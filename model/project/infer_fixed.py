"""Evaluate a training checkpoint on a course split."""

import argparse
import csv
import json
import time
from pathlib import Path
from pipeline_common import (
    TEST_SHA,
    adapter_files,
    append_json,
    audit_model,
    dataset,
    load_prompt,
    load_tokenizer,
    own_adapter,
    preflight_prompts,
    read_json,
    render,
    require,
    sha,
    source_hashes,
    trim_native,
    write_json,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--prompt", type=Path, required=True)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--allow-test", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    require(
        not a.output.exists() and a.batch == 8,
        "Expected a new output directory and a batch size of 8",
    )
    rows = dataset(a.data, False, a.allow_test)
    require(
        sha(a.data) != TEST_SHA or a.adapter is not None,
        "Test generation requires an explicitly selected trained adapter",
    )
    tok = load_tokenizer(a.model)
    prompt = load_prompt(a.prompt, tok)
    pids = preflight_prompts(tok, prompt, rows)
    if a.adapter:
        # SFT saves one adapter per round. GRPO saves a checkpoint every 50 steps.
        if a.adapter.name.startswith("checkpoint-"):
            meta = read_json(a.adapter / "experiment_metadata.json")
            require(
                meta["stage"] == "grpo"
                and meta["prompt_sha256"] == sha(a.prompt)
                and meta["adapter_files_sha256"] == adapter_files(a.adapter),
                "Checkpoint metadata mismatch",
            )
        else:
            own_adapter(a.adapter)
    if a.dry_run:
        print(
            json.dumps(
                {
                    "rows": len(rows),
                    "max_prompt_tokens": max(map(len, pids)),
                    "one_greedy": True,
                    "prompt_sha256": sha(a.prompt),
                }
            )
        )
        return
    import torch
    from transformers import set_seed
    from common import load_model as base_load, eos_token_ids
    from official.reward import parse_answer, INVALID

    set_seed(42)
    torch.set_num_threads(8)
    net, tok = base_load(
        str(a.model), adapter_path=str(a.adapter) if a.adapter else None, trainable=False
    )
    audit_model(net, False)
    net.eval()
    eos = eos_token_ids(net, tok)
    a.output.mkdir(parents=True)
    m = {
        "status": "running",
        "count": len(rows),
        "data_sha256": sha(a.data),
        "prompt_sha256": sha(a.prompt),
        "prompt": prompt,
        "max_new_tokens": 128,
        "do_sample": False,
        "num_return_sequences": 1,
        "num_beams": 1,
        "batch_size": 8,
        "seed": 42,
        "source_sha256": source_hashes("infer_fixed.py"),
        "adapter_files_sha256": adapter_files(a.adapter) if a.adapter else None,
        "native_eos_token_ids": eos,
        "answer_repairs": 0,
        "resampling": False,
    }
    write_json(a.output / "inference_manifest.json", m)
    beg = time.monotonic()
    results = []
    try:
        for start in range(0, len(rows), 8):
            chunk = rows[start : start + 8]
            inputs = tok(
                [render(tok, prompt, r["expression"]) for r in chunk],
                add_special_tokens=False,
                padding=True,
                return_tensors="pt",
            ).to("cuda")
            width = inputs["input_ids"].shape[1]
            require(
                [
                    x[mask.bool()].tolist()
                    for x, mask in zip(inputs["input_ids"], inputs["attention_mask"])
                ]
                == pids[start : start + len(chunk)],
                "Actual prompt tokens differ from preflight evidence",
            )
            with torch.inference_mode():
                out = net.generate(
                    **inputs,
                    max_new_tokens=128,
                    do_sample=False,
                    num_beams=1,
                    num_return_sequences=1,
                    pad_token_id=tok.pad_token_id,
                    use_cache=True,
                )
            require(
                len(out) == len(chunk) and torch.equal(out[:, :width], inputs["input_ids"]),
                "Native prefix changed",
            )
            for j, r in enumerate(chunk):
                ids, terminated = trim_native(out[j, width:].tolist(), eos)
                text = tok.decode(ids, skip_special_tokens=True)
                answer = parse_answer(text)
                rec = {
                    "id": r["id"],
                    "expression": r["expression"],
                    "difficulty": r.get("difficulty"),
                    "generated_text": text,
                    "parsed_answer": answer,
                    "valid_format": answer != INVALID,
                    "completion_ids": ids,
                    "completion_tokens_including_eos": len(ids),
                    "terminated_with_eos": terminated,
                }
                if "answer" in r:
                    rec.update(reference_answer=r["answer"], correct=answer == r["answer"])
                results.append(rec)
                append_json(a.output / "predictions.jsonl", rec)
            print(json.dumps({"inference_completed": len(results), "total": len(rows)}), flush=True)
        with (a.output / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
            z = csv.DictWriter(f, fieldnames=["id", "answer"])
            z.writeheader()
            z.writerows({"id": r["id"], "answer": r["parsed_answer"]} for r in results)
        metrics = {
            "count": len(rows),
            "valid_format": sum(r["valid_format"] for r in results),
            "invalid": sum(not r["valid_format"] for r in results),
        }
        if "answer" in rows[0]:
            metrics.update(
                correct=sum(r["correct"] for r in results),
                accuracy=sum(r["correct"] for r in results) / len(rows),
                per_difficulty={
                    d: {
                        "count": sum(r["difficulty"] == d for r in results),
                        "correct": sum(r["correct"] for r in results if r["difficulty"] == d),
                    }
                    for d in ["easy", "medium", "hard"]
                },
            )
        write_json(a.output / "metrics.json", metrics)
        m.update(
            status="completed",
            seconds=time.monotonic() - beg,
            evidence_sha256={
                n: sha(a.output / n)
                for n in ["predictions.jsonl", "predictions.csv", "metrics.json"]
            },
        )
        write_json(a.output / "inference_manifest.json", m)
    except BaseException as exc:
        m.update(status="failed", failure=repr(exc))
        write_json(a.output / "inference_manifest.json", m)
        raise


if __name__ == "__main__":
    main()
