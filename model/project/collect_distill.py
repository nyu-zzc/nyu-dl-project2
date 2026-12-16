"""Sample eight completions per training question from the current teacher."""

import argparse
import json
import time
from pathlib import Path
from pipeline_common import (
    TRAIN_SHA,
    adapter_files,
    append_json,
    dataset,
    ids_sha,
    initial_manifest,
    load_model,
    load_prompt,
    load_tokenizer,
    model_hashes,
    own_adapter,
    preflight_prompts,
    render,
    require,
    sha,
    source_hashes,
    trim_native,
    write_json,
)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--model", type=Path, required=True)
    a.add_argument("--train", type=Path, required=True)
    a.add_argument("--prompt", type=Path, required=True)
    a.add_argument("--adapter", type=Path)
    a.add_argument("--output", type=Path, required=True)
    a.add_argument("--seed", type=int, required=True)
    a.add_argument("--temperature", type=float, required=True)
    a.add_argument("--batch", type=int, default=8)
    a.add_argument("--dry-run", action="store_true")
    args = a.parse_args()
    require(
        (args.seed, args.temperature) in [(43, 0.8), (44, 1.0), (45, 1.0), (52, 1.0)]
        and args.batch == 8,
        "Unexpected collection seed, temperature or batch size",
    )
    require(
        (args.seed == 43) == (args.adapter is None),
        "Use the base model in round 1 and the previous SFT adapter thereafter",
    )
    require(not args.output.exists(), "Use a new output directory")
    rows = dataset(args.train)
    tok = load_tokenizer(args.model)
    prompt = load_prompt(args.prompt, tok, rows)
    prompt_ids = preflight_prompts(tok, prompt, rows)
    if args.adapter:
        own_adapter(args.adapter)
    pre = {
        "sources": len(rows),
        "samples_per_source": 8,
        "total_completions": len(rows) * 8,
        "max_prompt_tokens": max(map(len, prompt_ids)),
        "prompt_sha256": sha(args.prompt),
        "train_sha256": TRAIN_SHA,
        "seed": args.seed,
        "temperature": args.temperature,
    }
    if args.dry_run:
        print(json.dumps(pre))
        return
    import torch
    from transformers import set_seed
    from common import eos_token_ids
    from official.reward import parse_answer, INVALID

    set_seed(args.seed)
    torch.set_num_threads(8)
    model, tok = load_model(args.model, args.adapter)
    model.eval()
    eos = eos_token_ids(model, tok)
    initial = model_hashes(model)
    args.output.mkdir(parents=True)
    m = initial_manifest("distill", args, prompt, model)
    m.update(
        pre,
        source_sha256=source_hashes("collect_distill.py"),
        initial_model_hashes=initial,
        native_eos_token_ids=eos,
        teacher_adapter_files_sha256=adapter_files(args.adapter) if args.adapter else None,
        gpu=torch.cuda.get_device_name(),
    )
    write_json(args.output / "manifest.json", m)
    ncorrect = ntokens = 0
    beg = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    try:
        for start in range(0, len(rows), args.batch):
            chunk = rows[start : start + args.batch]
            batch = tok(
                [render(tok, prompt, r["expression"]) for r in chunk],
                padding=True,
                add_special_tokens=False,
                return_tensors="pt",
            ).to("cuda")
            width = batch["input_ids"].shape[1]
            require(width <= 512, "Prompt truncation forbidden")
            require(
                [
                    x[mask.bool()].tolist()
                    for x, mask in zip(batch["input_ids"], batch["attention_mask"])
                ]
                == prompt_ids[start : start + len(chunk)],
                "Actual prompt tokens differ from preflight evidence",
            )
            with torch.inference_mode():
                generated = model.generate(
                    **batch,
                    max_new_tokens=128,
                    do_sample=True,
                    temperature=args.temperature,
                    top_p=1.0,
                    top_k=0,
                    num_return_sequences=8,
                    pad_token_id=tok.pad_token_id,
                    use_cache=True,
                )
            require(
                generated.shape[0] == len(chunk) * 8
                and torch.equal(generated[:, :width], batch["input_ids"].repeat_interleave(8, 0)),
                "Native generated prefix mismatch",
            )
            batchcorrect = 0
            for local, r in enumerate(chunk):
                correct = []
                for draw in range(8):
                    ids, terminated = trim_native(generated[local * 8 + draw, width:].tolist(), eos)
                    text = tok.decode(ids, skip_special_tokens=True)
                    pred = parse_answer(text)
                    ok = pred == r["answer"]
                    ncorrect += ok
                    batchcorrect += ok
                    ntokens += len(ids)
                    raw = {
                        "raw_index": (start + local) * 8 + draw,
                        "source_index": start + local,
                        "source_id": r["id"],
                        "expression": r["expression"],
                        "provided_answer": r["answer"],
                        "difficulty": r["difficulty"],
                        "draw": draw,
                        "prompt_ids": prompt_ids[start + local],
                        "prompt_ids_sha256": ids_sha(prompt_ids[start + local]),
                        "completion_ids": ids,
                        "completion_ids_sha256": ids_sha(ids),
                        "completion_tokens_including_eos": len(ids),
                        "terminated_with_eos": terminated,
                        "truncated": not terminated,
                        "generated_text": text,
                        "parsed_answer": pred,
                        "valid_format": pred != INVALID,
                        "correct_final": ok,
                    }
                    append_json(args.output / "raw_generations.jsonl", raw)
                    if ok:
                        correct.append(text.strip())
                append_json(
                    args.output / "traces.jsonl",
                    {
                        "id": r["id"],
                        "expression": r["expression"],
                        "answer": r["answer"],
                        "difficulty": r["difficulty"],
                        "p": len(correct) / 8,
                        "correct": sorted(set(correct)),
                    },
                )
            log = {
                "batch": start // args.batch,
                "sources_completed": start + len(chunk),
                "generated_completions": (start + len(chunk)) * 8,
                "batch_correct": batchcorrect,
                "cumulative_correct": ncorrect,
                "generated_completion_tokens": ntokens,
                "elapsed_seconds": time.monotonic() - beg,
            }
            append_json(args.output / "batch_log.jsonl", log)
            print(json.dumps(log), flush=True)
        final = model_hashes(model)
        require(initial == final, "Frozen collection teacher changed")
        m.update(
            status="completed",
            completed_sources=len(rows),
            generated_completions=len(rows) * 8,
            correct_completions=ncorrect,
            generated_completion_tokens=ntokens,
            seconds=time.monotonic() - beg,
            final_model_hashes=final,
            teacher_unchanged=True,
            peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
            evidence_sha256={
                n: sha(args.output / n)
                for n in ["raw_generations.jsonl", "traces.jsonl", "batch_log.jsonl"]
            },
        )
        write_json(args.output / "manifest.json", m)
    except BaseException as exc:
        m.update(status="failed", failure=repr(exc), seconds=time.monotonic() - beg)
        write_json(args.output / "manifest.json", m)
        raise


if __name__ == "__main__":
    main()
