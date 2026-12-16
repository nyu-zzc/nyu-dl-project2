"""Run greedy decoding on a CSV with id and expression columns."""

import argparse
import csv
import hashlib
import json
import re
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
PROJECT = ROOT / "model/project"
HELPER_SHA256 = {
    "pipeline_common.py": "78c86e1e9e8032ffef0fbe110999fe232451aec5b9a9668aa8745728211028a8",
    "demo_format.py": "d34b461e921aedfdbf60f53345267bb7647e5355a4537f94a31e636150ed80e4",
    "common.py": "d44b51a073d8a90afab4ca85973e2b2fc917e1f1672a1557734c18cedd7eb95e",
    "snapshot_guard.py": "f4008d114a7eaf2e507e036e5715ab43fcaea6c64a0119a80ce6e9a7f8a925d8",
    "base_snapshot_manifest.json": "4bd525e4f68f026a9d6738ecdcd2887423d053ac454783b29251757ec3d2a581",
    "official/reward.py": "2230f95ef6b24b0a17a1f07a4ece3fb43585f52d354d0ee8ac76fca83982e9db",
    # The pipeline runs this entry point for each validation checkpoint.
    "infer_fixed.py": "19706a7051e19bdeb8a05226ce247d4ecb616a851c1a67f63e16141d1283bff7",
}


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_input(path):
    """Read each expression verbatim and validate IDs and optional labels."""
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        names = reader.fieldnames or []
        need(
            len(names) == len(set(names)) and {"id", "expression"} <= set(names),
            "CSV must have unique column names including id and expression",
        )
        values = list(reader)
    need(bool(values), "CSV must contain at least one question")
    for row in values:
        need(None not in row and all(v is not None for v in row.values()), "Malformed CSV row")
        need(isinstance(row["id"], str) and bool(row["id"].strip()), "Each id must be nonempty")
        need(
            isinstance(row["expression"], str) and bool(row["expression"].strip()),
            "Each expression must be nonempty",
        )
        if "answer" in names:
            need(
                re.fullmatch(r"[+-]?[0-9]+", row["answer"].strip()) is not None,
                "Optional answer column must contain provided integer labels for all rows",
            )
            row["answer"] = int(row["answer"])
    need(len({r["id"] for r in values}) == len(values), "Input IDs must be unique")
    return values


def helpers():
    for name, expected in HELPER_SHA256.items():
        need(sha(PROJECT / name) == expected, "Source checksum mismatch for " + name)
    sys.path.insert(0, str(PROJECT))
    import pipeline_common

    return pipeline_common


def source_hashes():
    return {
        "predict.py": sha(__file__),
        **{"model/project/" + n: sha(PROJECT / n) for n in HELPER_SHA256},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--prompt", type=Path, default=ROOT / "model/prompt_local.json")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    a = parser.parse_args()
    if a.self_test:
        self_test()
        return
    need(
        all(getattr(a, n) is not None for n in ["model", "data", "adapter", "output"]),
        "Supply --model, --data, --adapter and --output",
    )
    need(not a.output.exists(), "Choose a new output directory")
    p = helpers()
    rows = read_input(a.data)
    tok = p.load_tokenizer(a.model)
    prompt = p.load_prompt(a.prompt, tok)
    pids = p.preflight_prompts(tok, prompt, rows)
    metadata = p.read_json(a.adapter / "experiment_metadata.json")
    need(
        metadata["stage"] == "grpo"
        and metadata["step"] in range(50, 301, 50)
        and metadata["prompt_sha256"] == sha(a.prompt)
        and metadata["adapter_files_sha256"] == p.adapter_files(a.adapter),
        "Checkpoint or prompt checksum mismatch",
    )
    need(metadata["parameter_audit"]["saved_lora_parameters"] == 995328, "Unexpected adapter size")
    if a.dry_run:
        print(
            json.dumps(
                {
                    "status": "input_preflight_passed",
                    "rows": len(rows),
                    "data_sha256": sha(a.data),
                    "max_prompt_tokens": max(map(len, pids)),
                    "generic_CSV": True,
                    "GPU_used": False,
                    "model_forward": False,
                    "entrypoint_sha256": sha(__file__),
                    "helper_sha256": HELPER_SHA256,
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
    net, tok = base_load(str(a.model), adapter_path=str(a.adapter), trainable=False)
    p.audit_model(net, False)
    net.eval()
    eos = eos_token_ids(net, tok)
    need(eos == [151645, 151643], "Pinned dual EOS configuration differs")
    need(net.generation_config.repetition_penalty == 1.1, "Expected repetition penalty 1.1")
    need(net.config._attn_implementation == "sdpa", "Pinned SDPA backend required")
    need(
        all(t.dtype == torch.bfloat16 for n, t in net.named_parameters() if ".lora_" not in n),
        "BF16 base execution is required; use a BF16-capable CUDA device",
    )
    a.output.mkdir(parents=True)
    m = {
        "status": "running",
        "entrypoint": "predict.py",
        "entrypoint_sha256": sha(__file__),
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
        "repetition_penalty": 1.1,
        "base_dtype": "bfloat16",
        "attention_implementation": "sdpa",
        "source_sha256": source_hashes(),
        "helper_sha256": HELPER_SHA256,
        "adapter_files_sha256": p.adapter_files(a.adapter),
        "checkpoint_metadata_sha256": sha(a.adapter / "experiment_metadata.json"),
        "native_eos_token_ids": eos,
        "answer_repairs": 0,
        "resampling": False,
        "input_contract": "Any nonempty unique-id CSV with expression; optional labels are evaluation only",
        "conditions_on_id_or_difficulty": False,
        "answer_used_in_prompt": False,
        "max_prompt_tokens": max(map(len, pids)),
        "prompt_truncation": False,
        "generation_config_sha256": sha(a.model / "generation_config.json"),
    }
    p.write_json(a.output / "inference_manifest.json", m)
    began = time.monotonic()
    results = []
    try:
        for start in range(0, len(rows), 8):
            chunk = rows[start : start + 8]
            inputs = tok(
                [p.render(tok, prompt, r["expression"]) for r in chunk],
                add_special_tokens=False,
                padding=True,
                return_tensors="pt",
            ).to("cuda")
            width = inputs["input_ids"].shape[1]
            need(
                [
                    x[mask.bool()].tolist()
                    for x, mask in zip(inputs["input_ids"], inputs["attention_mask"])
                ]
                == pids[start : start + len(chunk)],
                "Actual prompt tokens differ from preflight",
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
                    repetition_penalty=1.1,
                    eos_token_id=eos,
                )
            need(
                len(out) == len(chunk) and torch.equal(out[:, :width], inputs["input_ids"]),
                "Native prefix changed",
            )
            for j, r in enumerate(chunk):
                ids, terminated = p.trim_native(out[j, width:].tolist(), eos)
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
                p.append_json(a.output / "predictions.jsonl", rec)
            print(json.dumps({"inference_completed": len(results), "total": len(rows)}), flush=True)
        with (a.output / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["id", "answer"])
            writer.writeheader()
            writer.writerows({"id": r["id"], "answer": r["parsed_answer"]} for r in results)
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
                        "count": sum((r["difficulty"] or "unspecified") == d for r in results),
                        "correct": sum(
                            r["correct"] for r in results if (r["difficulty"] or "unspecified") == d
                        ),
                    }
                    for d in sorted({r["difficulty"] or "unspecified" for r in results})
                },
            )
            if all(r["difficulty"] is None for r in results):
                metrics["per_difficulty"] = {
                    "unspecified": {"count": len(rows), "correct": metrics["correct"]}
                }
        p.write_json(a.output / "metrics.json", metrics)
        m.update(
            status="completed",
            seconds=time.monotonic() - began,
            evidence_sha256={
                n: sha(a.output / n)
                for n in ["predictions.jsonl", "predictions.csv", "metrics.json"]
            },
        )
        p.write_json(a.output / "inference_manifest.json", m)
    except BaseException as exc:
        m.update(status="failed", failure=repr(exc))
        p.write_json(a.output / "inference_manifest.json", m)
        raise


def self_test():
    import tempfile
    import unittest

    class CSVContract(unittest.TestCase):
        def test_unseen_csv_and_optional_metadata_do_not_change_prompt(self):
            p = helpers()
            with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
                f = Path(tmp) / "fresh.csv"
                f.write_text(
                    "id,expression,difficulty,answer\nfreshA,Uninterpreted example,unknown,7\n",
                    encoding="utf-8",
                )
                row = read_input(f)[0]
                with self.assertRaises(ValueError):
                    p.dataset(f, False, True)
                prompt = {"system": "fixed", "shots": []}
                before = p.messages(prompt, row["expression"])
                row.update(id="changed-id", difficulty="changed", answer=-123)
                self.assertEqual(before, p.messages(prompt, row["expression"]))
                self.assertEqual(before[-1]["content"], "Calculate Uninterpreted example")

        def test_empty_duplicate_or_malformed_input_rejected(self):
            bad = [
                "id,expression\n",
                "id,expression\n,abc\n",
                "id,expression\na, \n",
                "id,expression\na,abc\na,def\n",
                "id,id,expression\na,b,abc\n",
                "id,expression,answer\na,abc,not-an-integer\n",
                "id,expression\na\n",
            ]
            with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
                f = Path(tmp) / "fixture.csv"
                for text in bad:
                    f.write_text(text, encoding="utf-8")
                    with self.assertRaises(ValueError):
                        read_input(f)

        def test_unlabeled_sources_preserve_literal_expression_and_id(self):
            with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
                f = Path(tmp) / "fixture.csv"
                f.write_text(
                    "id,expression,unused\nnew-001,  literal question  ,metadata\n",
                    encoding="utf-8",
                )
                row = read_input(f)[0]
                self.assertEqual(row["id"], "new-001")
                self.assertEqual(row["expression"], "  literal question  ")
                self.assertNotIn("answer", row)

    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(CSVContract)
    )
    need(result.wasSuccessful(), "CSV tests failed")


if __name__ == "__main__":
    main()
