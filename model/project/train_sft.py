"""Train a fresh LoRA adapter on the pooled traces from this and earlier rounds."""

import argparse
import json
import math
import time
from pathlib import Path
from pipeline_common import (
    TRAIN_SHA,
    adapter_files,
    append_json,
    audit_model,
    dataset,
    initial_manifest,
    load_model,
    load_prompt,
    load_tokenizer,
    model_hashes,
    preflight_prompts,
    require,
    sha,
    source_hashes,
    write_json,
)
from trace_pool import verified_collection, choose_pairs, collate, completion_ce_sum


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--prompt", type=Path, required=True)
    p.add_argument("--collections", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--micro-batch", type=int, choices=[4, 8], default=4)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    require(not a.output.exists(), "Fresh output required")
    require(1 <= len(a.collections) <= 3, "Three prescribed cumulative rounds only")
    rows = dataset(a.train)
    tok = load_tokenizer(a.model)
    prompt = load_prompt(a.prompt, tok, rows)
    pids = preflight_prompts(tok, prompt, rows)
    records = []
    receipts = []
    for folder in a.collections:
        rec, receipt = verified_collection(folder, rows, tok, sha(a.prompt), pids)
        records.append(rec)
        receipts.append(receipt)
    require(
        [x["collection_seed"] for x in receipts] == [43, 44, 45][: len(receipts)],
        "Cumulative collection sequence differs",
    )
    pairs, rng = choose_pairs(records)
    byid = {r["id"]: i for i, r in enumerate(rows)}
    for x in pairs:
        x["prompt_ids"] = pids[byid[x["source_id"]]]
        x["completion_ids"] = tok(x["target_text"] + tok.eos_token, add_special_tokens=False)[
            "input_ids"
        ]
        require(
            x["completion_ids"][-1] == tok.eos_token_id and len(x["completion_ids"]) <= 129,
            "Bad full supervised completion/EOS",
        )
    total = math.ceil(len(pairs) / 32) * 4
    warmup = int(0.05 * total)
    plan = {
        "examples": len(pairs),
        "unique_sources": len({x["source_id"] for x in pairs}),
        "epochs": 4,
        "effective_batch": 32,
        "micro_batch": a.micro_batch,
        "seed": 42,
        "lr": 2e-4,
        "schedule": "cosine",
        "warmup_steps": warmup,
        "total_updates": total,
        "max_per_source": 3,
        "collection_receipts": receipts,
        "full_completion_tokens_per_epoch": sum(len(x["completion_ids"]) for x in pairs),
        "fresh_base_each_round": True,
        "CLEAN_and_canonical": True,
        "process_equations_verified": False,
        "supervision": "stripped teacher completion followed by EOS",
        "max_prompt_tokens": max(map(len, pids)),
    }
    if a.dry_run:
        print(json.dumps(plan, indent=2))
        return
    import torch
    from transformers import set_seed, get_cosine_schedule_with_warmup

    set_seed(42)
    torch.set_num_threads(8)
    net, tok = load_model(a.model, trainable=True, fresh_mixed=True)
    net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    net.enable_input_require_grads()
    net.config.use_cache = False
    net.train()
    initial = model_hashes(net)
    audit = audit_model(net, True)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.0)
    sched = get_cosine_schedule_with_warmup(opt, warmup, total)
    a.output.mkdir(parents=True)
    write_json(a.output / "plan.json", plan)
    for i, x in enumerate(pairs):
        x["example_index"] = i
        append_json(a.output / "selected_examples.jsonl", x)
    metadata_args = argparse.Namespace(
        **{**vars(a), "collections": [str(folder) for folder in a.collections]}
    )
    m = initial_manifest("sft", metadata_args, prompt, net)
    m.update(
        plan_sha256=sha(a.output / "plan.json"),
        source_sha256={
            **source_hashes("train_sft.py"),
            "trace_pool.py": sha(Path(__file__).with_name("trace_pool.py")),
        },
        initial_model_hashes=initial,
        gpu=torch.cuda.get_device_name(),
        completed_steps=0,
        total_updates=total,
        selected_examples_sha256=sha(a.output / "selected_examples.jsonl"),
    )
    write_json(a.output / "manifest.json", m)

    def save(step, folder):
        folder.mkdir(parents=True, exist_ok=False)
        net.save_pretrained(folder)
        torch.save(opt.state_dict(), folder / "optimizer.pt")
        torch.save(sched.state_dict(), folder / "scheduler.pt")
        write_json(
            folder / "experiment_metadata.json",
            {
                "stage": "sft",
                "step": step,
                "total_updates": total,
                "prompt_sha256": sha(a.prompt),
                "train_sha256": TRAIN_SHA,
                "parameter_audit": audit_model(net, True),
                "source_sha256": m["source_sha256"],
                "plan_sha256": m["plan_sha256"],
                "adapter_files_sha256": adapter_files(folder),
                "optimizer_sha256": sha(folder / "optimizer.pt"),
                "scheduler_sha256": sha(folder / "scheduler.pt"),
                "training_log_prefix_sha256": sha(a.output / "training_log.jsonl"),
            },
        )

    beg = time.monotonic()
    step = 0
    torch.cuda.reset_peak_memory_stats()
    try:
        for epoch in range(4):
            rng.shuffle(pairs)
            for begin in range(0, len(pairs), 32):
                chunk = pairs[begin : begin + 32]
                denom = sum(len(x["completion_ids"]) for x in chunk)
                opt.zero_grad(set_to_none=True)
                numerator = 0.0
                lr = opt.param_groups[0]["lr"]
                for j in range(0, len(chunk), a.micro_batch):
                    ids, attention, labels = collate(
                        chunk[j : j + a.micro_batch], tok.pad_token_id, "cuda"
                    )
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        loss_sum = completion_ce_sum(net, ids, attention, labels)
                    require(bool(torch.isfinite(loss_sum)), "Nonfinite CE")
                    (loss_sum / denom).backward()
                    numerator += float(loss_sum.detach())
                require(
                    all(p.grad is None for n, p in net.named_parameters() if ".lora_" not in n),
                    "Frozen base received a gradient",
                )
                norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
                require(bool(torch.isfinite(norm)), "Nonfinite gradient")
                opt.step()
                sched.step()
                step += 1
                log = {
                    "step": step,
                    "epoch": epoch + 1,
                    "batch_examples": len(chunk),
                    "example_indices": [x["example_index"] for x in chunk],
                    "source_ids": [x["source_id"] for x in chunk],
                    "supervised_completion_tokens": denom,
                    "ce_sum": numerator,
                    "loss": numerator / denom,
                    "unclipped_gradient_norm": float(norm),
                    "learning_rate_used": lr,
                    "next_learning_rate": opt.param_groups[0]["lr"],
                    "elapsed_seconds": time.monotonic() - beg,
                }
                append_json(a.output / "training_log.jsonl", log)
                print(
                    json.dumps(
                        {
                            k: log[k]
                            for k in [
                                "step",
                                "epoch",
                                "loss",
                                "learning_rate_used",
                                "elapsed_seconds",
                            ]
                        }
                    ),
                    flush=True,
                )
            save(step, a.output / f"checkpoint-{step}")
        require(step == total, "Optimizer update count mismatch")
        final = model_hashes(net)
        require(final["base"] == initial["base"], "Frozen base changed")
        save(step, a.output / "adapter")
        m.update(
            status="completed",
            completed_steps=step,
            training_seconds=time.monotonic() - beg,
            peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
            final_model_hashes=final,
            base_unchanged=True,
            final_parameter_audit=audit_model(net, True),
            adapter_files_sha256=adapter_files(a.output / "adapter"),
            evidence_sha256={
                n: sha(a.output / n)
                for n in ["plan.json", "selected_examples.jsonl", "training_log.jsonl"]
            },
        )
        write_json(a.output / "manifest.json", m)
    except BaseException as exc:
        m.update(status="failed", completed_steps=step, failure=repr(exc))
        write_json(a.output / "manifest.json", m)
        raise


if __name__ == "__main__":
    main()
