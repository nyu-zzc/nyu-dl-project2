"""Fine-tune the third SFT adapter with variance-weighted question sampling."""

import argparse
import inspect
import json
import math
import random
import time
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from pipeline_common import (
    COMMIT,
    TRAIN_SHA,
    adapter_files,
    append_json,
    audit_model,
    dataset,
    ids_sha,
    initial_manifest,
    load_model,
    load_prompt,
    load_tokenizer,
    messages,
    model_hashes,
    own_adapter,
    preflight_prompts,
    read_json,
    require,
    sha,
    source_hashes,
    trim_native,
    write_json,
)
from trace_pool import verified_collection
from official.reward import parse_answer, INVALID


def shaped_score(text, label):
    """Award less partial credit as the relative error grows."""
    pred = parse_answer(text)
    reward = (
        1.0
        if pred == label
        else 0.0
        if pred == INVALID
        else 0.1 + 0.2 * max(0.0, 1.0 - abs(pred - label) / max(abs(label), 1))
    )
    return {
        "reward": reward,
        "parsed_answer": pred,
        "valid_format": pred != INVALID,
        "correct_final": pred == label,
    }


def weighted_order(records, steps=300, groups=8, seed=42):
    # Sampling peaks at p = 0.5, where the teacher gets half its draws right.
    weights = [max(0.15, 2 * math.sqrt(r["p"] * (1 - r["p"]))) for r in records]
    return random.Random(seed).choices(
        range(len(records)), weights=weights, k=steps * groups
    ), weights


class WeightedSampler:
    def __init__(self, order):
        require(len(order) % 8 == 0, "Whole eight-source generation batches required")
        self.order = order

    def __iter__(self):
        # TRL reuses a rollout of 128 completions across 16 microbatches.
        # Keep each group together until the last microbatch has been consumed.
        for start in range(0, len(self.order), 8):
            for _ in range(16):
                for source in self.order[start : start + 8]:
                    for _ in range(16):
                        yield source

    def __len__(self):
        return len(self.order) * 16 * 16


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--prompt", type=Path, required=True)
    p.add_argument("--init-adapter", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    require(not a.output.exists(), "Fresh output required")
    rows = dataset(a.train)
    tok = load_tokenizer(a.model)
    prompt = load_prompt(a.prompt, tok, rows)
    pids = preflight_prompts(tok, prompt, rows)
    parent = own_adapter(a.init_adapter)
    require(
        parent["stage"] == "sft" and parent["prompt_sha256"] == sha(a.prompt),
        "SFT adapter and GRPO prompt must match",
    )
    records, receipt = verified_collection(a.weights, rows, tok, sha(a.prompt), pids)
    require(receipt["collection_seed"] == 52, "Expected seed 52 for sampling weights")
    wm = read_json(a.weights / "manifest.json")
    require(
        wm["teacher_adapter_files_sha256"] == adapter_files(a.init_adapter),
        "Sampling weights teacher differs from SFT initialization",
    )
    order, weights = weighted_order(records)
    plan = {
        "method": "GRPO with shaped rewards and variance-weighted sampling",
        "train_sha256": TRAIN_SHA,
        "source_commit": COMMIT,
        "prompt_sha256": sha(a.prompt),
        "steps": 300,
        "groups_per_step": 8,
        "num_generations": 16,
        "global_completions": 128,
        "micro_batch": 8,
        "accumulation": 16,
        "lr": 2e-5,
        "beta": 0.0,
        "temperature": 1.0,
        "seed": 42,
        "schedule": "cosine",
        "warmup_ratio": 0.05,
        "max_completion_tokens": 128,
        "max_prompt_tokens": max(map(len, pids)),
        "weight_floor": 0.15,
        "weights": weights,
        "source_order": order,
        "source_order_sha256": ids_sha(order),
        "weight_collection_receipt": receipt,
        "initial_adapter_files_sha256": adapter_files(a.init_adapter),
        "reference_model_used": False,
        "loss": "TRL GRPO, one update per rollout",
        "validation_or_test_training": False,
    }
    if a.dry_run:
        print(
            json.dumps(
                {k: v for k, v in plan.items() if k not in ["weights", "source_order"]}, indent=2
            )
        )
        return
    import torch
    from datasets import Dataset
    from transformers import set_seed, TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    require(version("trl") == "0.18.1", "Generation buffer requires TRL 0.18.1")
    set_seed(42)
    torch.set_num_threads(8)
    net, tok = load_model(a.model, a.init_adapter, True)
    initial = model_hashes(net)
    a.output.mkdir(parents=True)
    write_json(a.output / "plan.json", plan)
    for row, ids in zip(rows, pids):
        append_json(
            a.output / "prompts.jsonl",
            {"source_id": row["id"], "prompt_ids": ids, "prompt_ids_sha256": ids_sha(ids)},
        )
    m = initial_manifest("grpo", a, prompt, net)
    m.update(
        plan_sha256=sha(a.output / "plan.json"),
        source_sha256={
            **source_hashes("train_grpo.py"),
            "trace_pool.py": sha(Path(__file__).with_name("trace_pool.py")),
        },
        initial_model_hashes=initial,
        initial_adapter_files_sha256=adapter_files(a.init_adapter),
        trl_trainer_sha256=sha(inspect.getfile(GRPOTrainer)),
        gpu=torch.cuda.get_device_name(),
        completed_steps=0,
    )
    write_json(a.output / "manifest.json", m)
    ds = Dataset.from_list(
        [
            {
                "prompt": messages(prompt, r["expression"]),
                "answer": r["answer"],
                "source_index": i,
                "source_id": r["id"],
            }
            for i, r in enumerate(rows)
        ]
    )
    pending = {}
    active = {}
    used = {}
    totals = Counter()
    seen = Counter()
    current_capture = []

    def reward(completions, answer, source_index, **kw):
        texts = [x[0]["content"] if isinstance(x, list) else x for x in completions]
        require(
            len(texts) == 128 and source_index == pending["source_indices"],
            "Reward batch/source mismatch",
        )
        native = kw["completion_ids"]
        require(
            tok.batch_decode(native, skip_special_tokens=True) == texts, "Native IDs/text mismatch"
        )
        scores = [shaped_score(t, int(y)) for t, y in zip(texts, answer)]
        pending.update(scores=scores, texts=texts, native_ids=native)
        return [x["reward"] for x in scores]

    class Trainer(GRPOTrainer):
        capture = False

        def _get_train_sampler(self, dataset=None):
            require(self.accelerator.num_processes == 1, "Single process required")
            return WeightedSampler(order)

        def _get_per_token_logps(
            self, model, input_ids, attention_mask, logits_to_keep, batch_size=None
        ):
            out = super()._get_per_token_logps(
                model, input_ids, attention_mask, logits_to_keep, batch_size
            )
            if self.capture:
                current_capture.append(out.detach())
            return out

        def _generate_and_score_completions(self, inputs):
            step = self.state.global_step
            require(
                len(inputs) == 128 and step == totals["rollouts"],
                "Unexpected generation buffer/counter",
            )
            expected = [i for i in order[step * 8 : (step + 1) * 8] for _ in range(16)]
            actual = [x["source_index"] for x in inputs]
            require(actual == expected, "Weighted order not preserved")
            for x in inputs:
                require(
                    x["source_id"] == rows[x["source_index"]]["id"]
                    and x["answer"] == rows[x["source_index"]]["answer"]
                    and x["prompt"] == messages(prompt, rows[x["source_index"]]["expression"]),
                    "Train prompt/label mismatch",
                )
            pending.clear()
            pending["source_indices"] = actual
            out = super()._generate_and_score_completions(inputs)
            reward_tensor = torch.tensor(
                [x["reward"] for x in pending["scores"]], device=out["advantages"].device
            ).reshape(8, 16)
            advantages = (reward_tensor - reward_tensor.mean(1, keepdim=True)) / (
                reward_tensor.std(1, keepdim=True) + 1e-4
            )
            require(
                torch.equal(advantages.flatten(), out["advantages"]),
                "TRL advantage differs from shaped groups",
            )
            native = [
                ids[mask.bool()].tolist()
                for ids, mask in zip(out["completion_ids"], out["completion_mask"])
            ]
            require(
                native == pending["native_ids"] and out["old_per_token_logps"] is None,
                "Generated completion differs from rollout buffer",
            )
            actualp = [
                ids[mask.bool()].tolist()
                for ids, mask in zip(out["prompt_ids"], out["prompt_mask"])
            ]
            require(actualp == [pids[i] for i in actual], "TRL truncated/changed prompt")
            active.clear()
            for pos, (src, ids, text, score) in enumerate(
                zip(actual, native, pending["texts"], pending["scores"])
            ):
                trimmed, terminated = trim_native(ids, [tok.eos_token_id])
                require(trimmed == ids, "GRPO first-EOS mismatch")
                eid = step * 128 + pos
                active[eid] = {"ids": ids, "advantage": float(out["advantages"][pos])}
                append_json(
                    a.output / "raw_completions.jsonl",
                    {
                        "step_before_update": step,
                        "evidence_id": eid,
                        "position": pos,
                        "source_index": src,
                        "source_id": rows[src]["id"],
                        "expression": rows[src]["expression"],
                        "provided_answer": rows[src]["answer"],
                        "prompt_ids_sha256": ids_sha(pids[src]),
                        "completion_ids": ids,
                        "completion_ids_sha256": ids_sha(ids),
                        "generated_text": text,
                        "terminated_with_eos": terminated,
                        "truncated": not terminated,
                        "advantage": float(out["advantages"][pos]),
                        **score,
                    },
                )
            out["evidence_index"] = torch.arange(
                step * 128, (step + 1) * 128, device=out["advantages"].device
            )
            seen.update(order[step * 8 : (step + 1) * 8])
            tokens = sum(map(len, native))
            totals.update(
                rollouts=1, generated_completions=128, generated_tokens=tokens, source_groups=8
            )
            append_json(
                a.output / "rollouts.jsonl",
                {
                    "step_before_update": step,
                    "source_indices": order[step * 8 : (step + 1) * 8],
                    "mean_reward": float(reward_tensor.mean()),
                    "std_by_group": reward_tensor.std(1).tolist(),
                    "correct_per_group": [
                        sum(x["correct_final"] for x in pending["scores"][i : i + 16])
                        for i in range(0, 128, 16)
                    ],
                    "zero_reward_std_groups": int((reward_tensor.std(1) == 0).sum()),
                    "generated_tokens": tokens,
                    "cumulative_unique_sources": len(seen),
                    "totals": dict(totals),
                },
            )
            return out

        def _compute_loss(self, model, inputs):
            require(
                not self.capture and self.beta == 0 and self.num_iterations == 1,
                "Unexpected objective configuration",
            )
            current_capture.clear()
            self.capture = True
            try:
                loss = super()._compute_loss(model, inputs)
            finally:
                self.capture = False
            require(
                len(current_capture) == 1 and bool(torch.isfinite(loss)),
                "Unexpected/nonfinite policy forward",
            )
            logps = current_capture[0]
            step = self.state.global_step
            uses = used.setdefault(step, Counter())
            for j, eid in enumerate(inputs["evidence_index"].tolist()):
                mask = inputs["completion_mask"][j].bool()
                ids = inputs["completion_ids"][j][mask].tolist()
                require(
                    eid in active
                    and ids == active[eid]["ids"]
                    and float(inputs["advantages"][j]) == active[eid]["advantage"],
                    "Loss-use evidence mismatch",
                )
                uses[eid] += 1
                require(uses[eid] == 1, "Completion reused within optimizer update")
                append_json(
                    a.output / "token_logps.jsonl",
                    {
                        "step_before_update": step,
                        "evidence_id": eid,
                        "completion_ids": ids,
                        "advantage": active[eid]["advantage"],
                        "policy_logps": logps[j][mask].tolist(),
                        "old_is_detached_current": True,
                    },
                )
            append_json(
                a.output / "micro_losses.jsonl",
                {
                    "step_before_update": step,
                    "completion_count": len(inputs["evidence_index"]),
                    "completion_tokens": int(inputs["completion_mask"].sum()),
                    "trl_returned_loss": float(loss.detach()),
                    "gradient_accumulation": 16,
                },
            )
            return loss

    class Evidence(TrainerCallback):
        def on_pre_optimizer_step(self, args, state, control, model=None, optimizer=None, **kw):
            grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
            require(
                grads and all(bool(torch.isfinite(g).all()) for g in grads),
                "Nonfinite/missing gradients",
            )
            require(
                all(p.grad is None for n, p in model.named_parameters() if ".lora_" not in n),
                "Base gradient is forbidden",
            )
            append_json(
                a.output / "gradients.jsonl",
                {
                    "step_before_update": state.global_step,
                    "gradient_tensors": len(grads),
                    "post_clip_l2": math.sqrt(
                        sum(float(g.detach().double().square().sum()) for g in grads)
                    ),
                    "learning_rates": [g["lr"] for g in optimizer.param_groups],
                    "base_grads_absent": True,
                },
            )

        def on_step_end(self, args, state, control, optimizer=None, **kw):
            old = state.global_step - 1
            require(
                len(used.get(old, {})) == 128 and sum(used[old].values()) == 128,
                "Expected one loss term for each of the 128 completions",
            )
            steps = [float(v["step"]) for v in optimizer.state.values()]
            require(
                len(steps) == 240 and all(x == state.global_step for x in steps),
                "Adam states/step count mismatch",
            )
            totals["optimizer_steps"] = state.global_step
            print(
                json.dumps(
                    {
                        "step": state.global_step,
                        "mean_reward": float(sum(x["reward"] for x in pending["scores"]) / 128),
                        "unique_sources": len(seen),
                    }
                ),
                flush=True,
            )

        def on_log(self, args, state, control, logs=None, **kw):
            append_json(
                a.output / "training_log.jsonl", {"step": state.global_step, **(logs or {})}
            )

        def on_save(self, args, state, control, **kw):
            folder = a.output / f"checkpoint-{state.global_step}"
            write_json(
                folder / "experiment_metadata.json",
                {
                    "stage": "grpo",
                    "step": state.global_step,
                    "prompt_sha256": sha(a.prompt),
                    "train_sha256": TRAIN_SHA,
                    "source_sha256": m["source_sha256"],
                    "plan_sha256": m["plan_sha256"],
                    "parameter_audit": audit_model(net, True),
                    "adapter_files_sha256": adapter_files(folder),
                    "optimizer_sha256": sha(folder / "optimizer.pt"),
                    "scheduler_sha256": sha(folder / "scheduler.pt"),
                    "evidence_prefix_sha256": {
                        n: sha(a.output / n)
                        for n in [
                            "raw_completions.jsonl",
                            "token_logps.jsonl",
                            "rollouts.jsonl",
                            "gradients.jsonl",
                            "micro_losses.jsonl",
                        ]
                    },
                },
            )

    cfg = GRPOConfig(
        output_dir=str(a.output),
        max_steps=300,
        per_device_train_batch_size=8,
        gradient_accumulation_steps=16,
        generation_batch_size=128,
        num_generations=16,
        max_prompt_length=512,
        max_completion_length=128,
        learning_rate=2e-5,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        max_grad_norm=1.0,
        temperature=1.0,
        top_p=1.0,
        top_k=None,
        beta=0.0,
        loss_type="grpo",
        num_iterations=1,
        bf16=True,
        fp16=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        use_vllm=False,
        logging_steps=1,
        save_strategy="steps",
        save_steps=50,
        save_total_limit=None,
        report_to="none",
        remove_unused_columns=False,
        seed=42,
        data_seed=42,
        weight_decay=0.0,
        dataloader_num_workers=0,
        disable_tqdm=True,
    )
    if hasattr(cfg, "shuffle_dataset"):
        cfg.shuffle_dataset = False
    write_json(a.output / "grpo_config.json", cfg.to_dict())
    trainer = Trainer(
        model=net,
        args=cfg,
        processing_class=tok,
        reward_funcs=reward,
        train_dataset=ds,
        callbacks=[Evidence()],
    )
    require(
        trainer.accelerator.num_processes == 1 and trainer.ref_model is None,
        "Unexpected reference model with beta = 0",
    )
    m.update(status="training", actual_generation_config=trainer.generation_config.to_dict())
    write_json(a.output / "manifest.json", m)
    beg = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    try:
        trainer.train()
        require(
            trainer.state.global_step == totals["optimizer_steps"] == totals["rollouts"] == 300
            and seen == Counter(order),
            "Actual training schedule differs",
        )
        final = model_hashes(net)
        require(final["base"] == initial["base"], "Frozen base changed")
        trainer.save_model(str(a.output / "adapter"))
        m.update(
            status="completed",
            completed_steps=300,
            training_seconds=time.monotonic() - beg,
            peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
            totals=dict(totals),
            actual_unique_sources=len(seen),
            source_multiplicity=dict(seen),
            final_model_hashes=final,
            base_unchanged=True,
            adapter_files_sha256=adapter_files(a.output / "adapter"),
            final_parameter_audit=audit_model(net, True),
        )
    except BaseException as exc:
        m.update(
            status="failed",
            completed_steps=trainer.state.global_step,
            failure=repr(exc),
            totals=dict(totals),
        )
        raise
    finally:
        m["evidence_sha256"] = {
            n: sha(a.output / n)
            for n in [
                "plan.json",
                "prompts.jsonl",
                "grpo_config.json",
                "raw_completions.jsonl",
                "token_logps.jsonl",
                "rollouts.jsonl",
                "gradients.jsonl",
                "micro_losses.jsonl",
                "training_log.jsonl",
            ]
            if (a.output / n).exists()
        }
        write_json(a.output / "manifest.json", m)


if __name__ == "__main__":
    main()
