"""Plan or run three rounds of self-distillation followed by GRPO."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROUND = Path(__file__).resolve().parent
PROJECT = ROUND / "project"
sys.path.insert(0, str(PROJECT))
from pipeline_common import sha, read_json, write_json, require, adapter_files, TRAIN_SHA, VAL_SHA


def stage_commands(model, train, validation, prompt, runs, micro=4):
    """Use each SFT adapter as the teacher for the next collection."""

    def command(script, *tail):
        return [
            sys.executable,
            "-B",
            str(PROJECT / script),
            "--model",
            str(model),
            "--prompt",
            str(prompt),
            *map(str, tail),
        ]

    stages = [
        {
            "name": "base_validation",
            "kind": "infer",
            "output": runs / "base_validation",
            "command": command(
                "infer_fixed.py", "--data", validation, "--output", runs / "base_validation"
            ),
        }
    ]
    collections = []
    for i, (seed, temp) in enumerate([(43, 0.8), (44, 1.0), (45, 1.0)], 1):
        collect = runs / f"distill_r{i}"
        teacher = runs / f"sft_r{i - 1}" / "adapter" if i > 1 else None
        tail = ["--train", train, "--output", collect, "--seed", seed, "--temperature", temp] + (
            ["--adapter", teacher] if teacher else []
        )
        stages.append(
            {
                "name": f"distill_r{i}",
                "kind": "distill",
                "output": collect,
                "teacher": teacher,
                "seed": seed,
                "command": command("collect_distill.py", *tail),
            }
        )
        collections.append(collect)
        sft = runs / f"sft_r{i}"
        stages.append(
            {
                "name": f"sft_r{i}",
                "kind": "sft",
                "output": sft,
                "collections": collections[:],
                "command": command(
                    "train_sft.py",
                    "--train",
                    train,
                    "--collections",
                    *collections,
                    "--micro-batch",
                    micro,
                    "--output",
                    sft,
                ),
            }
        )
        stages.append(
            {
                "name": f"sft_r{i}_validation",
                "kind": "infer",
                "output": sft / "validation",
                "teacher": sft / "adapter",
                "command": command(
                    "infer_fixed.py",
                    "--data",
                    validation,
                    "--adapter",
                    sft / "adapter",
                    "--output",
                    sft / "validation",
                ),
            }
        )
    collect = runs / "distill_weights"
    teacher = runs / "sft_r3" / "adapter"
    stages.append(
        {
            "name": "distill_weights",
            "kind": "distill",
            "output": collect,
            "teacher": teacher,
            "seed": 52,
            "command": command(
                "collect_distill.py",
                "--train",
                train,
                "--adapter",
                teacher,
                "--output",
                collect,
                "--seed",
                52,
                "--temperature",
                1.0,
            ),
        }
    )
    grpo = runs / "grpo"
    stages.append(
        {
            "name": "grpo",
            "kind": "grpo",
            "output": grpo,
            "teacher": teacher,
            "weights": collect,
            "command": command(
                "train_grpo.py",
                "--train",
                train,
                "--init-adapter",
                teacher,
                "--weights",
                collect,
                "--output",
                grpo,
            ),
        }
    )
    for step in range(50, 301, 50):
        stages.append(
            {
                "name": f"grpo_validation_{step}",
                "kind": "infer",
                "output": grpo / f"validation-{step}",
                "teacher": grpo / f"checkpoint-{step}",
                "step": step,
                "command": command(
                    "infer_fixed.py",
                    "--data",
                    validation,
                    "--adapter",
                    grpo / f"checkpoint-{step}",
                    "--output",
                    grpo / f"validation-{step}",
                ),
            }
        )
    return stages


def verify_existing(stage, prompt_sha):
    out = stage["output"]
    name = "inference_manifest.json" if stage["kind"] == "infer" else "manifest.json"
    m = read_json(out / name)
    require(
        m["status"] == "completed",
        f"Stage {stage['name']} is incomplete. Inspect its log before restarting",
    )
    require(m["prompt_sha256"] == prompt_sha, "Completed stage prompt changed")
    for n, h in m["source_sha256"].items():
        require(sha(PROJECT / n) == h, "Completed stage code changed")
    for n, h in m["evidence_sha256"].items():
        require(sha(out / n) == h, "Completed stage evidence changed")
    if stage["kind"] == "infer":
        require(
            m["data_sha256"] == VAL_SHA and m["count"] == 300,
            "Only full validation is a pipeline evaluation",
        )
        require(
            m["adapter_files_sha256"]
            == (adapter_files(stage["teacher"]) if stage.get("teacher") else None),
            "Validation adapter mismatch",
        )
    else:
        require(m["train_sha256"] == TRAIN_SHA, "Training data mismatch")
        if stage["kind"] == "distill":
            require(
                m["seed"] == stage["seed"]
                and m["completed_sources"] == 1800
                and m["generated_completions"] == 14400,
                "Incomplete/mismatched collection",
            )
            require(
                m["teacher_adapter_files_sha256"]
                == (adapter_files(stage["teacher"]) if stage.get("teacher") else None),
                "Teacher checkpoint mismatch",
            )
        elif stage["kind"] == "sft":
            plan = read_json(out / "plan.json")
            require(
                plan["fresh_base_each_round"]
                and plan["epochs"] == 4
                and plan["effective_batch"] == 32,
                "SFT recipe mismatch",
            )
            require(
                len(plan["collection_receipts"]) == len(stage["collections"]),
                "Wrong cumulative corpus count",
            )
            for folder, receipt in zip(stage["collections"], plan["collection_receipts"]):
                require(
                    receipt["manifest_sha256"] == sha(folder / "manifest.json"),
                    "Cumulative collection lineage mismatch",
                )
            require(
                m["completed_steps"] == m["total_updates"]
                and m["adapter_files_sha256"] == adapter_files(out / "adapter"),
                "Incomplete SFT adapter",
            )
        elif stage["kind"] == "grpo":
            require(
                m["initial_adapter_files_sha256"] == adapter_files(stage["teacher"])
                and m["completed_steps"] == 300,
                "GRPO warm start/count mismatch",
            )
            plan = read_json(out / "plan.json")
            require(
                plan["weight_collection_receipt"]["manifest_sha256"]
                == sha(stage["weights"] / "manifest.json"),
                "GRPO weighting source mismatch",
            )
    return {
        "name": stage["name"],
        "status": "completed",
        "manifest_sha256": sha(out / name),
        "reused_without_execution": True,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--validation", type=Path, required=True)
    p.add_argument("--prompt", type=Path, required=True)
    p.add_argument("--runs", type=Path, default=ROUND / "runs")
    p.add_argument("--micro-batch", type=int, choices=[4, 8], default=4)
    p.add_argument("--execute", action="store_true")
    a = p.parse_args()
    for n in ["model", "train", "validation", "prompt", "runs"]:
        setattr(a, n, getattr(a, n).resolve())
    require(
        sha(a.train) == TRAIN_SHA and sha(a.validation) == VAL_SHA,
        "Pinned official train and validation required",
    )
    require(a.prompt.is_file(), "Missing six-shot prompt file")
    for n in [
        "pipeline_common.py",
        "collect_distill.py",
        "infer_fixed.py",
        "trace_pool.py",
        "train_sft.py",
        "train_grpo.py",
    ]:
        require((PROJECT / n).is_file(), "Missing stage implementation")
    stages = stage_commands(a.model, a.train, a.validation, a.prompt, a.runs, a.micro_batch)
    prompt_sha = sha(a.prompt)
    code = {p.name: sha(p) for p in PROJECT.glob("*.py")}
    plan = {
        "status": "planned",
        "source_commit": "d759a3d99a7a93ccb38744dfc92651515af0e5f1",
        "prompt_sha256": prompt_sha,
        "train_sha256": TRAIN_SHA,
        "validation_sha256": VAL_SHA,
        "source_sha256": code,
        "commands": [{"name": x["name"], "command": x["command"]} for x in stages],
        "all_sft_initializations": "fresh LoRA on frozen Qwen",
        "teacher_chain": "base -> SFT1 -> SFT2 -> SFT3 (seed 52 for sampling weights)",
        "validation_controls_training": False,
        "eligible_final_candidates": "GRPO checkpoints at 50-step intervals",
        "test_generation_planned": False,
        "gpu_used_by_dry_run": False,
    }
    if not a.execute:
        print(json.dumps(plan, indent=2))
        return
    a.runs.mkdir(parents=True, exist_ok=True)
    logs = ROUND / "logs"
    logs.mkdir(exist_ok=True)
    planpath = ROUND / "pipeline_plan.json"
    if planpath.exists():
        require(read_json(planpath) == plan, "Run configuration differs from pipeline_plan.json")
    else:
        write_json(planpath, plan)
    progress = []
    beg = time.monotonic()
    try:
        for stage in stages:
            require(
                sha(a.prompt) == prompt_sha and all(sha(PROJECT / n) == h for n, h in code.items()),
                "Frozen stage code/prompt changed",
            )
            if stage["output"].exists():
                receipt = verify_existing(stage, prompt_sha)
            else:
                # Verify the teacher before starting a new collection.
                if stage.get("teacher") and not stage["teacher"].name.startswith("checkpoint-"):
                    from pipeline_common import own_adapter

                    own_adapter(stage["teacher"])
                logpath = logs / f"{stage['name']}.log"
                require(not logpath.exists(), "Existing stage log must not be overwritten")
                print(
                    json.dumps({"launching": stage["name"], "command": stage["command"]}),
                    flush=True,
                )
                with logpath.open("w", encoding="utf-8") as stream:
                    result = subprocess.run(
                        stage["command"], stdout=stream, stderr=subprocess.STDOUT, cwd=ROUND
                    )
                require(
                    result.returncode == 0,
                    f"Stage {stage['name']} exited with code {result.returncode}. See {logpath}",
                )
                receipt = verify_existing(stage, prompt_sha)
                receipt.update(
                    reused_without_execution=False,
                    process_returncode=result.returncode,
                    log_sha256=sha(logpath),
                )
            progress.append(receipt)
            write_json(
                ROUND / "pipeline_progress.json",
                {
                    "status": "running",
                    "completed": progress,
                    "elapsed_seconds": time.monotonic() - beg,
                },
            )
        candidates = []
        for step in range(50, 301, 50):
            folder = a.runs / "grpo" / f"validation-{step}"
            q = read_json(folder / "metrics.json")
            candidates.append(
                {
                    "step": step,
                    "correct": q["correct"],
                    "hard": q["per_difficulty"]["hard"]["correct"],
                    "invalid": q["invalid"],
                    "adapter": str(a.runs / "grpo" / f"checkpoint-{step}"),
                    "metrics_sha256": sha(folder / "metrics.json"),
                    "adapter_files_sha256": adapter_files(a.runs / "grpo" / f"checkpoint-{step}"),
                }
            )
        best = max(candidates, key=lambda x: (x["correct"], x["hard"], -x["invalid"], -x["step"]))
        write_json(
            ROUND / "selection.json",
            {
                "status": "completed",
                "eligible": "post-GRPO only",
                "candidates": candidates,
                "selected": best,
                "selected_accuracy": best["correct"] / 300,
                "test_used_for_selection": False,
            },
        )
        write_json(
            ROUND / "pipeline_progress.json",
            {
                "status": "completed",
                "completed": progress,
                "elapsed_seconds": time.monotonic() - beg,
                "selection_sha256": sha(ROUND / "selection.json"),
            },
        )
    except BaseException as exc:
        write_json(
            ROUND / "pipeline_progress.json",
            {
                "status": "failed",
                "completed": progress,
                "failure": repr(exc),
                "elapsed_seconds": time.monotonic() - beg,
            },
        )
        raise


if __name__ == "__main__":
    main()
