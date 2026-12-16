"""Filter and deduplicate the teacher traces used for supervised training."""

import random
import re
from pathlib import Path
from pipeline_common import (
    COMMIT,
    TRAIN_SHA,
    ids_sha,
    read_json,
    read_jsonl,
    require,
    sha,
    trim_native,
)
from official.reward import parse_answer

CLEAN = re.compile(r"(\(?\d+\)? [-+*] \d+ = \d+\n)+FINAL: \d+")


def canonical(expression, trace):
    # For a * b - c, allow a single product when a factor ends in zero.
    m = re.fullmatch(r"(\d+) \* (\d+) - \d+", expression)
    if not m:
        return True
    ops = re.findall(r"^\S+ ([-+*]) ", trace, flags=re.M)
    if m.group(1).endswith("0") or m.group(2).endswith("0"):
        return ops in (["*", "-"], ["*", "*", "+", "-"])
    return ops == ["*", "*", "+", "-"]


def verified_collection(folder, rows, tokenizer, prompt_sha, prompt_ids):
    folder = Path(folder)
    m = read_json(folder / "manifest.json")
    require(
        m["status"] == "completed"
        and m["stage"] == "distill"
        and m["source_commit"] == COMMIT
        and m["train_sha256"] == TRAIN_SHA
        and m["prompt_sha256"] == prompt_sha,
        "Collection provenance mismatch",
    )
    require(
        m["completed_sources"] == 1800
        and m["generated_completions"] == 14400
        and m["samples_per_source"] == 8,
        "Incomplete collection",
    )
    for n in ["raw_generations.jsonl", "traces.jsonl", "batch_log.jsonl"]:
        require(sha(folder / n) == m["evidence_sha256"][n], "Collection evidence bytes differ")
    raw = read_jsonl(folder / "raw_generations.jsonl")
    require(len(raw) == 14400, "Wrong native sample count")
    texts = tokenizer.batch_decode([x["completion_ids"] for x in raw], skip_special_tokens=True)
    correct = {r["id"]: [] for r in rows}
    for i, (x, text) in enumerate(zip(raw, texts)):
        row = rows[i // 8]
        require(
            x["raw_index"] == i
            and x["source_index"] == i // 8
            and x["draw"] == i % 8
            and x["source_id"] == row["id"]
            and x["expression"] == row["expression"]
            and x["provided_answer"] == row["answer"],
            "Native source/order/label mismatch",
        )
        require(
            x["prompt_ids"] == prompt_ids[i // 8]
            and x["prompt_ids_sha256"] == ids_sha(x["prompt_ids"]),
            "Native prompt mismatch",
        )
        ids, terminated = trim_native(x["completion_ids"], m["native_eos_token_ids"])
        require(
            ids == x["completion_ids"]
            and terminated == x["terminated_with_eos"]
            and text == x["generated_text"]
            and ids_sha(ids) == x["completion_ids_sha256"],
            "Native completion evidence mismatch",
        )
        good = parse_answer(text) == row["answer"]
        require(
            good == x["correct_final"] and parse_answer(text) == x["parsed_answer"],
            "Native FINAL record mismatch",
        )
        if good:
            correct[row["id"]].append(text.strip())
    records = read_jsonl(folder / "traces.jsonl")
    require(len(records) == 1800, "Missing trace sources")
    for row, x in zip(rows, records):
        require(
            x["id"] == row["id"]
            and x["expression"] == row["expression"]
            and x["answer"] == row["answer"]
            and x["correct"] == sorted(set(correct[row["id"]]))
            and x["p"] == len(correct[row["id"]]) / 8,
            "Trace set/p do not reproduce raw completions",
        )
    return records, {
        "manifest_sha256": sha(folder / "manifest.json"),
        "evidence_sha256": m["evidence_sha256"],
        "collection_seed": m["seed"],
        "collection_temperature": m["temperature"],
    }


def choose_pairs(collections, seed=42):
    """Keep up to three distinct solutions per expression across all rounds."""
    rng = random.Random(seed)
    pool = {}
    sources = {}
    for records in collections:
        for rec in records:
            sources[rec["expression"]] = rec["id"]
            pool.setdefault(rec["expression"], set()).update(
                t for t in rec["correct"] if CLEAN.fullmatch(t) and canonical(rec["expression"], t)
            )
    selected = []
    for expression, traces in sorted(pool.items()):
        traces = sorted(traces)
        rng.shuffle(traces)
        selected.extend(
            {"source_id": sources[expression], "expression": expression, "target_text": t}
            for t in traces[:3]
        )
    require(selected, "No traces matched the SFT filters")
    return selected, rng


def collate(examples, pad, device="cpu"):
    import torch

    width = max(len(x["prompt_ids"]) + len(x["completion_ids"]) for x in examples)
    ids = []
    labels = []
    attention = []
    for x in examples:
        seq = x["prompt_ids"] + x["completion_ids"]
        n = width - len(seq)
        ids.append(seq + [pad] * n)
        labels.append([-100] * len(x["prompt_ids"]) + x["completion_ids"] + [-100] * n)
        attention.append([1] * len(seq) + [0] * n)
    return tuple(torch.tensor(x, dtype=torch.long, device=device) for x in [ids, attention, labels])


def completion_ce_sum(model, ids, attention, labels):
    """Sum next-token losses over the completion, ignoring prompt and padding."""
    import torch

    lm = model.get_base_model()
    hidden = lm.model(input_ids=ids, attention_mask=attention).last_hidden_state[:, :-1]
    targets = labels[:, 1:]
    keep = targets.ne(-100)
    return torch.nn.functional.cross_entropy(
        lm.lm_head(hidden[keep]).float(), targets[keep], reduction="sum"
    )
