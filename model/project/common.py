"""Shared, auditable model/prompt/parser/evaluation code for NYU DL Project 2.

No expression evaluator or answer lookup is used anywhere in this module.
Training labels may be read by the training entrypoint; evaluation never updates
weights. Inference is exactly one greedy generation for each supplied question.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from snapshot_guard import resolve_verified_model

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
MODEL_WEIGHTS_SHA256 = "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"
SYSTEM_PROMPT = (
    "You are a careful arithmetic assistant. Solve the expression using the "
    "correct order of operations. You may show a short calculation. "
    "End your response with a separate line in exactly this format: FINAL: <integer>"
)
USER_TEMPLATE = "Calculate: {expression}"
OFFICIAL_USER_TEMPLATE = (
    "Calculate {expression}. Use standard order of operations. Show brief working if helpful. "
    "End with a separate line FINAL: followed by the integer answer. For example: FINAL: 42"
)
REASON_SYSTEM_PROMPT = (
    "Solve integer arithmetic by writing the intermediate calculations before the answer. "
    "Apply parentheses first, then multiplication, then addition and subtraction from left to right. "
    "For multi-digit multiplication, show partial products and their sum. "
    "Use 1 to 4 short lines of arithmetic, without repeating the question or adding explanations. "
    "Finish with exactly one separate line: FINAL: <integer>"
)
REASON_USER_TEMPLATE = "Evaluate {expression}. Show the intermediate calculations."
STEPWISE_USER_TEMPLATE = (
    "Calculate {expression} step by step. Use standard order of operations. "
    "Show the intermediate arithmetic briefly. "
    "End with a separate line FINAL: followed by the integer answer. For example: FINAL: 42"
)
SHORT_EQ_USER_TEMPLATE = 'Calculate {expression}. Show the intermediate arithmetic using equations only, then repeat the answer on a separate line as FINAL: <integer>. No prose.'
INVALID_ANSWER = -999999
INVALID = INVALID_ANSWER


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Training seeds and software versions are logged; sampling reproducibility
    # remains conditional on the same device, dependencies, and batch layout.
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def read_rows(path: str | Path, require_answers: bool = False) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"id", "expression"} | ({"answer"} if require_answers else set())
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing columns {required - set(reader.fieldnames or [])}: {path}")
        rows = list(reader)
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("CSV must contain nonempty, unique IDs.")
    for row in rows:
        if not row["expression"].strip():
            raise ValueError("Empty question")
        if require_answers:
            row["answer"] = int(row["answer"])
    return rows


def parse_answer(text: str) -> int:
    """Exact official starter reward.py parser, including its invalid sentinel.

    Attribution: NYU DL F26 Project 2 supplied starter/reward.py. Require exactly
    one explicit final marker on the final nonempty line, and 1..6 digits.
    """
    if len(re.findall(r'(?im)^\s*FINAL\s*:', text)) != 1:
        return INVALID_ANSWER
    match = re.fullmatch(r'FINAL:\s*([+-]?[0-9]{1,6})', text.strip().splitlines()[-1].strip(), re.I)
    if not match:
        return INVALID_ANSWER
    return int(match.group(1))


def prompt_messages(expression: str, prompt: str = "official") -> list[dict[str, str]]:
    if prompt == "short_eq":
        return [{"role": "user", "content": SHORT_EQ_USER_TEMPLATE.format(expression=expression)}]
    if prompt == "official":
        return [{"role": "user", "content": OFFICIAL_USER_TEMPLATE.format(expression=expression)}]
    if prompt == "stepwise":
        return [{"role": "user", "content": STEPWISE_USER_TEMPLATE.format(expression=expression)}]
    if prompt == "reason":
        return [
            {"role": "system", "content": REASON_SYSTEM_PROMPT},
            {"role": "user", "content": REASON_USER_TEMPLATE.format(expression=expression)},
        ]
    if prompt != "concise":
        raise ValueError(f"Unknown fixed prompt: {prompt}")
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(expression=expression)},
    ]


def render_prompt(tokenizer, expression: str, prompt: str = "official") -> str:
    return tokenizer.apply_chat_template(
        prompt_messages(expression, prompt), tokenize=False, add_generation_prompt=True
    )


def prompt_manifest(prompt: str = "official") -> dict:
    if prompt not in {"official", "concise", "reason", "stepwise", "short_eq"}:
        raise ValueError(f"Unknown fixed prompt: {prompt}")
    return {
        "name": prompt,
        "system": {"official": None, "concise": SYSTEM_PROMPT, "reason": REASON_SYSTEM_PROMPT, "stepwise": None, "short_eq": None}[prompt],
        "user_template": {"official": OFFICIAL_USER_TEMPLATE, "concise": USER_TEMPLATE, "reason": REASON_USER_TEMPLATE, "stepwise": STEPWISE_USER_TEMPLATE, "short_eq": SHORT_EQ_USER_TEMPLATE}[prompt],
        "parser_source": "Exact supplied starter/reward.py parser",
        "parser_marker_regex": r'(?im)^\s*FINAL\s*:',
        "parser_final_line_fullmatch": r'FINAL:\s*([+-]?[0-9]{1,6})',
        "parser_flags": "re.I; exactly one marker; final stripped line",
        "invalid_answer_sentinel": INVALID_ANSWER,
        "conditions_on_id_or_difficulty": False,
    }


def load_model(
    model_path: str,
    adapter_path: str | None = None,
    trainable: bool = False,
    rank: int = 8,
    alpha: int = 16,
    targets: tuple[str, ...] | list[str] = ("q_proj", "v_proj"),
    device: str = "cuda",
    gradient_checkpointing: bool = False,
    cpu_threads: int = 8,
):
    if cpu_threads < 1:
        raise ValueError("cpu_threads must be positive")
    torch.set_num_threads(cpu_threads)
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    if device.startswith("cuda"):
        dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    else:
        dtype = torch.float32
    model_path = str(resolve_verified_model(model_path))
    local = True
    revision = None
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, local_files_only=local, trust_remote_code=False, revision=revision
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    base = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype,
        attn_implementation="sdpa",
        local_files_only=local,
        trust_remote_code=False,
        revision=revision,
        use_safetensors=True,
    ).to(device)
    # Validate the architecture as well as recording the source model identity.
    if (
        base.config.model_type != "qwen2"
        or base.config.num_hidden_layers != 24
        or base.config.hidden_size != 896
    ):
        raise ValueError("Expected the prescribed Qwen2.5-0.5B-Instruct architecture")
    base.requires_grad_(False)
    if adapter_path:
        model = PeftModel.from_pretrained(base, adapter_path, is_trainable=trainable)
        learned_count = sum(p.numel() for name, p in model.named_parameters() if "lora_" in name)
        if learned_count <= 0 or learned_count > 1_000_000:
            raise ValueError(f"Saved LoRA parameter count violates the cap: {learned_count}")
    elif trainable:
        model = get_peft_model(
            base,
            LoraConfig(
                r=rank,
                lora_alpha=alpha,
                lora_dropout=0.0,
                target_modules=list(targets),
                bias="none",
                task_type="CAUSAL_LM",
            ),
        )
    else:
        model = base
    if not trainable:
        model.requires_grad_(False)
    if trainable:
        # PEFT normally upcasts adapters; explicitly retain FP32 optimizer state.
        for name, parameter in model.named_parameters():
            if parameter.requires_grad:
                if "lora_" not in name:
                    raise RuntimeError(f"Non-LoRA parameter is trainable: {name}")
                parameter.data = parameter.data.float()
        audit_trainable_parameters(model)
        if gradient_checkpointing:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.enable_input_require_grads()
    model.config.use_cache = True
    model.eval()
    return model, tokenizer


def audit_trainable_parameters(model) -> dict:
    trainable = [(name, parameter.numel()) for name, parameter in model.named_parameters() if parameter.requires_grad]
    illegal = [name for name, _ in trainable if "lora_" not in name]
    count = sum(size for _, size in trainable)
    if illegal or count > 1_000_000:
        raise RuntimeError(f"Illegal trainable parameters: count={count}, names={illegal}")
    return {
        "trainable_parameters": count,
        "total_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "all_trainable_parameters_are_lora": not illegal,
        "trainable_tensors": [{"name": name, "numel": size} for name, size in trainable],
    }


def eos_token_ids(model, tokenizer) -> list[int]:
    value = model.generation_config.eos_token_id
    if value is None:
        value = tokenizer.eos_token_id
    return [int(value)] if isinstance(value, int) else [int(item) for item in value]


def completion_mask(completions: torch.Tensor, eos_ids: list[int]) -> torch.Tensor:
    """Include the first EOS in loss; exclude all tokens after that EOS."""
    is_eos = torch.zeros_like(completions, dtype=torch.bool)
    for token_id in eos_ids:
        is_eos |= completions.eq(token_id)
    # Before current position: EOS itself must still be scored.
    prior_eos = is_eos.long().cumsum(dim=1) - is_eos.long()
    return prior_eos.eq(0).to(torch.float32)


@torch.inference_mode()
def greedy_outputs(model, tokenizer, rows: list[dict], batch_size: int = 8, max_new_tokens: int = 128, prompt: str = "official", repetition_penalty: float = 1.0):
    if not 1 <= max_new_tokens <= 128:
        raise ValueError("Competition inference permits 1..128 new tokens")
    if not 0 < repetition_penalty < float("inf"):
        raise ValueError("repetition_penalty must be finite and positive")
    model.eval()
    device = next(model.parameters()).device
    tokenizer.padding_side = "left"
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        encoded = tokenizer(
            [render_prompt(tokenizer, row["expression"], prompt) for row in batch],
            padding=True,
            return_tensors="pt",
            add_special_tokens=False,
        ).to(device)
        outputs = model.generate(
            **encoded,
            do_sample=False,
            num_beams=1,
            num_return_sequences=1,
            max_new_tokens=max_new_tokens,
            repetition_penalty=repetition_penalty,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=eos_token_ids(model, tokenizer),
            use_cache=True,
        )
        completions = outputs[:, encoded.input_ids.shape[1] :]
        texts = tokenizer.batch_decode(completions, skip_special_tokens=True)
        lengths = completion_mask(completions, eos_token_ids(model, tokenizer)).sum(1).tolist()
        for row, text, length in zip(batch, texts, lengths):
            answer = parse_answer(text)
            yield {
                "id": row["id"],
                "expression": row["expression"],
                "difficulty": row.get("difficulty"),
                "generated_text": text,
                "parsed_answer": answer,
                "valid_format": answer != INVALID_ANSWER,
                "completion_tokens_including_eos": int(length),
            }


def evaluate(model, tokenizer, rows: list[dict], output_dir: str | Path, batch_size: int = 8, max_new_tokens: int = 128, prompt: str = "official", repetition_penalty: float = 1.0) -> dict:
    """Validation-only metrics; generated answers are never repaired."""
    if not 0 < repetition_penalty < float("inf"):
        raise ValueError("repetition_penalty must be finite and positive")
    if any("answer" not in row for row in rows):
        raise ValueError("Evaluation requires labeled validation rows")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    correct = valid = 0
    per_difficulty: dict[str, dict] = {}
    with (output_dir / "predictions.jsonl").open("w", encoding="utf-8") as handle:
        for row, prediction in zip(rows, greedy_outputs(model, tokenizer, rows, batch_size, max_new_tokens, prompt, repetition_penalty)):
            prediction["reference_answer"] = int(row["answer"])
            prediction["correct"] = prediction["parsed_answer"] != INVALID_ANSWER and prediction["parsed_answer"] == int(row["answer"])
            correct += prediction["correct"]
            valid += prediction["valid_format"]
            difficulty = str(row.get("difficulty", "unspecified"))
            bucket = per_difficulty.setdefault(difficulty, {"correct": 0, "count": 0, "valid_format": 0})
            bucket["correct"] += prediction["correct"]
            bucket["count"] += 1
            bucket["valid_format"] += prediction["valid_format"]
            handle.write(json.dumps(prediction, ensure_ascii=False) + "\n")
    for bucket in per_difficulty.values():
        bucket["accuracy"] = bucket["correct"] / bucket["count"]
        bucket["format_rate"] = bucket["valid_format"] / bucket["count"]
    metrics = {
        "count": len(rows),
        "correct": int(correct),
        "accuracy": correct / len(rows),
        "valid_format": int(valid),
        "format_rate": valid / len(rows),
        "per_difficulty": per_difficulty,
        "wall_seconds": time.perf_counter() - started,
        "max_new_tokens": max_new_tokens,
        "batch_size": batch_size,
        "repetition_penalty": repetition_penalty,
        "decoding": "one greedy completion; num_beams=1; num_return_sequences=1",
        "prompt_and_parser": prompt_manifest(prompt),
    }
    write_json(output_dir / "metrics.json", metrics)
    print(json.dumps(metrics, ensure_ascii=False), flush=True)
    return metrics
