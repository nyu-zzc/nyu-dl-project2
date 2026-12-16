"""Load the training splits, build the six-shot prompt and check adapter weights."""

from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path

COMMIT = "d759a3d99a7a93ccb38744dfc92651515af0e5f1"
TRAIN_SHA = "091ec0cc4610cdcc061d90d5e816e4de31111988b66d01bc0e3e21f4ba3a10c6"
VAL_SHA = "0c2139d34d23c79f4ba95cef71052e0a715ee4f5d57afa69df458c29d7916731"
TEST_SHA = "f2ecb6f6767e261ddc1e568c4621814af67b9ae1ed87b235e5419ad798da5896"
MAX_PROMPT = 512
MAX_NEW = 128
PARAMS = 995328


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def ids_sha(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def append_json(path, value):
    with Path(path).open("a", encoding="utf-8") as f:
        f.write(json.dumps(value, ensure_ascii=False) + "\n")


def dataset(path, train_only=True, allow_test=False):
    actual = sha(path)
    allowed = {TRAIN_SHA: 1800} if train_only else {TRAIN_SHA: 1800, VAL_SHA: 300}
    if allow_test:
        allowed[TEST_SHA] = 600
    require(actual in allowed, "Unexpected dataset checksum")
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    require(
        len(rows) == allowed[actual] and len({r["id"] for r in rows}) == len(rows),
        "Split size/unique IDs mismatch",
    )
    for r in rows:
        require(set(["id", "expression"]).issubset(r), "Missing data columns")
        if "answer" in r:
            r["answer"] = int(r["answer"])
        if train_only:
            require(r["id"].startswith("train_") and "answer" in r, "Training sources required")
    return rows


def load_prompt(path, tokenizer, train_rows=None):
    """Match each demonstration to its saved tokens and training label."""
    from official.reward import parse_answer

    p = read_json(path)
    require(p.get("source_commit") == COMMIT, "Prompt attribution commit mismatch")
    require(
        isinstance(p.get("system"), str) and len(p["system"]) > 0, "Missing fixed system prompt"
    )
    shots = p.get("shots")
    require(isinstance(shots, list) and len(shots) == 6, "Expected six training examples")
    byid = {r["id"]: r for r in train_rows} if train_rows else None
    cache = {}
    seen = set()
    for s in shots:
        require(
            s["source_id"].startswith("train_") and s["source_id"] not in seen,
            "Examples must be six distinct official training sources",
        )
        seen.add(s["source_id"])
        f = Path(s["source_file"])
        if not f.is_absolute():
            f = (Path(path).parent / f).resolve()
        require(sha(f) == s["source_file_sha256"], "Example source bytes changed")
        if f not in cache:
            cache[f] = read_jsonl(f)
        raw = cache[f][s["raw_index"]]
        require(
            raw.get("source_id") == s["source_id"]
            and raw.get("expression") == s["expression"]
            and raw.get("generated_text") == s["native_text"],
            "Example differs from its source completion",
        )
        ids = raw["completion_ids"]
        require(
            tokenizer.decode(ids, skip_special_tokens=True) == raw["generated_text"],
            "Example native tokens/text differ",
        )
        displayed = s.get("prompt_text", s["native_text"])
        if s.get("format_projection") is not None:
            from demo_format import project

            require(
                p.get("format_module_sha256") == sha(Path(__file__).with_name("demo_format.py")),
                "Fixed projection source changed",
            )
            projected = project(s["expression"], s["native_text"])
            require(
                projected is not None
                and projected == s["format_projection"]
                and projected["text"] == displayed,
                "Example formatting differs from demo_format.project",
            )
        else:
            require(displayed == s["native_text"], "Unrecorded example editing")
        require(
            parse_answer(displayed)
            == parse_answer(s["native_text"])
            == int(s["provided_answer"])
            == int(raw["provided_answer"]),
            "Example FINAL differs from supplied training label",
        )
        if byid is not None:
            require(
                s["source_id"] in byid
                and byid[s["source_id"]]["expression"] == s["expression"]
                and byid[s["source_id"]]["answer"] == int(s["provided_answer"]),
                "Example does not belong to official train",
            )
    return p


def messages(p, expression):
    out = [{"role": "system", "content": p["system"]}]
    for s in p["shots"]:
        out.extend(
            [
                {"role": "user", "content": "Calculate " + s["expression"]},
                {"role": "assistant", "content": s.get("prompt_text", s["native_text"])},
            ]
        )
    return out + [{"role": "user", "content": "Calculate " + expression}]


def render(tokenizer, p, expression):
    return tokenizer.apply_chat_template(
        messages(p, expression), tokenize=False, add_generation_prompt=True
    )


def preflight_prompts(tokenizer, p, rows):
    ids = [
        tokenizer(render(tokenizer, p, r["expression"]), add_special_tokens=False)["input_ids"]
        for r in rows
    ]
    require(
        ids and max(map(len, ids)) <= MAX_PROMPT,
        "Fixed prompt exceeds 512 tokens; truncation is forbidden",
    )
    return ids


def load_tokenizer(model):
    from snapshot_guard import resolve_verified_model
    from transformers import AutoTokenizer

    root = resolve_verified_model(str(model))
    tok = AutoTokenizer.from_pretrained(
        str(root), local_files_only=True, trust_remote_code=False, padding_side="left"
    )
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def trim_native(ids, eos_ids):
    require(
        isinstance(ids, list) and 1 <= len(ids) <= MAX_NEW,
        "Native completion length must be 1..128",
    )
    require(
        all(type(x) is int and 0 <= x < 151936 for x in ids),
        "Native token must be an integer in the pinned model vocabulary",
    )
    values = list(ids)
    for i, x in enumerate(values):
        if x in eos_ids:
            return values[: i + 1], True
    require(len(values) == MAX_NEW, "Nonterminated completion must reach the fixed token cap")
    return values, False


def adapter_files(path):
    return {n: sha(Path(path) / n) for n in ["adapter_model.safetensors", "adapter_config.json"]}


def own_adapter(path):
    path = Path(path)
    m = read_json(path.parent / "manifest.json")
    require(
        m["status"] == "completed" and m["stage"] in ["sft", "grpo"],
        "Adapter must be produced by a completed local stage",
    )
    require(
        m["train_sha256"] == TRAIN_SHA and m["source_commit"] == COMMIT,
        "Adapter provenance differs",
    )
    require(
        m["adapter_files_sha256"] == adapter_files(path),
        "Adapter bytes do not match local stage manifest",
    )
    return m


def model_hashes(model):
    hs = {"base": hashlib.sha256(), "lora": hashlib.sha256()}
    for n, p in model.named_parameters():
        k = "lora" if ".lora_" in n else "base"
        t = p.detach().cpu().contiguous()
        hs[k].update(n.encode())
        hs[k].update(str(t.dtype).encode())
        hs[k].update(t.view(__import__("torch").uint8).numpy().tobytes())
    return {k: h.hexdigest() for k, h in hs.items()}


def audit_model(model, trainable):
    saved = [(n, p) for n, p in model.named_parameters() if ".lora_" in n]
    learned = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    require(all(".lora_" in n for n, p in learned), "Base weights may not be trained")
    if saved:
        require(
            sum(p.numel() for n, p in saved) == PARAMS and len(saved) == 240,
            "Mixed LoRA parameter budget/config mismatch",
        )
    if trainable:
        require(
            len(learned) == 240
            and sum(p.numel() for n, p in learned) == PARAMS
            and all(str(p.dtype) == "torch.float32" for n, p in learned),
            "All mixed LoRA tensors must be FP32/trainable",
        )
    else:
        require(not learned, "Teacher/inference model must be fully frozen")
    return {
        "saved_lora_parameters": sum(p.numel() for n, p in saved),
        "trainable_parameters": sum(p.numel() for n, p in learned),
        "base_frozen": True,
        "lora_tensors": len(saved),
        "named_trainable_parameters": [{"name": n, "shape": list(p.shape)} for n, p in learned],
    }


def load_model(model, adapter=None, trainable=False, fresh_mixed=False):
    from common import load_model as load

    if adapter:
        own_adapter(adapter)
    net, tok = load(
        str(model),
        adapter_path=str(adapter) if adapter else None,
        trainable=bool(adapter and trainable),
    )
    if fresh_mixed:
        from peft import LoraConfig, get_peft_model

        require(adapter is None and trainable, "Fresh SFT must begin at the frozen base")
        net = get_peft_model(
            net,
            LoraConfig(
                task_type="CAUSAL_LM",
                r=4,
                lora_alpha=16,
                target_modules=["q_proj", "v_proj", "o_proj", "up_proj", "down_proj"],
                rank_pattern={"up_proj": 2, "down_proj": 2},
                alpha_pattern={"up_proj": 8, "down_proj": 8},
                lora_dropout=0.0,
                bias="none",
            ),
        )
        for p in net.parameters():
            if p.requires_grad:
                p.data = p.data.float()
    audit_model(net, trainable)
    return net, tok


def source_hashes(entry):
    root = Path(__file__).parent
    return {
        n: sha(root / n)
        for n in [
            entry,
            "pipeline_common.py",
            "demo_format.py",
            "common.py",
            "snapshot_guard.py",
            "base_snapshot_manifest.json",
            "official/reward.py",
        ]
    }


def initial_manifest(stage, args, prompt, model):
    from importlib.metadata import version
    import platform

    return {
        "status": "running",
        "stage": stage,
        "source_repository": "https://github.com/adhyayanverma/grpo-arithmetic-lora",
        "source_commit": COMMIT,
        "train_sha256": TRAIN_SHA,
        "prompt_sha256": sha(args.prompt),
        "prompt": prompt,
        "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "base_model_revision": "7ae557604adf67be50417f59c2c2f167def9a775",
        "software": {
            n: version(n)
            for n in ["torch", "transformers", "trl", "peft", "accelerate", "datasets"]
        },
        "python": platform.python_version(),
        "max_prompt_length": MAX_PROMPT,
        "max_completion_length": MAX_NEW,
        "truncation_allowed": False,
        "test_used_for_training": False,
        "parameter_audit": audit_model(model, stage in ["sft", "grpo"]),
    }
