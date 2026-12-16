"""Load Qwen and configure the LoRA layers for training or evaluation."""

from __future__ import annotations


import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from snapshot_guard import resolve_verified_model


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
        dtype = (
            torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
        )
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
        # Keep the optimizer state in FP32 even when Qwen runs in BF16.
        for name, parameter in model.named_parameters():
            if parameter.requires_grad:
                if "lora_" not in name:
                    raise RuntimeError(f"Non-LoRA parameter is trainable: {name}")
                parameter.data = parameter.data.float()
        audit_trainable_parameters(model)
        if gradient_checkpointing:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            model.enable_input_require_grads()
    model.config.use_cache = True
    model.eval()
    return model, tokenizer


def audit_trainable_parameters(model) -> dict:
    trainable = [
        (name, parameter.numel())
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]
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
