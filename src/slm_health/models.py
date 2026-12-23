"""Lazy model/tokenizer loaders shared by training, data generation and evals.

Every heavy import happens inside these functions, so the CPU-only dev box can
import this module (and the scripts that use it) without torch installed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .compat import disable_broken_torchvision

DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
_LOCAL_MODEL_ROOTS = frozenset({"models", "adapters", "merged_model", "runs", "data"})


def _is_model_dir(path: Path) -> bool:
    """True when ``path`` is a local HF folder with config + weights."""
    if not path.is_dir() or not (path / "config.json").is_file():
        return False
    weights = ("model.safetensors", "model.safetensors.index.json",
               "pytorch_model.bin", "pytorch_model.bin.index.json")
    return any((path / name).is_file() for name in weights)


def _looks_like_local_path(name: str) -> bool:
    if name.startswith((".", "/", "~")):
        return True
    first = name.replace("\\", "/").split("/", 1)[0]
    return first in _LOCAL_MODEL_ROOTS


def resolve_base_model(cfg_or_name: dict | str,
                       fallback: str | None = None) -> str:
    """Resolve ``base_model``, falling back to Qwen when the CPT dir is absent.

    - Existing local model folder (e.g. ``models/slm_med`` from CPT) → use it.
    - Local-looking path that is missing or incomplete (CPT not run) → fall
      back to ``cfg["base_model_fallback"]`` or ``Qwen/Qwen2.5-1.5B-Instruct``.
    - Hugging Face repo id → unchanged.
    """
    cfg = cfg_or_name if isinstance(cfg_or_name, dict) else {}
    if cfg:
        name = str(cfg.get("base_model") or DEFAULT_BASE_MODEL)
    else:
        name = str(cfg_or_name)
    fallback = fallback or str(cfg.get("base_model_fallback") or DEFAULT_BASE_MODEL)
    if _is_model_dir(Path(name).expanduser()):
        return name
    if _looks_like_local_path(name):
        print(f"[models] local base model {name!r} not found/incomplete — "
              f"using {fallback!r}", flush=True)
        return fallback
    return name


def apply_qlora(model, lora_cfg: dict | None = None, *,
                gradient_checkpointing: bool = True):
    """Prepare a 4-bit base model and attach one LoRA adapter.

    Also fixes the frozen-embedding / gradient-checkpointing trap: with a
    4-bit base the inputs to checkpointed blocks do not require grad, so the
    loss can have no ``grad_fn`` ("element 0 of tensors does not require grad
    and does not have a grad_fn"). We enable input requires-grad on the
    PEFT-wrapped model, use non-reentrant checkpointing and disable
    ``use_cache`` (which is incompatible with checkpointing).
    """
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    lcfg = lora_cfg or {}
    r = int(lcfg.get("r", 16))
    try:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=gradient_checkpointing,
            gradient_checkpointing_kwargs={"use_reentrant": False})
    except TypeError:  # older peft without gradient_checkpointing_kwargs
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=gradient_checkpointing)
    if hasattr(model, "config"):
        model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=r,
        lora_alpha=int(lcfg.get("alpha", 2 * r)),
        lora_dropout=float(lcfg.get("dropout", 0.05)),
        target_modules=lcfg.get("target_modules", "all-linear"),
        bias="none",
        task_type="CAUSAL_LM",
    ))
    if hasattr(model, "config"):
        model.config.use_cache = False
    # Must be called on the PEFT-wrapped model: the base embeddings are frozen.
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    else:  # older transformers/peft fallback
        def _require_grad(_module, _inputs, output):
            target = output[0] if isinstance(output, tuple) else output
            target.requires_grad_(True)

        model.get_input_embeddings().register_forward_hook(_require_grad)
    return model


def _torch_dtype(compute: str):
    import torch

    return {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[compute]


def quantization_config(load_in_4bit: bool = True, quant_type: str = "nf4",
                        double_quant: bool = True, compute: str = "fp16") -> Any:
    """4-bit NF4 with double quant (T4-safe: fp16 compute, not bf16)."""
    disable_broken_torchvision()
    from transformers import BitsAndBytesConfig

    if not load_in_4bit:
        return None
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=quant_type,
        bnb_4bit_use_double_quant=double_quant,
        bnb_4bit_compute_dtype=_torch_dtype(compute),
    )


def load_tokenizer(name: str, **kwargs: Any):
    disable_broken_torchvision()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name, **kwargs)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def validate_causal_lm_dir(model_dir: str) -> dict:
    """Assert ``model_dir`` is a self-contained HF causal-LM folder.

    Run right before an upload: a folder without a config/weights, or with a
    stray PEFT adapter at the root, is not loadable by
    ``AutoModelForCausalLM.from_pretrained`` on a fresh machine.
    Returns the parsed ``config.json``.
    """
    import json
    from pathlib import Path

    folder = Path(model_dir)
    cfg_path = folder / "config.json"
    if not cfg_path.exists():
        raise ValueError(f"{folder} has no config.json — not an HF model folder")
    config = json.loads(cfg_path.read_text(encoding="utf-8"))
    arch = config.get("architectures") or []
    if not any(str(a).endswith("ForCausalLM") for a in arch):
        raise ValueError(
            f"{folder}/config.json architectures={arch!r} is not a causal LM")
    weights = ("model.safetensors", "model.safetensors.index.json",
               "pytorch_model.bin")
    if not any((folder / name).exists() for name in weights):
        raise ValueError(
            f"{folder} has no model weights (looked for {', '.join(weights)})")
    if (folder / "adapter_config.json").exists():
        raise ValueError(
            f"{folder} contains a PEFT adapter; merge it before pushing")
    if not (folder / "tokenizer_config.json").exists():
        raise ValueError(f"{folder} has no tokenizer_config.json")
    return config


def merge_adapter_to_fp16(base_model: str, adapter_dir: str, out_dir: str,
                          trust_remote_code: bool = False) -> str:
    """Fold a LoRA adapter into fp16 base weights and save a normal model folder.

    Never save 4-bit: a 4-bit folder cannot be loaded with plain ``from_pretrained``.
    """
    disable_broken_torchvision()
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        base_model, torch_dtype=torch.float16,
        trust_remote_code=trust_remote_code)
    model = PeftModel.from_pretrained(model, adapter_dir)
    model = model.merge_and_unload()
    model.save_pretrained(out_dir, safe_serialization=True)
    load_tokenizer(base_model, trust_remote_code=trust_remote_code).save_pretrained(out_dir)
    validate_causal_lm_dir(out_dir)  # fail here, not after a 3 GB upload
    print(f"[merge] saved fp16 model to {out_dir}")
    return out_dir


def load_model(name: str, load_in_4bit: bool = True, compute: str = "fp16",
               quant_type: str = "nf4", double_quant: bool = True,
               device_map: str | dict | None = "auto", **kwargs: Any):
    disable_broken_torchvision()
    from transformers import AutoModelForCausalLM

    quant = quantization_config(load_in_4bit, quant_type, double_quant, compute)
    if quant is None:
        kwargs["torch_dtype"] = _torch_dtype(compute)
    else:
        kwargs["quantization_config"] = quant
    if device_map is not None:
        kwargs["device_map"] = device_map
    return AutoModelForCausalLM.from_pretrained(name, **kwargs)
