"""Lazy model/tokenizer loaders shared by training, data generation and evals.

Every heavy import happens inside these functions, so the CPU-only dev box can
import this module (and the scripts that use it) without torch installed.
"""

from __future__ import annotations

from typing import Any


def _torch_dtype(compute: str):
    import torch

    return {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[compute]


def quantization_config(load_in_4bit: bool = True, quant_type: str = "nf4",
                        double_quant: bool = True, compute: str = "fp16") -> Any:
    """4-bit NF4 with double quant (T4-safe: fp16 compute, not bf16)."""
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
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name, **kwargs)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(name: str, load_in_4bit: bool = True, compute: str = "fp16",
               quant_type: str = "nf4", double_quant: bool = True,
               device_map: str | None = "auto", **kwargs: Any):
    from transformers import AutoModelForCausalLM

    quant = quantization_config(load_in_4bit, quant_type, double_quant, compute)
    if quant is None:
        kwargs["torch_dtype"] = _torch_dtype(compute)
    else:
        kwargs["quantization_config"] = quant
    if device_map is not None:
        kwargs["device_map"] = device_map
    return AutoModelForCausalLM.from_pretrained(name, **kwargs)
