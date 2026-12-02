"""Smoke test: does this machine actually have the model stack + a GPU?

Run: python -m src.smoke_test

On the CPU-only dev box it prints why it cannot run and exits 0. On the GPU box
it loads Qwen2.5-1.5B in 4-bit, generates 10 tokens, and prints peak VRAM.
"""

from __future__ import annotations

import sys

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


def main() -> int:
    try:
        import torch  # lazy
    except ImportError:
        print("[smoke_test] torch is not installed — run this on the GPU box "
              "(pip install -r requirements.txt).")
        return 0
    if not torch.cuda.is_available():
        print("[smoke_test] no CUDA device visible — this check only makes sense on the GPU box.")
        return 0

    from src.slm_health.compat import disable_broken_torchvision

    disable_broken_torchvision()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from src.slm_health.distributed import gpu_names
    from src.slm_health.models import load_model

    print(f"GPUs visible: {torch.cuda.device_count()}  ({', '.join(gpu_names())})")
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = load_model(MODEL, load_in_4bit=True, compute="fp16")
    inputs = tok("Hello", return_tensors="pt").to(model.device)
    out = model.generate(**inputs, max_new_tokens=10, do_sample=False)
    text = tok.decode(out[0], skip_special_tokens=True)
    peak = torch.cuda.max_memory_allocated() / 1e9
    print(f"generated: {text!r}")
    print(f"peak VRAM: {peak:.2f} GB")
    if peak > 7.5:
        print("[smoke_test] WARNING: > 7.5 GB — QLoRA training will likely OOM.")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
