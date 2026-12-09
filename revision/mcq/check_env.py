"""Checks everything the queue needs, in about 2 minutes. Prints PASS/FAIL for each item; run before run_queue.py."""
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("HF_TOKEN_PATH", str(Path.home() / ".cache" / "huggingface" / "token"))
os.environ.setdefault("HF_HOME", str(ROOT / "hf-cache"))
ok = True


def check(name, cond, hint=""):
    global ok
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + ("" if cond else f"   -> {hint}"))
    ok = ok and bool(cond)


check("Python 3.10-3.12", (3, 10) <= sys.version_info[:2] <= (3, 12), "use Python 3.11")
try:
    import torch, transformers, peft, bitsandbytes, numpy  # noqa: E401
    print(f"      torch {torch.__version__}, transformers {transformers.__version__}, peft {peft.__version__}, "
          f"bitsandbytes {bitsandbytes.__version__}, numpy {numpy.__version__}")
    check("CUDA GPU visible", torch.cuda.is_available(), "install the CUDA build of torch (see README)")
    if torch.cuda.is_available():
        g = torch.cuda.get_device_properties(0)
        print(f"      GPU {g.name}, {g.total_memory / 2**30:.0f} GB")
        check("GPU memory >= 16 GB", g.total_memory >= 16 * 2**30, "the 7-8B runs need about 14 GB")
        check("bf16 supported", torch.cuda.is_bf16_supported(), "needs an Ampere or newer GPU")
        try:
            import bitsandbytes.functional as bnbf
            x = torch.randn(256, 256, dtype=torch.bfloat16, device="cuda")
            q, st = bnbf.quantize_4bit(x, quant_type="nf4")
            err = (bnbf.dequantize_4bit(q, st, quant_type="nf4") - x).abs().mean().item()
            check("4-bit NF4 quantization on GPU", err < 0.2, f"round-trip error {err:.3f}")
        except Exception as e:  # noqa: BLE001
            check("4-bit NF4 quantization on GPU", False, f"bitsandbytes error: {e}")
except ImportError as e:
    check("packages installed", False, f"{e}; run setup (README step 2)")

for s in ("train", "validation", "test"):
    p = ROOT / "data" / f"{s}.jsonl"
    want = json.loads((ROOT / "seed42_archive" / "llama" / "protocol.json").read_text(encoding="utf-8"))["data_sha256"][s]
    check(f"data/{s}.jsonl unchanged", p.exists() and hashlib.sha256(p.read_bytes()).hexdigest() == want,
          "re-extract the zip")

free = shutil.disk_usage(Path(os.environ["HF_HOME"]).anchor or ROOT).free / 2**30
print(f"      free disk at HF_HOME ({os.environ['HF_HOME']}): {free:.0f} GB")
check("free disk >= 45 GB (Llama + Qwen 7B)", free >= 45, "free space or set HF_HOME to a bigger drive")
if free < 115:
    print("NOTE  less than 115 GB free: the optional Qwen2.5-32B step (65 GB) may not fit; the 14B fallback needs 30 GB")

try:
    from huggingface_hub import HfApi
    from mcq import MODELS
    api = HfApi()
    for k in ("llama", "qwen"):
        try:
            api.model_info(MODELS[k]["repo"], revision=MODELS[k]["revision"])
            api.hf_hub_download(MODELS[k]["repo"], "config.json", revision=MODELS[k]["revision"])
            check(f"Hugging Face access to {MODELS[k]['repo']}", True)
        except Exception as e:  # noqa: BLE001
            check(f"Hugging Face access to {MODELS[k]['repo']}", False,
                  "Llama is gated: accept the licence on huggingface.co and run `hf auth login` " + type(e).__name__)
except Exception as e:  # noqa: BLE001
    check("huggingface_hub", False, str(e))

print("\nALL CHECKS PASSED - start the queue" if ok else "\nSOME CHECKS FAILED - fix them before starting the queue")
sys.exit(0 if ok else 1)
