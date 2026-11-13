"""Check the lab environment before running: versions, GPU, HF cache, model snapshots at the pinned revisions, data hashes."""
from __future__ import annotations

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent))  # works with python -I too

import hashlib
import json
import os
import sys

from common import CFG, DATA

ok = True


def say(flag, msg):
    global ok
    ok &= flag
    print(("OK   " if flag else "FAIL ") + msg)


import torch
import transformers
say(sys.version_info[:2] >= (3, 10), f"python {sys.version.split()[0]}")
say(True, f"torch {torch.__version__}  transformers {transformers.__version__}")
say(torch.cuda.is_available(), f"cuda available: {torch.cuda.is_available()}" +
    (f"  {torch.cuda.get_device_name(0)}  {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB" if torch.cuda.is_available() else ""))
say(bool(os.environ.get("HF_HOME")), f"HF_HOME = {os.environ.get('HF_HOME')}")
try:
    import numpy
    say(True, f"numpy {numpy.__version__}")
except ImportError:
    say(False, "numpy missing")
from huggingface_hub import snapshot_download
for name, mc in list(CFG["gen_models"].items()) + [("judge", CFG["judge_model"])]:
    hint = "RUNBOOK step 3" if name == "judge" else "expected in E:\\hf-cache from the earlier runs; check HF_HOME"
    try:
        from pathlib import Path
        p = Path(snapshot_download(mc["repo"], revision=mc["revision"], local_files_only=True))
        idx = p / "model.safetensors.index.json"
        need = sorted(set(json.loads(idx.read_text())["weight_map"].values())) if idx.exists() else ["model.safetensors"]
        missing = [f for f in need if not (p / f).exists()]
        say(not missing, f"{name}: {mc['repo']}@{mc['revision'][:8]} " +
            ("complete in cache" if not missing else f"INCOMPLETE ({len(missing)} weight files missing) -> {hint}"))
    except Exception:
        say(False, f"{name}: {mc['repo']}@{mc['revision'][:8]} NOT in cache -> {hint}")
summ = json.loads((DATA / "build_summary.json").read_text(encoding="utf-8"))
for f, h in summ["sha256"].items():
    say(hashlib.sha256((DATA / f).read_bytes()).hexdigest() == h, f"data/{f} sha256 matches")
print("\nALL OK" if ok else "\nFIX THE FAIL LINES FIRST")
sys.exit(0 if ok else 1)
