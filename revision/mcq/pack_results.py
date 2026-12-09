"""Zips everything needed for the paper into results_bundle.zip (small: no adapters, no model cache, no tokenised data)."""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
out = ROOT / "results_bundle.zip"
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted((ROOT / "results").rglob("*")):
        if p.is_file():
            z.write(p, p.relative_to(ROOT))
    work = ROOT / "work"
    if work.exists():
        for p in sorted(work.rglob("*")):
            rel = p.relative_to(ROOT)
            if not p.is_file() or "adapter" in p.parts:
                continue
            if p.parent == work / p.parts[-2] and p.suffix == ".jsonl" and p.parent.name != "eval":
                continue                                    # tokenised caches (work/<model>/{split}.jsonl): regenerable
            if p.suffix in (".jsonl", ".json", ".txt", ".md"):
                z.write(p, rel)
print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
