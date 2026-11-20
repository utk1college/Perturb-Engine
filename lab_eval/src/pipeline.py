"""Run stages end to end: generate (each model) -> judge -> audit gates -> report.

  python src/pipeline.py --stages S0,S1,S2,S3,S4      (resumable; re-run the same command after any stop)
  python src/pipeline.py --rejudge S0,S1,S2            (delete judge rows of those stages and score again)
  python src/pipeline.py --report-only

Control files (folder control/): STOP = stop after the current batch; FROZEN = protocol frozen after dev,
required before test (S3, S4) is judged; a failed gate writes PAUSED_<stage> and stops.
"""
from __future__ import annotations

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent))  # works with python -I too

import argparse
import sys
import time
from pathlib import Path

from analysis import write_audit, write_report
from common import CFG, CTRL, RES, frozen, log, progress, read_jsonl, stop_requested
from generate import generate_stage
from judge import judge_stage

# default: the base models only (entries without an adapter); fine-tuned models are run with --models
MODELS = [k for k, v in CFG["gen_models"].items() if not v.get("adapter")]
DEV, TEST = ["S0", "S1", "S2"], ["S3", "S4"]


def report():
    # every model with judged results (base and fine-tuned), so one report compares all arms
    have = [k for k in CFG["gen_models"] if (RES / "judge" / f"{k}.jsonl").exists()]
    write_report(have or MODELS, {"dev": DEV, "test": TEST})


def run_stage(st):
    for mk in MODELS:
        if not generate_stage([st], mk):
            return False
    if st in CFG["judge_requires_frozen"]:
        while not frozen():
            progress(step="waiting_for_FROZEN", stage=st, note="generation done; create control/FROZEN after the dev review")
            log(f"{st}: generation done; waiting for control/FROZEN before judging (checking every 2 min)")
            if stop_requested():
                return False
            time.sleep(120)
    if not judge_stage([st], MODELS, with_probes=(st == "S1")):
        return False
    fails = write_audit(st, [st], MODELS, with_probes=(st == "S1"))
    cum = DEV if st in DEV else TEST
    write_audit(f"cumulative_{'dev' if st in DEV else 'test'}", [s for s in cum if s <= st], MODELS, with_probes=False)
    report()
    if fails:
        (CTRL / f"PAUSED_{st}").write_text("\n".join(fails), encoding="utf-8")
        log(f"{st}: GATE FAILED -> paused. Fix the cause, delete control/PAUSED_{st}, re-run. " + " | ".join(fails))
        return False
    return True


def rejudge(stages):
    import json
    for mk in MODELS + ["probe"]:
        p = RES / "judge" / f"{mk}.jsonl"
        keep = [r for r in read_jsonl(p) if r["stage"] not in stages]
        with open(p, "w", encoding="utf-8", newline="\n") as f:
            for r in keep:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    log(f"rejudge: cleared judge rows for {stages}")
    for st in stages:
        judge_stage([st], MODELS, with_probes=(st == "S1"))
        write_audit(st, [st], MODELS, with_probes=(st == "S1"))
    report()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="S0,S1,S2,S3,S4")
    ap.add_argument("--rejudge", default=None)
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--models", default=None, help="comma list of gen_models keys (default: base models only)")
    ap.add_argument("--exclude-conditions", default="", help="e.g. null: skip these conditions (fine-tuned arms)")
    ap.add_argument("--items-file", default=None, help="only these item ids (one per line), e.g. the fine-tuning eval subset")
    a = ap.parse_args()
    if a.items_file:
        import os
        os.environ["LAB_EVAL_ITEMS"] = str(Path(a.items_file).resolve())
        log(f"item subset: {a.items_file}")
    if a.exclude_conditions:
        import os
        os.environ["LAB_EVAL_EXCLUDE_CONDITIONS"] = a.exclude_conditions
        log(f"excluding conditions: {a.exclude_conditions}")
    global MODELS
    if a.models:
        MODELS = a.models.split(",")
        unknown = [m for m in MODELS if m not in CFG["gen_models"]]
        if unknown:
            raise SystemExit(f"unknown models {unknown}; add them to config.json gen_models")
    if a.report_only:
        report()
        return
    if a.rejudge:
        rejudge(a.rejudge.split(","))
        return
    for st in a.stages.split(","):
        if (CTRL / f"PAUSED_{st}").exists():
            log(f"{st} is paused (control/PAUSED_{st}); delete it after fixing the cause")
            sys.exit(2)
        log(f"===== stage {st}: {CFG['stages'][st]}")
        if not run_stage(st):
            sys.exit(1)
        log(f"===== stage {st} complete")
    progress(step="finished", stages=a.stages)
    log("pipeline finished")


if __name__ == "__main__":
    main()
