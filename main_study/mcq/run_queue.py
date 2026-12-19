"""Runs the whole MCQ revision queue on one GPU, in priority order, and stops starting new work when the next step could
not finish before the deadline. Safe to start again at any time: every finished step is detected from its output file and
skipped, so after a crash, reboot or Ctrl+C just run it again (with the same deadline).

  python run_queue.py                                  # deadline 2026-12-09 18:00 (this PC's local time)
  python run_queue.py --deadline "2026-12-09 18:00"
  python run_queue.py --dry                            # print the plan, time estimates and what is done; run nothing
  python run_queue.py --no-large                       # skip the larger-model step

Order (most important first):
  1  base evaluation of Llama and Qwen (validation + test) + reproducibility check against the archived seed-42 run
  2  plain fine-tuning arm, seed 42, Llama and Qwen                    (editor: plain fine-tuning baseline)
  3  Llama seeds 43 and 44: standard, ours (NCCL), plain              (editor: variance across seeds)
     (+ Llama seed-42 reruns of standard and ours, only if step 1 shows this PC does not reproduce the archive)
  4  Qwen seed 43: standard, ours (NCCL), plain
  5  larger open model, evaluation only: Qwen2.5-32B (14B if 32B does not fit)   (editor: larger models)
     Its weights are downloaded in the background from the start, so this step only needs GPU time.
  6  Qwen seed 44: standard, ours (NCCL), plain (+ Qwen seed-42 reruns, only if needed)
Before each step the queue estimates its duration (from the measured times of earlier runs) and skips it if it would end
after the deadline. After every finished run, analyze.py rebuilds results/; at the end results_bundle.zip is written.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
WORK = ROOT / "work"
RES = ROOT / "results"
SMOKE = os.environ.get("MCQ_SMOKE") == "1"          # local CPU test with a tiny model; never set this on the GPU PC
REPRO_MIN = 97.0                                     # % identical base predictions needed to reuse the seed-42 archive
DEFAULT_DEADLINE = "2026-12-09 18:00"
EVAL_MIN = {"llama": 15, "qwen": 14}                 # validation + test evaluation of one trained arm (measured 19 Nov)
LARGE_MIN = {"qwen32": 90, "qwen14": 45}             # test evaluation only, weights already on disk
SAFETY = 1.10                                        # estimates are multiplied by this


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def say(msg):
    line = f"{now()}  {msg}"
    print(line, flush=True)
    RES.mkdir(exist_ok=True)
    with open(RES / "queue_log.txt", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def status(state):
    RES.mkdir(exist_ok=True)
    (RES / "STATUS.json").write_text(json.dumps(state, indent=1), encoding="utf-8")


def mcq(args, logfile):
    """Run one mcq.py command, append its full output to logfile, return the exit code."""
    logfile.parent.mkdir(parents=True, exist_ok=True)
    with open(logfile, "a", encoding="utf-8", errors="replace") as f:
        f.write(f"\n===== {now()}  mcq.py {' '.join(args)}\n")
        f.flush()
        p = subprocess.run([PY, "-u", str(ROOT / "mcq.py"), *args], stdout=f, stderr=subprocess.STDOUT, cwd=ROOT)
    return p.returncode


def prepare(m):
    w = WORK / m
    if (w / "protocol.json").exists():
        return 0
    args = ["prepare", "--data", str(ROOT / "data"), "--work", str(w), "--model", m]
    if SMOKE:
        args += ["--repo", os.environ["MCQ_SMOKE_REPO"], "--revision", os.environ.get("MCQ_SMOKE_REV", "main"), "--limit", "12"]
    return mcq(args, WORK / f"{m}_prepare.out.txt")


def evaluate(m, split, tag, adapter=None, budget=None):
    w = WORK / m
    if (w / "eval" / f"{tag}_{split}.jsonl").exists():
        return 0
    args = ["eval", "--work", str(w), "--split", split, "--tag", tag]
    if adapter:
        args += ["--adapter", str(adapter)]
    if budget:
        args += ["--token-budget", str(budget)]
    return mcq(args, w / f"eval_{tag}.out.txt")


def arm_done(m, arm, seed):
    return (WORK / m / "eval" / f"{arm}_s{seed}_test.jsonl").exists()


def run_arm(m, arm, seed):
    """train -> validation eval -> gate -> test eval. Returns 'done', 'gate_fail' or 'error:<step>'."""
    name = f"{arm}_s{seed}"
    w = WORK / m
    if arm_done(m, arm, seed):
        return "done"
    if (w / "runs" / name / "GATE_FAIL").exists():
        return "gate_fail"
    adapter = w / "runs" / name / "adapter"
    if not (adapter / "adapter_config.json").exists():
        say(f"train {m} {name} ...")
        if mcq(["train", "--work", str(w), "--arm", arm, "--seed", str(seed), "--name", name], w / f"train_{name}.out.txt"):
            return "error:train"
    if evaluate(m, "validation", name, adapter):
        return "error:eval_validation"
    g = mcq(["gate", "--work", str(w), "--tag", name], w / f"eval_{name}.out.txt")
    if g == 4:
        (w / "runs" / name / "GATE_FAIL").write_text(now(), encoding="utf-8")
        return "gate_fail"
    if g:
        return "error:gate"
    if evaluate(m, "test", name, adapter):
        return "error:eval_test"
    return "done"


def train_minutes(m, arm):
    """Measured training time of this arm on this PC if any run finished, else the archived 19 Nov time."""
    vals = []
    for p in (WORK / m / "runs").glob(f"{arm}_s*/run_meta.json") if (WORK / m / "runs").exists() else []:
        meta = json.loads(p.read_text(encoding="utf-8"))
        if "minutes" in meta:
            vals.append(meta["minutes"])
    if vals:
        return max(vals)
    arch = ROOT / "seed42_archive" / m / "runs" / arm / "run_meta.json"
    if arch.exists():
        return json.loads(arch.read_text(encoding="utf-8"))["minutes"]
    if arm == "plain":                               # one forward/backward per unit instead of two
        return 0.6 * train_minutes(m, "standard")
    return 120.0


def arm_minutes(m, arm, seed):
    if SMOKE:
        return 5.0
    name = f"{arm}_s{seed}"
    trained = (WORK / m / "runs" / name / "adapter" / "adapter_config.json").exists()
    return SAFETY * ((0 if trained else train_minutes(m, arm)) + EVAL_MIN.get(m, 15))


def repro_check(m):
    """Share of identical base predictions (test) between this environment and the archived seed-42 run."""
    new = WORK / m / "eval" / "base_test.jsonl"
    old = ROOT / "seed42_archive" / m / "eval" / "base_test.jsonl"
    if SMOKE or not new.exists() or not old.exists():
        return None
    load = lambda p: {(x["id"], x["view"]): x["pred"] for x in map(json.loads, open(p, encoding="utf-8")) if x}
    a, b = load(new), load(old)
    keys = set(a) & set(b)
    return round(100 * sum(a[k] == b[k] for k in keys) / max(1, len(keys)), 2)


def analyze():
    with open(RES / "analyze.out.txt", "w", encoding="utf-8") as f:
        subprocess.run([PY, str(ROOT / "analyze.py")], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)


# ------------------------------------------------------------------ larger model: background download
def pick_large():
    hf = Path(os.environ["HF_HOME"])
    hf.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(hf).free / 2**30
    if not (WORK / "qwen" / "eval" / "base_test.jsonl").exists():
        free -= 35                                   # keep room for the Llama and Qwen 7B weights (~31 GB)
    if free >= 120:
        return "qwen32"
    if free >= 60:
        return "qwen14"
    return None


def download_large(big, box):
    try:
        from huggingface_hub import snapshot_download
        from mcq import MODELS
        m = MODELS[big]
        snapshot_download(m["repo"], revision=m["revision"],
                          allow_patterns=["*.json", "*.safetensors", "*.txt", "tokenizer*", "merges.txt", "vocab.json"])
        box["ok"] = True
    except Exception as e:  # noqa: BLE001
        box["error"] = f"{type(e).__name__}: {e}"


def parse_deadline(s):
    if s.startswith("+"):                            # "+90" = 90 minutes from now (testing)
        return dt.datetime.now() + dt.timedelta(minutes=float(s[1:]))
    return dt.datetime.strptime(s, "%Y-%m-%d %H:%M")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deadline", default=DEFAULT_DEADLINE, help='"YYYY-MM-DD HH:MM" local time, or "+MINUTES"')
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--no-large", action="store_true")
    a = ap.parse_args()
    if not SMOKE:
        # the token stays where `hf auth login` puts it by default, even though models are cached in ./hf-cache
        os.environ.setdefault("HF_TOKEN_PATH", str(Path.home() / ".cache" / "huggingface" / "token"))
        os.environ.setdefault("HF_HOME", str(ROOT / "hf-cache"))
    deadline = parse_deadline(a.deadline)
    WORK.mkdir(exist_ok=True)
    ms = ["llama", "qwen"]
    L = lambda s: [("arm", "llama", arm, s) for arm in ("standard", "ours", "plain")]
    Q = lambda s: [("arm", "qwen", arm, s) for arm in ("standard", "ours", "plain")]
    plan = ([("base", "llama"), ("base", "qwen"), ("arm", "llama", "plain", 42), ("arm", "qwen", "plain", 42)]
            + L(43) + L(44) + [("rerun", "llama")] + Q(43) + [("large",)] + Q(44) + [("rerun", "qwen")])
    if SMOKE:
        plan = [s for s in plan if not (s[0] == "arm" and s[3] == 44)]

    if a.dry:
        t = dt.datetime.now()
        print(f"deadline {deadline:%Y-%m-%d %H:%M}, now {t:%Y-%m-%d %H:%M}")
        for st in plan:
            if st[0] == "arm":
                done = arm_done(st[1], st[2], st[3])
                mins = 0 if done else arm_minutes(st[1], st[2], st[3])
            elif st[0] == "base":
                done = (WORK / st[1] / "eval" / "base_test.jsonl").exists()
                mins = 0 if done else 40
            else:
                done, mins = False, 0
            t += dt.timedelta(minutes=mins)
            print(f"{'DONE' if done else 'todo'}  {' '.join(map(str, st)):28s} ~{mins:4.0f} min  -> ends ~{t:%a %H:%M}"
                  + ("   (would be SKIPPED: after deadline)" if t > deadline else ""))
        print("rerun = only if the reproducibility check fails; large = only if time is left (about 1.5 h)")
        return

    say(f"queue start (python {sys.version.split()[0]}, HF_HOME={os.environ.get('HF_HOME')}, "
        f"deadline {deadline:%Y-%m-%d %H:%M})")
    state = {"started": now(), "deadline": f"{deadline:%Y-%m-%d %H:%M}", "steps": {}, "repro": {}}
    big, box, thread = None, {}, None
    if not a.no_large and not SMOKE:
        big = pick_large()
        if big:
            thread = threading.Thread(target=download_large, args=(big, box), daemon=True)
            thread.start()
            say(f"downloading {big} weights in the background (network only, GPU untouched)")
        else:
            say("not enough free disk for the larger model (needs 60 GB for 14B, 120 GB for 32B): step will be skipped")

    def fits(minutes):
        return dt.datetime.now() + dt.timedelta(minutes=minutes) <= deadline

    for st in plan:
        key = " ".join(map(str, st))
        if st[0] == "base":
            m = st[1]
            ok = prepare(m) == 0 and evaluate(m, "validation", "base") == 0 and evaluate(m, "test", "base") == 0
            state["steps"][key] = "done" if ok else "error"
            state["repro"][m] = repro_check(m)
            if state["repro"][m] is not None:
                say(f"reproducibility {m}: {state['repro'][m]}% of base test predictions identical to the archived run")
            if not ok:
                say(f"ERROR: base step failed for {m}; see work/{m}/eval_base.out.txt. Nothing else can run for {m}.")
        elif st[0] == "arm":
            _, m, arm, seed = st
            if state["steps"].get(f"base {m}") != "done":
                state["steps"][key] = "skipped (base failed)"
            elif arm_done(m, arm, seed):
                state["steps"][key] = "done"
            elif not fits(arm_minutes(m, arm, seed)):
                state["steps"][key] = "skipped (deadline)"
                say(f"{key}: skipped, would end after the deadline (~{arm_minutes(m, arm, seed):.0f} min)")
            else:
                t0 = time.time()
                r = run_arm(m, arm, seed)
                state["steps"][key] = r
                say(f"{key}: {r} ({(time.time() - t0) / 60:.0f} min)")
                analyze()
        elif st[0] == "rerun":
            m = st[1]
            rp = state["repro"].get(m)
            if rp is None or rp >= REPRO_MIN:
                continue
            say(f"{m}: reproducibility {rp}% < {REPRO_MIN}% -> seed-42 reruns of standard and ours on this PC")
            for arm in ("standard", "ours"):
                k = f"arm {m} {arm} 42"
                if arm_done(m, arm, 42):
                    state["steps"][k] = "done"
                elif fits(arm_minutes(m, arm, 42)):
                    state["steps"][k] = run_arm(m, arm, 42)
                    say(f"{k}: {state['steps'][k]}")
                    analyze()
                else:
                    state["steps"][k] = "skipped (deadline)"
        elif st[0] == "large" and big:
            done = (WORK / big / "eval" / "base_test.jsonl").exists()
            if not done and thread is not None and thread.is_alive():
                say(f"waiting for the {big} download to finish (up to the time left)")
                while thread.is_alive() and fits(LARGE_MIN[big] + 5):
                    thread.join(60)
            if done:
                state["steps"]["large " + big] = "done"
            elif not box.get("ok"):
                state["steps"]["large " + big] = "skipped (download not finished: " + box.get("error", "no time") + ")"
                say(state["steps"]["large " + big])
            elif not fits(SAFETY * LARGE_MIN[big]):
                state["steps"]["large " + big] = "skipped (deadline)"
                say(f"large {big}: skipped, would end after the deadline")
            else:
                budget = 2048 if big == "qwen32" else 6000
                ok = prepare(big) == 0 and evaluate(big, "test", "base", budget=budget) == 0
                if not ok and big == "qwen32":
                    say("qwen32 evaluation failed (probably out of GPU memory); see work/qwen32/eval_base.out.txt")
                state["steps"]["large " + big] = "done" if ok else "error (see work/" + big + "/eval_base.out.txt)"
                say(f"large {big}: {state['steps']['large ' + big]}")
                analyze()
        status(state)
    analyze()
    state["finished"] = now()
    status(state)
    subprocess.run([PY, str(ROOT / "pack_results.py")], cwd=ROOT)
    say("queue finished; results_bundle.zip is ready")


if __name__ == "__main__":
    main()
