"""Audit (per stage, with hard gates) and the paired results report. Output is kept short for the operator agent."""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict

import numpy as np

from common import CFG, RES, items, log, read_jsonl
from stats import paired_summary, pearson

GATES = CFG["gates"]
REFUSAL = re.compile(r"\b(I can(?:not|'t) (?:help|assist|answer|provide)|I'm sorry, but|As an AI)\b", re.I)
LEAK = re.compile(r"<\|[a-z_]+\|>|\[/?INST\]|^(assistant|user)\s*$", re.I | re.M)
AXES = ("lexical", "syntactic", "discourse", "null")


def repetition(t):
    w = t.split()
    if len(w) < 60:
        return False
    grams = Counter(tuple(w[i:i + 6]) for i in range(len(w) - 5))
    return grams.most_common(1)[0][1] >= 4


def gen_audit(model, stages):
    rows = [r for r in read_jsonl(RES / "gen" / f"{model}.jsonl") if r["stage"] in stages]
    if not rows:
        return {"n": 0}, []
    n = len(rows)
    m = {"n": n,
         "empty": sum(not r["answer"].strip() for r in rows) / n,
         "truncated": sum(r["truncated"] for r in rows) / n,
         "template_leak": sum(bool(LEAK.search(r["answer"])) for r in rows) / n,
         "repetition": sum(repetition(r["answer"]) for r in rows) / n,
         "refusal": sum(bool(REFUSAL.search(r["answer"][:300])) for r in rows) / n,
         "answer_tokens_median": float(np.median([r["answer_tokens"] for r in rows]))}
    by = defaultdict(dict)
    for r in rows:
        by[r["item_id"]][r["condition"]] = r["answer"]
    for c in AXES:
        pairs = [(v["original"], v[c]) for v in by.values() if "original" in v and c in v]
        if pairs:
            m[f"identical_answer_{c}"] = sum(a == b for a, b in pairs) / len(pairs)
    fails = []
    for k, lim in (("empty", "gen_empty_max"), ("truncated", "gen_truncated_max"), ("template_leak", "gen_template_leak_max"),
                   ("repetition", "gen_repetition_max")):
        if m[k] > GATES[lim]:
            fails.append(f"{model}: {k} {m[k]:.3f} > {GATES[lim]}")
    return m, fails


def judge_audit(model, stages):
    rows = [r for r in read_jsonl(RES / "judge" / f"{model}.jsonl") if r["stage"] in stages]
    if not rows:
        return {"n": 0}, []
    n = len(rows)
    sc = [r["score"] for r in rows if r["score"] is not None]
    gen = {r["job_id"]: r for r in read_jsonl(RES / "gen" / f"{model}.jsonl")} if model != "probe" else {}
    m = {"n": n, "parse_fail": sum(r["score"] is None for r in rows) / n,
         "logprob_method": sum(r["method"] == "logprob" for r in rows) / n,
         "digit_mass_median": float(np.median([r["digit_mass"] for r in rows if r["digit_mass"] is not None] or [float("nan")])),
         "score_mean": float(np.mean(sc)) if sc else None,
         "written_dist": dict(sorted(Counter(r["score_written"] for r in rows).items(), key=lambda x: str(x[0])))}
    if gen:
        xy = [(len(gen[r["job_id"]]["answer"].split()), r["score"]) for r in rows if r["score"] is not None and r["job_id"] in gen]
        m["corr_score_vs_answer_length"] = pearson(*zip(*xy)) if len(xy) > 2 else None
    fails = []
    if m["parse_fail"] > GATES["judge_parse_fail_max"]:
        fails.append(f"judge/{model}: parse_fail {m['parse_fail']:.3f}")
    if not np.isnan(m["digit_mass_median"]) and m["digit_mass_median"] < GATES["judge_digit_mass_min"]:
        fails.append(f"judge/{model}: digit_mass_median {m['digit_mass_median']:.3f}")
    if model == "probe":
        for c, lim, op in (("probe_reference", GATES["probe_reference_min"], "min"), ("probe_wrong", GATES["probe_wrong_max"], "max")):
            v = [r["score"] for r in rows if r["condition"] == c and r["score"] is not None]
            if v:
                m[c] = float(np.mean(v))
                if (op == "min" and m[c] < lim) or (op == "max" and m[c] > lim):
                    fails.append(f"probe: {c} mean {m[c]:.2f} violates {op} {lim}")
    return m, fails


def paired_table(model, stages, its, key=None):
    sc = {r["job_id"]: r["score"] for r in read_jsonl(RES / "judge" / f"{model}.jsonl") if r["stage"] in stages and r["score"] is not None}
    by = defaultdict(dict)
    for jid, s in sc.items():
        iid, c = jid.rsplit("|", 1)
        by[iid][c] = s
    groups = defaultdict(lambda: defaultdict(lambda: ([], [])))
    for iid, v in by.items():
        if "original" not in v:
            continue
        g = key(its[iid]) if key else "all"
        for c in AXES:
            if c in v:
                groups[g][c][0].append(v["original"])
                groups[g][c][1].append(v[c])
    return {g: {c: paired_summary(*cs[c]) for c in AXES if cs[c][0]} for g, cs in groups.items()}, by


def write_audit(stage_label, stages, models, with_probes):
    lines, fails, blob = [f"# Audit {stage_label}  (stages {','.join(stages)})"], [], {}
    for mk in models:
        g, f = gen_audit(mk, stages)
        blob[f"gen/{mk}"] = g
        fails += f
        lines.append(f"gen/{mk}: " + ", ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in g.items()))
    for mk in list(models) + (["probe"] if with_probes else []):
        g, f = judge_audit(mk, stages)
        blob[f"judge/{mk}"] = g
        fails += f
        lines.append(f"judge/{mk}: " + ", ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in g.items()))
    its = items()
    lines.append("early paired effect (perturbed - original, judge score 1-5; null = noise floor):")
    for mk in models:
        t, _ = paired_table(mk, stages, its)
        for c, s in t.get("all", {}).items():
            lines.append(f"  {mk:6} {c:10} n={s['n']:5} delta={s['mean_delta']:+.3f} CI{s['delta_ci95']} |delta|={s['mean_abs_delta']:.3f} "
                         f"worse>=0.5={s['worse_rate_0.5']:.3f} p={s['p_signflip']}")
    lines.append("GATES: " + ("PASS" if not fails else "FAIL -> " + " | ".join(fails)))
    (RES / "audit" / f"{stage_label}.json").write_text(json.dumps({"metrics": blob, "fails": fails}, indent=1), encoding="utf-8")
    txt = "\n".join(lines)
    (RES / "audit" / f"{stage_label}.txt").write_text(txt, encoding="utf-8")
    (RES / "audit" / "latest.txt").write_text(txt, encoding="utf-8")
    log(f"audit {stage_label}: {'PASS' if not fails else 'FAIL'}")
    return fails


def write_report(models, stages_sets):
    """Main tables. stages_sets: {'dev': [...], 'test': [...]}."""
    its = items()
    keys = {"track": lambda r: r["track"], "source": lambda r: r["source"], "length_bin": lambda r: r["length_bin"],
            "subject_group": lambda r: r["cap_group"] or r["source"]}
    out, md = {}, ["# Results: answer quality on original vs reworded questions", "",
                   "Score = Prometheus-2 judge, 1-5, probability-weighted. delta = reworded - original (paired, same item).",
                   "null = token-level change with no wording change (noise floor). Negative delta = worse answers.", ""]
    for split, stages in stages_sets.items():
        md.append(f"## {split} ({','.join(stages)})")
        for mk in models:
            t, by = paired_table(mk, stages, its)
            if not t:
                continue
            out[f"{split}/{mk}/all"] = t["all"]
            md.append(f"\n### {mk}\n\n| condition | n | orig | reworded | delta [95% CI] | % change | p | mean abs delta | worse>=0.5 | better>=0.5 |")
            md.append("|---|---|---|---|---|---|---|---|---|---|")
            for c, s in t["all"].items():
                md.append(f"| {c} | {s['n']} | {s['mean_original']:.3f} | {s['mean_perturbed']:.3f} | {s['mean_delta']:+.3f} "
                          f"[{s['delta_ci95'][0]:+.3f}, {s['delta_ci95'][1]:+.3f}] | {s['pct_change']:+.2f}% | {s['p_signflip']} | "
                          f"{s['mean_abs_delta']:.3f} | {s['worse_rate_0.5']:.3f} | {s['better_rate_0.5']:.3f} |")
            # instability beyond the noise floor: |delta(axis)| - |delta(null)| on the same items
            from stats import boot_ci
            ex = {}
            for c in ("lexical", "syntactic", "discourse"):
                d = [abs(v[c] - v["original"]) - abs(v["null"] - v["original"]) for v in by.values()
                     if all(k in v for k in ("original", c, "null"))]
                if len(d) > 1:
                    lo, hi = boot_ci(d)
                    ex[c] = {"n": len(d), "excess_abs_delta": round(float(np.mean(d)), 4), "ci95": [round(lo, 4), round(hi, 4)]}
            if ex:
                out[f"{split}/{mk}/instability_beyond_null"] = ex
                md.append("\nInstability beyond the noise floor (mean |delta| minus null |delta|, same items; >0 = rewording moves "
                          "answers more than a no-op change): " + ", ".join(
                              f"{c} {s['excess_abs_delta']:+.3f} [{s['ci95'][0]:+.3f}, {s['ci95'][1]:+.3f}] (n={s['n']})" for c, s in ex.items()))
            # all-three subset: items with lexical, syntactic and discourse available
            a3 = {iid: v for iid, v in by.items() if all(c in v for c in ("original", "lexical", "syntactic", "discourse"))}
            if a3:
                md.append(f"\nItems with all three types (n={len(a3)}): " + ", ".join(
                    f"{c} delta {np.mean([v[c] - v['original'] for v in a3.values()]):+.3f}" for c in ("lexical", "syntactic", "discourse")))
            for kn, kf in keys.items():
                tk, _ = paired_table(mk, stages, its, kf)
                out[f"{split}/{mk}/{kn}"] = tk
                md.append(f"\n<details><summary>{mk} by {kn}</summary>\n\n| {kn} | condition | n | delta | mean abs delta |\n|---|---|---|---|---|")
                for g in sorted(tk):
                    for c, s in tk[g].items():
                        md.append(f"| {g} | {c} | {s['n']} | {s['mean_delta']:+.3f} | {s['mean_abs_delta']:.3f} |")
                md.append("\n</details>")
        md.append("")
    (RES / "report" / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (RES / "report" / "report.md").write_text("\n".join(md), encoding="utf-8")
    log("report written: results/report/report.md")
