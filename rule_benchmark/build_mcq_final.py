"""Build the final MCQ dataset: strongest valid rewrite per axis + null control.

Run with the project venv, isolated mode, from anywhere:
  .venv311\\Scripts\\python.exe -I rule_benchmark\\build_mcq_final.py explore-train --n 600
  .venv311\\Scripts\\python.exe -I rule_benchmark\\build_mcq_final.py pilot            # first 200 validation
  .venv311\\Scripts\\python.exe -I rule_benchmark\\build_mcq_final.py build            # all splits, then assemble
  .venv311\\Scripts\\python.exe -I rule_benchmark\\build_mcq_final.py assemble         # only re-assemble + verify

Design (owner decisions): same questions and splits; existing rules only (old rule_benchmark engine + perturb_v3);
fixed priority per axis (PRIORITY.md, written before validation/test is built); trivial rules only as fallback;
every chosen rewrite passes v3 hard checks and v3 SBERT + two-way NLI at the v3 thresholds; only the question stem
changes (choices, answer, context byte-identical); no LLM writes anything. Resumable: per-item decisions are cached
in OUT/work/<split>.jsonl.
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from perturb_v3 import checks as C  # noqa: E402
from perturb_v3 import engine as E  # noqa: E402
from rule_benchmark.common import file_hash, normalized, read_json, read_rows  # noqa: E402

SRC = ROOT / "scratch" / "educational-combined-final-20261029"
OUT = ROOT / "scratch" / "mcq-final-20261119"
CFG = json.loads((ROOT / "perturb_v3" / "config.json").read_text(encoding="utf-8"))
SPLITS = ["train", "validation", "test"]
AXES = ["lexical", "syntactic", "discourse"]
MAX_CANDS = 6          # candidates that may reach the (expensive) model checks per item and axis
REORDER = {"dis.title_to_end", "dis.question_first", "dis.drop_pleasantry", "dis.frame"}  # same as perturb_v3.run

# ---------------------------------------------------------------- fixed priority (rank = list position)
# Decided from rule definitions and a look at TRAIN samples only; never from model results. See PRIORITY.md.
PRIORITY = {
    "lexical": [
        "lex.word",
        "lexical.central_idea", "lexical.central_point", "lexical.author_aim", "lexical.text_aim",
        "lexical.main_relation", "lexical.composition", "lexical.occurrence", "lexical.increase_noun",
        "lexical.cause_phrase", "lexical.type", "lexical.called",
        "lexical.necessity", "lexical.necessity_present", "lexical.necessity_base",
        "lexical.before", "lexical.after", "lexical.simultaneous",
        "lexical.count", "lexical.count_initial", "lexical.amount", "lexical.amount_initial", "lexical.percent",
        "lex.phrase", "lex.contraction",
        "lexical.purpose", "lexical.approximately",
        "lexical.following",
    ],
    "syntactic": [
        "syntactic.subject_passive", "syntactic.object_passive", "syntactic.passive_to_active",
        "syn.move_clause", "syntactic.condition_last", "syntactic.comparison_inverse",
        "syntactic.independent_fact_order", "syntactic.function_question",
        "syn.how_in_what_way", "syn.can_to_possible", "syn.polar_to_whether", "syn.why_to_reason",
        "syntactic.embedded_existential", "syntactic.embedded_copular", "syntactic.embedded_subject",
        "syntactic.embedded_object",
        "syn.wh_to_imperative",
        "syntactic.choice_fronting",
    ],
    "discourse": ["dis.title_to_end", "dis.question_first", "dis.drop_pleasantry", "dis.frame"],
}
FALLBACK_RULES = {"lexical": {"lexical.following"}, "syntactic": {"syntactic.choice_fronting"},
                  "discourse": {"dis.frame"}}


def rank_key(axis, rule):
    """Map an emitted rule name to its entry in PRIORITY (v3 lexical names combine kinds, e.g. lex.phrase+word)."""
    if axis == "lexical" and rule.startswith("lex."):
        kinds = set(rule[4:].split("+"))
        for k in ("word", "phrase", "contraction"):
            if k in kinds:
                return "lex." + k
    return rule


def tier_of(axis, rule):
    return "fallback" if rule_key_in(axis, rule) else "strong"


def rule_key_in(axis, rule):
    return rank_key(axis, rule) in FALLBACK_RULES[axis]


def gen_h(*parts):
    return int(hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


# ---------------------------------------------------------------- engines
_OLD = None


def old_engine():
    global _OLD
    if _OLD is None:
        from rule_benchmark.engine import Engine
        _OLD = Engine()
    return _OLD


def choice_guard(stem, text, choices):
    """Symmetric: the rewrite must not newly contain an answer option's text."""
    nt, no = f" {normalized(text)} ", f" {normalized(stem)} "
    for c in choices:
        w = normalized(c)
        if w and f" {w} " in nt and f" {w} " not in no:
            return "new_answer_option_text"
    return None


def as_v3(stem, axis, rule, text):
    """Wrap an old-engine candidate in the dict shape the v3 checks expect."""
    v = {"axis": axis, "rule": rule, "rewrite": text}
    if axis == "lexical":
        ops = [op for op in difflib.SequenceMatcher(a=stem, b=text, autojunk=False).get_opcodes() if op[0] != "equal"]
        a, b = min(o[1] for o in ops), max(o[2] for o in ops)
        c, d = min(o[3] for o in ops), max(o[4] for o in ops)
        v["edits"] = [{"start": a, "end": b, "from": stem[a:b], "to": text[c:d], "kind": "old"}]
    elif axis == "syntactic":
        v["from"], v["to"] = stem, text
    return v


def pool(row):
    """All candidates (both engines) per axis, unordered. Returns {axis: [v3-shaped dict]}."""
    stem, choices, item_id = row["question"], row["choices"], row["id"]
    out = {a: [] for a in AXES}
    acc, _ = old_engine().generate(stem, choices)
    for c in acc:
        axis = "lexical" if c["rule"].startswith("lexical.") else "syntactic"
        v = as_v3(stem, axis, c["rule"], c["text"])
        v["engine"] = "old"
        out[axis].append(v)
    lex, _ = E.lexical(item_id, stem)
    if lex:
        lex["engine"] = "v3"
        out["lexical"].append(lex)
        if len(lex["edits"]) > 1:
            for e in lex["edits"]:
                edits = E.fix_articles(stem, [(e["start"], e["end"], e["to"])])
                out["lexical"].append({"axis": "lexical", "rule": "lex." + e["kind"], "edits": [e], "engine": "v3",
                                       "rewrite": E.apply_edits(stem, edits)})
    for v in E.syntactic_options(item_id, stem, None):
        v["engine"] = "v3"
        out["syntactic"].append(v)
    for v in E.discourse_options(item_id, stem, None):
        v["engine"] = "v3"
        out["discourse"].append(v)
    return out


def ordered(axis, cands, item_id):
    """Fixed priority; ties (same rule family) broken by more edits first, then stable hash."""
    order = {r: i for i, r in enumerate(PRIORITY[axis])}
    unknown = [v["rule"] for v in cands if rank_key(axis, v["rule"]) not in order]
    if unknown:
        raise KeyError(f"rule without priority: {set(unknown)}")
    seen, out = set(), []
    for v in sorted(cands, key=lambda v: (order[rank_key(axis, v["rule"])], -len(v.get("edits", [])),
                                           gen_h(item_id, v["rule"], v["rewrite"]))):
        if v["rewrite"] not in seen:
            seen.add(v["rewrite"])
            out.append(v)
    return out


def th_for(v):
    t = CFG["thresholds"]
    if v["rule"] == "dis.frame":
        return t["dis.frame"]
    if v["rule"] in REORDER:
        return t["dis.reorder"]
    return t[v["axis"]]


# ---------------------------------------------------------------- per-item decision
def process(batch, scorer):
    """batch: source rows. Returns one record per item with a decision per axis."""
    recs, queues = {}, []
    for row in batch:
        stem = row["question"]
        pools = pool(row)
        rec = {"id": row["id"], "axes": {}}
        for axis in AXES:
            ar = {"status": "missing", "tried": [], "pool_rules": sorted({v["rule"] for v in pools[axis]})}
            q = []
            for v in ordered(axis, pools[axis], row["id"]):
                fail = None
                if normalized(v["rewrite"]) == normalized(stem):
                    fail = "unchanged_after_normalisation"
                if not fail:
                    fail = choice_guard(stem, v["rewrite"], row["choices"])
                if not fail:
                    fail = C.hard_check(stem, v)
                    fail = "hard:" + fail if fail else None
                if fail:
                    ar["tried"].append({"rule": v["rule"], "fail": fail})
                elif len(q) < MAX_CANDS:
                    q.append(v)
            ar["_queue"] = q
            rec["axes"][axis] = ar
            queues.append((row, axis, ar))
        recs[row["id"]] = rec
    while True:
        work = [(row, axis, ar, ar["_queue"].pop(0)) for row, axis, ar in queues
                if ar["status"] != "ok" and ar["_queue"]]
        if not work:
            break
        pairs = []
        for row, axis, ar, v in work:
            lo, ln = C.local_pair(row["question"], v)
            pairs.append((row["question"], v["rewrite"], lo, ln, v["rule"] in REORDER))
        scores = scorer.score(pairs)
        for (row, axis, ar, v), s, p in zip(work, scores, pairs):
            if p[0].strip() == p[2].strip():
                s["single_sentence"] = True
            fail = C.semantic_fail(s, "x", {"x": th_for(v)})
            if fail:
                ar["tried"].append({"rule": v["rule"], "fail": "semantic:" + fail})
                continue
            ar.update({"status": "ok", "rule": v["rule"], "engine": v["engine"], "rewrite": v["rewrite"],
                       "tier": tier_of(axis, v["rule"]), "scores": s})
    for rec in recs.values():
        for ar in rec["axes"].values():
            ar.pop("_queue", None)
    return [recs[r["id"]] for r in batch]


def null_version(item_id, stem):
    """Exactly one doubled space between two words, position chosen by hash of the id."""
    spots = [m.start() for m in re.finditer(r"(?<=\S) (?=\S)", stem)]
    if not spots:
        raise ValueError("no single space to double")
    i = spots[gen_h("null", item_id) % len(spots)]
    return stem[:i] + "  " + stem[i + 1:]


def code_sha():
    parts = [Path(__file__).read_bytes()] + [(ROOT / "perturb_v3" / f).read_bytes()
                                              for f in ("engine.py", "checks.py", "config.json")]
    parts += [(ROOT / "rule_benchmark" / "engine.py").read_bytes(), (ROOT / "rule_benchmark" / "common.py").read_bytes()]
    return hashlib.sha256(b"".join(parts)).hexdigest()[:16]


# ---------------------------------------------------------------- commands
def run_split(split, scorer, limit=None, batch=32):
    rows = read_rows(SRC / f"{split}.jsonl")
    if limit:
        rows = rows[:limit]
    work = OUT / "work"
    work.mkdir(parents=True, exist_ok=True)
    wf = work / f"{split}.jsonl"
    sha = code_sha()
    done = {}
    if wf.exists():
        for l in open(wf, encoding="utf-8"):
            r = json.loads(l)
            if r["code_sha"] != sha:
                raise SystemExit(f"{wf} was written by different code ({r['code_sha']} != {sha}); delete work/ to restart")
            done[r["id"]] = r
    todo = [r for r in rows if r["id"] not in done]
    print(f"[{split}] {len(rows)} items, {len(todo)} to do", flush=True)
    t0 = time.time()
    with open(wf, "a", encoding="utf-8") as f:
        for i in range(0, len(todo), batch):
            t1 = time.time()
            recs = process(todo[i:i + batch], scorer)
            for rec in recs:
                rec["code_sha"] = sha
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"  {min(i + batch, len(todo))}/{len(todo)}  {time.time() - t0:.0f}s "
                  f"({(time.time() - t1) / len(recs):.2f}s/q)", flush=True)
    secs = time.time() - t0
    return len(todo), secs


def load_work(split, ids=None):
    out = {}
    for l in open(OUT / "work" / f"{split}.jsonl", encoding="utf-8"):
        r = json.loads(l)
        if ids is None or r["id"] in ids:
            out[r["id"]] = r
    return out


def make_scorer():
    return C.Scorer(CFG, device="cuda")


def require_priority():
    if not (OUT / "PRIORITY.md").exists():
        raise SystemExit("PRIORITY.md must be written before validation/test is built")


def pilot_cmd(a):
    require_priority()
    sc = make_scorer()
    n, secs = run_split("validation", sc, limit=a.n)
    rows = read_rows(SRC / "validation.jsonl")[:a.n]
    recs = load_work("validation", {r["id"] for r in rows})
    write_pilot(rows, recs, secs, n)


def write_pilot(rows, recs, secs, n_new):
    by = {r["id"]: r for r in rows}
    L = [f"# MCQ final rewrites: pilot (first {len(rows)} validation questions)", "",
         f"Engine/code sha `{code_sha()}`; v3 thresholds from `perturb_v3/config.json`; priority from `PRIORITY.md`.",
         f"Time: {secs:.0f} s for {n_new} new questions this run = {secs / max(1, n_new):.2f} s per question "
         "(GPU RTX 3050 4 GB, includes model load only once at start of run, not in this figure).", "",
         "## Coverage per axis", "", "| axis | strong | fallback | missing |", "|---|---|---|---|"]
    for ax in AXES:
        c = Counter(("missing" if r["axes"][ax]["status"] != "ok" else r["axes"][ax]["tier"]) for r in recs.values())
        L.append(f"| {ax} | {c['strong']} ({c['strong'] / len(rows):.1%}) | {c['fallback']} ({c['fallback'] / len(rows):.1%}) "
                 f"| {c['missing']} ({c['missing'] / len(rows):.1%}) |")
    L += ["", "## Rule distribution (chosen)", ""]
    for ax in AXES:
        c = Counter(r["axes"][ax]["rule"] for r in recs.values() if r["axes"][ax]["status"] == "ok")
        L.append(f"- **{ax}**: " + ", ".join(f"`{k}` {v}" for k, v in c.most_common()))
    L += ["", "## Pool: rules that produced any candidate (before checks), items", ""]
    for ax in AXES:
        c = Counter(x for r in recs.values() for x in r["axes"][ax]["pool_rules"])
        L.append(f"- **{ax}**: " + ", ".join(f"`{k}` {v}" for k, v in c.most_common()))
    L += ["", "## Check-failure reasons (all tried candidates, by rule and reason)", ""]
    for ax in AXES:
        c = Counter((t["rule"], re.sub(r"[\d.]+|\{.*\}", "#", t["fail"]).split(" ")[0] if not t["fail"].startswith("hard:")
                     else "hard:" + re.sub(r"[\d.]+|\{.*\}", "#", t["fail"][5:])[:40])
                    for r in recs.values() for t in r["axes"][ax]["tried"])
        L.append(f"**{ax}**")
        L += [f"- `{k[0]}`: {k[1]} x{v}" for k, v in c.most_common(25)] or ["- (none)"]
        L.append("")
    L += ["## Missing axes: reasons (first 3 per axis)", ""]
    for ax in AXES:
        miss = [r for r in recs.values() if r["axes"][ax]["status"] != "ok"]
        L.append(f"**{ax}**: {len(miss)} missing; pool empty for {sum(not r['axes'][ax]['pool_rules'] for r in miss)}")
        for r in miss[:3]:
            L.append(f"- `{r['id'][:10]}` pool={r['axes'][ax]['pool_rules']} tried={r['axes'][ax]['tried'][:3]}")
        L.append("")
    rng = random.Random(20261119)
    L += ["## 15 samples per axis (original stem vs rewrite)", ""]
    for ax in AXES:
        ok = sorted((r for r in recs.values() if r["axes"][ax]["status"] == "ok"), key=lambda r: r["id"])
        L += [f"### {ax}", ""]
        for r in rng.sample(ok, min(15, len(ok))):
            a = r["axes"][ax]
            L += [f"- `{a['rule']}` ({a['tier']}, {a['engine']}) sbert_local={a['scores']['sbert_local']}",
                  f"  - original: {by[r['id']]['question']!r}", f"  - rewrite:  {a['rewrite']!r}"]
        L.append("")
    (OUT / "PILOT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", OUT / "PILOT.md")


def explore_cmd(a):
    """Rule frequencies and examples in a TRAIN sample, no model checks. For choosing the priority order."""
    rows = read_rows(SRC / "train.jsonl")
    rng = random.Random(1)
    rows = rng.sample(rows, a.n)
    counts, ex = defaultdict(Counter), defaultdict(lambda: defaultdict(list))
    for r in rows:
        for ax, vs in pool(r).items():
            for v in vs:
                counts[ax][v["rule"]] += 1
                if len(ex[ax][v["rule"]]) < 2:
                    ex[ax][v["rule"]].append((r["question"][-160:], v["rewrite"][-160:]))
    for ax in AXES:
        print(f"== {ax}: items with any = n/a")
        for k, n in counts[ax].most_common():
            print(f"  {k}: {n}")
            for o, w in ex[ax][k]:
                print(f"      O: {o!r}\n      R: {w!r}")


def build_cmd(a):
    require_priority()
    sc = make_scorer()
    for s in SPLITS:
        run_split(s, sc)
    assemble_cmd(a)


def assemble_cmd(a):
    require_priority()
    OUT.mkdir(parents=True, exist_ok=True)
    src_manifest = read_json(SRC / "manifest.json")
    out_rows, stats = {}, {}
    for s in SPLITS:
        src = read_rows(SRC / f"{s}.jsonl")
        recs = load_work(s)
        rows = []
        for r in src:
            rec = recs[r["id"]]
            new = {k: r[k] for k in ("answer", "choices", "context", "id", "question", "role", "source", "subject")}
            new["legacy_variants"], new["legacy_selected_rules"] = r["variants"], r["selected_rules"]
            new["variants"], new["selected_rules"], new["tier"], new["missing_reasons"] = {}, {}, {}, {}
            for ax in AXES:
                ar = rec["axes"][ax]
                if ar["status"] == "ok":
                    new["variants"][ax], new["selected_rules"][ax], new["tier"][ax] = ar["rewrite"], ar["rule"], ar["tier"]
                else:
                    new["variants"][ax], new["selected_rules"][ax], new["tier"][ax] = None, None, "missing"
                    new["missing_reasons"][ax] = ar["tried"] or "no_rule_produced_a_candidate"
            new["variants"]["null"] = null_version(r["id"], r["question"])
            new["selected_rules"]["null"], new["tier"]["null"] = "null.double_space", "control"
            new["status"] = r.get("status")
            rows.append(new)
        out_rows[s] = rows
    verify(out_rows, SRC)
    files = {}
    for s in SPLITS:
        p = OUT / f"{s}.jsonl"
        with p.open("w", encoding="utf-8", newline="\n") as f:
            for row in out_rows[s]:
                f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        files[f"{s}.jsonl"] = file_hash(p)
    cov = {s: {ax: dict(Counter(r["tier"][ax] for r in out_rows[s])) for ax in AXES} for s in SPLITS}
    rules = {s: {ax: dict(Counter(r["selected_rules"][ax] for r in out_rows[s] if r["selected_rules"][ax]).most_common())
                 for ax in AXES} for s in SPLITS}
    manifest = {
        "status": "automatically screened; independent review pending",
        "counts": {s: len(out_rows[s]) for s in SPLITS},
        "files_sha256": files,
        "source_dataset": {"dir": "scratch/educational-combined-final-20261029", "manifest_files": src_manifest["files"]},
        "priority_md_sha256": file_hash(OUT / "PRIORITY.md"),
        "coverage_by_split_axis": cov, "rule_distribution": rules,
        "thresholds": CFG["thresholds"], "max_candidates_scored_per_item_axis": MAX_CANDS,
        "engines": {"perturb_v3": CFG["version"], "spacy_v3": CFG["spacy_model"],
                    "old_engine": "rule_benchmark/engine.py (spacy en_core_web_sm)", "build_code_sha": code_sha(),
                    "builder": "rule_benchmark/build_mcq_final.py"},
        "model_revisions": CFG["models"],
        "tier_definition": {"strong": "any rule except the fallback rules", "fallback": FALLBACK_RULES_JSON(),
                            "missing": "no candidate passed hard + meaning checks", "control": "null.double_space"},
        "training_note": "discourse versions are built for all splits but are intended for evaluation only; "
                         "exclude variants.discourse from training to test generalisation to unseen rewording.",
        "integrity": "verified: see build log; ids/splits/choices/answer/context identical to source",
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_review(out_rows, cov)
    print(json.dumps(cov["test"], indent=1))


def FALLBACK_RULES_JSON():
    return {k: sorted(v) for k, v in FALLBACK_RULES.items()}


def verify(out_rows, src_dir):
    """Integrity: mirrors dataset_rows() in rule_benchmark/lab_inference.py plus byte-identity with the source."""
    ids, texts, passages = set(), {}, {}
    for s in SPLITS:
        src = {r["id"]: r for r in read_rows(src_dir / f"{s}.jsonl")}
        assert len(out_rows[s]) == len(src), f"{s}: count mismatch"
        for row in out_rows[s]:
            o = src[row["id"]]
            assert row["id"] not in ids and row["role"] == s, "Duplicate ID or incorrect split"
            ids.add(row["id"])
            for k in ("choices", "answer", "context", "question"):
                assert row[k] == o[k], f"{k} changed for {row['id']}"
            n = len(row["choices"])
            assert n in {4, 5} and len(set(row["choices"])) == n and len(row["answer"]) == 1 and row["answer"] in "ABCDE"[:n]
            v = row["variants"]
            assert set(v) == {"lexical", "syntactic", "discourse", "null"}
            null = v["null"]
            assert null != row["question"] and normalized(null) == normalized(row["question"]) \
                and re.sub(r" {2,}", " ", null) == re.sub(r" {2,}", " ", row["question"]) and null.count("  ") == 1 \
                and row["question"].count("  ") == null.count("  ") - 1, "bad null"
            real = [row["question"]] + [v[a] for a in AXES if v[a] is not None]
            assert all(isinstance(t, str) and t.strip() for t in real)
            assert len({normalized(t) for t in real}) == len(real), f"identical versions for {row['id']}"
            context = normalized(row.get("context", ""))
            for t in real + [null]:
                key = (context, normalized(t))
                assert not (key in texts and texts[key] != s), "Text crosses splits"
                texts[key] = s
            if context:
                assert not (context in passages and passages[context] != s), "Shared passage crosses splits"
                passages[context] = s
            for a in AXES:  # each rewrite keeps the question mark count/literals through hard checks; recheck cheap invariants
                if v[a] is not None:
                    assert row["tier"][a] in {"strong", "fallback"}
    print("integrity checks passed", flush=True)


def write_review(out_rows, cov):
    rng = random.Random(20261119)
    L = ["# MCQ final dataset: review sheet", "", "## Coverage (share of questions)", "",
         "| split | axis | strong | fallback | missing |", "|---|---|---|---|---|"]
    for s in SPLITS:
        n = len(out_rows[s])
        for ax in AXES:
            c = cov[s][ax]
            L.append(f"| {s} ({n}) | {ax} | {c.get('strong', 0)} ({c.get('strong', 0) / n:.1%}) | "
                     f"{c.get('fallback', 0)} ({c.get('fallback', 0) / n:.1%}) | {c.get('missing', 0)} ({c.get('missing', 0) / n:.1%}) |")
    L += ["", "Null control: every question has one (doubled space). `dis.frame` is counted as fallback.", "",
          "## 25 random test samples per axis (seed 20261119)", ""]
    test = out_rows["test"]
    for ax in AXES:
        ok = [r for r in test if r["variants"][ax] is not None]
        L += [f"### {ax}", ""]
        for r in rng.sample(ok, min(25, len(ok))):
            L += [f"- `{r['id'][:10]}` rule `{r['selected_rules'][ax]}` ({r['tier'][ax]})",
                  f"  - original: {r['question']!r}", f"  - rewrite:  {r['variants'][ax]!r}"]
        L.append("")
    (OUT / "REVIEW.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("explore-train"); p.add_argument("--n", type=int, default=600); p.set_defaults(f=explore_cmd)
    p = sub.add_parser("pilot"); p.add_argument("--n", type=int, default=200); p.set_defaults(f=pilot_cmd)
    p = sub.add_parser("build"); p.set_defaults(f=build_cmd)
    p = sub.add_parser("assemble"); p.set_defaults(f=assemble_cmd)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    a.f(a)


if __name__ == "__main__":
    main()
