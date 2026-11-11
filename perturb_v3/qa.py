"""Regression QA over finished engine outputs.

Every pattern below is an error class found by reading rewrites during the CP1-CP3 audits. A hit counts only
when the pattern appears MORE often in the rewrite than in its original (so typos already in the source
are not blamed on the engine). Also checks structure: 3 rows per item, no duplicates, one engine hash.

python -I -c "import sys; sys.path.insert(0,r'<repo>'); import runpy; runpy.run_module('perturb_v3.qa', run_name='__main__')"
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BAD = {
    "inverted contraction expanded": r"\b(do|does|did|is|are|was|were|should|would|could|can|will|have|has) not (i|you|he|she|it|we|they|there|the|this|that)\b[^.?!]*\?",
    "neg/adverb before be": r"\b(not|so) (is|are|was|were)\b",
    "in specific": r"\bin specific\b",
    "nearly no / nearly surely": r"\bnearly (no|none|nothing|never|surely|everywhere)\b",
    "permit for": r"\bpermit(s|ted|ting)? for\b",
    "occurred to (from 'happened')": r"\boccur(s|red|ring)? (upon|to be)\b",
    "happen/occur to me": r"\bhappen(s|ed)? to (me|us|him|her|them)\b",
    "assist + bare verb": r"\bassist(s|ed)? (me|us|you|them|him|her) (understand|determine|find|figure|get|make|see|know|decide)\b",
    "could not assist but": r"\bassist but\b",
    "more particular": r"\b(more|very|too) particular\b",
    "supposed/assumed to (meaning shift)": r"\b(is|are|was|were|be) (supposed|assumed) to\b",
    "tried + noun object": r"\btried (murder|flight|coup|suicide|escape)\b",
    "thank you a lot": r"\bthank you (a lot|so much|tons)\b",
    "would like to know to know/as to": r"\bwould like to know (to know|as to)\b",
    "for the aim of": r"\bfor the aim of\b",
    "for example X (no comma)": r"\b(to|from|by|of) for example\b",
    "above-noted": r"-noted\b",
    "principal panel/menu/etc": r"\bprincipal (panel|menu|function|thread|branch|page|memory|road|window|loop|file|class)\b",
    "begin the engine/car": r"\bbegin (the|an?|my) (engine|car|motor|computer|program)\b",
    "at present + adjective": r"\bat present [a-z]+-[a-z]+\b",
    "in what way ... so ADJ": r"^In what way (is|are|was|were|can|could|do|does|did)\b[^?]*\bso [a-z]+",
    "in what way is it that": r"\bIn what way (is|was|can|could) it (be |possible )?that\b",
    "in what way do I/you": r"\bIn what way (do|does|did|can|could|would|should) (I|you|we|one)\b",
    "explain how I tell": r"\bExplain how (I|we|you) (tell|know)\b",
    "is it possible for it/there": r"\bIs it possible for (it|there|this|that) to\b",
    "possible for me to ask": r"\bpossible for me to (ask|say|add)\b",
    "dropped ')' before end": r"\(e\.g\.[^)]*[.?]$",
    "doubled word": r"\b(\w+) \1\b",
}
BAD = {k: re.compile(v, re.I | re.M) for k, v in BAD.items()}


def main(splits=("dev", "test")):
    sys.stdout.reconfigure(encoding="utf-8")
    report = {}
    for split in splits:
        q = {json.loads(l)["id"]: json.loads(l)["question"]
             for l in open(ROOT / "data" / "human_exam_final" / f"eval_{split}.jsonl", encoding="utf-8")}
        out = ROOT / "data" / "perturb_v3" / split
        rows = [json.loads(l) for l in open(out / "variants.jsonl", encoding="utf-8")]
        per = Counter(r["id"] for r in rows)
        dup = Counter((r["id"], r["axis"]) for r in rows)
        hits = defaultdict(list)
        for r in rows:
            if r["status"] != "ok":
                continue
            o, n = q[r["id"]], r["rewrite"]
            for name, rx in BAD.items():
                if len(rx.findall(n)) > len(rx.findall(o)):
                    m = rx.search(n)
                    hits[name].append((r["id"], r["rule"], n[max(0, m.start() - 50):m.end() + 30]))
        summ = json.load(open(out / "summary.json", encoding="utf-8"))
        report[split] = {
            "items": len(q), "items_with_3_rows": sum(v == 3 for v in per.values()),
            "missing_items": len(set(q) - set(per)), "duplicate_rows": sum(v > 1 for v in dup.values()),
            "engine_sha256": summ["engine_sha256"], "ok_rewrites": sum(r["status"] == "ok" for r in rows),
            "regression_hits": {k: len(v) for k, v in hits.items()},
        }
        for k, v in hits.items():
            for x in v[:3]:
                print(f"[{split}] {k}: {x[0]} {x[1]} ...{x[2]!r}")
    print(json.dumps(report, indent=1))
    (ROOT / "data" / "perturb_v3" / "qa_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
