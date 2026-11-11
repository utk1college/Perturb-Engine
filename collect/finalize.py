"""Final eval dataset v2 (docs/FINAL_DATASET_BRIEF.md + docs/FINAL_DATASET_EXPANSION_BRIEF.md). Deterministic (seed 42), no downloads, no LLM, no text edits.
Run from repo root:  .venv-collect\\Scripts\\python.exe -I collect\\finalize.py
Inputs: data/human_exam/items.jsonl (build.py), data/human_exam/parts/stackexchange_dump.jsonl (s9b build, official archive.org dump), parts/medquad.jsonl (s8), the ExamBench items file (EXB, read only),
collect/pinned_split_v1.json + collect/pinned_audit_v1.json (the v1 dev/test assignment and audit ids, so frozen items never move).
Embeddings: all-mpnet-base-v2 run locally; cache in data/human_exam/emb_cache.npz (read) and data/human_exam_raw/finalize_cache.npz (written)."""
import sys, json, re, csv, random, hashlib, platform
from pathlib import Path
from collections import Counter, defaultdict
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).parent))
from common import norm
ROOT = Path(__file__).resolve().parent.parent
IN = ROOT / "data" / "human_exam"; OUT = ROOT / "data" / "human_exam_final"; OUT.mkdir(parents=True, exist_ok=True)
CACHE2 = ROOT / "data" / "human_exam_raw" / "finalize_cache.npz"
EXB = Path(r"C:\Users\utkum\AppData\Local\Temp\claude\06d0a52389a559a7\af1cbcde-058b-4420-b22f-2bb620848f36\scratchpad\handoff_x\data\exambench-written-v2\items.jsonl")
MINQ_A = 5
BUILD_DATE = "2026-11-10"; SEED = 42
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
W = lambda s: len((s or "").split())
def rl(p): return [json.loads(l) for l in open(p, encoding="utf-8")]
items = rl(IN / "items.jsonl")
PIN_V1 = json.load(open(ROOT / "collect" / "pinned_split_v1.json"))
PIN = json.load(open(ROOT / "collect" / "pinned_split_v21.json")); PIN_V2 = json.load(open(ROOT / "collect" / "pinned_split_v2.json")); PIN_AUDIT = json.load(open(ROOT / "collect" / "pinned_audit_v2.json"))  # v2 = v1 plus the v2 build's assignments; frozen
assert all(PIN[k] == v for k, v in PIN_V1.items() if k in PIN) and all(PIN[k] == v for k, v in PIN_V2.items() if k in PIN)
MISMATCH = json.load(open(ROOT / "collect" / "mismatch_decisions.json")) if (ROOT / "collect" / "mismatch_decisions.json").exists() else {}  # id -> note; hand-reviewed, never threshold-based
dropped = []
def drop(it, reason, note=""): dropped.append(dict(id=it["id"], source=it["source"], reason=reason, note=note))

# ---------- source drop (owner) ----------
items2 = []
for it in items:
    if it["source"] == "mit_ocw": drop(it, "D_SOURCE_DROPPED", "owner decision 2026-11-10: drop MIT OCW")
    else: items2.append(it)
items = [i for i in items2 if i["source"] != "stackexchange"]  # v3: the Hugging Face mirror Stack Exchange items are not used any more (mis-paired answers)
# Stack Exchange from the official 2024-03-31 dump (s9b_se_parse.py build), MedQuAD (s8)
se3 = rl(IN / "parts" / "stackexchange_dump.jsonl"); medq = rl(IN / "parts" / "medquad.jsonl")
seen_q = {norm(i["question"]) for i in items}
for it in se3:
    k = norm(it["question"])
    if k in seen_q: drop(it, "D_DUP", "exact duplicate question"); continue
    seen_q.add(k); it["_new"] = True; items.append(it)
for d in rl(IN / "parts" / "stackexchange_dump_dropped.jsonl") + rl(IN / "parts" / "medquad_dropped.jsonl"): dropped.append(d)

STOP = set("the of and to a in is that it for on as with be are this by or an not from at which can have has was were their its if but they will would should may such these those into than also more other there what when how why who whom between under".split())
FOREIGN = set("der die das und ist nicht ein eine einer den dem des mit von zu auf für sich als auch werden wird sind bei nach nur oder wenn les des est une dans pour que qui pas sur par plus au aux el la los las es una por con para se del su como pero più che di il per non sono una nel la le e il lo gli".split())
def english(t):
    t = re.sub(r"\$[^$]*\$|\\[A-Za-z]+", " ", t)
    toks = re.findall(r"[A-Za-z']+", t.lower())
    if len(toks) < 15: return True
    eng = sum(x in STOP for x in toks) / len(toks); frn = sum(x in FOREIGN for x in toks) / len(toks)
    return not (frn >= 0.10 and frn > eng)
def bad_chars(it): return "\ufffd" in it["question"] or "\ufffd" in it["key_text"] or re.search("[\ue000-\uf8ff]", it["question"] + it["key_text"])

# ---------- Track A ----------
# Tightened from the brief's bare words after eyeballing matches: bare "image" (brand image, image generation), "figure as", "attached"
# (conditions attached to an offer) and "see below" in a key are false positives. We keep references to an absent exhibit.
FIG_A = re.compile(r"\b(figure|fig\.?)\s*\d|\b(this|the)\s+(figure|diagram)\b|\b(following|above|below|attached|given|shown)\s+(figure|diagram|image|picture|graph|chart|plot|illustration)\b|\bgraph shown\b|\btable \d|\battached (file|document|table|figure|image|pdf)|\bsee (the )?(figure|diagram|table)\b|\babove figure\b", re.I)
FIG_A_Q = re.compile(r"\bsee below\b", re.I)  # "see below" inside a key points at the key's own later text, so only the question counts
PASS_A = re.compile(r"the above (case|text|passage|scenario)|previous (question|part)|part \(?[a-h]\)? above", re.I)
A_SRC = {"lexam", "tutoreval", "sciex"}
trackA, fig_matches = [], []
for it in [i for i in items if i["source"] in A_SRC]:
    q, k = it["question"], it["key_text"]
    nkp = len(it.get("key_points") or [])
    if W(q) < MINQ_A: drop(it, "D_SHORT", f"question {W(q)} words"); continue
    if it["source"] == "tutoreval":
        if nkp < 2: drop(it, "D_SHORT", f"{nkp} key points"); continue
    elif W(k) < 25: drop(it, "D_SHORT", f"key {W(k)} words"); continue
    m = FIG_A.search(q) or FIG_A.search(k) or FIG_A_Q.search(q)
    if m:
        fig_matches.append((it["id"], m.group(0)))
        drop(it, "D_FIGURE", m.group(0)); continue
    if (PASS_A.search(q) or PASS_A.search(k)) and not it.get("case_text"): drop(it, "D_PASSAGE", "refers to missing context"); continue
    if not (english(q) and english(k)): drop(it, "D_LANG", "stopword ratio"); continue
    if bad_chars(it): drop(it, "D_GARBLED", "replacement/private-use character"); continue
    trackA.append(it)

# ---------- Track B (Stack Exchange) ----------
URL = re.compile(r"https?://\S+|www\.\S+")
# Tightened after eyeballing: bare "below" (below 10 K) and bare "attached" (attached to) were the main false positives; the "big picture" idiom is not an image.
BELOW = r"(?:see|shown|described|given|listed|following|image|picture|figure|diagram|table|equation|formula|link|links|answer|answers|text|example|code|list|quote|quoted|illustrated|screenshot|graph|plot|chart|attached)\b(?:\s+\w+){0,2}\s+below\b|\bbelow\s*[:\]\)]|\bbelow\s*$|\b(?:the|this|these|those) \w+ below\b"
FIG_B = re.compile(r"\b(image|images|screenshot|screenshots|video|videos|figure|fig\.|diagram|diagrams|pictures?)\b|\b(" + BELOW + r")|\battached (file|files|image|images|picture|photo|screenshot|document|pdf|link)\b|\(attached\)|!\[|<img|\.(png|jpe?g|gif|svg)\b", re.I | re.M)
BIGPIC = re.compile(r"\b(big|bigger|whole|complete|clear|full|general|overall|broader|larger|wider) picture\b", re.I)
FIGVERB = re.compile(r"\bfigure[sd]?\s+(out|it|this|that|these|those|something|why|how|what|which|whether)\b|\bfigured\b|\bfiguring\b|\bfigures? (of speech|prominently|in)\b", re.I)  # verb/idiom uses of "figure"
CLEAN = lambda t: FIGVERB.sub(" ", BIGPIC.sub(" ", t))
THREAD = re.compile(r"other answer|answers above|in the comments|as @|^edit:|update:", re.I | re.M)
RECO = re.compile(r"recommend|good book|best (book|resource|software|tool|way to learn)|reference request", re.I)
PERS = re.compile(r"\bmy (landlord|employer|boss|wife|husband|partner|neighbou?r|tenant|lawyer|company|car|house|visa)\b|can i sue|am i (allowed|liable)|should i\b|what should i do", re.I)
PERS_H = re.compile(r"\bmy (doctor|symptoms|son|daughter|mother|father|baby)\b|should i (take|see|go)|i have been", re.I)
TIMELY = re.compile(r"currently|right now|this (week|month|year)|recent(ly)?|today|latest|upcoming", re.I)
# v2.1: answers that lean on other answers or comments (names are case-sensitive; the phrases are not)
THREAD2 = re.compile(r"\b[A-Z][\w.-]+['\u2019]s (answer|comment)\b|\b(answer|comment|post)s? (by|from) @?[A-Z]\w+|(?i:follow up on|in addition to|adding to|to add to) (?!the\b|a\b|an\b)[A-Z][\w.-]*( [A-Z][\w.-]*)?['\u2019]s|^\s*@?(?!It\b|This\b|That\b|He\b|She\b|There\b|What\b|Which\b)[A-Z][\w.-]+ is (right|correct)\b|(?i:\bthe (other|accepted) answers?\b)", re.M)
thread2_hits = []
HOWTO = re.compile(r"\bhow (do|can) i (configure|install|set up|fix)\b", re.I)
HOWTO_SITES = {"security", "electronics"}  # brief section 2: applied only if >1 in 5 kept samples were tech support (decided after eyeballing, see NOTES_manual.md)
USE_HOWTO = False
CODE_LINE = re.compile(r"^(?!\s*(\\|-\s|\*\s))((\s{4,}|\t)\S|.*[(=].*;\s*$|.*[{]\s*$|\s*[}]\s*$)|^\s*(def |class |import |from \S+ import|return\b|for \(|while \(|if \(|#include|public |void |int |print\(|\w+\s*=\s*\S.*[;)]\s*$)")
MATHTOK = re.compile(r"\$|\\[A-Za-z]+|\^|_\{|^[=+\-*/<>0-9.,()]+$")
def code_frac(t):
    ls = [l for l in t.split("\n") if l.strip()]
    return sum(bool(CODE_LINE.search(l)) for l in ls) / len(ls) if ls else 0
def math_frac(t):
    tk = t.split()
    return sum(bool(MATHTOK.search(x)) for x in tk) / len(tk) if tk else 0
def url_stats(t):
    u = URL.findall(t); return len(u), sum(len(x) for x in u) / max(1, len(t))
SITE_CAP = {"cs": "Computer Science", "cstheory": "Computer Science", "ai": "Computer Science", "datascience": "Computer Science", "scicomp": "Computer Science",
    "quantumcomputing": "Computer Science", "crypto": "Computer Science", "computergraphics": "Computer Science", "networkengineering": "Computer Science", "security": "Computer Science",
    "cseducators": "Computer Science", "math": "Mathematics", "physics": "Physics", "chemistry": "Chemistry", "biology": "Biology", "bioinformatics": "Biology", "stats": "Statistics",
    "health": "Medicine", "electronics": "Engineering", "engineering": "Engineering", "robotics": "Engineering", "materials": "Engineering", "dsp": "Engineering",
    "mathoverflow": "Research Mathematics", "space": "Space and Aviation", "aviation": "Space and Aviation", "quant": "Finance and OR", "or": "Finance and OR", "skeptics": "Skeptics",
    "sustainability": "Earth Science", "earthscience": "Earth Science", "hsm": "History", "history": "History", "astronomy": "Astronomy", "economics": "Economics", "philosophy": "Philosophy",
    "linguistics": "Linguistics", "politics": "Political Science", "law": "Law", "softwareengineering": "Software Engineering", "matheducators": "Math Education", "cogsci": "Cognitive Science"}
CAPS = {"Computer Science": 600, "Mathematics": 500, "Physics": 500, "Chemistry": 500, "Biology": 500, "Statistics": 500, "Medicine": 500}; DEFAULT_CAP = 300
def lenbin(n): return "short" if n < 15 else ("medium" if n <= 50 else "long")
def site_of(it): return it["source_details"].get("site", "")
def classify_b(it):
    q, k, st = it["question"], it["key_text"], site_of(it)
    if "?" not in q: return "D_NOQUESTION", "no ?"
    m = FIG_B.search(CLEAN(q)) or FIG_B.search(CLEAN(k))
    if m: return "D_FIGURE", m.group(0)
    if W(q) < 25 or W(q) > 400 or W(k) < 50 or W(k) > 700: return "D_LENGTH", f"q{W(q)} a{W(k)}"
    if code_frac(k) > 0.20: return "D_CODE", f"code lines {code_frac(k):.2f}"
    if math_frac(k) > 0.50: return "D_CODE", f"math tokens {math_frac(k):.2f}"
    n, f = url_stats(k)
    if n >= 3 or f > 0.15: return "D_LINKS", f"{n} urls, {f:.2f} chars"
    if THREAD.search(k): return "D_THREAD", THREAD.search(k).group(0)
    m2 = THREAD2.search(k)
    if m2:
        thread2_hits.append((it["id"], k[max(0, m2.start() - 40):m2.end() + 40].replace("\n", " ")))
        return "D_THREAD", "T2: " + m2.group(0).strip()
    if RECO.search(q) or RECO.search(k): return "D_RECOMMEND", (RECO.search(q) or RECO.search(k)).group(0)
    if USE_HOWTO and st in HOWTO_SITES and (HOWTO.search(q) or HOWTO.search(k)): return "D_HOWTO", (HOWTO.search(q) or HOWTO.search(k)).group(0)
    if st in ("law", "politics", "economics") and (PERS.search(q) or PERS.search(k)): return "D_PERSONAL", (PERS.search(q) or PERS.search(k)).group(0)
    if st == "health" and (PERS_H.search(q) or PERS_H.search(k)): return "D_PERSONAL", (PERS_H.search(q) or PERS_H.search(k)).group(0)
    if st in ("law", "politics", "economics", "health") and (TIMELY.search(q) or TIMELY.search(k)): return "D_TIMELY", (TIMELY.search(q) or TIMELY.search(k)).group(0)
    if bad_chars(it): return "D_GARBLED", "replacement/private-use character"
    return None, None
B_all = [i for i in items if i["source"] == "stackexchange"]
rule_stats = defaultdict(Counter); rule_samples = defaultdict(list); B_surv = []
for it in B_all:
    it["cap_group"] = SITE_CAP[site_of(it)]
    r, note = classify_b(it)
    if r is None: B_surv.append(it); continue
    rule_stats[site_of(it)][r] += 1
    if len(rule_samples[(site_of(it), r)]) < (5 if it.get("_new") else 3): rule_samples[(site_of(it), r)].append(f'{it["id"]} [{note}] Q: {it["question"][:110]!r}')
    drop(it, r, note)
M_all = medq
for it in M_all: it["cap_group"] = "Medicine"

# ---------- Embeddings + decontamination ----------
import numpy as np
from sentence_transformers import SentenceTransformer
model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")
cache = dict(np.load(IN / "emb_cache.npz", allow_pickle=True)["c"].item())
if CACHE2.exists(): cache.update(dict(np.load(CACHE2, allow_pickle=True)["c"].item()))
ck = lambda t: hashlib.sha1(t[:2000].encode("utf-8")).hexdigest()
new_cache = {}
def embed(texts):
    miss = sorted({t[:2000] for t in texts if ck(t) not in cache})
    if miss:
        enc = model.encode(miss, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
        for t, v in zip(miss, enc): cache[ck(t)] = v; new_cache[ck(t)] = v
    return np.stack([cache[ck(t)] for t in texts]).astype(np.float32)
exb = rl(EXB)
EX = embed([x["question"] for x in exb])
decon_hist = Counter(); decon_max = {}
def decon(L):
    if not L: return []
    E = embed([i["question"] for i in L]); mx = (E @ EX.T).max(axis=1); out = []
    for it, m in zip(L, mx):
        decon_max[it["id"]] = float(m)
        if m >= 0.85: drop(it, "D_DECONTAM", f"cos {m:.3f} to ExamBench"); decon_hist[it["source"]] += 1
        else: out.append(it)
    return out
# v3: embeddings (decontamination, cross-track, grouping, question-key cosine) only for Stack Exchange items that passed every filter and rank within 1.5x the cap of their cap group
rank_key = lambda i: (-i["source_details"].get("answer_score", 0), abs(W(i["key_text"]) - 200), i["id"])
_bycg = defaultdict(list)
for it in B_surv: _bycg[it["cap_group"]].append(it)
B_pool, B_beyond = [], []
for cg, L in sorted(_bycg.items()):
    L.sort(key=rank_key); n_ = int(1.5 * CAPS.get(cg, DEFAULT_CAP)); B_pool += L[:n_]; B_beyond += L[n_:]
keepA = decon(trackA); keepB = decon(B_pool); keepM = decon(M_all)
def cross(L, ref, name):  # drop items of lower-priority track L that match a higher-priority track item at cos >= 0.92
    if not L or not ref: return L
    LE = embed([i["question"] for i in L]); RE = embed([i["question"] for i in ref]); out = []
    cm = np.concatenate([(LE[s:s + 1024] @ RE.T).max(axis=1) for s in range(0, len(L), 1024)])
    for it, m in zip(L, cm):
        if m >= 0.92: drop(it, "D_DUP_CROSS", f"cos {m:.3f} to a {name} question")
        else: out.append(it)
    return out
keepM = cross(keepM, keepA, "exam"); keepB = cross(keepB, keepA + keepM, "exam/reference")
def mism(L):  # hand-reviewed key/question mismatches (collect/mismatch_decisions.json); their cap slots are refilled by the selection below
    out = []
    for it in L:
        if it["id"] in MISMATCH: drop(it, "D_MISMATCH", MISMATCH[it["id"]])
        else: out.append(it)
    return out
keepA, keepB, keepM = mism(keepA), mism(keepB), mism(keepM)

# ---------- Near-duplicate groups for Track B (only inside the embedded pool; cosine >= 0.92) ----------
nB = len(keepB); par = list(range(nB))
def find(i):
    while par[i] != i: par[i] = par[par[i]]; i = par[i]
    return i
BE = embed([i["question"] for i in keepB]) if nB else np.zeros((0, 768), np.float32)
for s in range(0, nB, 512):
    sim = BE[s:s + 512] @ BE.T
    for a, row in enumerate(sim):
        for b in np.where(row >= 0.92)[0]:
            if b != s + a: par[find(s + a)] = find(int(b))
roots = defaultdict(list)
for i in range(nB): roots[find(i)].append(i)
n_new = 0
for r, mem in sorted(roots.items(), key=lambda kv: min(keepB[i]["id"] for i in kv[1])):
    n_new += 1; g = f"g3_{n_new:06d}"
    for i in mem: keepB[i]["group_id"] = g

# ---------- Selection (caps) ----------
sel_conv, reserve_conv, sel_med, reserve_med = [], [], [], []
by = defaultdict(list)
for it in keepB: by[it["cap_group"]].append(it)
for cg, L in sorted(by.items()):
    cap = CAPS.get(cg, DEFAULT_CAP)
    L.sort(key=rank_key)  # raw answer score, then answer length nearest 200 words, then id
    sel_conv += L[:cap]; reserve_conv += L[cap:]
for it in B_beyond: it["group_id"] = None  # beyond the embedded pool: clean, unselected, no embeddings
# MedQuAD: stratify by qtype x source folder, proportional allocation, rank by length nearest 200 words then id
strata_m = defaultdict(list)
for it in keepM: strata_m[(it["source_details"]["qtype"], it["source_details"]["folder"])].append(it)
for L in strata_m.values(): L.sort(key=lambda i: (abs(W(i["key_text"]) - 200), i["id"]))
CAP_M = CAPS["Medicine"]
pm = [i for i in keepM if i["id"] in PIN][:CAP_M]; pmid = {i["id"] for i in pm}  # v2-selected MedQuAD items that survive cleaning stay selected
tot = sum(len(v) for v in strata_m.values())
exact = {k: CAP_M * len(v) / tot for k, v in strata_m.items()}
have_s = Counter((i["source_details"]["qtype"], i["source_details"]["folder"]) for i in pm)
avail = {k: [i for i in v if i["id"] not in pmid] for k, v in strata_m.items()}
want_s = {k: max(0.0, exact[k] - have_s[k]) for k in strata_m}
take = {k: min(len(avail[k]), int(want_s[k])) for k in strata_m}
while sum(take.values()) < CAP_M - len(pm):
    cand = [k for k in strata_m if take[k] < len(avail[k])]
    if not cand: break
    k = max(cand, key=lambda k: (want_s[k] - take[k], -len(k[0]), k)); take[k] += 1
for k in sorted(strata_m):
    sel_med += [i for i in strata_m[k] if i["id"] in pmid] + avail[k][:take[k]]; reserve_med += avail[k][take[k]:]

# ---------- Splits (v1 assignments pinned; new groups split fresh, stratified by track x cap group) ----------
final = [(i, "exam") for i in keepA] + [(i, "conversational") for i in sel_conv] + [(i, "reference") for i in sel_med]
for it, tr in final:
    it["track"] = tr
    if tr == "exam": it["cap_group"] = it["source"]  # strata for track A are the sources
gid = lambda it: it.get("group_id") or it["id"]
groups = defaultdict(list)
for it, tr in final: groups[(gid(it))].append(it)
split_of = {}
for g, mem in groups.items():
    pins = sorted((m["id"], PIN[m["id"]]) for m in mem if m["id"] in PIN)
    if pins:
        for m in mem: split_of[m["id"]] = pins[0][1]
stratum_groups = defaultdict(list); stratum_n = Counter(); stratum_pdev = Counter()
for g, mem in sorted(groups.items()):
    key = (mem[0]["track"], mem[0]["cap_group"]) if len({m["track"] for m in mem}) == 1 else (sorted(mem, key=lambda x: x["id"])[0]["track"], sorted(mem, key=lambda x: x["id"])[0]["cap_group"])
    stratum_n[key] += len(mem)
    if mem[0]["id"] in split_of or any(m["id"] in split_of for m in mem):
        stratum_pdev[key] += sum(1 for m in mem if split_of.get(m["id"]) == "dev")
    else: stratum_groups[key].append(g)
rng = random.Random(SEED); carry = 0.0
for key in sorted(stratum_n):
    gl = sorted(stratum_groups[key]); rng.shuffle(gl)
    want = 0.10 * stratum_n[key] - stratum_pdev[key] + carry; got = 0
    for g in gl:
        sz = len(groups[g])
        if want > 0.0001 and got + sz / 2 <= want and got < want: sp = "dev"; got += sz
        else: sp = "test"
        for m in groups[g]: split_of[m["id"]] = sp
    carry = (want - got) if gl else 0.0
assert all(it["id"] in split_of for it, _ in final)
# question-key agreement: cosine(question, key) with all-mpnet-base-v2 (keys longer than the model window are truncated). Diagnostic only; nothing is dropped by threshold.
_QE = embed([it["question"] for it, _ in final]); _KE = embed([it["key_text"] for it, _ in final])
qk = {it["id"]: float((a * b).sum()) for (it, _), a, b in zip(final, _QE, _KE)}
rows = []
for it, tr in final:
    it = dict(it); it.pop("_new", None); it["split"] = split_of[it["id"]]; it["qk_cosine"] = round(qk[it["id"]], 4)
    it["question_words"] = W(it["question"]); it["length_bin"] = lenbin(it["question_words"]); rows.append(it)
rows.sort(key=lambda x: x["id"])
def fin(L, tr):
    out = []
    for it in L:
        it = dict(it); it.pop("_new", None); it["track"] = tr; it["split"] = "reserve"; it["qk_cosine"] = None; it["question_words"] = W(it["question"]); it["length_bin"] = lenbin(it["question_words"]); out.append(it)
    return sorted(out, key=lambda x: x["id"])
reserve = fin(reserve_conv + B_beyond, "conversational"); reserve_m = fin(reserve_med, "reference")
def wj(name, L):
    with open(OUT / name, "w", encoding="utf-8", newline="\n") as f:
        for r in L: f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
test = [r for r in rows if r["split"] == "test"]; dev = [r for r in rows if r["split"] == "dev"]
wj("eval_test.jsonl", test); wj("eval_dev.jsonl", dev); wj("se_reserve.jsonl", reserve); wj("medquad_reserve.jsonl", reserve_m); wj("dropped_final.jsonl", sorted(dropped, key=lambda d: (d["id"], d["reason"])))

# ---------- Audit sample (200 rows: Track A 50, Stack Exchange 125, MedQuAD 25); the v1 150 ids are kept ----------
def alloc(sizes, total, minimum=1):
    tt = sum(sizes.values()); a = {k: max(minimum, int(total * v / tt)) for k, v in sizes.items()}
    rem = sorted(sizes, key=lambda k: (-(total * sizes[k] / tt - int(total * sizes[k] / tt)), k))
    while sum(a.values()) < total:
        for k in rem:
            if sum(a.values()) >= total: break
            a[k] += 1
    while sum(a.values()) > total:
        k = max(a, key=lambda k: (a[k], k)); a[k] -= 1
    return a
ar = random.Random(SEED + 1); byid = {r["id"]: r for r in test}
aud = [byid[i] for i in PIN_AUDIT if i in byid]; have = {r["id"] for r in aud}
def top_up(pool, groupkey, total, targets):
    cur = Counter(groupkey(r) for r in aud if r["id"] in {p["id"] for p in pool})
    need = total - sum(cur.values())
    for _ in range(max(0, need)):
        g = max([k for k in targets if any(groupkey(p) == k and p["id"] not in have for p in pool)], key=lambda k: (targets[k] - cur[k], k))
        cand = sorted([p for p in pool if groupkey(p) == g and p["id"] not in have], key=lambda x: x["id"])
        pick = ar.choice(cand); aud.append(pick); have.add(pick["id"]); cur[g] += 1
poolA = [r for r in test if r["track"] == "exam"]; poolS = [r for r in test if r["track"] == "conversational"]; poolM = [r for r in test if r["track"] == "reference"]
top_up(poolA, lambda r: r["source"], 50, alloc(Counter(r["source"] for r in poolA), 50, 3))
top_up(poolS, lambda r: r["cap_group"], 125, alloc(Counter(r["cap_group"] for r in poolS), 125, 3))
top_up(poolM, lambda r: r["source_details"]["qtype"], 25, alloc(Counter(r["source_details"]["qtype"] for r in poolM), 25, 1))
order = {"exam": 0, "conversational": 1, "reference": 2}
aud.sort(key=lambda r: (order[r["track"]], r["id"]))
with open(OUT / "audit_sample.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f); w.writerow(["id", "track", "subject", "title", "question", "key_text", "url", "key_verdict", "question_ok", "notes"])
    for r in aud: w.writerow([r["id"], r["track"], r["subject"], r["source_details"].get("title", ""), r["question"], r["key_text"], r["source_details"].get("answer_url") or r["source_details"].get("url", ""), "", "", ""])
(OUT / "AUDIT_HOWTO.md").write_text("""# How to fill in audit_sample.csv
1. Open audit_sample.csv in Excel (UTF-8). Each row is one question with its reference answer (key_text). Do not edit id, question or key_text.
2. Read `question`, then `key_text`. Open `url` if you need the original context (Stack Exchange rows link to the answer; MedQuAD rows link to the NIH/CDC page).
3. `key_verdict`: type `correct` (key answers the question accurately), `partly` (relevant but incomplete or partly wrong) or `wrong`.
4. `question_ok`: type `yes` if the question stands alone and makes sense without a figure, other thread or missing text; otherwise `no`.
5. Use `notes` for anything odd (leftover markup, missing context, outdated fact, wrong subject).
6. Judge facts from your own knowledge or the linked source. Do not use an AI tool to produce verdicts.
7. Leave a row blank if you cannot judge it (outside your expertise) and say so in notes.
8. Rows are ordered: exam (Track A) first, then conversational (Stack Exchange), then reference (MedQuAD). Judge them all the same way.
9. Save as CSV (UTF-8) and return the file with your name or initials in the filename.
10. Questions: ask the owner. Do not look at eval_dev/eval_test beyond this file.
""", encoding="utf-8")

# ---------- Counts ----------
cnt = dict(total_test=len(test), total_dev=len(dev), reserve_conversational=len(reserve), reserve_reference=len(reserve_m))
cnt["track_source_subject_split"] = dict(Counter(f'{r["track"]} | {r["source"]} | {r["subject"]} | {r["split"]}' for r in rows))
cnt["track_capgroup_split"] = dict(Counter(f'{r["track"]} | {r["cap_group"]} | {r["split"]}' for r in rows))
cnt["by_track_split"] = dict(Counter(f'{r["track"]} | {r["split"]}' for r in rows))
cnt["by_source_split"] = dict(Counter(f'{r["source"]} | {r["split"]}' for r in rows))
cnt["by_length_bin"] = dict(Counter(f'{r["track"]} | {r["length_bin"]}' for r in rows))
cnt["drops_by_reason_per_source"] = {s: dict(Counter(d["reason"] for d in dropped if d["source"] == s)) for s in sorted({d["source"] for d in dropped})}
cnt["rule_drops_by_site"] = {s: dict(c) for s, c in sorted(rule_stats.items())}
cnt["decontam_dropped_by_source"] = dict(decon_hist)
cnt["decontam_max_cosine_kept"] = round(max([v for k, v in decon_max.items() if v < 0.85] or [0]), 4)
cnt["audit_rows"] = dict(Counter(f'{r["track"]} | {r["source"]}' for r in aud))
cnt["caps"] = {**{k: CAPS[k] for k in CAPS}, "default": DEFAULT_CAP}
json.dump(cnt, open(OUT / "counts_final.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, sort_keys=True)

# ---------- Self-checks ----------
kept_all = rows + reserve + reserve_m
assert not any(r["source"] == "mit_ocw" for r in kept_all)
assert len({r["id"] for r in kept_all}) == len(kept_all), "duplicate ids"
assert not any("10_MPlus" in r["source_details"].get("folder", "") or "11_MPlus" in r["source_details"].get("folder", "") or "12_MPlus" in r["source_details"].get("folder", "") for r in kept_all)
gsplit = defaultdict(set)
for r in rows: gsplit[gid(r)].add(r["split"])
assert all(len(v) == 1 for v in gsplit.values()), "group crosses splits"
pinned_moved = [i for i, s in PIN.items() if i in {r["id"] for r in rows} and {r["id"]: r["split"] for r in rows}[i] != s]
assert not pinned_moved, ("pinned item changed split", pinned_moved[:5])
v1_missing = [i for i in PIN if i not in {r["id"] for r in rows}]
for r in kept_all:
    if r["source"] == "stackexchange": assert classify_b(r)[0] is None, ("regex hit", r["id"])
print("selfcheck ok: no mit_ocw, no MedQuAD 10-12, no group crosses splits, no pinned item moved, no SE regex hit; v1 items no longer present:", len(v1_missing))
if new_cache:
    cache2 = dict(np.load(CACHE2, allow_pickle=True)["c"].item()) if CACHE2.exists() else {}
    cache2.update(new_cache); np.savez(CACHE2, c=np.array(cache2, dtype=object))

# ---------- Console diagnostics (also saved in diagnostics.txt) ----------
lines = []
P = lambda *a: lines.append(" ".join(str(x) for x in a))
P("== Track A input/kept per source")
srcA = Counter(i["source"] for i in items if i["source"] in A_SRC)
for s in sorted(A_SRC): P(s, "in", srcA[s], "after checks", sum(1 for i in trackA if i["source"] == s), "final", sum(1 for i in keepA if i["source"] == s))
P("== Track A D_FIGURE matches:", fig_matches)
P("== SE per-site rule drops (site total -> counts, pct)")
tot_site = Counter(site_of(i) for i in B_all)
for s in sorted(tot_site): P(s, tot_site[s], dict(rule_stats[s]), {r: round(100 * c / tot_site[s]) for r, c in rule_stats[s].items()})
P("== SE dropped samples")
for (s, r), v in sorted(rule_samples.items()):
    for x in v: P(" ", s, r, x)
P("== new-site KEPT samples (5 per site)")
for s in sorted({site_of(i) for i in B_surv if i.get("_new")}):
    for it in [i for i in B_surv if site_of(i) == s][:5]: P("  KEPT", s, it["id"], "Q:", it["question"][:100].replace("\n", " "), "| A:", it["key_text"][:90].replace("\n", " "))
P("== v2.1 new thread-regex (THREAD2) matches, first 10 distinct:")
_seen = set()
for i_, ctx in thread2_hits:
    if i_ in _seen: continue
    _seen.add(i_)
    if len(_seen) <= 10: P("  T2", i_, "|", ctx)
P("== 40 lowest question-key cosines among kept items (id, cosine, source, question excerpt | key excerpt); D_MISMATCH decisions: ", len(MISMATCH))
for r_ in sorted(rows, key=lambda r: (r["qk_cosine"], r["id"]))[:40]:
    P("  QK", r_["id"], r_["qk_cosine"], r_["source"], "| Q:", r_["question"][:160].replace("\n", " "), "| K:", r_["key_text"][:160].replace("\n", " "))
P("== qk cosine percentiles (kept rows) 1/5/50:", [round(float(np.percentile([r["qk_cosine"] for r in rows], p)), 3) for p in (1, 5, 50)])
_R_OTHER = re.compile(r"\b(good|great|other|existing) answers (here|already|above)\b", re.I)
_hits = [r for r in rows + reserve if r["source"] == "stackexchange" and _R_OTHER.search(r["key_text"])]
P("== kept/reserve keys mentioning other answers (good|great|other|existing answers here|already|above); 20 or fewer, so listed only:", len(_hits))
for r_ in _hits: P("  OTHERANS", r_["id"], r_["split"], _R_OTHER.search(r_["key_text"]).group(0), "|", r_["key_text"][:120].replace("\n", " "))
P("== SE survivors", len(B_surv), "after decontam/cross", len(keepB), "selected", len(sel_conv), "reserve", len(reserve))
P("== MedQuAD kept", len(M_all), "after decontam/cross", len(keepM), "selected", len(sel_med), "reserve", len(reserve_m))
P("== decontam", dict(decon_hist), "max kept cos", cnt["decontam_max_cosine_kept"])
P("== cap groups", {k: len(v) for k, v in sorted(by.items())})
P("== split", Counter(r["split"] for r in rows), Counter(f'{r["track"]}|{r["split"]}' for r in rows))
(OUT / "diagnostics.txt").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(l for l in lines if not l.startswith("  ")))
sys.stdout.flush()

# ---------- Docs + manifest ----------
import importlib.metadata as md
def table(d): return "\n".join(f"| {k} | {v} |" for k, v in sorted(d.items()))
srcc = Counter(f'{r["track"]} / {r["source"]}' for r in rows)
capc = Counter(f'{r["track"]} / {r["cap_group"]}' for r in rows)
lbc = Counter(f'{r["track"]} / {r["length_bin"]}' for r in rows)
dropc = Counter(d["reason"] for d in dropped)
extra = (OUT / "NOTES_manual.md").read_text(encoding="utf-8") if (OUT / "NOTES_manual.md").exists() else ""
datasheet = f"""# DATASHEET: human-written long-answer evaluation set v3 (build {BUILD_DATE})
## Motivation
Evaluate answer-quality judges on human-written long answers with human-written keys, across many subjects. Built for the ExamBench journal study; kept separate from ExamBench training data (decontaminated, see below).
## Composition
Three tracks. **Exam (primary)**: LEXam (law exam questions with reference answers), TutorEval (closed-book questions with key points), SciEx (university CS exam questions with gold solutions).
**Conversational (secondary)**: Stack Exchange questions (title plus body) with the accepted answer (score >= 2), 42 sites from the official 2024-03-31 dump. **Reference**: MedQuAD (NIH/CDC consumer-health questions with institutional answers).
Test {len(test)} items, dev {len(dev)} items; unselected clean reserves: Stack Exchange {len(reserve)}, MedQuAD {len(reserve_m)}. Splits are 10% dev / 90% test, stratified by track and cap group, grouped (no group crosses splits; Stack Exchange groups are near-duplicate questions at cosine >= 0.92, MedQuAD groups are source documents). The dev/test assignment of every item id from earlier builds is frozen: an id that is selected again keeps its split. Dev is for tuning prompts and rules; test is frozen.
Every record has `question_words` and `length_bin` (short < 15 words, medium 15-50, long > 50) for the length analysis.
| track / source | items (dev+test) |
|---|---|
{table(srcc)}

| track / cap group | items (dev+test) |
|---|---|
{table(capc)}

| track / question length bin | items |
|---|---|
{table(lbc)}

### Stack Exchange licence versions (answer licence, selected items dev+test)
| licence | items |
|---|---|
{table(Counter(r["licence"].split(" (")[0] for r in rows if r["source"] == "stackexchange"))}

### Cap table (design choice: core subjects weighted higher)
Computer Science 600 (cs, cstheory, ai, datascience, scicomp, quantumcomputing, crypto, computergraphics, networkengineering, security, cseducators); Mathematics, Physics, Chemistry, Biology (biology, bioinformatics), Statistics and Medicine 500; every other cap group 300 (Engineering = electronics, engineering, robotics, materials, dsp; Space and Aviation; Finance and OR = quant, or; Earth Science = earthscience, sustainability; History includes hsm; and so on). Ranking: answer score, then answer length nearest 200 words, then id. Items already selected in v1 stay selected. Medicine caps are applied separately for Stack Exchange `health` (conversational track) and MedQuAD (reference track).
## Collection
All text is copied verbatim from the sources (no model wrote, completed or cleaned any text; only whitespace and HTML-to-text conversion are applied deterministically). Stack Exchange comes from the official Stack Exchange data dump of 2024-03-31 on archive.org (item `stackexchange`, the last release before the 2024 LLM restrictions; 42 site archives, MD5 verified against archive.org, SHA-256 recorded), parsed by streaming Posts.xml and Users.xml with no extraction to disk. Each key is the answer whose Id equals the question's AcceptedAnswerId and whose ParentId is that question (exact pairing; `D_PAIRING` = 0); closed questions are dropped (`D_CLOSED`) and the answer needs a score of at least 2. Question text is the title plus the body. Why the source changed: the earlier Hugging Face mirror (HuggingFaceH4/stack-exchange-preferences) attaches accepted answers to the wrong question for 16-23% of kept items per site, which a similarity threshold cannot repair; no mirror data is used in this version. LEXam, TutorEval and SciEx come from their Hugging Face releases (revisions in sources.csv of the collection build). MedQuAD comes from github.com/abachaa/MedQuAD at a pinned commit (folders 1-9 only; SHA-256 of every file recorded). MIT OCW was collected and then dropped (owner decision). CBSE excluded; OpenLearn blocked by the server and skipped. BioASQ is not included (needs registration by the owner).
Candidate counts are 150-330% higher than the old mirror's on the same sites because the mirror's card says its questions "have >=2 answers" (it was built for preference models) and it has no title field, whereas the dump gives every accepted answer with score >= 2 and the prefilter also sees the title.
Deleted users: {sum(1 for r in rows if r["source"] == "stackexchange" and not r["source_details"].get("answer_author_url"))} selected answers and {sum(1 for r in rows if r["source"] == "stackexchange" and not r["source_details"].get("question_author_url"))} selected questions come from deleted accounts; the display name stored in the dump is kept and the profile URL is null.
## Filters (counts of items removed in this stage, all reasons)
| reason | count |
|---|---|
{table(dropc)}

Exam: question >= 5 words; key >= 25 words (TutorEval: >= 2 key points); no missing figure/table references; no missing-context references; English; no replacement characters. Conversational: not closed, exact accepted-answer pairing, answer score >= 2, question (title or body) contains "?"; no figure/image/"below"/attachment words; question 25-400 words, answer 50-700; code lines <= 20% and maths tokens <= 50%; fewer than 3 URLs and <= 15% URL characters; no thread-dependent phrases; no recommendation requests; law/politics/economics/health: no personal-advice and no time-sensitive questions (health personal phrases: my doctor/symptoms/son/daughter/mother/father/baby, should I take/see/go, I have been); security and electronics: no "how do I configure/install/set up/fix" (D_HOWTO); no replacement characters. Reference (MedQuAD): answer 50-700 words, not mainly links or contact details, no figure words, no exact duplicate answers, non-empty answer. v2.1: MedQuAD standard blocks are cut deterministically (GARD Human Phenotype Ontology intro, symptom table and explanation) and the answer is dropped as `D_BOILERPLATE` if fewer than 50 words of prose remain; GHR "These resources address the diagnosis or management of..." lists and answers that are mostly bullet lists of organisations are dropped as `D_BOILERPLATE`; cuts are recorded in `extraction.boilerplate_cut`. Stack Exchange `D_THREAD` also catches answers that name other answerers ("X's answer", "answer by X", "to add to X's", "X is right") and "the other/accepted answer". `D_MISMATCH`: items whose key clearly answers a different question, chosen by hand from the lowest question-key cosines (`qk_cosine` field, all-mpnet-base-v2); no automatic threshold. Decontamination (all tracks): any question with cosine >= 0.85 (all-mpnet-base-v2) to any ExamBench question is removed. Cross-track (priority exam > reference > conversational): a lower-priority question with cosine >= 0.92 to a higher-priority one is removed.
## Licences and attribution
| source | licence | attribution requirement |
|---|---|---|
| Stack Exchange (42 sites, official dump 2024-03-31) | CC BY-SA, version per post as recorded in the dump (`licence` = the answer's own ContentLicense, `source_details.question_licence` = the question's); counts in the next table | name the Stack Exchange Network and the site as source, link the question, show author names and link each to their profile. Kept per item in `source_details`: `site`, `url`, `answer_url`, `answer_author`, `answer_author_url`, `question_author`, `question_author_url`, `content_license`. ShareAlike applies to derived text. |
| MedQuAD | CC BY 4.0 | credit the source, link the licence, cite Ben Abacha A., Demner-Fushman D. (2019) A question-entailment approach to question answering, BMC Bioinformatics 20, 511. Content originates from NIH and CDC web pages. |
| LEXam | CC BY 4.0 | credit the source. |
| SciEx | CC BY-NC-SA 4.0 | non-commercial, share-alike, credit the source. |
| TutorEval | no licence stated | research evaluation only; **text is never redistributed**. |
Publication plan: release the scripts, record IDs and URLs, not the text. TutorEval text is never redistributed.
## Sites left out on purpose (design, not licence)
Language sites (english, ell, latin and similar: questions are about wording), religion sites, personal finance, workplace, academia (career advice), gaming, hobby sites and tech-support sites (superuser, askubuntu, serverfault, unix, Stack Overflow).
## Known limitations
- Community keys (Stack Exchange) are not expert-verified; accepted or upvoted does not mean correct. The owner's team audit (audit_sample.csv, 200 rows) is pending.
- The exam track is law-heavy (LEXam is the largest source); SciEx is small; TutorEval keys are bullet points.
- MedQuAD questions follow templates ("What is (are) X?"), so there is less room for rewording; the study reports it per source. Its answers come from public-health pages and are written for the general public.
- Stack Exchange difficulty is labelled "medium" (mathoverflow: "hard") without an official label.
- Filters are regex rules and will have false positives and false negatives.
- Near-duplicate grouping uses embeddings; paraphrases below the thresholds can remain.
{extra}
## Rebuild
`.venv-collect\\Scripts\\python.exe -I collect\\finalize.py` from the repo root; inputs and hashes are in manifest.json. Metadata for dataset catalogues: croissant.json (Croissant 1.0 with Responsible-AI fields).
"""
(OUT / "DATASHEET.md").write_text(datasheet, encoding="utf-8")
report = f"""# FINAL REPORT v3 (build {BUILD_DATE})
Final set: **{len(rows)}** items = test {len(test)} + dev {len(dev)}; plus {len(reserve)} Stack Exchange and {len(reserve_m)} MedQuAD clean items in reserve. MIT OCW: 0 items. Stack Exchange now comes from the official 2024-03-31 dump (exact answer pairing). Exam items unchanged; MedQuAD unchanged except one source-mismatch item replaced. Earlier dev/test assignments are unchanged.

| track / source | items |
|---|---|
{table(srcc)}

| track / cap group | items |
|---|---|
{table(capc)}

Removed in this stage: {sum(dropc.values())} items. By reason:
| reason | count |
|---|---|
{table(dropc)}

Decontamination against ExamBench removed {sum(decon_hist.values())} items ({dict(decon_hist)}); highest kept similarity {cnt["decontam_max_cosine_kept"]}.
Audit file: audit_sample.csv (200 rows from test) with AUDIT_HOWTO.md.
{extra}
"""
(OUT / "FINAL_REPORT.md").write_text(report, encoding="utf-8")

def fobj(n, p): return {"@type": "cr:FileObject", "@id": n, "name": n, "contentUrl": n, "encodingFormat": "application/jsonlines" if n.endswith("jsonl") else "text/csv", "sha256": sha(p)}
FIELDS = [("id", "sc:Text", "record id"), ("track", "sc:Text", "exam | conversational | reference"), ("split", "sc:Text", "dev | test | reserve"), ("source", "sc:Text", "lexam | tutoreval | sciex | stackexchange | medquad"),
    ("subject", "sc:Text", "original subject label"), ("cap_group", "sc:Text", "group used for per-subject caps and splits"), ("subject_area", "sc:Text", "coarse area"), ("level", "sc:Text", "university | general_public"),
    ("difficulty", "sc:Text", "source label or default (medium)"), ("question", "sc:Text", "question text, verbatim from source"), ("key_text", "sc:Text", "human-written reference answer, verbatim"),
    ("key_type", "sc:Text", "reference_answer | gold_solution | key_points | community_answer"), ("group_id", "sc:Text", "near-duplicate or document group; never crosses splits"),
    ("question_words", "sc:Integer", "word count of question"), ("length_bin", "sc:Text", "short <15 | medium 15-50 | long >50 words"), ("source_details", "sc:Text", "JSON: URL, author, score, licence-relevant provenance"), ("licence", "sc:Text", "per-record licence string")]
croissant = {
 "@context": {"@language": "en", "@vocab": "https://schema.org/", "citeAs": "cr:citeAs", "column": "cr:column", "conformsTo": "dct:conformsTo", "cr": "http://mlcommons.org/croissant/", "rai": "http://mlcommons.org/croissant/RAI/",
   "data": {"@id": "cr:data", "@type": "@json"}, "dataType": {"@id": "cr:dataType", "@type": "@vocab"}, "dct": "http://purl.org/dc/terms/", "examples": {"@id": "cr:examples", "@type": "@json"}, "extract": "cr:extract",
   "field": "cr:field", "fileProperty": "cr:fileProperty", "fileObject": "cr:fileObject", "fileSet": "cr:fileSet", "format": "cr:format", "includes": "cr:includes", "isLiveDataset": "cr:isLiveDataset", "jsonPath": "cr:jsonPath",
   "key": "cr:key", "md5": "cr:md5", "parentField": "cr:parentField", "path": "cr:path", "recordSet": "cr:recordSet", "references": "cr:references", "regex": "cr:regex", "repeated": "cr:repeated", "replace": "cr:replace",
   "sc": "https://schema.org/", "separator": "cr:separator", "source": "cr:source", "subField": "cr:subField", "transform": "cr:transform"},
 "@type": "sc:Dataset", "conformsTo": "http://mlcommons.org/croissant/1.0", "name": "ExamBench human-written answer evaluation set", "version": "2.0.0", "datePublished": BUILD_DATE,
 "description": "Human-written questions with human-written reference answers from exam sets (LEXam, TutorEval, SciEx), Stack Exchange accepted answers and MedQuAD institutional answers, with a frozen dev/test split, for evaluating answer-quality judges. Metadata only; the release is scripts, ids and URLs, not item text.",
 "url": "TBD: repository with scripts and record ids will be announced at publication", "citeAs": "TBD (authors of the ExamBench study); cite the source datasets listed in DATASHEET.md",
 "license": ["https://creativecommons.org/licenses/by-sa/4.0/", "https://creativecommons.org/licenses/by-sa/3.0/", "https://creativecommons.org/licenses/by-sa/2.5/", "https://creativecommons.org/licenses/by/4.0/", "https://creativecommons.org/licenses/by-nc-sa/4.0/"],
 "creator": {"@type": "sc:Organization", "name": "TBD (study authors)"},
 "distribution": [fobj("eval_dev.jsonl", OUT / "eval_dev.jsonl"), fobj("eval_test.jsonl", OUT / "eval_test.jsonl"), fobj("audit_sample.csv", OUT / "audit_sample.csv")],
 "recordSet": [{"@type": "cr:RecordSet", "@id": "items", "name": "items", "description": "One row per evaluation item (dev and test files share this schema).",
   "field": [{"@type": "cr:Field", "@id": f"items/{n}", "name": n, "description": d, "dataType": t, "source": {"fileObject": {"@id": "eval_test.jsonl"}, "extract": {"jsonPath": f"$.{n}"}}} for n, t, d in FIELDS]}],
 "rai:dataCollection": "Questions and reference answers were taken verbatim from public sources (Hugging Face releases of LEXam, TutorEval and SciEx; the official Stack Exchange data dump of 2024-03-31 from archive.org; the MedQuAD GitHub repository at a pinned commit, folders 1-9). Selection used deterministic regex filters, embedding-based near-duplicate grouping and decontamination against the ExamBench training questions. No model wrote or edited any text.",
 "rai:dataCollectionType": ["Secondary Data Analysis"],
 "rai:dataPreprocessingProtocol": "HTML to text and whitespace normalisation only; rule-based filters (see DATASHEET.md filters); per-subject caps ranked by answer score; seed 42.",
 "rai:dataBiases": "Law-heavy exam track; Stack Exchange over-represents English-speaking, technically-oriented volunteers and the topics they choose to ask; accepted/upvoted answers reflect community preference, not verified truth; MedQuAD uses US public-health sources and templated questions; subject caps weight core subjects higher by design.",
 "rai:dataLimitations": "Community keys are not expert-verified (human audit of 200 rows is pending); regex filters have false positives and negatives; difficulty labels are source labels or defaults; facts in some answers may be outdated; not suitable as a source of medical or legal advice.",
 "rai:personalSensitiveInformation": "Stack Exchange posts carry public usernames and links (required for CC BY-SA attribution); personal-situation questions in law, politics, economics and health were filtered by rule. Medical items are general-public health information, not patient data. No data from private individuals' records.",
 "rai:dataUseCases": "Intended: evaluating and tuning automatic graders and judges of long answers, and robustness studies of answer-quality scoring. Not intended: training models to give medical or legal advice, or redistribution of TutorEval text.",
 "rai:dataSocialImpact": "Supports more reliable evaluation of AI graders. Risks: misuse of medical or legal items as advice; attribution and ShareAlike duties must be respected when text is shared.",
 "rai:hasSyntheticData": False,
 "prov:wasDerivedFrom": ["https://archive.org/details/stackexchange", "https://github.com/abachaa/MedQuAD", "https://huggingface.co/datasets/tuanh23/SciEx", "https://huggingface.co/datasets/princeton-nlp/TutorEval", "https://huggingface.co/datasets/LEXam-Benchmark/LEXam"]}
json.dump(croissant, open(OUT / "croissant.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
man = dict(date=BUILD_DATE, python=platform.python_version(), seed=SEED,
    libs={k: md.version(k) for k in ["sentence-transformers", "numpy", "torch"]},
    script={"collect/finalize.py": sha(__file__)},
    inputs={"data/human_exam/items.jsonl": sha(IN / "items.jsonl"), "parts/stackexchange_dump.jsonl": sha(IN / "parts" / "stackexchange_dump.jsonl"), "parts/medquad.jsonl": sha(IN / "parts" / "medquad.jsonl"),
        "collect/pinned_split_v1.json": sha(ROOT / "collect" / "pinned_split_v1.json"), "collect/pinned_split_v2.json": sha(ROOT / "collect" / "pinned_split_v2.json"), "collect/pinned_split_v21.json": sha(ROOT / "collect" / "pinned_split_v21.json"), "collect/pinned_audit_v1.json": sha(ROOT / "collect" / "pinned_audit_v1.json"), "exambench items.jsonl": sha(EXB)},
    outputs={p.name: sha(p) for p in sorted(OUT.iterdir()) if p.is_file() and p.name != "manifest.json"})
json.dump(man, open(OUT / "manifest.json", "w", encoding="utf-8"), indent=1)
print("done")
