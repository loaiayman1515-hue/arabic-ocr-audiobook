"""Two-stage Quran passage detection (notebook cell 16, v3 policy, unchanged logic).

Stage 1 retrieves candidate spans; stage 2 locates, delimits and classifies them against Tanzil.
v3 policy: only a correctly matched ﴿ … ﴾ pair can become a reviewable Quran candidate. Unbracketed
runs are still verified (they feed the "context" disambiguation, exactly like the notebook) but are
returned as suppressed, never as candidates. Nothing here approves anything.

Change vs notebook: the module-global CONTEXT became per-call state (audit D9)."""

from __future__ import annotations

import re
from collections import defaultdict

import numpy as np
from rapidfuzz import fuzz, process

from arabic_ocr.domain.arabic import ARABIC_DIGITS, normalize_text, skeleton, tokenize_with_offsets
from arabic_ocr.domain.quran.index import SURA_BY_NORM, SURA_NAMES, QuranIndex
from arabic_ocr.pipelines.config import QuranConfig

QURAN_CUES = [
    normalize_text(c)
    for c in (
        "قال تعالى",
        "قوله تعالى",
        "لقوله تعالى",
        "وقوله تعالى",
        "قال الله",
        "يقول الله",
        "قوله",
        "تعالى",
        "عز وجل",
        "حتى بلغ",
        "إلى قوله",
        "فإذا فيها",
        "فإذا فيه",
        "نزلت",
        "فنزلت",
        "وفيه نزلت",
        "فقرأ",
        "قرأ",
        "الآية",
    )
]
COMMON_FORMULAS = {
    normalize_text(f)
    for f in (
        "لا إله إلا الله",
        "أشهد أن لا إله إلا الله",
        "إن شاء الله",
        "ما شاء الله",
        "الحمد لله",
        "سبحان الله",
        "الله أكبر",
        "لا حول ولا قوة إلا بالله",
        "رسول الله",
        "عبد الله",
        "رضي الله عنه",
        "والله أعلم",
        "الرحمن الرحيم",
        "بسم الله",
        "إنا لله وإنا إليه راجعون",
        "عز وجل",
        "والله",
        "صدق الله",
    )
}
CITATION_RE = re.compile(
    r"[\[\(]\s*(?:سورة\s*)?([ء-ي][ء-يً-ْ ]{0,20}?)\s*[:：،]\s*"
    r"([0-9٠-٩]{1,3})(?:\s*[-–]\s*([0-9٠-٩]{1,3}))?\s*[\]\)]"
)


def _cue_before(text, start, window=40):
    before = normalize_text(text[max(0, start - window) : start])
    return next((c for c in QURAN_CUES if before.endswith(c) or f" {c} " in f" {before} "[-(len(c) + 25) :]), None)


def parse_citation(text, end, window=60):
    """Inline citation right after a quotation, e.g. [الأنعام: ٦٥] or (سورة طه: ١٦)."""
    m = CITATION_RE.search(text[end : end + window])
    if not m:
        return None
    name = normalize_text(m.group(1))
    sura = SURA_BY_NORM.get(name) or SURA_BY_NORM.get(name.replace("سوره ", ""))
    if not sura:
        return None
    a1 = int(m.group(2).translate(ARABIC_DIGITS))
    a2 = int((m.group(3) or m.group(2)).translate(ARABIC_DIGITS))
    return {"sura": sura, "ayah_from": a1, "ayah_to": a2, "text": m.group(0)}


def retrieve_candidates(qi: QuranIndex, text: str, cfg: QuranConfig):
    """Stage 1. Candidate spans in the ORIGINAL text (char offsets), each with its source."""
    toks = tokenize_with_offsets(text)
    norms = [t["norm"] for t in toks]
    skels = [t["skel"] for t in toks]
    cands = []
    for m in re.finditer(r"﴿([^﴾﴿]{1,1500})﴾", text):  # v3: only a correctly matched Quranic pair
        cands.append(
            {
                "start": m.start(),
                "end": m.end(),
                "text": m.group(0),
                "inner": m.group(1),
                "inner_start": m.start(1),
                "bracketed": True,
                "source": "brackets",
            }
        )
    covered = [False] * len(toks)
    for n in (5, 4, 3):
        for i in range(len(toks) - n + 1):
            if tuple(norms[i : i + n]) in qi.grams[n]:
                for j in range(i, i + n):
                    covered[j] = True
    skel_cov = [False] * len(toks)
    for i in range(len(toks) - 2):
        if tuple(skels[i : i + 3]) in qi.skel3:
            for j in range(i, i + 3):
                skel_cov[j] = True
    two_cov = [False] * len(toks)
    for i in range(len(toks) - 1):
        if tuple(norms[i : i + 2]) in qi.grams[2]:
            two_cov[i] = two_cov[i + 1] = True

    def add_run(i, j, source):
        cs, ce = toks[i]["start"], toks[j - 1]["end"]
        if any(cs < c["end"] and ce > c["start"] for c in cands):
            return  # brackets / earlier runs win
        cands.append(
            {
                "start": cs,
                "end": ce,
                "text": text[cs:ce],
                "inner": text[cs:ce],
                "inner_start": cs,
                "bracketed": False,
                "source": source,
            }
        )

    for flags, source, min_len in (
        (covered, "exact_ngram>=3", 3),
        (skel_cov, "skeleton_3gram", cfg.min_skeleton_run_words),
    ):
        i = 0
        while i < len(toks):
            if not flags[i]:
                i += 1
                continue
            j = i
            while j < len(toks) and (flags[j] or (j + 1 < len(toks) and flags[j + 1] and skel_cov[j])):
                j += 1
            if j - i >= min_len:
                add_run(i, j, source)
            i = j
    i = 0  # 2-word phrases only with a quotation cue right before them
    while i < len(toks):
        if two_cov[i] and not covered[i]:
            j = i
            while j < len(toks) and two_cov[j]:
                j += 1
            if j - i >= 2 and _cue_before(text, toks[i]["start"]):
                add_run(i, j, "2gram_after_cue")
            i = j
        else:
            i += 1
    for c in cands:
        c["cue"] = _cue_before(text, c["start"])
        c["citation"] = parse_citation(text, c["end"])
    return sorted(cands, key=lambda c: c["start"])


def _word_sim(a, b):
    if a == b:
        return 1.0
    if skeleton(a) == skeleton(b):
        return 0.8  # dot confusion (typical OCR error)
    r = fuzz.ratio(a, b)
    return 0.7 * r / 100 if r >= 75 else 0.0


def local_align(P, qi: QuranIndex, w0, w1):
    """Smith-Waterman word alignment of passage words P against Quran words [w0, w1).
    Returns (score, pa, pb, qa, qb, exact, fuzzy) with half-open ranges."""
    W = qi.words[w0:w1]
    n, m = len(P), len(W)
    H = np.zeros((n + 1, m + 1))
    T = np.zeros((n + 1, m + 1), dtype=np.int8)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            s = _word_sim(P[i - 1], W[j - 1])
            diag = H[i - 1, j - 1] + (2 * s - 0.6 if s > 0 else -1.0)
            up, left = H[i - 1, j] - 0.8, H[i, j - 1] - 0.8
            best = max(0.0, diag, up, left)
            H[i, j] = best
            T[i, j] = 0 if best == 0 else (1 if best == diag else (2 if best == up else 3))
    i, j = np.unravel_index(np.argmax(H), H.shape)
    score = float(H[i, j])
    pb, qb = int(i), int(j)
    exact = fuzzy = 0
    while i > 0 and j > 0 and T[i, j] != 0:
        if T[i, j] == 1:
            s = _word_sim(P[i - 1], W[j - 1])
            exact += s == 1.0
            fuzzy += 0 < s < 1.0
            i, j = i - 1, j - 1
        elif T[i, j] == 2:
            i -= 1
        else:
            j -= 1
    return score, int(i), pb, w0 + int(j), w0 + qb, exact, fuzzy


def candidate_locations(qi: QuranIndex, P, cfg: QuranConfig):
    votes = defaultdict(float)
    for n in (5, 4, 3, 2):
        for j in range(len(P) - n + 1):
            for q in qi.grams[n].get(tuple(P[j : j + n]), ())[:400]:
                votes[q - j] += n
    sk = [skeleton(w) for w in P]
    for j in range(len(P) - 2):
        for q in qi.skel3.get(tuple(sk[j : j + 3]), ())[:400]:
            votes[q - j] += 1.5
    if not votes and len(P) >= 2:  # heavy OCR noise: ayah-level fuzzy fallback
        for _, _, idx in process.extract(" ".join(P), qi.ayah_texts, scorer=fuzz.partial_ratio, limit=5):
            votes[qi.span[qi.ayah_keys[idx]][0]] += 1
    return sorted(votes, key=lambda s: -votes[s])[: cfg.max_align_candidates]


def verify_candidate(qi: QuranIndex, cand, cfg: QuranConfig, context: dict):
    """Stage 2. Locate, delimit and classify one candidate. Never approves anything."""
    toks = tokenize_with_offsets(cand["inner"])
    P = [t["norm"] for t in toks]
    rec = {k: cand[k] for k in ("start", "end", "text", "bracketed", "source", "cue", "citation")}
    rec.update(
        {
            "normalized": " ".join(P),
            "n_words": len(P),
            "status": "not_found",
            "confidence": 0.0,
            "reasons": [],
            "alternatives": [],
            "sura": None,
            "ayah_start": None,
            "ayah_end": None,
            "ayahs": [],
            "word_from": None,
            "word_to": None,
            "quote_type": None,
            "tanzil_quote_text": "",
            "tanzil_full_ayahs": "",
            "review_status": "pending_human_review",
        }
    )
    if not P:
        rec["reasons"].append("no Arabic words")
        return rec
    locs = []
    for s0 in candidate_locations(qi, P, cfg):
        w0, w1 = max(0, s0 - 3), min(len(qi.words), s0 + len(P) + 3)
        _score, pa, pb, qa, qb, exact, fuzzy = local_align(P, qi, w0, w1)
        if pb - pa == 0:
            continue
        cov = (pb - pa) / len(P)
        sim = fuzz.ratio(" ".join(P[pa:pb]), qi.text(qa, qb)) / 100
        locs.append(
            {
                "qa": qa,
                "qb": qb,
                "pa": pa,
                "pb": pb,
                "sim": sim,
                "coverage": cov,
                "exact": exact,
                "fuzzy": fuzzy,
                "score": round(sim * cov, 4),
            }
        )
    distinct = []
    for loc in sorted(locs, key=lambda x: -x["score"]):
        if all(loc["qb"] <= d["qa"] or loc["qa"] >= d["qb"] for d in distinct):
            distinct.append(loc)
    if not distinct or distinct[0]["coverage"] < 0.5 or distinct[0]["sim"] < 0.7:
        rec["reasons"].append(
            "no Quran location covers this text well enough"
            + (" (bracketed text: may be a heading or a non-Quranic quotation)" if cand["bracketed"] else "")
        )
        return rec
    best = distinct[0]
    close = [d for d in distinct[1:] if d["score"] >= best["score"] - cfg.ambiguity_margin]
    for d in distinct[1:6]:
        keys, _, _ = qi.coverage(d["qa"], d["qb"])
        rec["alternatives"].append(
            {
                "ayahs": [f"{k[0]}:{k[1]}" for k in keys],
                "score": round(d["score"], 3),
                "word_from": qi.pos_in_ayah[d["qa"]],
                "word_to": qi.pos_in_ayah[d["qb"] - 1],
            }
        )
    resolved_by = None
    cit = cand.get("citation")
    if cit:  # citation printed after the quotation: strongest disambiguator (still verified)

        def matches_cit(d):
            keys, _, _ = qi.coverage(d["qa"], d["qb"])
            return all(k[0] == cit["sura"] and cit["ayah_from"] <= k[1] <= cit["ayah_to"] for k in keys)

        agree = [d for d in [best, *close] if matches_cit(d)]
        if agree:
            if agree[0] is not best or close:
                resolved_by = f"inline citation {cit['text']}"
            best = agree[0]
            close = [d for d in close if d is not best and not matches_cit(d)]
            rec["reasons"].append(f"agrees with inline citation {cit['text']}")
        else:
            rec["reasons"].append(f"CONFLICT with inline citation {cit['text']}")
    if close and context.get("last"):
        ls, la = context["last"]
        near = [
            d
            for d in [best, *close]
            if all(k[0] == ls and 0 <= k[1] - la <= cfg.context_max_ayah_gap for k in qi.coverage(d["qa"], d["qb"])[0])
        ]
        if len(near) == 1:
            best = near[0]
            close = []
            resolved_by = f"context: follows {ls}:{la} in the same passage" + (
                f" (cue '{cand['cue']}')" if cand.get("cue") else ""
            )
    keys, ps, pe = qi.coverage(best["qa"], best["qb"])
    toks_in = toks[best["pa"] : best["pb"]]
    rec.update(
        {
            "sura": keys[0][0],
            "sura_name": SURA_NAMES[keys[0][0] - 1],
            "ayah_start": keys[0][1],
            "ayah_end": keys[-1][1],
            "ayahs": [f"{k[0]}:{k[1]}" for k in keys],
            "word_from": qi.pos_in_ayah[best["qa"]],
            "word_to": qi.pos_in_ayah[best["qb"] - 1],
            "quote_start": cand["inner_start"] + toks_in[0]["start"],
            "quote_end": cand["inner_start"] + toks_in[-1]["end"],
            "tanzil_quote_text": qi.verbatim(best["qa"], best["qb"]),
            "tanzil_full_ayahs": " ۝ ".join(qi.ayahs[k] for k in keys),
            "similarity": round(best["sim"], 3),
            "coverage": round(best["coverage"], 3),
            "exact_words": best["exact"],
            "fuzzy_words": best["fuzzy"],
        }
    )
    rec["quote_type"] = "multi_ayah" if len(keys) > 1 else ("partial_ayah" if (ps or pe) else "full_ayah")
    if len({k[0] for k in keys}) > 1:
        rec["reasons"].append("crosses a sura boundary")
    if best["coverage"] < 1:
        rec["reasons"].append(
            f"{len(P) - (best['pb'] - best['pa'])} word(s) of the span are outside the match (boundary trimmed)"
        )
    exact_match = best["fuzzy"] == 0 and best["sim"] == 1.0
    if close:
        rec["status"] = "ambiguous"
        rec["reasons"].append(
            f"{len(close)} other location(s) match equally well: "
            + "; ".join(",".join(f"{k[0]}:{k[1]}" for k in qi.coverage(d["qa"], d["qb"])[0]) for d in close[:4])
        )
    elif not exact_match:
        rec["status"] = "possible_ocr_corruption"
        rec["reasons"].append(f"not identical to Tanzil: {best['fuzzy']} fuzzy word(s), similarity {best['sim']:.2f}")
    else:
        rec["status"] = rec["quote_type"]
    if resolved_by:
        rec["reasons"].append("disambiguated by " + resolved_by)
    if rec["quote_type"] == "partial_ayah":
        rec["reasons"].append(f"partial quotation: words {rec['word_from']}-{rec['word_to']} of {rec['ayahs'][0]}")
    if not cand["bracketed"]:
        rec["reasons"].append(f"unbracketed (found by {cand['source']})")
    uniq = 0.5 if close else (0.8 if resolved_by and not resolved_by.startswith("inline") else 1.0)
    length = min(1.0, 0.55 + 0.1 * len(P))
    bonus = (
        (0.05 if cand["bracketed"] else 0)
        + (0.03 if cand.get("cue") else 0)
        + (0.1 if cit and "agrees with inline citation" in " ".join(rec["reasons"]) else 0)
        - (0.3 if cit and "CONFLICT" in " ".join(rec["reasons"]) else 0)
    )
    rec["confidence"] = round(max(0.0, min(1.0, best["sim"] * best["coverage"] * uniq * length + bonus)), 2)
    if rec["status"] in ("full_ayah", "partial_ayah", "multi_ayah"):
        context["last"] = (keys[-1][0], keys[-1][1])
    return rec


def detect_quran(qi: QuranIndex, text: str, cfg: QuranConfig):
    """Two-stage detection for one text region. Returns (candidates, suppressed)."""
    context = {"last": None}
    recs, suppressed = [], []
    for c in retrieve_candidates(qi, text, cfg):
        r = verify_candidate(qi, c, cfg, context)
        if not c["bracketed"]:  # v3: outside ﴿ ﴾ -> never Quran audio, no review
            r["status_if_not_suppressed"] = r["status"]
            r["status"] = "not_bracketed"
            suppressed.append(r)
            continue
        # Kept from the notebook (unreachable under v3 because only bracketed candidates get here).
        if (
            cfg.suppress_common_formulas
            and not c["bracketed"]
            and not c.get("citation")
            and r["normalized"] in COMMON_FORMULAS
        ):
            r["status_if_not_suppressed"] = r["status"]
            r["status"] = "suppressed_common_formula"
            suppressed.append(r)
            continue
        recs.append(r)
    return recs, suppressed
