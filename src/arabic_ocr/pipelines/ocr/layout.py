"""Layout analysis (notebook cell 10, unchanged logic): text lines, rules, ornaments, headings,
page numbers, footnote zone, right-to-left columns. Thresholds come from LayoutConfig."""

from __future__ import annotations

import cv2
import numpy as np

from arabic_ocr.pipelines.config import LayoutConfig
from arabic_ocr.pipelines.ocr.preprocess import ink_threshold


def _runs(mask_1d):
    """[start, end) runs of True values."""
    m = np.concatenate([[0], mask_1d.astype(np.int8), [0]])
    d = np.diff(m)
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def find_rules(bw, h, w, min_width_frac=0.15):
    """Thin, isolated, long horizontal lines (footnote separators, matn/sharh separators)."""
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(20, int(w * 0.08)), 1))
    lines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, kernel)
    n, _, stats, _ = cv2.connectedComponentsWithStats(lines, connectivity=8)
    gap = max(6, int(0.006 * h))
    rules = []
    for i in range(1, n):
        x, y, ww, hh, _ = stats[i]
        if ww < min_width_frac * w or hh > 0.012 * h:
            continue
        above = bw[max(0, y - gap) : y, x : x + ww]
        below = bw[y + hh : min(h, y + hh + gap), x : x + ww]
        if (above.mean() / 255 if above.size else 0) < 0.06 and (below.mean() / 255 if below.size else 0) < 0.06:
            rules.append(
                {"y0": int(y), "y1": int(y + hh), "x0": int(x), "x1": int(x + ww), "width_frac": round(ww / w, 3)}
            )
    return rules


def estimate_pitch(prof, lo=25, hi=260):
    """Dominant line pitch (px) from the autocorrelation of the row-ink profile."""
    p = prof - prof.mean()
    if not np.any(p):
        return 80
    ac = np.correlate(p, p, "full")[len(p) - 1 :]
    ac = ac / (ac[0] + 1e-9)
    hi = min(hi, len(ac) - 1)
    if hi <= lo:
        return 80
    seg = ac[lo:hi]
    peaks = [i for i in range(1, len(seg) - 1) if seg[i] >= seg[i - 1] and seg[i] > seg[i + 1]]
    if not peaks:
        return int(lo + np.argmax(seg))
    top = max(seg[i] for i in peaks)
    first = next(i for i in peaks if seg[i] >= 0.45 * top)  # first strong peak = true pitch, not a multiple
    return int(lo + first)


def component_stats(bw_band):
    """Font-size signals from connected components: median letter-body height and mean stroke
    width (2*area/perimeter). Tiny components (dots, tashkeel) are ignored."""
    n, _, stats, _ = cv2.connectedComponentsWithStats((bw_band > 0).astype(np.uint8), connectivity=8)
    hs, area, perim = [], 0.0, 0.0
    big = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 25]
    if not big:
        return 0.0, 0.0
    areas = np.array([stats[i, cv2.CC_STAT_AREA] for i in big])
    keep = [i for i, a in zip(big, areas) if a >= np.percentile(areas, 40)]
    for i in keep:
        hs.append(stats[i, cv2.CC_STAT_HEIGHT])
    # stroke width over kept components via contours on the band
    cnts, _h = cv2.findContours((bw_band > 0).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    for c in cnts:
        a = cv2.contourArea(c)
        if a >= 25:
            area += a
            perim += cv2.arcLength(c, True)
    stroke = 2 * area / perim if perim else 0.0
    return float(np.median(hs)) if hs else 0.0, float(stroke)


def segment_lines(bw, h, w, rules):
    """Text lines as bands between valleys of the smoothed row profile. Smoothing scale comes
    from the page's own line pitch, so a line's tashkeel and dots stay inside the same band."""
    work = bw.copy()
    for r in rules:  # rules are not text
        work[max(0, r["y0"] - 3) : r["y1"] + 3, r["x0"] : r["x1"]] = 0
    prof = (work > 0).sum(axis=1).astype(np.float32)
    pitch = estimate_pitch(prof)
    sigma = max(2.0, 0.18 * pitch)
    k = np.arange(-int(3 * sigma), int(3 * sigma) + 1)
    g = np.exp(-(k**2) / (2 * sigma**2))
    g /= g.sum()
    sm = np.convolve(prof, g, mode="same")
    floor = max(2.0, 0.003 * w)
    # peaks = baselines; at least half a (small-font) pitch apart
    peaks = [i for i in range(1, len(sm) - 1) if sm[i] >= sm[i - 1] and sm[i] > sm[i + 1] and sm[i] > 4 * floor]
    pk = []
    for p in peaks:
        if pk and p - pk[-1] < 0.45 * pitch:
            if sm[p] > sm[pk[-1]]:
                pk[-1] = p
        else:
            pk.append(p)
    cuts = [0] + [int(a + np.argmin(sm[a:b])) for a, b in zip(pk, pk[1:])] + [h]
    # Bands taller than ~2 pitches (a text line glued to an ornament or to the next line) are
    # split again at their internal blank rows, so no text line is swallowed by an ornament.
    refined = []
    for a, b in zip(cuts, cuts[1:]):
        rows = np.where(prof[a:b] > floor)[0]
        if rows.size and (rows[-1] - rows[0]) > 1.9 * pitch:
            blank = prof[a:b] <= floor
            inner = [(s, e) for s, e in _runs(blank) if s > rows[0] and e < rows[-1] and e - s >= 4]
            pos = a
            for s, e in inner:
                refined.append((pos, a + s))
                pos = a + e
            refined.append((pos, b))
        else:
            refined.append((a, b))
    lines = []
    for a, b in refined:
        rows = np.where(prof[a:b] > floor)[0]
        if rows.size == 0:
            continue
        y0, y1 = a + int(rows[0]), a + int(rows[-1]) + 1
        band = work[y0:y1]
        cols = np.where(band.sum(axis=0) > 0)[0]
        if cols.size == 0 or band.sum() / 255 < 0.02 * w * 3:
            continue
        x0, x1 = int(cols[0]), int(cols[-1] + 1)
        ch, stroke = component_stats(band[:, x0:x1])
        lines.append(
            {
                "y0": y0,
                "y1": y1,
                "x0": x0,
                "x1": x1,
                "height": int(y1 - y0),
                "baseline": int(a + np.argmax(prof[a:b])),
                "comp_height": round(ch, 1),
                "stroke": round(stroke, 2),
                "ink": round(float((band[:, x0:x1] > 0).mean()), 3),
                "width_frac": round((x1 - x0) / w, 3),
                "center_offset": round(((x0 + x1) / 2 - w / 2) / w, 3),
            }
        )
    for i, l in enumerate(lines):  # local pitch (baseline to baseline)
        nb = [abs(l["baseline"] - lines[j]["baseline"]) for j in (i - 1, i + 1) if 0 <= j < len(lines)]
        l["pitch"] = int(min(nb)) if nb else int(pitch)
    return lines


def classify_lines(lines, rules, h, w):
    """Tag each band: ornament / page_number / heading / text (footnotes are decided later)."""
    if not lines:
        return lines
    med_h = float(np.median([l["height"] for l in lines]))
    med_c = float(np.median([l["comp_height"] for l in lines if l["comp_height"] > 0] or [1]))
    for i, l in enumerate(lines):
        l["type"] = "text"
        if l["ink"] < 0.05 and l["height"] > 1.8 * med_h:
            l["type"] = "ornament"  # frames, dividers
        elif i in (0, len(lines) - 1) and l["width_frac"] < 0.25 and abs(l["center_offset"]) < 0.12:
            near = lines[i + 1] if i == 0 else lines[i - 1]
            gap = (near["y0"] - l["y1"]) if i == 0 else (l["y0"] - near["y1"])
            l["type"] = "page_number" if gap > 0.5 * med_h else "text"
        # centred narrow bands at the very bottom/top = page-number frame pieces (تدريب الراوي style)
        if (
            l["type"] == "text"
            and (l["y0"] > 0.86 * h or l["y1"] < 0.06 * h)
            and abs(l["center_offset"]) < 0.05
            and l["width_frac"] < 0.5
        ):
            l["type"] = "page_number"
        if (
            l["type"] == "text"
            and l["comp_height"] > 1.3 * med_c
            and abs(l["center_offset"]) < 0.1
            and l["width_frac"] < 0.85
        ):
            l["type"] = "heading"
    # rules directly under a short centred line are heading underlines, not separators
    for r in rules:
        above = [l for l in lines if l["y1"] <= r["y0"] + 4]
        r["kind"] = "separator"
        if above:
            a = above[-1]
            # underline = rule hugging a short line (heading) from below, whatever its alignment
            if (
                r["y0"] - a["y1"] < 0.35 * med_h
                and a["width_frac"] < 0.6
                and (r["x1"] - r["x0"]) <= 1.4 * (a["x1"] - a["x0"])
            ):
                r["kind"] = "underline"
    return lines


def detect_columns(bw, lines, w):
    """Vertical gutter detection across text lines. Returns column x-ranges ordered right->left."""
    text = [l for l in lines if l["type"] in ("text", "heading")]
    if len(text) < 6:
        return [(0, w)]
    prof = np.zeros(w)
    for l in text:
        prof += (bw[l["y0"] : l["y1"]] > 0).any(axis=0)
    occupied = prof > 0.15 * len(text)
    runs = _runs(~occupied)
    gutters = [(a, b) for a, b in runs if b - a > 0.03 * w and a > 0.2 * w and b < 0.8 * w]
    if not gutters:
        return [(0, w)]
    cuts = [0] + [int((a + b) / 2) for a, b in gutters] + [w]
    cols = [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1)]
    return sorted(cols, key=lambda c: -c[0])  # Arabic: rightmost column first


def score_footnote_split(lines, rules, h, w, min_score_no_rule=0.60):
    """Multi-signal search for the boundary between main text and footnotes.
    Signals: smaller letters (component height), thinner strokes, tighter line pitch, a separator
    rule, a larger gap, lower position. A rule is neither required nor sufficient on its own."""
    txt = [i for i, l in enumerate(lines) if l["type"] in ("text", "heading")]
    if len(txt) < 3:
        return None
    seps = [r for r in rules if r.get("kind") == "separator"]
    gaps = [lines[txt[i + 1]]["y0"] - lines[txt[i]]["y1"] for i in range(len(txt) - 1)]
    med_gap = max(1.0, float(np.median(gaps)))
    cands = []

    def med(ls, k):
        return float(np.median([l[k] for l in ls if l[k] > 0] or [0]))

    for k in range(1, len(txt)):
        above = [lines[i] for i in txt[:k]]
        below = [lines[i] for i in txt[k:]]
        top_y = below[0]["y0"]
        if top_y < 0.15 * h or len(above) < 2:
            continue
        c_up, c_dn = med(above, "comp_height"), med(below, "comp_height")
        s_up, s_dn = med(above, "stroke"), med(below, "stroke")
        p_up = med(above[1:], "pitch") if len(above) > 1 else med(above, "pitch")
        p_dn = med(below, "pitch")
        gap = top_y - above[-1]["y1"]
        ratios = {
            "comp_height": c_dn / c_up if c_up else 1,
            "stroke": s_dn / s_up if s_up else 1,
            "pitch": p_dn / p_up if p_up and len(below) > 1 else 1,
            "gap": gap / med_gap,
        }
        signals = {
            "smaller_letters": ratios["comp_height"] < 0.85,
            "thinner_strokes": ratios["stroke"] < 0.88,
            "tighter_pitch": ratios["pitch"] < 0.88,
            "separator_rule": any(above[-1]["y1"] - 6 <= r["y0"] and r["y1"] <= top_y + 6 for r in seps),
            "large_gap": ratios["gap"] > 1.6,
            "lower_part": top_y > 0.4 * h,
        }
        weights = {
            "smaller_letters": 0.2,
            "thinner_strokes": 0.25,
            "tighter_pitch": 0.15,
            "separator_rule": 0.25,
            "large_gap": 0.1,
            "lower_part": 0.05,
        }
        # every line below the split must look small too (otherwise it is a paragraph break)
        consistent = np.mean(
            [(l["stroke"] < 0.92 * s_up) or (l["comp_height"] < 0.85 * c_up) for l in below if l["stroke"] > 0] or [0]
        )
        signals["consistent_small_font_below"] = bool(consistent >= 0.7)
        score = sum(weights[n] for n, v in signals.items() if v and n in weights)
        if not signals["consistent_small_font_below"]:
            score *= 0.5
        # Short footnote zone under a rule at the bottom of the page: the font change can be too small
        # to measure on 1-4 lines, so rule + position + (gap or pitch) is accepted, and the split is
        # marked for confirmation by the OCR text (it must start with a marker or be a continuation).
        short_ruled = bool(
            signals["separator_rule"]
            and top_y > 0.6 * h
            and len(below) <= 4
            and (signals["large_gap"] or signals["tighter_pitch"])
        )
        if short_ruled:
            signals["consistent_small_font_below"] = True
            signals["short_ruled_zone_needs_text_confirmation"] = True
            score = max(score, 0.5)
        if not (signals["smaller_letters"] or signals["thinner_strokes"] or signals["separator_rule"]):
            continue
        # a font comparison needs enough main text above, and a footnote zone needs >= 2 lines,
        # unless a separator rule is present (then one footnote line is plausible)
        body_above = [l for l in above if l["type"] == "text"]
        if not signals["separator_rule"] and (len(body_above) < 3 or len(below) < 2):
            continue
        rule_y = max([r["y0"] for r in seps if above[-1]["y1"] - 6 <= r["y0"] and r["y1"] <= top_y + 6] or [-1])
        cand = {
            "split_line": txt[k],
            "y": int(top_y),
            "score": round(float(score), 3),
            "rule_y": int(rule_y),
            "signals": {n: bool(v) for n, v in signals.items()},
            "ratios": {n: round(float(v), 3) for n, v in ratios.items()},
        }
        cands.append(cand)
    if not cands:
        return None
    # A separator rule with consistently smaller text below it wins over a font-only split:
    # in matn + sharh books the bold matn at the top otherwise makes the sharh look "small".
    ruled = [c for c in cands if c["signals"]["separator_rule"] and c["signals"]["consistent_small_font_below"]]
    if ruled:  # several rules (matn/sharh rule above, footnote rule below): footnotes are the lowest
        best = max(ruled, key=lambda c: (c["rule_y"], -c["y"]))
    else:  # no rule: font evidence must be strong (bold passages also change stroke width)
        strong = [c for c in cands if c["score"] >= min_score_no_rule]
        best = max(strong or cands, key=lambda c: (c["score"], -c["y"]))
        if not strong:
            best = dict(best, rejected=True)
    best["alternatives"] = [{"y": c["y"], "score": c["score"]} for c in sorted(cands, key=lambda c: -c["score"])[:3]]
    return best


def analyze_layout(img_rgb, cfg: LayoutConfig | None = None):
    """Return page elements with type, bbox and inferred reading order.
    Element types: heading, body, footnote_zone, page_number, ornament, rule."""
    cfg = cfg or LayoutConfig()
    footnote_min_score = cfg.footnote_min_score
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    t = ink_threshold(gray)
    bw = (gray < t).astype(np.uint8) * 255
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))  # drop speckle, keep dots
    rules = find_rules(bw, h, w)
    lines = classify_lines(segment_lines(bw, h, w, rules), rules, h, w)
    split = score_footnote_split(lines, rules, h, w, cfg.footnote_min_score_no_rule)
    if split and split["score"] < footnote_min_score:
        split = dict(split, rejected=True)
    foot_from = split["split_line"] if split and not split.get("rejected") else None
    for i, l in enumerate(lines):
        if foot_from is not None and i >= foot_from and l["type"] in ("text", "heading"):
            l["type"] = "footnote"
    columns = detect_columns(bw, lines, w)
    order = 0
    for col in columns:  # right-to-left columns, top-to-bottom lines
        for l in sorted(lines, key=lambda l: l["y0"]):
            cx = (l["x0"] + l["x1"]) / 2
            if col[0] <= cx < col[1] and "order" not in l:
                l["order"] = order
                order += 1
    for l in lines:
        l.setdefault("order", order)
    body_lines = [l for l in lines if l["type"] in ("text", "heading")]
    foot_lines = [l for l in lines if l["type"] == "footnote"]

    def box(ls, pad=12):
        if not ls:
            return None
        return [
            max(0, min(l["x0"] for l in ls) - pad),
            max(0, min(l["y0"] for l in ls) - pad),
            min(w, max(l["x1"] for l in ls) + pad),
            min(h, max(l["y1"] for l in ls) + pad),
        ]

    return {
        "size": [w, h],
        "ink_threshold": round(t, 1),
        "rules": rules,
        "lines": lines,
        "columns": columns,
        "footnote_split": split,
        "body_bbox": box(body_lines),
        "footnote_bbox": box(foot_lines),
        "page_number_bbox": box([l for l in lines if l["type"] == "page_number"]),
        "n_lines": {
            k: sum(1 for l in lines if l["type"] == k)
            for k in ("text", "heading", "footnote", "page_number", "ornament")
        },
    }


def crop(img, bbox):
    if not bbox:
        return None
    x0, y0, x1, y1 = bbox
    return img[y0:y1, x0:x1]


def draw_layout(img_rgb, lay, scale=0.35):
    colors = {
        "text": (40, 90, 220),
        "heading": (150, 0, 200),
        "footnote": (220, 120, 0),
        "page_number": (0, 160, 0),
        "ornament": (130, 130, 130),
    }
    vis = img_rgb.copy()
    for l in lay["lines"]:
        cv2.rectangle(vis, (l["x0"], l["y0"]), (l["x1"], l["y1"]), colors.get(l["type"], (0, 0, 0)), 4)
        cv2.putText(vis, str(l["order"]), (max(0, l["x1"] + 8), l["y1"]), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (200, 0, 0), 3)
    for r in lay["rules"]:
        cv2.line(vis, (r["x0"], r["y0"]), (r["x1"], r["y0"]), (255, 0, 0), 8)
    if lay["footnote_split"] and not lay["footnote_split"].get("rejected"):
        y = lay["footnote_split"]["y"]
        cv2.line(vis, (0, y - 10), (vis.shape[1], y - 10), (255, 140, 0), 6)
    return cv2.resize(vis, None, fx=scale, fy=scale)
