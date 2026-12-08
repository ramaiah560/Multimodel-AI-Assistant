"""Pure metric functions (no deps beyond stdlib; unit-tested)."""
from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter, defaultdict


# ---------- normalisation & edit distance ---------------------------------------------------
def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"[^\w\s.%$-]", " ", text)
    text = re.sub(r"(?<!\d)[.](?!\d)", " ", text)  # drop sentence dots, keep 3.14
    return re.sub(r"\s+", " ", text).strip()


def edit_distance(a: list, b: list) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


def wer(reference: str, hypothesis: str) -> float:
    ref, hyp = normalize(reference).split(), normalize(hypothesis).split()
    return edit_distance(ref, hyp) / max(1, len(ref))


def cer(reference: str, hypothesis: str) -> float:
    ref, hyp = list(normalize(reference)), list(normalize(hypothesis))
    return edit_distance(ref, hyp) / max(1, len(ref))


def corpus_wer(pairs: list[tuple[str, str]]) -> float:
    """Word-weighted WER over many clips (not the mean of per-clip WERs)."""
    errors = sum(edit_distance(normalize(r).split(), normalize(h).split()) for r, h in pairs)
    words = sum(len(normalize(r).split()) for r, _ in pairs)
    return errors / max(1, words)


# ---------- tables -------------------------------------------------------------------------
_SEP = re.compile(r"^\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$")


def parse_markdown_table(md: str) -> list[list[str]]:
    rows = []
    for line in md.strip().splitlines():
        line = line.strip()
        if not line.startswith("|") or _SEP.match(line):
            continue
        rows.append([normalize(c) for c in line.strip("|").split("|")])
    return rows


def _f1(pred: Counter, gold: Counter) -> float:
    tp = sum((pred & gold).values())
    if not tp:
        return 0.0
    p, r = tp / sum(pred.values()), tp / sum(gold.values())
    return 2 * p * r / (p + r)


def table_scores(pred_md: str, gold_md: str) -> dict[str, float]:
    """cell_f1: (row, col, value) must match; content_f1: values only (robust to a
    shifted header row); shape_match: same number of rows and columns."""
    pred, gold = parse_markdown_table(pred_md), parse_markdown_table(gold_md)
    pos = lambda t: Counter((r, c, v) for r, row in enumerate(t) for c, v in enumerate(row) if v)
    val = lambda t: Counter(v for row in t for v in row if v)
    shape = lambda t: (len(t), max((len(r) for r in t), default=0))
    return {"cell_f1": _f1(pos(pred), pos(gold)), "content_f1": _f1(val(pred), val(gold)),
            "shape_match": float(shape(pred) == shape(gold))}


# ---------- QA ------------------------------------------------------------------------------
_NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def numeric_match(expected: str, answer: str, rel_tol: float = 0.02) -> bool | None:
    """If the expected answer is a single number, check the answer contains it (±2%).
    Returns None when the expected answer is not numeric (use the LLM judge then)."""
    exp = _NUM.findall(expected)
    if len(exp) != 1 or len(normalize(expected).split()) > 3:
        return None
    target = float(exp[0].replace(",", ""))
    for m in _NUM.findall(answer):
        try:
            v = float(m.replace(",", ""))
        except ValueError:
            continue
        if math.isclose(v, target, rel_tol=rel_tol, abs_tol=1e-9):
            return True
    return False


def accuracy_by(results: list[dict], key: str = "modality") -> dict[str, dict]:
    groups: dict[str, list[bool]] = defaultdict(list)
    for r in results:
        groups[r[key]].append(bool(r["correct"]))
        groups["overall"].append(bool(r["correct"]))
    return {k: {"n": len(v), "correct": sum(v), "accuracy": round(sum(v) / len(v), 3)}
            for k, v in groups.items()}


def percentile(values: list[float], p: float) -> float:
    if not values:
        return float("nan")
    xs = sorted(values)
    k = (len(xs) - 1) * p / 100
    lo, hi = math.floor(k), math.ceil(k)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def latency_summary(values_ms: list[float]) -> dict[str, float]:
    return {"n": len(values_ms), "p50": round(percentile(values_ms, 50), 1),
            "p95": round(percentile(values_ms, 95), 1),
            "mean": round(sum(values_ms) / len(values_ms), 1) if values_ms else float("nan")}
