"""Metrics (Person 3).

    score_qa(pred, gold)  -> {"em": 0/1, "f1": 0..1}
    score_sum(pred, ref)  -> {"rouge_l": 0..1, "bertscore": 0..1}

``gold`` / ``ref`` may be a string or a list of acceptable strings; the best
match is used (standard SQuAD-style multi-reference scoring).

QA normalisation follows SQuAD: lowercase, strip punctuation, drop articles
(a/an/the), collapse whitespace. BERTScore is the F1 from the raw (not
baseline-rescaled) scorer, so identical strings give ~1.0.
"""
import re
import string
from collections import Counter
from pathlib import Path

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_PUNCT = set(string.punctuation)


def normalize_answer(s: str) -> str:
    s = (s or "").lower()
    s = "".join(ch for ch in s if ch not in _PUNCT)
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())


def _as_list(x):
    if x is None:
        return [""]
    if isinstance(x, (list, tuple)):
        return [str(i) for i in x] or [""]
    return [str(x)]


def _f1_single(pred: str, gold: str) -> float:
    p = normalize_answer(pred).split()
    g = normalize_answer(gold).split()
    if not p and not g:
        return 1.0
    if not p or not g:
        return 0.0
    common = Counter(p) & Counter(g)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    prec = overlap / len(p)
    rec = overlap / len(g)
    return 2 * prec * rec / (prec + rec)


# Datasets like Qasper have "Unanswerable" references; the prompt tells the model to
# say "not found". Both mean the same thing, so they must match each other.
_UNANSWERABLE_GOLD = {"unanswerable", "not found", "no answer", "not answerable"}
_UNANSWERABLE_PRED = {"not found", "unanswerable", "not mentioned", "no answer",
                      "not answerable", "information not found", "not found in the context"}


def _is_unanswerable_gold(golds) -> bool:
    return any(normalize_answer(g) in _UNANSWERABLE_GOLD for g in golds)


def _is_unanswerable_pred(pred: str) -> bool:
    n = normalize_answer(pred)
    return n in _UNANSWERABLE_PRED or (("not found" in n or "unanswerable" in n) and len(n.split()) <= 8)


def score_qa(pred: str, gold) -> dict:
    golds = _as_list(gold)
    if _is_unanswerable_gold(golds):
        ok = float(_is_unanswerable_pred(pred))
        return {"em": ok, "f1": ok}
    np_ = normalize_answer(pred)
    em = float(any(np_ == normalize_answer(g) for g in golds))
    f1 = max(_f1_single(pred, g) for g in golds)
    return {"em": em, "f1": round(f1, 4)}


# ---------- summarization ----------

_rouge = None
_bert = None


def _rouge_l(pred: str, refs) -> float:
    global _rouge
    if _rouge is None:
        # pyrefly: ignore[missing-import]
        from rouge_score import rouge_scorer
        _rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    if not (pred or "").strip():
        return 0.0
    return max(_rouge.score(r, pred)["rougeL"].fmeasure for r in refs)


def _bertscore_f1(pred: str, refs) -> float:
    """Lazy singleton so the model loads once, and QA-only runs never need torch."""
    global _bert
    if not (pred or "").strip():
        return 0.0
    if _bert is None:
        # pyrefly: ignore[missing-import]
        from bert_score import BERTScorer
        model = _bertscore_model()
        _bert = BERTScorer(model_type=model, lang="en", rescale_with_baseline=False)
    _, _, f = _bert.score([pred] * len(refs), refs)
    return float(f.max())


def _bertscore_model() -> str:
    try:
        import yaml
        root = Path(__file__).resolve().parents[2]
        with open(root / "configs" / "experiment.yaml", encoding="utf-8") as fh:
            return yaml.safe_load(fh).get("bertscore_model", "roberta-large")
    except Exception:
        return "roberta-large"


def score_sum(pred: str, ref) -> dict:
    refs = _as_list(ref)
    return {
        "rouge_l": round(_rouge_l(pred, refs), 4),
        "bertscore": round(_bertscore_f1(pred, refs), 4),
    }