"""Evaluation metrics for prompt scoring."""

import re

from rouge_score import rouge_scorer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DEFAULT_WEIGHTS = {
    "exact_match": 0.30,
    "contains_match": 0.20,
    "token_f1": 0.20,
    "rouge_l": 0.20,
    "semantic_sim": 0.10,
}

_rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", text.lower())


def exact_match(prediction: str, expected: str) -> float:
    return 1.0 if prediction.strip().lower() == expected.strip().lower() else 0.0


def contains_match(prediction: str, expected: str) -> float:
    return 1.0 if expected.strip().lower() in prediction.strip().lower() else 0.0


def token_f1(prediction: str, expected: str) -> float:
    pred_toks = _tokenize(prediction)
    exp_toks = _tokenize(expected)
    if not pred_toks or not exp_toks:
        return 0.0
    pred_set = set(pred_toks)
    exp_set = set(exp_toks)
    common = pred_set & exp_set
    if not common:
        return 0.0
    precision = len(common) / len(pred_set)
    recall = len(common) / len(exp_set)
    return 2 * precision * recall / (precision + recall)


def rouge_l(prediction: str, expected: str) -> float:
    if not prediction.strip() or not expected.strip():
        return 0.0
    scores = _rouge.score(expected, prediction)
    return scores["rougeL"].fmeasure


def semantic_similarity(prediction: str, expected: str) -> float:
    if not prediction.strip() or not expected.strip():
        return 0.0
    if prediction.strip().lower() == expected.strip().lower():
        return 1.0
    try:
        vec = TfidfVectorizer(min_df=1).fit_transform([prediction, expected])
        return float(cosine_similarity(vec[0], vec[1])[0][0])
    except Exception:
        return 0.0


def compute_score(
    prediction: str,
    expected: str,
    weights: dict[str, float] | None = None,
) -> tuple[float, dict[str, float]]:
    w = weights or DEFAULT_WEIGHTS
    scores = {
        "exact_match": exact_match(prediction, expected),
        "contains_match": contains_match(prediction, expected),
        "token_f1": token_f1(prediction, expected),
        "rouge_l": rouge_l(prediction, expected),
        "semantic_sim": semantic_similarity(prediction, expected),
    }
    overall = sum(scores[k] * w.get(k, 0.0) for k in scores)
    return overall, scores
