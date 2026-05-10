"""Evaluates a prompt candidate against a set of test cases."""

import uuid

from src.generator import PromptCandidate
from src.llm import LLMProtocol
from src.metrics import compute_score
from src.schemas import MetricScores
from src.schemas import PromptVersion, TestCase


def evaluate_candidate(
    candidate: PromptCandidate,
    test_cases: list[TestCase],
    llm: LLMProtocol,
    iteration: int = 0,
) -> PromptVersion:
    predictions: list[str] = []
    all_metric_dicts: list[dict] = []
    total_score = 0.0

    for case in test_cases:
        full_prompt = f"{candidate.prompt_text}\n\nInput: {case.input}"
        prediction = llm.complete(full_prompt)
        predictions.append(prediction)

        score, metrics = compute_score(prediction, case.expected_output)
        total_score += score
        all_metric_dicts.append(metrics)

    n = len(test_cases)
    avg = {
        k: sum(d[k] for d in all_metric_dicts) / n
        for k in all_metric_dicts[0]
    }
    overall = total_score / n

    return PromptVersion(
        version_id=str(uuid.uuid4())[:8],
        prompt_text=candidate.prompt_text,
        strategy=candidate.strategy,
        iteration=iteration,
        scores=MetricScores(
            exact_match=avg["exact_match"],
            contains_match=avg["contains_match"],
            token_f1=avg["token_f1"],
            rouge_l=avg["rouge_l"],
            semantic_sim=avg["semantic_sim"],
            overall=overall,
        ),
        predictions=predictions,
    )
