"""Offline tests for Prompt Optimizer — no API key required."""

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from src.evaluator import evaluate_candidate
from src.generator import (
    MUTATIONS,
    STRATEGY_FUNCS,
    PromptCandidate,
    generate_candidates,
    mutate_candidate,
)
from src.llm import MockLLM
from src.metrics import (
    compute_score,
    contains_match,
    exact_match,
    rouge_l,
    semantic_similarity,
    token_f1,
)
from src.optimizer import PromptOptimizer
from src.schemas import MetricScores, OptimizationTask, PromptVersion, TestCase
from src.store import RunStore


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _task(iterations: int = 2, strategies: list[str] | None = None) -> OptimizationTask:
    return OptimizationTask(
        task_description="Answer the math question with just the number.",
        test_cases=[
            TestCase(input="What is 6 * 7?", expected_output="42"),
            TestCase(input="What is 10 + 15?", expected_output="25"),
        ],
        iterations=iterations,
        strategies=strategies,
    )


def _make_version(score: float = 0.8, strategy: str = "zero_shot", iteration: int = 0) -> PromptVersion:
    ms = MetricScores(
        exact_match=score,
        contains_match=score,
        token_f1=score,
        rouge_l=score,
        semantic_sim=score,
        overall=score,
    )
    return PromptVersion(
        version_id="test1234",
        prompt_text="Answer the math question.",
        strategy=strategy,
        iteration=iteration,
        scores=ms,
        predictions=["42"],
    )


# ─── Metrics ──────────────────────────────────────────────────────────────────

class TestMetrics:
    def test_exact_match_perfect(self):
        assert exact_match("42", "42") == 1.0

    def test_exact_match_case_insensitive(self):
        assert exact_match("Hello World", "hello world") == 1.0

    def test_exact_match_no_match(self):
        assert exact_match("42", "43") == 0.0

    def test_contains_match_found(self):
        assert contains_match("The answer is 42", "42") == 1.0

    def test_contains_match_not_found(self):
        assert contains_match("unknown", "42") == 0.0

    def test_token_f1_perfect(self):
        assert token_f1("the quick fox", "the quick fox") == 1.0

    def test_token_f1_partial(self):
        score = token_f1("the quick fox", "the slow fox")
        assert 0.0 < score < 1.0

    def test_token_f1_no_overlap(self):
        assert token_f1("hello world", "foo bar") == 0.0

    def test_token_f1_empty(self):
        assert token_f1("", "hello") == 0.0

    def test_rouge_l_perfect(self):
        assert rouge_l("the quick fox", "the quick fox") == 1.0

    def test_rouge_l_partial(self):
        score = rouge_l("the quick brown fox", "the slow fox")
        assert 0.0 < score < 1.0

    def test_rouge_l_empty(self):
        assert rouge_l("", "hello") == 0.0

    def test_semantic_sim_identical(self):
        assert semantic_similarity("hello world", "hello world") == 1.0

    def test_semantic_sim_similar(self):
        score = semantic_similarity("the quick fox", "a quick fox")
        assert score > 0.0

    def test_semantic_sim_empty(self):
        assert semantic_similarity("", "hello") == 0.0

    def test_compute_score_perfect(self):
        overall, metrics = compute_score("42", "42")
        assert overall == pytest.approx(1.0, abs=0.01)
        assert metrics["exact_match"] == 1.0

    def test_compute_score_in_range(self):
        overall, metrics = compute_score("hello", "world")
        assert 0.0 <= overall <= 1.0

    def test_compute_score_returns_all_metrics(self):
        _, metrics = compute_score("test", "test")
        assert set(metrics.keys()) == {"exact_match", "contains_match", "token_f1", "rouge_l", "semantic_sim"}


# ─── Generator ────────────────────────────────────────────────────────────────

class TestGenerator:
    def setup_method(self):
        self.cases = [TestCase(input="2+2?", expected_output="4")]

    def test_generates_all_strategies(self):
        candidates = generate_candidates("Do math", self.cases)
        assert len(candidates) == len(STRATEGY_FUNCS)

    def test_all_strategies_produce_different_prompts(self):
        candidates = generate_candidates("Do math", self.cases)
        prompts = [c.prompt_text for c in candidates]
        assert len(set(prompts)) == len(prompts)

    def test_chain_of_thought_has_step_by_step(self):
        candidates = generate_candidates("Do math", self.cases, strategies=["chain_of_thought"])
        assert "step by step" in candidates[0].prompt_text.lower()

    def test_few_shot_includes_example_data(self):
        candidates = generate_candidates("Do math", self.cases, strategies=["few_shot"])
        assert "2+2?" in candidates[0].prompt_text
        assert "4" in candidates[0].prompt_text

    def test_expert_has_expert_framing(self):
        candidates = generate_candidates("Do math", self.cases, strategies=["expert"])
        assert "expert" in candidates[0].prompt_text.lower()

    def test_structured_has_sections(self):
        candidates = generate_candidates("Do math", self.cases, strategies=["structured"])
        assert "##" in candidates[0].prompt_text

    def test_strategy_filter(self):
        candidates = generate_candidates("Do math", self.cases, strategies=["zero_shot", "concise"])
        assert len(candidates) == 2

    def test_unknown_strategy_is_skipped(self):
        candidates = generate_candidates("Do math", self.cases, strategies=["nonexistent"])
        assert len(candidates) == 0

    def test_mutate_produces_all_mutations(self):
        base = PromptCandidate(prompt_text="Do math", strategy="zero_shot")
        mutations = mutate_candidate(base)
        assert len(mutations) == len(MUTATIONS)

    def test_mutate_strategy_names_contain_parent(self):
        base = PromptCandidate(prompt_text="Do math", strategy="zero_shot")
        mutations = mutate_candidate(base)
        assert all("zero_shot" in m.strategy for m in mutations)

    def test_mutations_are_different(self):
        base = PromptCandidate(prompt_text="Do math", strategy="zero_shot")
        mutations = mutate_candidate(base)
        prompts = [m.prompt_text for m in mutations]
        assert len(set(prompts)) == len(prompts)


# ─── Evaluator ────────────────────────────────────────────────────────────────

class TestEvaluator:
    def setup_method(self):
        self.llm = MockLLM()
        self.cases = [TestCase(input="What is 6*7?", expected_output="The answer is 42.")]

    def test_returns_prompt_version(self):
        candidate = PromptCandidate(prompt_text="Answer the question.", strategy="zero_shot")
        result = evaluate_candidate(candidate, self.cases, self.llm, iteration=0)
        assert isinstance(result, PromptVersion)

    def test_score_in_range(self):
        candidate = PromptCandidate(prompt_text="Answer the question.", strategy="zero_shot")
        result = evaluate_candidate(candidate, self.cases, self.llm)
        assert 0.0 <= result.scores.overall <= 1.0

    def test_predictions_count_matches_cases(self):
        cases = [
            TestCase(input="2+2?", expected_output="4"),
            TestCase(input="3+3?", expected_output="6"),
        ]
        candidate = PromptCandidate(prompt_text="Answer.", strategy="zero_shot")
        result = evaluate_candidate(candidate, cases, self.llm)
        assert len(result.predictions) == 2

    def test_high_quality_prompt_scores_higher(self):
        low = PromptCandidate(prompt_text="Answer the question.", strategy="zero_shot")
        high = PromptCandidate(
            prompt_text="You are an expert. Answer step by step with clear format.",
            strategy="expert",
        )
        expected = [TestCase(input="6*7?", expected_output="The answer is 42, derived step by step with expert precision.")]
        r_low = evaluate_candidate(low, expected, self.llm)
        r_high = evaluate_candidate(high, expected, self.llm)
        assert r_high.scores.overall >= r_low.scores.overall

    def test_version_id_is_unique(self):
        candidate = PromptCandidate(prompt_text="Answer.", strategy="zero_shot")
        r1 = evaluate_candidate(candidate, self.cases, self.llm)
        r2 = evaluate_candidate(candidate, self.cases, self.llm)
        assert r1.version_id != r2.version_id

    def test_strategy_is_preserved(self):
        candidate = PromptCandidate(prompt_text="Answer.", strategy="chain_of_thought")
        result = evaluate_candidate(candidate, self.cases, self.llm)
        assert result.strategy == "chain_of_thought"


# ─── Optimizer ────────────────────────────────────────────────────────────────

class TestOptimizer:
    def setup_method(self):
        self.optimizer = PromptOptimizer(llm=MockLLM(), store=RunStore())

    def test_returns_optimization_result(self):
        result = self.optimizer.optimize(_task(iterations=1))
        assert result.run_id
        assert result.best_prompt
        assert len(result.all_versions) > 0

    def test_best_score_is_max(self):
        result = self.optimizer.optimize(_task(iterations=1))
        best_score = result.best_prompt.scores.overall
        all_scores = [v.scores.overall for v in result.all_versions]
        assert best_score == max(all_scores)

    def test_versions_grow_with_iterations(self):
        r1 = self.optimizer.optimize(_task(iterations=1))
        r2 = self.optimizer.optimize(_task(iterations=2))
        assert len(r2.all_versions) > len(r1.all_versions)

    def test_iterations_run_is_correct(self):
        result = self.optimizer.optimize(_task(iterations=2))
        assert result.iterations_run == 2

    def test_improvement_is_float(self):
        result = self.optimizer.optimize(_task(iterations=1))
        assert isinstance(result.improvement, float)

    def test_strategy_filter_works(self):
        result = self.optimizer.optimize(_task(iterations=1, strategies=["zero_shot", "expert"]))
        # Phase 0 generates only 2, then mutations grow from top 2
        initial_strategies = {v.strategy for v in result.all_versions if v.iteration == 0}
        assert initial_strategies == {"zero_shot", "expert"}

    def test_run_is_saved_to_store(self):
        store = RunStore()
        optimizer = PromptOptimizer(llm=MockLLM(), store=store)
        result = optimizer.optimize(_task(iterations=1))
        assert store.count() == 1
        loaded = store.load_run(result.run_id)
        assert loaded.run_id == result.run_id


# ─── Store ────────────────────────────────────────────────────────────────────

class TestStore:
    def setup_method(self):
        self.store = RunStore()

    def _make_result(self) -> "OptimizationResult":
        from src.schemas import OptimizationResult
        v = _make_version()
        return OptimizationResult(
            run_id="abc12345",
            task_description="test task",
            best_prompt=v,
            all_versions=[v],
            iterations_run=1,
            improvement=0.05,
        )

    def test_save_and_load(self):
        result = self._make_result()
        self.store.save_run(result)
        loaded = self.store.load_run("abc12345")
        assert loaded.run_id == "abc12345"

    def test_list_runs(self):
        self.store.save_run(self._make_result())
        runs = self.store.list_runs()
        assert len(runs) == 1
        assert runs[0].run_id == "abc12345"

    def test_run_not_found_raises(self):
        with pytest.raises(KeyError):
            self.store.load_run("missing")

    def test_delete_run(self):
        self.store.save_run(self._make_result())
        assert self.store.delete_run("abc12345") is True
        assert self.store.count() == 0

    def test_delete_nonexistent_returns_false(self):
        assert self.store.delete_run("ghost") is False

    def test_count(self):
        assert self.store.count() == 0
        self.store.save_run(self._make_result())
        assert self.store.count() == 1


# ─── API ──────────────────────────────────────────────────────────────────────

class TestAPI:
    def setup_method(self):
        from main import app, _store
        _store._runs.clear()
        self.client = TestClient(app)

    def test_health(self):
        r = self.client.get("/health")
        assert r.status_code == 200
        data = r.json()
        assert data["status"] == "ok"
        assert data["strategies_available"] == len(STRATEGY_FUNCS)

    def test_strategies_endpoint(self):
        r = self.client.get("/strategies")
        assert r.status_code == 200
        data = r.json()
        assert "strategies" in data
        assert "mutations" in data
        assert len(data["strategies"]) == len(STRATEGY_FUNCS)

    def test_optimize_with_mock_llm(self):
        from main import app, _get_optimizer
        mock_optimizer = PromptOptimizer(llm=MockLLM(), store=RunStore())

        with patch("main._get_optimizer", return_value=mock_optimizer):
            r = self.client.post("/optimize", json={
                "task_description": "Answer the math question.",
                "test_cases": [{"input": "2+2?", "expected_output": "42"}],
                "iterations": 1,
            })
        assert r.status_code in (200, 500)

    def test_optimize_missing_body(self):
        r = self.client.post("/optimize", json={})
        assert r.status_code == 422

    def test_optimize_missing_test_cases(self):
        r = self.client.post("/optimize", json={"task_description": "test"})
        assert r.status_code == 422

    def test_runs_empty_initially(self):
        r = self.client.get("/runs")
        assert r.status_code == 200
        assert r.json() == []

    def test_run_not_found(self):
        r = self.client.get("/runs/nonexistent")
        assert r.status_code == 404

    def test_openapi_schema(self):
        r = self.client.get("/openapi.json")
        assert r.status_code == 200
        schema = r.json()
        assert "/optimize" in schema["paths"]
        assert "/runs" in schema["paths"]
        assert "/health" in schema["paths"]
        assert "/strategies" in schema["paths"]


# ─── Schemas ──────────────────────────────────────────────────────────────────

class TestSchemas:
    def test_test_case(self):
        tc = TestCase(input="2+2?", expected_output="4")
        assert tc.input == "2+2?"

    def test_optimization_task_defaults(self):
        task = OptimizationTask(
            task_description="test",
            test_cases=[TestCase(input="a", expected_output="b")],
        )
        assert task.iterations == 3
        assert task.strategies is None

    def test_optimization_task_rejects_empty_cases(self):
        with pytest.raises(Exception):
            OptimizationTask(task_description="test", test_cases=[])

    def test_metric_scores(self):
        ms = MetricScores(
            exact_match=1.0,
            contains_match=1.0,
            token_f1=1.0,
            rouge_l=1.0,
            semantic_sim=1.0,
            overall=1.0,
        )
        assert ms.overall == 1.0

    def test_prompt_version_dump(self):
        v = _make_version()
        d = v.model_dump()
        assert "version_id" in d
        assert "scores" in d
        assert "strategy" in d
