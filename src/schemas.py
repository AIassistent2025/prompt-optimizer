"""Pydantic schemas for prompt-optimizer."""

from pydantic import BaseModel, Field


class TestCase(BaseModel):
    input: str
    expected_output: str


class OptimizationTask(BaseModel):
    task_description: str
    test_cases: list[TestCase] = Field(..., min_length=1)
    iterations: int = Field(default=3, ge=1, le=10)
    strategies: list[str] | None = None  # None = all strategies

    model_config = {"json_schema_extra": {"example": {
        "task_description": "Answer the math question with just the number.",
        "test_cases": [
            {"input": "What is 6 * 7?", "expected_output": "42"},
            {"input": "What is 10 + 15?", "expected_output": "25"},
        ],
        "iterations": 3,
    }}}


class MetricScores(BaseModel):
    exact_match: float
    contains_match: float
    token_f1: float
    rouge_l: float
    semantic_sim: float
    overall: float


class PromptVersion(BaseModel):
    version_id: str
    prompt_text: str
    strategy: str
    iteration: int
    scores: MetricScores
    predictions: list[str]


class OptimizationResult(BaseModel):
    run_id: str
    task_description: str
    best_prompt: PromptVersion
    all_versions: list[PromptVersion]
    iterations_run: int
    improvement: float


class RunSummary(BaseModel):
    run_id: str
    task_description: str
    best_score: float
    versions_tried: int
    iterations_run: int
    created_at: str


class HealthResponse(BaseModel):
    status: str
    model: str
    strategies_available: int
