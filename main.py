"""Prompt Optimizer API — FastAPI application."""

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from src.config import API_HOST, API_PORT, MODEL_NAME
from src.generator import STRATEGY_FUNCS, MUTATIONS
from src.llm import AnthropicLLM
from src.optimizer import PromptOptimizer
from src.schemas import (
    HealthResponse,
    OptimizationResult,
    OptimizationTask,
    RunSummary,
)
from src.store import RunStore

app = FastAPI(
    title="Prompt Optimizer API",
    description=(
        "Automated prompt engineering: iteratively improves prompts using "
        "7 generation strategies, 4 mutation operators, and 5 evaluation metrics."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_store = RunStore()


def _get_optimizer() -> PromptOptimizer:
    return PromptOptimizer(llm=AnthropicLLM(), store=_store)


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health():
    """Health check."""
    return HealthResponse(
        status="ok",
        model=MODEL_NAME,
        strategies_available=len(STRATEGY_FUNCS),
    )


@app.get("/strategies", tags=["Optimizer"])
async def list_strategies():
    """List available prompt generation strategies and mutation operators."""
    return {
        "strategies": list(STRATEGY_FUNCS.keys()),
        "mutations": list(MUTATIONS.keys()),
    }


@app.post("/optimize", response_model=OptimizationResult, tags=["Optimizer"])
async def optimize(task: OptimizationTask):
    """Run prompt optimization.

    Generates candidates across all strategies, evaluates each against your
    test cases using 5 metrics (exact match, contains, token F1, ROUGE-L,
    semantic similarity), then iteratively mutates the top performers.
    Returns the best prompt and full version history.
    """
    try:
        optimizer = _get_optimizer()
        return optimizer.optimize(task)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/runs", response_model=list[RunSummary], tags=["Runs"])
async def list_runs():
    """List all optimization runs."""
    return _store.list_runs()


@app.get("/runs/{run_id}", response_model=OptimizationResult, tags=["Runs"])
async def get_run(run_id: str):
    """Get a specific optimization run by ID."""
    try:
        return _store.load_run(run_id)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")


@app.delete("/runs/{run_id}", tags=["Runs"])
async def delete_run(run_id: str):
    """Delete an optimization run."""
    if not _store.delete_run(run_id):
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found")
    return {"deleted": run_id}


if __name__ == "__main__":
    uvicorn.run("main:app", host=API_HOST, port=API_PORT, reload=True)
