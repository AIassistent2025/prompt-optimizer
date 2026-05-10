"""Main optimization loop — iteratively improves prompts via generation + mutation."""

import uuid

from src.evaluator import evaluate_candidate
from src.generator import STRATEGY_FUNCS, generate_candidates, mutate_candidate
from src.llm import LLMProtocol
from src.schemas import OptimizationResult, OptimizationTask, PromptVersion
from src.store import RunStore


class PromptOptimizer:
    def __init__(self, llm: LLMProtocol, store: RunStore | None = None):
        self.llm = llm
        self.store = store or RunStore()

    def optimize(self, task: OptimizationTask) -> OptimizationResult:
        run_id = str(uuid.uuid4())[:8]
        all_versions: list[PromptVersion] = []

        # ── Phase 0: generate all strategy candidates ─────────────────────────
        strategies = task.strategies or list(STRATEGY_FUNCS.keys())
        candidates = generate_candidates(task.task_description, task.test_cases, strategies)

        for candidate in candidates:
            version = evaluate_candidate(candidate, task.test_cases, self.llm, iteration=0)
            all_versions.append(version)

        all_versions.sort(key=lambda v: v.scores.overall, reverse=True)
        initial_best = all_versions[0].scores.overall if all_versions else 0.0

        # ── Iterations: mutate top-3, re-evaluate ─────────────────────────────
        for i in range(1, task.iterations + 1):
            top = all_versions[:3]
            new_candidates = []
            for version in top:
                from src.generator import PromptCandidate
                base = PromptCandidate(
                    prompt_text=version.prompt_text,
                    strategy=version.strategy,
                )
                new_candidates.extend(mutate_candidate(base))

            for candidate in new_candidates:
                version = evaluate_candidate(candidate, task.test_cases, self.llm, iteration=i)
                all_versions.append(version)

            all_versions.sort(key=lambda v: v.scores.overall, reverse=True)

        best = all_versions[0]
        improvement = round(best.scores.overall - initial_best, 4)

        result = OptimizationResult(
            run_id=run_id,
            task_description=task.task_description,
            best_prompt=best,
            all_versions=all_versions,
            iterations_run=task.iterations,
            improvement=improvement,
        )

        self.store.save_run(result)
        return result
