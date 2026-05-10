"""In-memory run store with optional JSON persistence."""

import json
import os
from datetime import datetime, timezone

from src.schemas import OptimizationResult, RunSummary


class RunStore:
    def __init__(self, persist_path: str | None = None):
        self._runs: dict[str, dict] = {}
        self.persist_path = persist_path
        if persist_path and os.path.exists(persist_path):
            self._load()

    def save_run(self, result: OptimizationResult) -> None:
        self._runs[result.run_id] = {
            "result": result.model_dump(),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        if self.persist_path:
            self._flush()

    def load_run(self, run_id: str) -> OptimizationResult:
        entry = self._runs.get(run_id)
        if not entry:
            raise KeyError(f"Run '{run_id}' not found")
        return OptimizationResult(**entry["result"])

    def list_runs(self) -> list[RunSummary]:
        summaries = []
        for run_id, entry in self._runs.items():
            r = entry["result"]
            summaries.append(RunSummary(
                run_id=run_id,
                task_description=r["task_description"],
                best_score=r["best_prompt"]["scores"]["overall"],
                versions_tried=len(r["all_versions"]),
                iterations_run=r["iterations_run"],
                created_at=entry["created_at"],
            ))
        return summaries

    def delete_run(self, run_id: str) -> bool:
        if run_id in self._runs:
            del self._runs[run_id]
            if self.persist_path:
                self._flush()
            return True
        return False

    def count(self) -> int:
        return len(self._runs)

    def _flush(self) -> None:
        with open(self.persist_path, "w") as f:
            json.dump(self._runs, f, indent=2)

    def _load(self) -> None:
        with open(self.persist_path) as f:
            self._runs = json.load(f)
