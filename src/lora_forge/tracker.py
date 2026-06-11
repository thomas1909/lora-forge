"""File-based experiment tracking (W&B/MLflow-compatible shape, zero infra).
Each run = one JSON file: params, metric history, selected checkpoint."""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

from pydantic import BaseModel, Field


class RunRecord(BaseModel):
    run_id: str
    name: str
    params: dict = Field(default_factory=dict)
    metrics: dict[str, list[tuple[int, float]]] = Field(default_factory=dict)
    best_checkpoint: str = ""
    status: str = "running"
    started_at: float = Field(default_factory=time.time)


class Tracker:
    def __init__(self, runs_dir: str | Path = "runs"):
        self.runs_dir = Path(runs_dir)
        self.runs_dir.mkdir(parents=True, exist_ok=True)

    def start_run(self, name: str, params: dict) -> RunRecord:
        run = RunRecord(run_id=uuid.uuid4().hex[:10], name=name, params=params)
        self._save(run)
        return run

    def log_metric(self, run: RunRecord, key: str, step: int, value: float) -> None:
        run.metrics.setdefault(key, []).append((step, value))
        self._save(run)

    def finish(self, run: RunRecord, best_checkpoint: str = "") -> None:
        run.status = "finished"
        run.best_checkpoint = best_checkpoint
        self._save(run)

    def _save(self, run: RunRecord) -> None:
        path = self.runs_dir / f"{run.run_id}.json"
        path.write_text(run.model_dump_json(indent=2), encoding="utf-8")

    def load_all(self) -> list[RunRecord]:
        return [RunRecord.model_validate(json.loads(p.read_text(encoding="utf-8")))
                for p in sorted(self.runs_dir.glob("*.json"))]

    def comparison_table(self, metric: str = "val_loss") -> list[dict]:
        """Sweep summary: final value of `metric` per run, best first (lower=better)."""
        rows = []
        for run in self.load_all():
            history = run.metrics.get(metric, [])
            final = history[-1][1] if history else None
            rows.append({"run": run.name, "params": run.params,
                         metric: final, "status": run.status})
        return sorted(rows, key=lambda r: (r[metric] is None, r[metric]))
