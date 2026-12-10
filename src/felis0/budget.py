"""Persistent rollout accounting for the authorized recovery continuation."""

import json
from pathlib import Path
import time
from contextlib import contextmanager


class ExperimentBudget:
    """Reserve before work; count interruptions conservatively on resume."""

    LIMITS = {"gate_a": 6, "diagnostic": 16, "search": 80, "confirmation": 12}
    WALL_SECONDS = 600.0
    INITIAL_COUNTS = {"gate_a": 1, "diagnostic": 3, "search": 0, "confirmation": 0}

    def __init__(self, path: Path):
        self.path = path
        if path.exists():
            self.state = json.loads(path.read_text(encoding="utf-8"))
            if self.state.get("schema") != "continuation-600s-v1":
                raise ValueError("Budget is not the authorized continuation ledger")
            if self.state.get("active_since") is not None:
                self.state["elapsed_s"] += max(0.0, time.time() - self.state["active_since"])
                self.state["active_since"] = None
                self._save()
        else:
            self.state = {"schema": "continuation-600s-v1",
                          "counts": self.INITIAL_COUNTS.copy(), "elapsed_s": 0.0,
                          "active_since": None,
                          "prior_wall": "incomplete; separate original allowance not reset"}
            self._save()
        self.LIMITS = self.LIMITS.copy()
        for category in ("search", "confirmation"):
            additional = self.state.get(f"additional_{category}_limit", 0)
            if type(additional) is not int or additional < 0:
                raise ValueError(f"Invalid additional {category} allowance")
            self.LIMITS[category] += additional

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.state, indent=2), encoding="utf-8")
        temporary.replace(self.path)

    def reserve(self, category: str) -> None:
        if category not in self.LIMITS:
            raise ValueError("Unknown evaluation category")
        if self.state["elapsed_s"] >= self.WALL_SECONDS:
            raise RuntimeError("Continuation wall-clock allowance exhausted")
        counts = self.state["counts"]
        if counts[category] >= self.LIMITS[category]:
            raise RuntimeError(f"{category} budget exhausted")
        if category == "gate_a" and counts["diagnostic"] >= self.LIMITS["diagnostic"]:
            raise RuntimeError("diagnostic budget exhausted")
        counts[category] += 1
        if category == "gate_a":
            counts["diagnostic"] += 1
        self._save()

    @contextmanager
    def analysis(self):
        """Charge non-rollout screening time to the shared allowance."""
        if self.state["elapsed_s"] >= self.WALL_SECONDS:
            raise RuntimeError("Continuation wall-clock allowance exhausted")
        self.state["active_since"] = time.time()
        self._save()
        try:
            yield
        finally:
            self.state["elapsed_s"] += max(0.0, time.time() - self.state["active_since"])
            self.state["active_since"] = None
            self._save()

    @contextmanager
    def work(self, category: str):
        self.reserve(category)
        with self.analysis():
            yield
