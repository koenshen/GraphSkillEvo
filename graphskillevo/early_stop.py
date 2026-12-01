"""Observed SearchQA dev scores and exact bounds for population screening."""
from __future__ import annotations

import math
from dataclasses import dataclass


def _hard(row: dict) -> int:
    value = row["hard"]
    if value not in (0, 1):
        raise ValueError(f"Expected binary dev EM for {row['id']!r}, got {value!r}")
    return int(value)


class DevHistory:
    """Mean EM per item across distinct evaluations; Python's stable sort breaks ties."""

    def __init__(self) -> None:
        self.counts: dict[str, tuple[int, int]] = {}

    def observe(self, rows: list[dict]) -> None:
        for row in rows:
            key = str(row["id"])
            correct, observed = self.counts.get(key, (0, 0))
            self.counts[key] = (correct + _hard(row), observed + 1)

    def order(self, items: list[dict]) -> list[dict]:
        def difficulty(item: dict) -> float:
            correct, observed = self.counts.get(str(item["id"]), (0, 1))
            return correct / observed

        return sorted(items, key=difficulty)


@dataclass
class ScreenedValidation:
    rows: list[dict]
    n_total: int
    cutoff_count: int
    correct_count: int
    out_dir: str
    soft: float | None = None

    @property
    def n_observed(self) -> int:
        return len(self.rows)

    @property
    def complete(self) -> bool:
        return self.n_observed == self.n_total

    @property
    def upper_count(self) -> int:
        return self.correct_count + self.n_total - self.n_observed

    @property
    def hard(self) -> float | None:
        return self.correct_count / self.n_total if self.complete else None

    def to_record(self) -> dict:
        return {
            "hard": self.hard, "soft": self.soft, "n": self.n_observed,
            "out_dir": self.out_dir, "examples": [], "reflection_context": "",
            "complete": self.complete, "n_observed": self.n_observed,
            "n_total": self.n_total, "correct_count": self.correct_count,
            "upper_count": self.upper_count, "cutoff_count": self.cutoff_count,
        }

    def add_batch(self, requested: list[dict], returned: list[dict]) -> None:
        """Reorder concurrent results by requested ID. A missing result is never a wrong answer."""
        by_id = {str(row["id"]): row for row in returned}
        keys = [str(item["id"]) for item in requested]
        if len(returned) != len(keys) or set(by_id) != set(keys):
            raise ValueError(f"Dev batch results do not match the requested IDs in {self.out_dir}")
        rows = [by_id[key] for key in keys]
        for row in rows:
            if not math.isfinite(row["soft"]) or not 0 <= row["soft"] <= 1:
                raise ValueError(f"Invalid soft dev score for {row['id']!r}")
        self.correct_count += sum(_hard(row) for row in rows)
        self.rows.extend(rows)
