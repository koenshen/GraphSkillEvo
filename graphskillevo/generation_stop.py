"""Measure progress once per complete generation against its incoming champion."""

from __future__ import annotations

import math
from dataclasses import dataclass


MIN_GENERATIONS = 3
PATIENCE = 2
DELTA = 0.5


@dataclass
class GenerationStopState:
    generation: int = 0
    cusum: float = 0.0
    flat_generations: int = 0


def observe_generation(
    state: GenerationStopState,
    *,
    generation: int,
    total_generations: int,
    rho: float,
    champion_scores: dict[str, float],
    candidates: list[tuple[str, dict[str, float] | None]],
) -> dict:
    """Update a single generation's CUSUM using the strongest observed child.

    A cached decision has no new observations and contributes zero. For fresh
    evaluations the champion is compared only on the child's observed IDs.
    """
    if generation != state.generation + 1 or not 1 <= generation <= total_generations:
        raise ValueError("Expected the next completed generation within the configured budget")
    if not 0 <= rho <= 1 or not candidates or not champion_scores:
        raise ValueError("Expected rho in [0, 1], evaluated children and a complete champion")

    observations = []
    for child_id, scores in candidates:
        if scores is not None and not scores:
            raise ValueError(f"No observed dev answers for {child_id}")
        d = 0
        u = 0
        for key, child in (scores or {}).items():
            parent = champion_scores[key]
            if child not in (0, 1) or parent not in (0, 1):
                raise ValueError(f"Expected binary dev scores on {key}")
            d += int(child) - int(parent)
            u += int(child != parent)
        observations.append({
            "id": child_id, "cached": scores is None, "n": len(scores or {}),
            "d": d, "u": u, "z": d / math.sqrt(u) if u else 0.0,
        })

    max_z = max(item["z"] for item in observations)
    state.generation = generation
    state.cusum = max(0.0, state.cusum + max_z - DELTA)
    state.flat_generations = state.flat_generations + 1 if state.cusum == 0 else 0
    earliest = max(MIN_GENERATIONS, math.ceil(rho * total_generations))
    return {
        "generation": generation, "total_generations": total_generations, "rho": rho,
        "min_generations": MIN_GENERATIONS, "patience": PATIENCE, "delta": DELTA,
        "threshold_generation": earliest, "candidates": observations, "max_z": max_z,
        "cusum": state.cusum, "flat_generations": state.flat_generations,
        "stop": earliest <= generation < total_generations and state.flat_generations >= PATIENCE,
    }
