"""Result containers for pricing, risk measures, and yield solving."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class PriceResult:
    """Vectorised pricing outputs per 100 face value."""

    dirty: NDArray[np.float64]
    clean: NDArray[np.float64]
    accrued: NDArray[np.float64]
    status: NDArray[np.int8]


@dataclass(frozen=True)
class RiskResult:
    """Vectorised analytic risk measures."""

    macaulay: NDArray[np.float64]
    modified: NDArray[np.float64]
    dv01: NDArray[np.float64]
    convexity: NDArray[np.float64]
    status: NDArray[np.int8]


@dataclass(frozen=True)
class SolveResult:
    """Vectorised yield solver outputs."""

    yield_val: NDArray[np.float64]
    iters: NDArray[np.int32]
    status: NDArray[np.int8]
    messages: tuple[str, ...]
