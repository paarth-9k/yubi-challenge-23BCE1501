"""Global configuration constants for yubi_bonds."""

from __future__ import annotations

from decimal import Decimal

# Chunk size chosen so each chunk's working set fits comfortably in L2 cache.
DEFAULT_CHUNK_SIZE: int = 65_536

# Flow-count bucket widths used to pad CashflowBatch arrays [width, rows].
FLOW_BUCKETS: tuple[int, ...] = (4, 8, 16, 32, 64, 128, 256)

# Serialisation rounding policy (ADR-008): ROUND_HALF_EVEN at output boundary only.
PRICE_DECIMALS: int = 6
YIELD_DECIMALS: int = 10
RISK_DECIMALS: int = 8

# Reference engine Decimal precision.
REFERENCE_DECIMAL_PREC: int = 50

# Standard face value per unit.
STANDARD_FACE: Decimal = Decimal("100")

# Default fixed valuation date for deterministic demo runs.
DEFAULT_DEMO_VALUATION_DATE: str = "2026-12-04"
DEFAULT_DEMO_SEED: int = 20261205
DEFAULT_DEMO_PORTFOLIO_SIZE: int = 50_000
