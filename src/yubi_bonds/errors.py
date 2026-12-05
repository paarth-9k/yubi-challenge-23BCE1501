"""Typed global exceptions for yubi_bonds.

Row-level validation or solver failures never raise these; they return a
row status from ``yubi_bonds.status``. Only global faults (unreadable input
files, malformed curve definitions, missing system configuration) raise
exceptions from this module.
"""

from __future__ import annotations


class YubiBondsError(Exception):
    """Base exception for global faults in yubi_bonds."""


class InputFileError(YubiBondsError):
    """Raised when an input file cannot be read or parsed."""


class InvalidCurveError(YubiBondsError):
    """Raised when curve inputs are malformed (e.g. duplicate/unsorted tenors)."""


class CalendarLoadError(YubiBondsError):
    """Raised when a calendar JSON file is invalid."""
