"""Shared pytest fixtures and Hypothesis profiles for yubi_bonds."""

from __future__ import annotations

from hypothesis import settings

settings.register_profile(
    "yubi_deterministic",
    derandomize=True,
    max_examples=300,
    deadline=None,
)
settings.load_profile("yubi_deterministic")
