"""Smoke tests for Phase 0 setup."""

from __future__ import annotations

from yubi_bonds import __version__
from yubi_bonds.cli import main
from yubi_bonds.status import OK, is_error


def test_version_and_status() -> None:
    assert __version__ == "0.1.0"
    assert not is_error(OK)
    assert main(["--version"]) == 0
