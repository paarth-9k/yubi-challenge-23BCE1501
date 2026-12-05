"""Entry point for ``python -m yubi_bonds``."""

from __future__ import annotations

import sys

from yubi_bonds.cli import main

if __name__ == "__main__":
    sys.exit(main())
