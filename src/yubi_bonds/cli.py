"""CLI entry point for yubi-bonds."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    """Run the yubi-bonds CLI."""
    parser = argparse.ArgumentParser(
        prog="yubi-bonds",
        description="High-precision deterministic bond pricing engine",
    )
    parser.add_argument("--version", action="store_true", help="Print version and exit")
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.version:
        from yubi_bonds import __version__

        print(f"yubi-bonds {__version__}")
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
