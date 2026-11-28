#!/usr/bin/env python3
"""Exp9311 CLI: V792 contract, fourteen consumer shards, V791 root isolation, and replay authority."""

from pathlib import Path
import sys

MODEL_SPECS: list[dict[str, str]] = []

ROOT = Path(__file__).resolve().parents[2]
for candidate in [ROOT / "python", ROOT]:
    text = str(candidate)
    if text not in sys.path:
        sys.path.insert(0, text)


if __name__ == "__main__":
    from carnot.reporting.v792_contract import main

    raise SystemExit(main())
