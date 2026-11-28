#!/usr/bin/env python3
"""Exp9507 CLI alias: V806 contract, twenty consumer shards, V780-V805 root isolation, and replay authority."""

from pathlib import Path
import sys

MODEL_SPECS: list[dict[str, str]] = []

ROOT = Path(__file__).resolve().parents[2]
for candidate in [ROOT / "python", ROOT]:
    text = str(candidate)
    if text not in sys.path:
        sys.path.insert(0, text)


if __name__ == "__main__":
    from carnot.reporting.v806_contract import main

    raise SystemExit(main())
