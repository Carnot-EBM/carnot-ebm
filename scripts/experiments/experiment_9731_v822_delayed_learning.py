#!/usr/bin/env python3
"""REQ-REPORT-9731-V822: measure frozen cached-feature learning without an LLM."""

from pathlib import Path
import sys

MODEL_SPECS: list[dict[str, str]] = []
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "python"), str(ROOT)]

if __name__ == "__main__":
    from carnot.reporting.delayed_learning_runner_v822 import main

    raise SystemExit(main())
