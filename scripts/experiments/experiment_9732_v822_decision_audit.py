#!/usr/bin/env python3
"""REQ-REPORT-9732-V822: audit cached static, online and secondary decision rows."""

from pathlib import Path
import sys

MODEL_SPECS: list[dict[str, str]] = []
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "python"), str(ROOT)]

if __name__ == "__main__":
    from carnot.reporting.decision_audit_runner_v822 import main

    raise SystemExit(main())
