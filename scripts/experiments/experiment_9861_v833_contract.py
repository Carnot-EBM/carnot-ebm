#!/usr/bin/env python3
"""REQ-REPORT-9861-GATES: bootstrap imports for replay outside the checkout."""

from pathlib import Path
import sys

MODEL_SPECS: list[dict[str, str]] = []
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

if __name__ == "__main__":
    from carnot.reporting.v833_contract import main

    raise SystemExit(main())
