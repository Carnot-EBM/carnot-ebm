#!/usr/bin/env python3
"""REQ-REPORT-9893-PUBLICATION: run admission and replay outside the checkout."""

from pathlib import Path
import sys

MODEL_SPECS: list[dict[str, str]] = []
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

if __name__ == "__main__":
    from carnot.reporting.summ_admission_9893 import main

    raise SystemExit(main())
