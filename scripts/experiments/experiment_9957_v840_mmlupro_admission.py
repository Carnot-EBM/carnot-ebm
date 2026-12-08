#!/usr/bin/env python3
"""REQ-REPORT-9957-PUBLICATION: admit frozen logits with no labels or model load."""

from pathlib import Path
import sys

MODEL_SPECS: list[dict[str, str]] = []
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

if __name__ == "__main__":
    from carnot.reporting.mmlupro_admission_9957 import main

    raise SystemExit(main())
