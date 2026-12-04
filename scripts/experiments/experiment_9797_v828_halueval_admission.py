#!/usr/bin/env python3
"""REQ-REPORT-9797-PUBLICATION: bootstrap admission and replay outside the checkout."""

from pathlib import Path
import sys

MODEL_SPECS: list[dict[str, str]] = []
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.halueval_admission_9797 import main

if __name__ == "__main__":
    raise SystemExit(main())
