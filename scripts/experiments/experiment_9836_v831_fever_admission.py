#!/usr/bin/env python3
"""REQ-REPORT-9836-PUBLICATION: cold replay works without a caller PYTHONPATH."""

from pathlib import Path
import sys

MODEL_SPECS: list[dict[str, str]] = []
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

if __name__ == "__main__":
    from carnot.reporting.fever_admission_9836 import main

    raise SystemExit(main())
