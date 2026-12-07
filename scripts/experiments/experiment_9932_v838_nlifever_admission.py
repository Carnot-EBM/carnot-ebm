#!/usr/bin/env python3
"""REQ-REPORT-9932-PUBLICATION: admit frozen evidence with no model or labels."""

from pathlib import Path
import sys

MODEL_SPECS: list[dict[str, str]] = []
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

if __name__ == "__main__":
    from carnot.reporting.nlifever_admission_9932 import main

    raise SystemExit(main())
