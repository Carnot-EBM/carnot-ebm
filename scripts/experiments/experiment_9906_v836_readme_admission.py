#!/usr/bin/env python3
"""REQ-REPORT-9906-PUBLICATION: admit and replay without a model or labels."""

from pathlib import Path
import sys

MODEL_SPECS: list[dict[str, str]] = []
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

if __name__ == "__main__":
    from carnot.reporting.readme_admission_9906 import main

    raise SystemExit(main())
