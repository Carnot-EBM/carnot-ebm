#!/usr/bin/env python3
"""REQ-REPORT-9911-GATES: run frozen README parity from any working directory."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.readme_rust_parity_9911 import main

if __name__ == "__main__":
    raise SystemExit(main())
