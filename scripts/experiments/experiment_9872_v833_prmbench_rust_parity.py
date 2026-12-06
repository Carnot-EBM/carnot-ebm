#!/usr/bin/env python3
"""REQ-REPORT-9872-GATES: run the standalone parity experiment from any directory."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.prmbench_rust_parity_9872 import main

if __name__ == "__main__":
    raise SystemExit(main())
