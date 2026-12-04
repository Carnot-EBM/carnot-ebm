#!/usr/bin/env python3
"""REQ-REPORT-9777-GATES: direct CLI for live collection and authenticated replay."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.halueval_logits_b_9777 import main

if __name__ == "__main__":
    raise SystemExit(main())
