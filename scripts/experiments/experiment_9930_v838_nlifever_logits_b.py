#!/usr/bin/env python3
"""REQ-REPORT-9930-PUBLISH: use one implementation for live collection and CPU replay."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.nlifever_logits_b_9930 import main

if __name__ == "__main__":
    raise SystemExit(main())
