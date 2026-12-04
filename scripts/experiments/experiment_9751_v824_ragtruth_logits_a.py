#!/usr/bin/env python3
"""REQ-REPORT-9751-GATES: standalone live collection and authenticated cold replay."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.ragtruth_logits_a_v824 import main

if __name__ == "__main__":
    raise SystemExit(main())
