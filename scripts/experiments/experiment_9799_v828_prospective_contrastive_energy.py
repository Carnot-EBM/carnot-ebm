#!/usr/bin/env python3
"""REQ-REPORT-9799-SEAL: run the frozen-head pipeline from any directory."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.prospective_contrastive_energy_9799 import main

if __name__ == "__main__":
    raise SystemExit(main())
