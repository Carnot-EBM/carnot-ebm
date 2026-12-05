#!/usr/bin/env python3
"""REQ-REPORT-9838-SEAL: run FEVER calibration or cold replay without loading a model."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.fever_prospective_energy_9838 import main

if __name__ == "__main__":
    raise SystemExit(main())
