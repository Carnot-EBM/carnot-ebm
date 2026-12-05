#!/usr/bin/env python3
"""REQ-REPORT-9812-SEAL: run from any directory without importing model weights."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.dialogue_prospective_energy_9812 import main

if __name__ == "__main__":
    raise SystemExit(main())
