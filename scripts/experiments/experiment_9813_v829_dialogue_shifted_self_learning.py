#!/usr/bin/env python3
"""REQ-REPORT-9813-GATES: expose isolated online and recovery worker commands."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.dialogue_shifted_self_learning_9813 import main

if __name__ == "__main__":
    raise SystemExit(main())
