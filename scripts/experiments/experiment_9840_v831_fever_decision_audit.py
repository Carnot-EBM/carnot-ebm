#!/usr/bin/env python3
"""REQ-REPORT-9840-GATES: expose the no-model FEVER audit through a direct CLI."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.fever_decision_audit_9840 import main

if __name__ == "__main__":
    raise SystemExit(main())
