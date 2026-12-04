#!/usr/bin/env python3
"""REQ-REPORT-9801-GATES: expose the no-model sealed audit through a direct CLI."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.prospective_decision_audit_9801 import main

if __name__ == "__main__":
    raise SystemExit(main())
