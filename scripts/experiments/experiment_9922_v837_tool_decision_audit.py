#!/usr/bin/env python3
"""REQ-REPORT-9922-GATES: direct no-model tool-output audit CLI."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.tool_decision_audit_9922 import main

if __name__ == "__main__":
    raise SystemExit(main())
