#!/usr/bin/env python3
"""REQ-REPORT-9896-GATES: direct no-model summarization audit CLI."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.summ_decision_audit_9896 import main

if __name__ == "__main__":
    raise SystemExit(main())
