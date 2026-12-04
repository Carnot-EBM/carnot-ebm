#!/usr/bin/env python3
"""REQ-REPORT-9757-GATES-4: expose the one-shot no-model audit runner."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.prospective_audit_v824 import main

if __name__ == "__main__":
    raise SystemExit(main())
