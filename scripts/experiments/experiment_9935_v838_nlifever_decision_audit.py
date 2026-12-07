#!/usr/bin/env python3
"""REQ-NLIFEVER-9935-PUBLISH: expose the sealed audit without loading a generator."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.nlifever_decision_audit_9935 import main

if __name__ == "__main__":
    raise SystemExit(main())
