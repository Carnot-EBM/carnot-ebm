#!/usr/bin/env python3
"""REQ-ACL-9983-5: same implementation for live GPU collection and cold CPU replay."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from carnot.reporting.acl_logits_a_9983 import main

if __name__ == "__main__":
    raise SystemExit(main())
