"""REQ-REPORT-9759-PUBLICATION: reconcile V824 with no model loading."""

from pathlib import Path
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "python")]
from carnot.reporting.v824_capstone import main

MODEL_SPECS: list[dict[str, str]] = []

if __name__ == "__main__":
    raise SystemExit(main())
