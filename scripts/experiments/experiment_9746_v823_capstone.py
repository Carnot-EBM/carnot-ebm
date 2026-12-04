"""REQ-REPORT-9746-PUBLICATION: reconcile V823 without loading a model."""

from pathlib import Path
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "python")]
from carnot.reporting.v823_capstone import main

MODEL_SPECS: list[dict[str, str]] = []

if __name__ == "__main__":
    raise SystemExit(main())
