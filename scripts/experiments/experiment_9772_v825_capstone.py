"""REQ-REPORT-9772-GATES: expose CPU reconciliation without loading a model."""

from pathlib import Path
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "python")]
from carnot.reporting.v825_capstone_9772 import main

MODEL_SPECS: list[dict[str, str]] = []

if __name__ == "__main__":
    raise SystemExit(main())
