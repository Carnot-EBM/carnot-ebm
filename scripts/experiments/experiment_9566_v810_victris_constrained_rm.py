"""REQ-VICTRIS-9566-V11: Victris v11 Constrained RM+ KKT dynamics (2510.17067), Scale-Invariant IREG-PRM+ (2510.04407), Nested-Projection OGD (NP-OGD, 2605.21107), Online Conformal Prediction Beyond Feedback (OCPQ, 2608.07139), and 11-generation Conformal Elo auditor."""

from __future__ import annotations

import os
from pathlib import Path
import sys

os.environ["PYTHONUNBUFFERED"] = "1"
sys.path[:0] = [
    str(Path(__file__).resolve().parents[2] / "python"),
    str(Path(__file__).resolve().parents[2]),
]

from carnot.victris.constrained_rm import main  # noqa: E402

MODEL_SPECS: list[dict[str, object]] = []

if __name__ == "__main__":
    raise SystemExit(main())
