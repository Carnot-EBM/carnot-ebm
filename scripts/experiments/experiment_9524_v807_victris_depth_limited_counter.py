"""REQ-VICTRIS-9524-V807: Victris v8 depth-limited matrix-valued counter-strategy leaf evaluator, Gate-Localized Conformal Prediction (GLCP), corrupted-feedback OCP, vectorized matrix CFR+, and 8-generation Conformal Elo auditor."""

from __future__ import annotations

import os
from pathlib import Path
import sys

os.environ["PYTHONUNBUFFERED"] = "1"
sys.path[:0] = [
    str(Path(__file__).resolve().parents[2] / "python"),
    str(Path(__file__).resolve().parents[2]),
]

from carnot.victris.depth_limited_counter import main  # noqa: E402

MODEL_SPECS: list[dict[str, object]] = []

if __name__ == "__main__":
    raise SystemExit(main())
