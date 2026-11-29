"""REQ-VICTRIS-9552-V10: Victris v10 Scale-Invariant Predictive Regret Matching+ (IR-PRM+), Alternating Regret Matching (RVU), Online Conformal Episodic Agent (OCEA), CompCRC/Randomized-CRC, and 10-generation Conformal Elo auditor."""

from __future__ import annotations

import os
from pathlib import Path
import sys

os.environ["PYTHONUNBUFFERED"] = "1"
sys.path[:0] = [
    str(Path(__file__).resolve().parents[2] / "python"),
    str(Path(__file__).resolve().parents[2]),
]

from carnot.victris.alternating_prm import main  # noqa: E402

MODEL_SPECS: list[dict[str, object]] = []

if __name__ == "__main__":
    raise SystemExit(main())
