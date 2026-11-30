"""REQ-VICTRIS-9580-V811: Victris v12 Optimal Alternating Regret OLO/OCO learner (2608.24731), Pooled Cost Projection energy-weighted conformal controller (PCP, OpenReview 2026), Audit-Certified Conformal Routing (ACR, OpenReview 2026), and 12-generation Conformal Elo auditor."""

from __future__ import annotations

import os
from pathlib import Path
import sys

os.environ["PYTHONUNBUFFERED"] = "1"
sys.path[:0] = [
    str(Path(__file__).resolve().parents[2] / "python"),
    str(Path(__file__).resolve().parents[2]),
]

from carnot.victris.optimal_alt_regret import main  # noqa: E402

MODEL_SPECS: list[dict[str, object]] = []

if __name__ == "__main__":
    raise SystemExit(main())
