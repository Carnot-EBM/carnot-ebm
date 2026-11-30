"""REQ-VICTRIS-9622-V15: Victris v15 Coupled Conformal Shield (NeurIPS 2026 OpenReview), Two-Sided Conformal Evidence Sets (CES, 2611.10335), Matchability-Aware Conformal Prediction (CAELUM, 2611.10738), Adaptive Conformal Risk Masking (CARM, 2611.06151), Conformal Context Eviction (TRACE, 2611.34954), carried v13/v14 conformal controllers, clean-env direct_consumers scrubbing, and 15-generation Conformal Elo auditor."""

from __future__ import annotations

import os
from pathlib import Path
import sys

os.environ["PYTHONUNBUFFERED"] = "1"
sys.path[:0] = [
    str(Path(__file__).resolve().parents[2] / "python"),
    str(Path(__file__).resolve().parents[2]),
]

from carnot.victris.coupled_conformal_shield import main  # noqa: E402

MODEL_SPECS: list[dict[str, object]] = []

if __name__ == "__main__":
    raise SystemExit(main())
