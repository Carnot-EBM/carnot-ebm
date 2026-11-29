"""REQ-VICTRIS-9538-V9: Victris v9 Imperfect-Recall Regret Matching (IR-RM), Compositional Conformal Risk Control (CompCRC), Randomized and Bootstrapped Conformal Risk Control, and 9-generation Conformal Elo auditor."""

from __future__ import annotations

import os
from pathlib import Path
import sys

os.environ["PYTHONUNBUFFERED"] = "1"
sys.path[:0] = [
    str(Path(__file__).resolve().parents[2] / "python"),
    str(Path(__file__).resolve().parents[2]),
]

from carnot.victris.imperfect_recall_rm import main  # noqa: E402

MODEL_SPECS: list[dict[str, object]] = []

if __name__ == "__main__":
    raise SystemExit(main())
