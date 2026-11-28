"""REQ-VICTRIS-9496-V805: Victris depth-limited CFR+ energy subgame search, EMFuse opponent-mixture adapter, safe-subgame/sequential-equilibrium/CPC conformal guard, Conformal Elo, and conformity-shift auditor."""

from __future__ import annotations

import os
from pathlib import Path
import sys

os.environ["PYTHONUNBUFFERED"] = "1"
sys.path[:0] = [
    str(Path(__file__).resolve().parents[2] / "python"),
    str(Path(__file__).resolve().parents[2]),
]

from carnot.victris.opponent_mixture import main  # noqa: E402

MODEL_SPECS: list[dict[str, object]] = []

if __name__ == "__main__":
    raise SystemExit(main())
