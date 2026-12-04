"""REQ-VICTRIS-9737-QUALIFY: entrypoint for the offline V823 qualification."""

from pathlib import Path
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "python")]

from carnot.victris.semibandit_corrupted_csa_conformal import main  # noqa: E402

MODEL_SPECS: list[dict[str, object]] = []

if __name__ == "__main__":
    raise SystemExit(main())
