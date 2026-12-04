"""REQ-VICTRIS-9749-QUALIFY: entrypoint for V824's no-model-load qualification."""

from pathlib import Path
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "python")]

from carnot.reporting.victris_v25_runner_9749 import main  # noqa: E402

MODEL_SPECS: list[dict[str, object]] = []

if __name__ == "__main__":
    raise SystemExit(main())
