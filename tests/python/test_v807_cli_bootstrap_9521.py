"""SCENARIO-REPORT-9521-V807-CONTROLS: retain standalone CLI bootstrap coverage."""

import os
from pathlib import Path
import subprocess
import sys

from coverage import Coverage


def test_private_cli_bootstrap_and_date_refusal(tmp_path):
    """REQ-REPORT-9521-V807: private script startup imports and rejects a bad date."""
    root = Path(__file__).resolve().parents[2]
    cli = root / "scripts/experiments/experiment_9521_v807_contract.py"
    config = tmp_path / "bootstrap.ini"
    config.write_text("[run]\ninclude = " + str(cli) + "\n[report]\nexclude_lines =\n")
    data = Path(os.environ.get("CARNOT_9521_BOOTSTRAP_DATA", str(tmp_path / ".coverage")))
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    print("[test9521] private CLI bootstrap before", flush=True)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "coverage",
            "run",
            "--rcfile=" + str(config),
            "--data-file=" + str(data),
            str(cli),
            "--date",
            "bad",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    print("[test9521] private CLI bootstrap after", result.returncode, flush=True)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "phase=refused:run_date" in result.stdout
    tracer = Coverage(data_file=str(data), config_file=False)
    tracer.set_option("report:exclude_lines", [])
    tracer.load()
    _, statements, excluded, missing, _ = tracer.analysis2(str(cli))
    assert statements and not excluded and not missing
