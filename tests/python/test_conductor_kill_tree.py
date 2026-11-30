"""Agent kill reaches the whole process tree; gate policy stays brace free.

Covers REQ-CONDUCTOR-KILLTREE-1 / SCENARIO-CONDUCTOR-KILLTREE-1 and
REQ-CONDUCTOR-GATESCOPE-1 / SCENARIO-CONDUCTOR-GATESCOPE-1.
"""

import inspect
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import research_conductor as rc  # noqa: E402


def _alive(pid: int) -> bool:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return False
    return stat.rsplit(")", 1)[1].split()[0] != "Z"


def test_kill_reaches_new_sessions_and_orphans(tmp_path):
    """SCENARIO-CONDUCTOR-KILLTREE-1: new session, orphaned, and scrubbed-env children die."""
    pids = tmp_path / "pids"
    run_id = f"test-{os.getpid()}-{time.time_ns()}"
    # Agent shell: one orphan in its own session, one child with an empty environment.
    script = (
        f"setsid sh -c 'echo $$ >> {pids}; exec sleep 60' >/dev/null 2>&1 & "
        f"env -i /bin/sh -c 'echo $$ >> {pids}; exec /bin/sleep 60' & "
        "wait"
    )
    bystander = subprocess.Popen(["sleep", "60"])
    agent = subprocess.Popen(
        ["sh", "-c", script],
        env={**os.environ, rc._AGENT_RUN_ENV: run_id},
        start_new_session=True,
    )
    try:
        deadline = time.time() + 10
        while time.time() < deadline:
            found = [int(x) for x in pids.read_text().split()] if pids.exists() else []
            if len(found) == 2:
                break
            time.sleep(0.05)
        assert len(found) == 2

        assert rc._kill_agent_run(run_id) >= 3
        agent.wait(timeout=10)
        deadline = time.time() + 5
        while any(map(_alive, found)) and time.time() < deadline:
            time.sleep(0.05)
        assert not any(map(_alive, found))
        assert bystander.poll() is None
    finally:
        rc._kill_agent_run(run_id)
        bystander.kill()
        bystander.wait()


def test_gate_policy_reaches_experiment_and_planner_prompts():
    """SCENARIO-CONDUCTOR-GATESCOPE-1: both prompt builders carry the policy."""
    assert "{" not in rc.VALIDATION_GATE_POLICY
    assert "prompt += VALIDATION_GATE_POLICY" in inspect.getsource(rc.research_step)
    assert "{VALIDATION_GATE_POLICY}" in inspect.getsource(rc._plan_next_milestone)
