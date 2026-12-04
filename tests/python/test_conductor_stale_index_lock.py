"""A stale git index lock is reported and left in place.

Covers REQ-CONDUCTOR-STALELOCK-1 / SCENARIO-CONDUCTOR-STALELOCK-1.
"""

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import research_conductor as rc  # noqa: E402


def test_only_an_old_lock_is_reported_after_a_failed_commit(tmp_path, monkeypatch):
    """SCENARIO-CONDUCTOR-STALELOCK-1: old lock reported and kept; fresh or no lock is quiet."""
    records = []
    monkeypatch.setattr(rc, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(rc, "log_step", lambda *args: records.append(args))
    monkeypatch.setattr(rc, "_stage_all_except_claimed", lambda: None)
    monkeypatch.setattr(rc, "run_cmd", lambda *a, **k: (128, "", "index.lock': File exists"))
    lock = tmp_path / ".git" / "index.lock"
    lock.parent.mkdir()

    assert rc.git_commit_and_push("x", push=False) is False  # no lock
    lock.touch()
    assert rc.git_commit_and_push("x", push=False) is False  # fresh lock
    assert records == []

    old = time.time() - rc._STALE_INDEX_LOCK_S - 60
    os.utime(lock, (old, old))
    assert rc.git_commit_and_push("x", push=False) is False
    assert [r[:2] for r in records] == [("OPERATOR-ATTENTION: GIT_INDEX_LOCK_STALE", "BLOCK")]
    assert str(lock) in records[0][2]
    assert lock.exists()
