"""REQ-REPORT-9326-V793 and REQ-REPORT-9325-V793: bounded, isolated reporting."""

import json
import os

import pytest

from carnot import reporting
from carnot.reporting import validation_schedule_runner_9139 as runner


@pytest.mark.parametrize("previous", [None, "caller-coverage.ini"])
@pytest.mark.parametrize("failure", [None, OSError, RuntimeError])
def test_schedule_restores_coverage_environment(tmp_path, monkeypatch, previous, failure):
    """SCENARIO-REPORT-9326-V793-SESSION-ISOLATION: release config and tracer on exit."""
    if previous is None:
        monkeypatch.delenv("COVERAGE_RCFILE", raising=False)
    else:
        monkeypatch.setenv("COVERAGE_RCFILE", previous)
    events = []

    class Tracer:
        def __init__(self, **kwargs):
            assert os.environ["COVERAGE_RCFILE"] == kwargs["config_file"]

        def start(self):
            events.append("start")

        def stop(self):
            events.append("stop")

        def save(self):
            events.append("save")

    def measure(work, raw):
        assert os.environ["COVERAGE_RCFILE"] != previous
        if failure:
            raise failure("measurement failed")

    monkeypatch.setattr(runner, "Coverage", Tracer)
    monkeypatch.setattr(runner.s, "authenticate", lambda *_: dict(checks=[], references=[]))
    monkeypatch.setattr(runner, "measure", measure)
    monkeypatch.setattr(runner, "verification", lambda *_: None)
    monkeypatch.setattr(runner.s.prior, "run_check", lambda *a, **k: {})
    monkeypatch.setattr(
        runner, "build", lambda *_: dict(schedule_ready_score=0, honest_verdict="test")
    )
    monkeypatch.setattr(runner, "publish_primary", lambda *_: None)
    argv = ["--output", str(tmp_path / "report.json")]
    if failure is RuntimeError:
        with pytest.raises(RuntimeError, match="measurement failed"):
            runner.main(argv)
    else:
        assert runner.main(argv) == int(failure is not None)
    assert os.environ.get("COVERAGE_RCFILE") == previous
    assert events == ["start", "stop", "save"]


def test_obligation_cache_hashes_nested_content_without_full_buffer(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9325-V793-BOUNDED-HASHING: full identity with bounded encoding."""
    value = {
        "affected_v789_paths": ["é.py"],
        "historical_rows": [{"values": [None, True, False, 3.5, {"nested": "☃"}]}],
    }
    expected = reporting._orig_canon(value)
    key = (
        ("affected_v789_paths", json.dumps(value["affected_v789_paths"], separators=(",", ":"))),
    )
    hit = (expected, b"serialized table", "file digest")
    monkeypatch.setattr(reporting, "_VO_CACHE", {key: hit})
    original = json.dumps

    def bounded_dumps(payload, *args, **kwargs):
        assert payload is not value, "allocated complete canonical table"
        return original(payload, *args, **kwargs)

    monkeypatch.setattr(json, "dumps", bounded_dumps)
    assert reporting._vo_hit(value) == hit
    value["historical_rows"][0]["values"].append("changed")
    assert reporting._vo_hit(value) is None
