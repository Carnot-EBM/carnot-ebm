"""REQ-REPORT-9283-V790: repeated private replay must not rewrite the cold cache."""

import json
import os
from types import SimpleNamespace

import pytest
import yaml

from carnot.reporting import historical_contract_inputs as h


def test_cold_cache_is_written_once_and_private_roots_are_checked(tmp_path, monkeypatch):
    """SCENARIO-REPORT-9283-V790-CONTROLS: reuse parsing, preserve destination checks."""
    cache = tmp_path / "cache.pkl"
    template = tmp_path / "template"
    roots, inspections, writes = [], [], []
    for name in [
        "_LOADED_CACHES",
        "_DIGESTS",
        "_YAML_CACHE",
        "_COMPACT_CACHE",
        "_PROJECTED_CACHE",
        "_JSON_CACHE",
        "_V788_CACHE",
    ]:
        monkeypatch.setattr(h, name, {})
    monkeypatch.setattr(h, "_CACHE_FILE", cache)
    monkeypatch.setattr(h, "_TPL_HB", template)

    def original_root(path, generation, *, suite="contract"):
        roots.append((path, generation, suite))
        return path

    def inspect(path):
        inspections.append(path)
        return {"root": str(path), "checks": [{"passed": True}]}

    dumps = h.pickle.dumps

    def record_write(value):
        writes.append(value)
        return dumps(value)

    monkeypatch.setattr(h, "original_root", original_root)
    monkeypatch.setattr(h.pickle, "dumps", record_write)
    prior = SimpleNamespace(inspect=inspect)
    first = h.cached_v788_inspect(prior, tmp_path / "first")
    second = h.cached_v788_inspect(prior, tmp_path / "second")
    assert first["root"] == str(tmp_path / "first/v788")
    assert second["root"] == str(tmp_path / "second/v788")
    first["checks"][0]["passed"] = False
    assert second["checks"][0]["passed"] is True
    assert inspections == [template / "v788"]
    assert len(writes) == 1
    assert h.pickle.loads(cache.read_bytes())["saved"] is True
    assert json.loads(h._V788_CACHE["tpl"])["checks"][0]["passed"] is True
    for base in [tmp_path / "first", tmp_path / "second"]:
        assert all((base / sub, gen, suite) in roots for sub, gen, suite in h._V788_SUBROOTS)


def test_compact_primary_cache_preserves_metadata_and_detects_new_bytes(tmp_path, monkeypatch):
    """REQ-REPORT-9283-V790: compact reads cache original bytes without sharing mutations."""
    monkeypatch.setattr(h, "_COMPACT_CACHE", {})
    source = tmp_path / "primary.json"
    value = {
        "status": "complete",
        "scan_rows": [{"nested": [1, 2]}],
        "historical_input_roots": [{"root": "private"}],
        "validation_obligations": {"rows": [1]},
        "validation_scope_manifest": {"owned": ["source.py"]},
        "metadata": {"ready": True},
    }
    source.write_text(json.dumps(value, indent=2) + "\n")
    first = h.load_compact_primary(source)
    assert first == dict(
        value,
        scan_rows=[],
        historical_input_roots=[],
        validation_obligations={},
        validation_scope_manifest={},
    )
    first["metadata"]["ready"] = False
    assert h.load_compact_primary(source)["metadata"]["ready"] is True
    value["status"] = "blocked"
    source.write_text(json.dumps(value, indent=2) + "\n")
    assert h.load_compact_primary(source)["status"] == "blocked"
    assert len(h._COMPACT_CACHE) == 2


def test_compact_sidecar_reuse_checks_complete_content(tmp_path):
    """SCENARIO-REPORT-9577-V811-REPLAY-REUSE: reuse bytes, refuse changed content."""
    from carnot.reporting import v811_contract_evidence as e

    payload = {"rows": [{"id": "exp9577", "passed": True}]}
    reference = e.compact_table(tmp_path, "validation_obligations", payload)
    path = tmp_path / reference["path"]
    before = path.stat()
    assert e.compact_table(tmp_path, "validation_obligations", payload) == reference
    assert path.stat().st_ino == before.st_ino
    assert path.stat().st_mtime_ns == before.st_mtime_ns

    path.write_text(json.dumps({"rows": [{"id": "exp9577", "passed": False}]}))
    tampered = path.read_bytes()
    with pytest.raises(ValueError, match="compact_sidecar_drift:validation_obligations"):
        e.compact_table(tmp_path, "validation_obligations", payload)
    assert path.read_bytes() == tampered
    path.write_text("invalid json")
    with pytest.raises(ValueError):
        e.compact_table(tmp_path, "validation_obligations", payload)
    assert path.read_text() == "invalid json"


def test_large_research_yaml_cache_preserves_all_fields(monkeypatch):
    """SCENARIO-REPORT-9577-V811-REPLAY-REUSE: comments cannot discard archive fields."""
    monkeypatch.setattr(h, "_YAML_CACHE", {})
    stream = (
        b"# Carnot Research\nmetadata: retained\npad: "
        + b"x" * 1_000_000
        + b"\nmilestones:\n- id: 2026.11.811\n  status: completed\n  tasks:\n"
        b"  - id: exp9577-contract\n    deliverable: results/contract.json\n"
    )
    expected = yaml.load(stream, Loader=h._FAST_LOADER)
    actual = h._cached_safe_load(stream)
    assert actual == expected
    actual["milestones"][0]["tasks"][0]["deliverable"] = "changed"
    assert h._cached_safe_load(stream) == expected
    assert len(h._YAML_CACHE) == 1


def test_v811_qualification_includes_cache_regressions():
    """SCENARIO-REPORT-9577-V811-REPLAY-REUSE: qualify regressions and preserve V810."""
    from carnot.reporting import v811_contract as c

    path = "tests/python/test_historical_contract_input_cache.py"
    assert path in dict(c.SHARDS)["direct_consumers_core"]
    assert path not in dict(c.previous.SHARDS)["direct_consumers_core"]


@pytest.mark.parametrize("mode", ["clone", "unsupported", "corrupt"])
def test_private_copy_preserves_bytes_and_independent_writes(tmp_path, monkeypatch, mode):
    """SCENARIO-REPORT-9591-V812-PRIVATE-COPY: cloning cannot weaken byte custody."""
    source = tmp_path / "original.yaml"
    target = tmp_path / "private.yaml"
    data = b"milestone: frozen\n"
    source.write_bytes(data)
    calls = []

    def clone(destination, request, original):
        calls.append(request)
        assert request == 0x40049409
        if mode == "unsupported":
            raise OSError("filesystem has no clone support")
        os.write(destination, b"corrupted" if mode == "corrupt" else os.read(original, 4096))

    monkeypatch.setattr(h.fcntl, "ioctl", clone)
    if mode == "corrupt":
        with pytest.raises(ValueError, match="historical_input_drift"):
            h._copy_private(source, target, data)
    else:
        h._copy_private(source, target, data)
        assert calls == [0x40049409]
        assert target.read_bytes() == source.read_bytes() == data
        assert target.stat().st_ino != source.stat().st_ino
        target.write_text("private edit\n")
        assert source.read_bytes() == data
        source.write_text("original edit\n")
        assert target.read_text() == "private edit\n"
