"""REQ-REPORT-9283-V790: repeated private replay must not rewrite the cold cache."""

import json
from types import SimpleNamespace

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
