"""SCENARIO-PUBLISH-1750-PRIVATE-OUTPUT: private results and model discovery."""

import json
from pathlib import Path
import runpy
from unittest.mock import Mock

import huggingface_hub
import pytest

from scripts import experiment_1750 as e


def test_fallback_model_discovery_preserves_private_results(tmp_path, monkeypatch):
    """REQ-PUBLISH-026: a fallback model and failed identity retain local output."""
    monkeypatch.chdir(tmp_path)
    fallback = tmp_path / "mock-models"
    monkeypatch.setattr(
        e, "Path", lambda path: fallback if path == "/tmp/models_mock" else Path(path)
    )
    api = Mock()
    api.whoami.return_value = {}
    monkeypatch.setattr(e, "HfApi", lambda: api)
    value = e.run_experiment()
    assert value["artifact_uploaded"] == "mock.pt"
    assert value["honest_verdict"] == "blocked_credentials"
    assert (
        json.loads((tmp_path / "results/experiment_1750_huggingface_retry.json").read_bytes())
        == value
    )
    api.upload_file.assert_not_called()


def test_empty_model_directory_fails_before_upload(tmp_path, monkeypatch):
    """REQ-PUBLISH-026: absent model files cannot produce a successful retry."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "python/carnot/models").mkdir(parents=True)
    api = Mock()
    monkeypatch.setattr(e, "HfApi", api)
    with pytest.raises(FileNotFoundError, match="No models found"):
        e.run_experiment()
    api.assert_not_called()
    assert not (tmp_path / "results").exists()


def test_cli_keeps_results_in_private_working_directory(tmp_path, monkeypatch):
    """REQ-PUBLISH-026: direct script entry honors the caller's private tree."""
    monkeypatch.chdir(tmp_path)
    models = tmp_path / "python/carnot/models"
    models.mkdir(parents=True)
    (models / "small.pt").write_bytes(b"weights")
    api = Mock()
    api.whoami.return_value = {}
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: api)
    runpy.run_path(e.__file__, run_name="__main__")
    value = json.loads((tmp_path / "results/experiment_1750_huggingface_retry.json").read_bytes())
    assert value["artifact_uploaded"] == "small.pt"
    assert not value["hf_upload_succeeded"]
    assert not (tmp_path / "README.md").exists()
    api.upload_file.assert_not_called()
