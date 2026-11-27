"""Offline interpreter selection; no subprocess, network or model loading."""
from pathlib import Path

import pytest

import diffusion_editor.demo.flux_service as bridge


@pytest.fixture
def paths(tmp_path, monkeypatch):
    root = tmp_path / "project with spaces"
    root.mkdir()
    monkeypatch.setattr(bridge, "ROOT", root)
    monkeypatch.delenv("DIFFUSION_EDITOR_FLUX_PYTHON", raising=False)
    return root


def test_local_runtime_selected_without_cli_flags(paths):
    local = paths / ".venv-flux/Scripts/python.exe"
    local.parent.mkdir(parents=True)
    local.touch()
    assert bridge.resolve_flux_python() == local.resolve()


def test_legacy_sibling_runtime_remains_supported(paths):
    assert bridge.resolve_flux_python() == (paths.parent / "FLUX/.venv/Scripts/python.exe").resolve()


def test_explicit_runtime_overrides_environment_and_local(paths, monkeypatch):
    local = paths / ".venv-flux/Scripts/python.exe"
    local.parent.mkdir(parents=True)
    local.touch()
    environment = paths / "environment/python.exe"
    monkeypatch.setenv("DIFFUSION_EDITOR_FLUX_PYTHON", str(environment))
    assert bridge.resolve_flux_python() == environment.resolve()
    explicit = paths / "explicit/python.exe"
    assert bridge.resolve_flux_python(explicit) == explicit.resolve()
    # A broken explicit setting remains visible; never silently switch runtimes.
    assert not bridge.resolve_flux_python(explicit).exists()
