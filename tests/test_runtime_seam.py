"""The runtime seam must pick the right backend per VRA_RUNTIME, without
importing any heavy model deps at factory time."""

from __future__ import annotations

import importlib

import pytest

import vra.config as config


@pytest.fixture
def _reload():
    """Reload the factories so they observe a patched runtime."""

    def _do():
        import vra.perception
        import vra.reasoning

        importlib.reload(vra.perception)
        importlib.reload(vra.reasoning)
        return vra.perception, vra.reasoning

    return _do


def test_cloud_runtime_selects_torch_and_gemini(monkeypatch, _reload):
    monkeypatch.setattr(config.settings, "runtime", config.Runtime.CLOUD)
    perception, reasoning = _reload()
    assert type(perception.get_perception_client()).__name__ == "TorchPerceptionClient"
    assert type(reasoning.get_reasoning_client()).__name__ == "VertexReasoningClient"


def test_local_runtime_selects_mlx(monkeypatch, _reload):
    monkeypatch.setattr(config.settings, "runtime", config.Runtime.LOCAL)
    perception, reasoning = _reload()
    assert type(perception.get_perception_client()).__name__ == "MLXPerceptionClient"
    assert type(reasoning.get_reasoning_client()).__name__ == "MLXReasoningClient"
