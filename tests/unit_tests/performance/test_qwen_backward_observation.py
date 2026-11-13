"""Check observation failures preserve the actual replay exception."""

import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location(
    "qwen_backward_observation", ROOT / "tests/integration/megatron_fidelity/observe_qwen_expert_backward.py"
)
observation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(observation)


def run_observation(monkeypatch, tmp_path, replay_error, observed, write_error=False):
    destination = tmp_path / "output"
    native = tmp_path / "native"
    native.mkdir()
    for rank in (0, 1):
        (native / ("rank" + str(rank) + ".json")).write_text("{}")
    ready = tmp_path / "ready.json"
    ready.write_text(json.dumps({"expert_groups": [[0, 1]]}))
    key = ("0.decoder.layers.5.mlp", 0)
    expected = {"input": torch.tensor([1.0]), "input_gradient": torch.tensor([2.0])}
    original_hook = lambda model, current_step, moe_layer_type, retained: retained.append(
        dict(layer=key[0], microbatch=key[1], **expected)
    )
    capture = SimpleNamespace(observe_module_work=original_hook)

    def replay():
        if observed:
            capture.observe_module_work(None, None, None)
        if replay_error is not None:
            raise replay_error

    class EvidencePath(type(Path())):
        def resolve(self, *args, **kwargs):
            if self == destination:
                return Path("/mnt/codesign-exp/ycfeng/test_observation")
            return super().resolve(*args, **kwargs)

    monkeypatch.setattr(observation, "Path", EvidencePath)
    monkeypatch.setitem(sys.modules, "audit_old_dense_work", capture)
    monkeypatch.setitem(sys.modules, "replay_qwen_expert_receives",
                        SimpleNamespace(main=replay, __file__="replay.py"))
    monkeypatch.setitem(sys.modules, "qwen_expert_replay",
                        SimpleNamespace(load_native_pair=lambda *args: ({0: {key: expected}}, {})))
    monkeypatch.setattr(sys, "argv", ["observe.py", "--observed-layer", key[0],
        "--observed-microbatch", "0", "--native-expert-audit-directory", str(native),
        "--native-expert-ready", str(ready), "--fake-current-rank-id", "0",
        "--output-directory", str(destination)])
    if write_error:
        def fail_save(*args):
            raise OSError("Injected observation write failure")
        monkeypatch.setattr(torch, "save", fail_save)
    try:
        observation.main()
    finally:
        assert capture.observe_module_work is original_hook
    return destination


def test_startup_failure_has_unqualified_observation_and_preserves_original(monkeypatch, tmp_path):
    error = RuntimeError("CUDA_DEVICE_MAX_CONNECTIONS must be 1")
    with pytest.raises(RuntimeError) as actual:
        run_observation(monkeypatch, tmp_path, error, observed=False)
    assert actual.value is error
    report = json.loads((tmp_path / "output/observed_moe_gradients.json").read_text())
    assert not report["qualified_observation"]
    assert report["observed_boundary_count"] == 0
    assert report["replay_error"] == {"type": "RuntimeError", "message": str(error)}
    assert not (tmp_path / "output/observed_moe_gradients.pt").exists()


def test_missing_observation_after_success_still_fails(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="not observed exactly once"):
        run_observation(monkeypatch, tmp_path, None, observed=False)
    report = json.loads((tmp_path / "output/observed_moe_gradients.json").read_text())
    assert not report["qualified_observation"]
    assert "replay_error" not in report


def test_strict_refusal_retains_completed_earlier_boundary(monkeypatch, tmp_path):
    error = ValueError("Fake local expert send differs from native")
    with pytest.raises(ValueError) as actual:
        run_observation(monkeypatch, tmp_path, error, observed=True)
    assert actual.value is error
    report = json.loads((tmp_path / "output/observed_moe_gradients.json").read_text())
    assert report["qualified_observation"]
    assert all(row["exact"] for row in report["comparisons"].values())
    assert (tmp_path / "output/observed_moe_gradients.pt").is_file()


def test_observation_write_failure_cannot_mask_strict_refusal(monkeypatch, tmp_path, capsys):
    error = ValueError("Fake local expert send differs from native")
    with pytest.raises(ValueError) as actual:
        run_observation(monkeypatch, tmp_path, error, observed=True, write_error=True)
    assert actual.value is error
    assert "Injected observation write failure" in capsys.readouterr().err


def test_completed_observation_saves_tensor_comparisons(monkeypatch, tmp_path):
    destination = run_observation(monkeypatch, tmp_path, None, observed=True)
    report = json.loads((destination / "observed_moe_gradients.json").read_text())
    assert report["qualified_observation"]
    assert report["observed_boundary_count"] == 1
    assert report["missing_native_gradients"] == []
    assert "replay_error" not in report
