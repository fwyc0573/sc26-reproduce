"""Verify operand receipts survive the launcher working-directory transition."""

import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "tests/integration/megatron_fidelity/submit_target_qwen_operands.py"


@pytest.mark.parametrize("wait_error", [False, True])
def test_relative_receipt_survives_platform_callback(monkeypatch, tmp_path, wait_error):
    task = tmp_path / "task"
    task.mkdir()
    native = task / "native.json"
    native.write_text(json.dumps({"source_sha256": {}, "image": "company.invalid/megatron",
        "command": ["/bin/bash", "-c", "exec native"], "name": "native-job",
        "terminal": {"phase": "Succeeded", "replicas": [{"name": "native-replica", "status": {
            "containerStatuses": [{"state": {"terminated": {"exitCode": 0}}}]}}]}}))
    business = task / "business.json"
    business.write_text(json.dumps({"target_source": "/native/source", "execution_completed": True,
        "qualified_native_operands": True,
        "commands": [{"directory": "/mnt/codesign-exp/ycfeng/native/tensor_parallel"}]}))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("STEPMIND_BACKEND", "rjob")
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--native-submission", "task/native.json",
        "--native-work-report", "task/business.json", "--case", "tensor_parallel",
        "--cloud-directory", "/mnt/codesign-exp/ycfeng/operand-regression",
        "--submission-report", "task/submission.json", "--local-report", "task/result.json",
        "--threads", "1", "--chunk-elements", "8"])
    observed = []

    def wait(workers):
        assert Path.cwd() == Path("/data/ycfeng")
        receipt = json.loads((task / "submission.json").read_text())
        assert receipt["name"] == "operand-job"
        observed.append(receipt)
        if not wait_error:
            Path(receipt["qualification_report"]).write_text(json.dumps({
                "passed": True, "execution_completed": True,
                "case": "tensor_parallel", "ranks": 8, "steps": 15,
                "total_rank_steps": 120,
                "native_business_sha256": receipt["native_business_sha256"],
            }))
        if wait_error:
            raise RuntimeError("Injected platform wait failure")

    class Workers:
        pass

    Workers.wait = wait

    class Config:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    def inspect(client, name):
        receipt = json.loads((task / "submission.json").read_text())
        return {"metadata": {"uid": "operand-uid", "labels": {
                    "kubebrain.brainpp.cn/creator": "i-fengyicheng"}},
                "status": {"phase": "Succeeded"},
                "spec": {"image": receipt["image"], "nfs": receipt["expected_nfs"],
                         "cloud": "/mnt/codesign-exp"}}, [
            {"name": "operand-replica", "status": {"containerStatuses": [{
                "restartCount": 0, "state": {"terminated": {"exitCode": 0}}}]}}]

    def spawn(config, **kwargs):
        assert config.gpu == 0
        return Workers.wait(SimpleNamespace(rjob=SimpleNamespace(meta=SimpleNamespace(name="operand-job"))))

    stubs = {
        "steptron.exp.base_exp": {"ResourceConfig": Config},
        "steptron.utils.stepmind": {"RJob": object, "get_rjob_client": lambda: SimpleNamespace(
            group="jobs", version="v1", namespace="personal", plural="rjobs",
            api=SimpleNamespace(get_namespaced_custom_object=lambda **kwargs: {
                "metadata": {"uid": "native-uid", "labels": {"kubebrain.brainpp.cn/creator": "i-fengyicheng"}},
                "status": {"phase": "Succeeded"}})), "spawn_tasks": spawn},
        "steptron.utils.stepmind_control": {"RJobWorkers": Workers},
        "submit_qwen_parallel_capture": {"inspect": inspect},
        "submit_target_qwen_native_work": {"verify_hashes": lambda hashes: None},
    }
    for name, attributes in stubs.items():
        module = ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    spec = importlib.util.spec_from_file_location("operand_submission_under_test", SCRIPT)
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    if wait_error:
        with pytest.raises(RuntimeError, match="Injected platform wait failure"):
            launcher.main()
    else:
        assert launcher.main() == 0
    assert len(observed) == 1
    assert Workers.wait is wait
    receipt = json.loads((task / "submission.json").read_text())
    assert receipt["terminal"]["phase"] == "Succeeded"
    if wait_error:
        assert receipt["source_hashes_unchanged"] is False
        assert receipt["freeze_released"] is False
        assert "source_release_evidence" not in receipt
        assert "qualification_sha256" not in receipt
    else:
        assert receipt["source_hashes_unchanged"] is True
        assert receipt["freeze_released"] is True
        assert receipt["qualification_sha256"]
        assert receipt["source_release_evidence"]["image_verified"] is True
    assert receipt["native_completion"]["container_evidence"] == "saved native terminal receipt"
    saved_native = json.loads(native.read_text())
    saved_native["terminal"]["replicas"][0]["status"]["containerStatuses"][0]["state"]["terminated"]["exitCode"] = 1
    with pytest.raises(ValueError, match="Saved native Qwen containers"):
        launcher.completed_native(launcher.get_rjob_client(), saved_native)
