"""CPU regressions for actual StepTron iteration and BrainPP serialization."""

from contextlib import ExitStack, nullcontext
from copy import deepcopy
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[3]
INTEGRATION = ROOT / "tests/integration/megatron_fidelity"
CODESIGN = "juicefs+s3://oss.i.shaipower.com/codesign-exp:/mnt/codesign-exp"
TENANT = "juicefs+s3://oss.i.shaipower.com/tenant:/mnt/shared-storage/tenant"


class NativeSubmissionMounts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(INTEGRATION))
        cls.addClassCleanup(sys.path.remove, str(INTEGRATION))
        cls.native = importlib.import_module("submit_target_native_timing")
        cls.sdk = importlib.import_module("steptron.utils.stepmind")
        cls.ResourceConfig = importlib.import_module("steptron.exp.base_exp").ResourceConfig
        cls.Task = importlib.import_module("brainpp.rjob").Task

    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.dict(os.environ, {
            "STEPMIND_BACKEND": "rjob", "EXP_ID": "native-mount-cpu-test",
            "KUBEBRAIN_WORKSPACE_NAME": "native-mount-cpu-test",
        }))
        self.stack.enter_context(patch("requests.sessions.Session.request",
                                      side_effect=AssertionError("Network access is forbidden")))
        self.stack.enter_context(patch.object(self.sdk, "get_rjob_client",
                                             side_effect=AssertionError("No platform client")))
        directory = self.stack.enter_context(tempfile.TemporaryDirectory(
            prefix="native-mount-test-", dir="/data/ycfeng/tmp"))
        self.task = Path(directory)
        self.task.chmod(0o755)
        source = self.task / "source.py"
        source.write_text("# CPU submission fixture\n")
        self.plan = {
            "case": "dense", "marker": "mount-cpu-test", "image": self.native.IMAGE,
            "cpu": 8, "gpu": 1, "memory_gb": 128, "mounts": [CODESIGN],
            "recipe": "", "resource_stage": "native_timing", "resource_allocation_id": "whole",
            "source_sha256": {str(source): self.native.timing.sha256(source)},
            **{key: str(self.task / (key + ".json")) for key in
               ("plan_path", "receipt_path", "local_report", "verified_path")},
        }
        self.authorization = {"approval_sha256": "a" * 64, "resources": {
            "cpu": 8, "gpu": 1, "memory_gb": 128, "replicas": 1,
            "image": self.plan["image"], "positive_tags": ["H800"],
            # Match require_staged_budget's actual shared-list return behavior.
            "mounts": self.plan["mounts"],
        }}
        self.prepared_path = self.task / "approved_plan.json"
        self.before = self.plan_bytes()
        self.prepared_path.write_bytes(self.before)
        self.before_hash = self.native.resource_admission.canonical_sha256(self.plan)
        self.authorization_before = deepcopy(self.authorization)

    def plan_bytes(self):
        return json.dumps(self.plan, sort_keys=True, separators=(",", ":")).encode()

    def assert_inputs_unchanged(self):
        self.assertEqual(self.plan_bytes(), self.before)
        self.assertEqual(self.prepared_path.read_bytes(), self.before)
        self.assertEqual(self.native.resource_admission.canonical_sha256(self.plan), self.before_hash)
        self.assertEqual(self.authorization, self.authorization_before)

    def config(self):
        return self.ResourceConfig(
            cpu=8, gpu=1, mem_gb=128, replica=1, image=self.plan["image"],
            positive_tags=["H800"], extra_requirements=[], custom_resources=[],
            mounts=list(self.plan["mounts"]), envs={}, command="{COMMAND}",
            pull_code=False, preemptible=False, task_specs={"default": {"is_critical": True}})

    def payload(self, config):
        return self.native.serialize_job(self.sdk.RJob, config, ["/bin/true"])["spec"]["taskSpecs"]["default"]

    def executor_patches(self):
        self.stack.enter_context(patch.object(self.native, "account_gpus", return_value={
            "excluded_nodes": [], "blockers": []}))
        self.stack.enter_context(patch.object(self.native, "repository", return_value=(None, [])))
        self.stack.enter_context(patch.object(self.native, "admission_lock", return_value=nullcontext()))
        self.stack.enter_context(patch.object(self.native, "require_staged_budget", return_value=self.authorization))
        reserve = self.stack.enter_context(patch.object(self.native, "reserve_staged_budget",
            side_effect=AssertionError("Invalid iterator resources must not reserve a budget")))
        return reserve

    def execute(self, dry_run, spawn):
        return self.native.execute(self.plan, dry_run, self.ResourceConfig, self.sdk.RJob,
            self.Task, SimpleNamespace(wait=lambda: None), spawn, None,
            reader=Mock(side_effect=AssertionError("No platform reads")))

    def test_exact_sdk_serialization_and_changed_mount_annotations(self):
        config = self.config()
        payload = self.payload(config)
        self.native.verify_staged_config(config, self.authorization)
        self.native.verify_staged_serialized_resources(payload, self.authorization)
        for change in ("missing", "wrong_uri", "extra_mount"):
            with self.subTest(change=change):
                candidate = deepcopy(payload)
                annotations = candidate["template"]["metadata"]["annotations"]
                if change == "missing":
                    del annotations["mount.brainpp.cn/juicefs"]
                elif change == "wrong_uri":
                    annotations["mount.brainpp.cn/juicefs"] = TENANT.removeprefix("juicefs+")
                else:
                    annotations["mount.brainpp.cn/host"] = "/unexpected:/unexpected"
                with self.assertRaisesRegex(ValueError, "Serialized cloud mount differs"):
                    self.native.verify_staged_serialized_resources(candidate, self.authorization)
        self.assert_inputs_unchanged()

    def test_real_iterator_adds_unapproved_mount_and_strict_checks_reject(self):
        config = self.config()
        names = []
        for name, resolved in config:
            names.append(name)
            self.assertEqual(resolved.mounts, [CODESIGN, TENANT])
            payload = self.payload(resolved)
            with self.assertRaisesRegex(ValueError, "configuration differs from staged budget"):
                self.native.verify_staged_config(resolved, self.authorization)
            with self.assertRaisesRegex(ValueError, "Serialized cloud mount differs"):
                self.native.verify_staged_serialized_resources(payload, self.authorization)
        self.assertEqual(names, ["default"])
        self.assert_inputs_unchanged()

    def test_execute_rejects_iterator_mount_before_reservation_or_spawn(self):
        reserve = self.executor_patches()
        spawn = Mock(side_effect=AssertionError("Invalid iterator resources must not spawn"))
        with self.assertRaisesRegex(ValueError, "configuration differs from staged budget|Serialized cloud mount differs"):
            self.execute(False, spawn)
        reserve.assert_not_called()
        spawn.assert_not_called()
        self.assertFalse(Path(self.plan["plan_path"]).exists())
        self.assertFalse(Path(self.plan["receipt_path"]).exists())
        self.assert_inputs_unchanged()

    def test_dry_run_matches_mockspawn_and_preserves_plan_and_authorization(self):
        self.executor_patches()
        configs = []
        serialize = self.native.serialize_job

        def capture(job_type, config, command):
            configs.append(config)
            return serialize(job_type, config, command)

        self.stack.enter_context(patch.object(self.native, "serialize_job", side_effect=capture))
        result = self.execute(True, Mock(side_effect=AssertionError("Dry run must not spawn")))
        self.assertEqual(len(configs), 1)
        config, = configs
        submitted = []

        def submit(job):
            submitted.append(job.job.to_k8s_template(namespace="shai-core")["spec"]["taskSpecs"]["default"])
            return job

        controller = SimpleNamespace(submit=submit)
        self.stack.enter_context(patch.object(self.sdk, "RJobController", return_value=controller))

        def local_rjob_run(resource_cfg, command, code_mount_point):
            self.sdk.RJob.submit_rjob(resource_cfg, "codesign", command=command,
                                     code_mount_point=code_mount_point)
            return SimpleNamespace(wait=lambda: None)

        self.stack.enter_context(patch("steptron.utils.stepmind_control.rjob_run", side_effect=local_rjob_run))
        # Exercise actual spawn_tasks -> actual RJob.submit_rjob -> actual iterator/add/serializer.
        # Only the platform boundary and wait are replaced; no client is constructed.
        self.sdk.spawn_tasks(config, command="/bin/true", charged_group="codesign",
                             use_image=True, code_mount_point="/data/ycfeng")
        self.assert_inputs_unchanged()
        mount_annotations = lambda payload: {key: value for key, value in
            payload["template"]["metadata"]["annotations"].items() if key.startswith("mount.brainpp.cn/")}
        self.assertEqual(len(submitted), 1)
        self.assertEqual(mount_annotations(result["serialized_task"]), mount_annotations(submitted[0]))
        self.assertIn(TENANT.removeprefix("juicefs+"),
                      mount_annotations(result["serialized_task"])["mount.brainpp.cn/juicefs"])
        with self.assertRaisesRegex(ValueError, "Serialized cloud mount differs"):
            self.native.verify_staged_serialized_resources(submitted[0], self.authorization)
        self.assertFalse(Path(self.plan["plan_path"]).exists())
        self.assertFalse(Path(self.plan["receipt_path"]).exists())


    def test_declared_two_mounts_pass_real_iteration_and_mockspawn(self):
        # A new prospective fixture declares both mounts before sealing its identity.
        self.plan["mounts"].append(TENANT)
        self.before = self.plan_bytes()
        self.before_hash = self.native.resource_admission.canonical_sha256(self.plan)
        self.prepared_path.write_bytes(self.before)
        self.authorization_before = deepcopy(self.authorization)
        self.executor_patches()
        result = self.execute(True, Mock(side_effect=AssertionError("Dry run must not spawn")))
        self.native.verify_staged_serialized_resources(result["serialized_task"], self.authorization)
        config = self.config()
        submitted = []

        def submit(job):
            payload = job.job.to_k8s_template(namespace="shai-core")["spec"]["taskSpecs"]["default"]
            submitted.append(payload)
            self.native.verify_staged_config(config, self.authorization)
            self.native.verify_staged_serialized_resources(payload, self.authorization)
            return job

        self.stack.enter_context(patch.object(self.sdk, "RJobController",
            return_value=SimpleNamespace(submit=submit)))

        def local_rjob_run(resource_cfg, command, code_mount_point):
            self.sdk.RJob.submit_rjob(resource_cfg, "codesign", command=command,
                                     code_mount_point=code_mount_point)
            return SimpleNamespace(wait=lambda: None)

        self.stack.enter_context(patch("steptron.utils.stepmind_control.rjob_run", side_effect=local_rjob_run))
        self.sdk.spawn_tasks(config, command="/bin/true", charged_group="codesign",
                             use_image=True, code_mount_point="/data/ycfeng")
        self.assertEqual(len(submitted), 1)
        self.assertEqual(config.mounts, [CODESIGN, TENANT])
        self.assert_inputs_unchanged()
        self.assertFalse(Path(self.plan["plan_path"]).exists())
        self.assertFalse(Path(self.plan["receipt_path"]).exists())


if __name__ == "__main__":
    unittest.main()
