"""Identify the first NaN backward operation in a recorded Qwen fake command."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[3]


if len(sys.argv) > 1 and sys.argv[1] in ("--anomaly-worker", "--native-gradient-worker"):
    anomaly = sys.argv[1] == "--anomaly-worker"
    del sys.argv[1]
    sys.path.insert(0, str(ROOT))
    import torch

    torch.autograd.set_detect_anomaly(anomaly, check_nan=True)
    import megatron.training.training as training
    import megatron.profiler.utils as fake_work
    from megatron.training import get_args

    def tensor_values(tensor):
        value = tensor.detach().float()
        finite = torch.isfinite(value)
        return {"shape": list(tensor.shape), "dtype": str(tensor.dtype),
                "finite": bool(finite.all()), "nan_count": int(torch.isnan(value).sum()),
                "inf_count": int(torch.isinf(value).sum()), "sum": float(value.sum()),
                "min": float(value.min()), "max": float(value.max())}

    def observe(kind, **values):
        args = get_args()
        print("[DEBUG-qwen-nan]", json.dumps({"kind": kind, "iteration": args.current_iter,
              "microbatch": args.current_microbatch, **values}), flush=True)

    original_loss = fake_work.sim_loss_func

    def loss(loss_mask, output_tensor, args):
        observe("loss_inputs", loss_mask=tensor_values(loss_mask),
                losses=tensor_values(output_tensor))
        result = original_loss(loss_mask, output_tensor, args)
        observe("loss_result", loss=tensor_values(result[0]))
        return result

    fake_work.sim_loss_func = loss
    original_setup = training.setup_model_and_optimizer
    parameters = []
    original_backward = fake_work.sim_backward_step

    def backward(*args, **kwargs):
        result = original_backward(*args, **kwargs)
        nonfinite = [{"name": name, **tensor_values(param.main_grad)}
                     for name, param in parameters if not torch.isfinite(param.main_grad).all()]
        observe("main_gradients_after_backward", nonfinite=nonfinite,
                parameter_count=len(parameters))
        return result

    fake_work.sim_backward_step = backward

    def setup(*args, **kwargs):
        model, optimizer, scheduler = original_setup(*args, **kwargs)
        for chunk in model:
            parameters.extend((name, param) for name, param in chunk.named_parameters()
                              if hasattr(param, "main_grad"))
            for name, module in chunk.named_modules():
                if not name.endswith("self_attention.linear_proj"):
                    continue

                def projection(layer, inputs, output, name=name):
                    tensor = output[0] if isinstance(output, tuple) else output
                    observe("projection_forward", module=name, input=tensor_values(inputs[0]),
                            weight=tensor_values(layer.weight), output=tensor_values(tensor))

                    def gradient(value):
                        observe("projection_grad_output", module=name, gradient=tensor_values(value))
                        return value

                    tensor.register_hook(gradient)

                module.register_forward_hook(projection)
        return model, optimizer, scheduler

    training.setup_model_and_optimizer = setup
    runpy.run_path(str(Path(__file__).with_name("capture_old_dense_controls.py")), run_name="__main__")
else:
    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--command-report", type=Path, required=True)
        parser.add_argument("--tag", required=True)
        parser.add_argument("--cloud-directory", type=Path, required=True)
        parser.add_argument("--local-report", type=Path, required=True)
        parser.add_argument("--dry-run", action="store_true")
        parser.add_argument("--native-gradients", action="store_true",
                            help="Observe actual main_grad with the native guard, without anomaly checks")
        options = parser.parse_args()
        cloud = options.cloud_directory.resolve()
        cloud.relative_to(Path("/mnt/codesign-exp/ycfeng"))
        source = json.loads(options.command_report.read_text())
        item = next(row for row in source["commands"] if row["tag"] == options.tag)
        command = list(item["command"])
        entry = next(index for index, value in enumerate(command)
                     if Path(value).name == "capture_old_dense_controls.py")
        worker_mode = "--native-gradient-worker" if options.native_gradients else "--anomaly-worker"
        command[entry:entry + 1] = [str(Path(__file__).resolve()), worker_mode]
        command[0] = sys.executable
        command[command.index("--output") + 1] = str(cloud / "samples.json")
        command[command.index("--scaling-replay-cache-tag") + 1] = cloud.name
        report = {
            "scope": "Expected-failure autograd diagnosis; this is not a functional or timing pass.",
            "command": command, "source_command_report": str(options.command_report),
            "tag": options.tag, "source": str(ROOT), "python": sys.version,
            "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in (
                "megatron/core/transformer/moe/moe_layer.py", "megatron/core/tensor_parallel/mappings.py",
                "tests/integration/megatron_fidelity/capture_old_dense_controls.py")},
            "functional_fit_pass": False, "anomaly_detection": not options.native_gradients,
        }
        if options.dry_run:
            print(json.dumps(report, indent=2))
            return 0
        cloud.mkdir(parents=True, exist_ok=False)
        report["nvidia_smi"] = subprocess.check_output(["nvidia-smi", "-L"], text=True)
        env = os.environ.copy()
        env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env["PATH"]
        env["CUDA_DEVICE_MAX_CONNECTIONS"] = "1"
        log = cloud / "anomaly.log"
        with log.open("w") as output:
            result = subprocess.run(command, cwd=cloud, env=env, stdout=output, stderr=subprocess.STDOUT)
        text = log.read_text()
        matches = re.findall(r"Function '([^']+)' returned nan values", text)
        observations = [json.loads(line.split("[DEBUG-qwen-nan]", 1)[1])
                        for line in text.splitlines() if "[DEBUG-qwen-nan]" in line]
        report.update(model_returncode=result.returncode, log=str(log), nan_backward_operations=matches,
                      anomaly_identified=result.returncode != 0 and bool(matches),
                      observations=observations)
        report["native_gradients_nonfinite"] = any(
            row["nonfinite"] for row in observations if row["kind"] == "main_gradients_after_backward")
        report["native_guard_rejected"] = "found NaN in local grad norm" in text
        report["diagnosis_identified"] = (report["native_gradients_nonfinite"] and report["native_guard_rejected"]
                                          if options.native_gradients else report["anomaly_identified"])
        payload = json.dumps(report, indent=2) + "\n"
        (cloud / "diagnosis.json").write_text(payload)
        options.local_report.write_text(payload)
        print("QWEN_AUTOGRAD_NAN", json.dumps(matches), flush=True)
        return 0 if report["diagnosis_identified"] else 1

    if __name__ == "__main__":
        raise SystemExit(main())
