"""Submit one H800 for baseline regressions and asynchronous Nsight qualification."""

import argparse
import json
import os
from pathlib import Path
import shlex
import socket


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-tag", required=True)
    parser.add_argument("--matrix-size", type=int, required=True)
    parser.add_argument("--launches", type=int, required=True)
    parser.add_argument("--sleep-cycles", type=int, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    task = root / "task_memory/task_2026-11-12_megatron_trace_fidelity_migration"
    cloud = Path("/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112") / args.run_tag
    cloud.resolve().relative_to(Path("/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112"))
    command = shlex.join([
        "/opt/conda/envs/megatron_env/bin/python", "-u",
        str(root / "tests/integration/megatron_fidelity/qualify_baseline.py"),
        "--cloud-directory", str(cloud), "--local-report", str(task / (args.run_tag + ".json")),
        "--matrix-size", str(args.matrix_size), "--launches", str(args.launches),
        "--sleep-cycles", str(args.sleep_cycles),
    ])
    from steptron.exp.base_exp import ResourceConfig
    from steptron.utils.stepmind import spawn_tasks

    cfg = ResourceConfig(
        cpu=8, gpu=1, mem_gb=64, replica=1,
        image="hub.i.basemind.com/mg-echo/megatron-h800@sha256:b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4",
        positive_tags=["H800"], extra_requirements=[],
        mounts=["juicefs+s3://oss.i.shaipower.com/codesign-exp:/mnt/codesign-exp"],
        custom_resources=[], envs={}, command="{COMMAND}",
        pull_code=False, preemptible=False,
        task_specs={"default": {"is_critical": True}},
    )
    os.chdir(root)
    evidence = {
        "host": socket.gethostname(),
        "expected_nfs": f"{socket.gethostbyname(socket.gethostname())}:{root}:{root}",
        "image": cfg.image, "gpu": cfg.gpu, "replica": cfg.replica,
        "charged_group": "codesign", "command": command,
    }
    print(json.dumps(evidence, indent=2), flush=True)
    if args.dry_run:
        return
    assert os.environ["STEPMIND_BACKEND"] == "rjob"
    assert os.environ["BRAINPP_ACCESS_KEY"] and os.environ["BRAINPP_SECRET_KEY"]
    os.environ["EXP_ID"] = "megatron-baseline-qualification"
    workers = spawn_tasks(cfg, command=command, charged_group="codesign", use_image=True, code_mount_point=str(root))
    evidence.update(name=workers.rjob.meta.name, final_status=workers.poll())
    (task / (args.run_tag + "_submission.json")).write_text(json.dumps(evidence, indent=2) + "\n")
    print(json.dumps(evidence, indent=2), flush=True)


if __name__ == "__main__":
    main()
