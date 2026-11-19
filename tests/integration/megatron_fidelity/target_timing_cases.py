"""One registry for target timing protocols, topology, inputs and residual policies."""

from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
TASK = ROOT / "task_memory/task_2026-11-12_megatron_trace_fidelity_migration"
CLOUD = Path("/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112")
IMAGE = "hub.i.basemind.com/mg-echo/megatron-h800@sha256:b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4"
DENSE_PHASES = {
    "forward": {"get_batch", "forward_step", "loss_func"},
    "backward": {"backward_step", "dp_allreduce", "ep_allreduce", "tp_allreduce", "finalize_model_grads"},
    "optimizer": {"optimizer_step"},
}


@dataclass(frozen=True)
class TimingCase:
    name: str
    family: str
    world: int
    tp: int
    pp: int
    ep: int
    microbatches: int
    global_batch: int
    native_stem: str
    native_marker: str
    operand_stem: str
    operand_marker: str
    marker: str
    phases: dict
    residual_policies: dict
    deterministic_backward: bool = False

    @property
    def prefix(self):
        return "target_dense" if self.family == "dense" else "target_qwen_" + self.name

    def evidence(self, task=TASK):
        return {
            "native_submission": Path(task) / f"{self.native_stem}_submission_{self.native_marker}.json",
            "native_business": Path(task) / f"{self.native_stem}_business_{self.native_marker}.json",
            "qualification_submission": Path(task) / f"{self.operand_stem}_submission_{self.operand_marker}.json",
            "qualification": Path(task) / f"{self.operand_stem}s_{self.operand_marker}.json",
            "readiness": Path(task) / "target_qwen_timing_replay_cpu_20261119zzdi.json",
        }

    def qualification_directory(self):
        return CLOUD / f"{self.operand_stem}s_{self.operand_marker}"

    def native_directory(self):
        return CLOUD / f"{self.native_stem}_{self.native_marker}"

    def stage_ranks(self, stage):
        width = self.world // self.pp
        return range(stage * width, (stage + 1) * width)


CASES = {
    "dense": TimingCase("dense", "dense", 4, 1, 2, 1, 4, 8,
        "target_dense_operand", "1115fk", "target_dense_operand", "1115fo", "20261119formal2",
        DENSE_PHASES, {"native": "dense", "fake": None}),
    "expert_replicas": TimingCase("expert_replicas", "qwen", 8, 1, 2, 2, 8, 32,
        "target_qwen_native_work", "20261117x", "target_qwen_expert_operand", "20261118d",
        "20261120qwenformal3", DENSE_PHASES,
        {"native": TASK / "target_qwen_expert_replicas_native_residual_policy_20261120.json", "fake": None}, True),
    "tensor_parallel": TimingCase("tensor_parallel", "qwen", 8, 2, 2, 2, 8, 16,
        "target_qwen_tp_native_work", "20261118r", "target_qwen_tp_operand", "20261118v",
        "20261120qwenformal3", DENSE_PHASES,
        {"native": TASK / "target_qwen_tensor_parallel_native_residual_policy_20261120.json", "fake": None}, True),
}


def get_case(name="dense"):
    if isinstance(name, TimingCase):
        return name
    try:
        return CASES[name]
    except KeyError as failure:
        raise ValueError("Unregistered target timing case: " + str(name)) from failure


def training_arguments(case, business):
    case = get_case(case)
    row = next(row for row in business["commands"] if row.get("case") == case.name)
    command = row["command"]
    position = next(index for index, argument in enumerate(command)
                    if Path(argument).name == "capture_target_qwen_parallel_inputs.py")
    capture_values = {"--target-source", "--parallel-input-directory", "--output-directory",
                      "--warmup-steps", "--timing-mode"}
    capture_flags = {"--audit-work", "--deterministic-backward"}
    arguments = []
    position += 1
    while position < len(command):
        argument = command[position]
        if argument in capture_values:
            position += 2
        elif argument in capture_flags:
            position += 1
        else:
            arguments.append(argument)
            position += 1
    for option, wanted in (("--tensor-model-parallel-size", case.tp),
                           ("--pipeline-model-parallel-size", case.pp),
                           ("--expert-model-parallel-size", case.ep),
                           ("--global-batch-size", case.global_batch), ("--train-iters", 15)):
        if arguments[arguments.index(option) + 1] != str(wanted):
            raise ValueError("Accepted native arguments disagree with registry: " + option)
    if row["world_size"] != case.world or row["steps"] != 15:
        raise ValueError("Accepted native rank/window differs from registry")
    return arguments


def worker_recipe(prior, temporary, cloud, cpu=8):
    recipe = prior["command"][2].split("exec ", 1)[0]
    lines = [line for line in recipe.splitlines() if not line.startswith((
        "mkdir ", "export TMPDIR=", "export TRITON_CACHE_DIR=", "export TORCHINDUCTOR_CACHE_DIR=",
        "export NCCL_DEBUG_FILE="))]
    lines.extend((f"mkdir -p {temporary}", f"export TMPDIR={temporary}",
                  f"export TRITON_CACHE_DIR={temporary}/triton",
                  f"export TORCHINDUCTOR_CACHE_DIR={temporary}/inductor",
                  f"export NCCL_DEBUG_FILE={cloud}/nccl.%h.%p.log",
                  f"export OMP_NUM_THREADS={cpu}", f"export MKL_NUM_THREADS={cpu}"))
    return "set -euo pipefail\numask 022\n" + "\n".join(lines) + "\n"


def socket_path(temporary):
    return str(Path(temporary) / "pymp-xxxxxxxx/listener-xxxxxxxx")
