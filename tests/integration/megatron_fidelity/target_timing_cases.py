"""One registry for target timing protocols, topology, inputs and residual policies."""

from copy import deepcopy
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[3]
TASK = ROOT / "task_memory/task_2026-11-12_megatron_trace_fidelity_migration"
CLOUD = Path("/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112")
IMAGE = "hub.i.basemind.com/mg-echo/megatron-h800@sha256:b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4"
CLOUD_MOUNTS = ("juicefs+s3://oss.i.shaipower.com/codesign-exp:/mnt/codesign-exp",)
RECORDING_PURPOSE = 'deterministic-operand-measurement'
RECORDING_CASES = ('dense_te_cp1_s4096_pp4_det', 'dense_te_cp2_s4096_pp4_det')
REGISTERED_OPERAND_RECORDING_OWNERS = {
    ('dense_te_cp1_s4096_pp4_det', 'op1128a'): '23172cc2c98f3af2d0213955fd12617d9c4754050db92d899b6bcc7843554bbe',
    ('dense_te_cp2_s4096_pp4_det', 'op1128a'): 'ae0ac6baf93b9f333368c3fc81804bc1b2bf36e9dead5eb5489b41a7ae26f80b',
}
MEMORY_PURPOSE = 'strict-replay-memory-pilot'

# Observable definitions, not a physical certificate or resource authorization.
ACCEPTANCE_CONTRACTS = {
    'empirical-launch-active-v1': {
        'cases': ['dense_te_cp1_s4096_pp4_det', 'dense_te_cp2_s4096_pp4_det'],
        'compute': 'profiled replay versus launch-attributed native GPU-active union, total and each phase',
        'step': 'event-on scheduler versus matched unprofiled native rank-maximum step',
        'policy_treatment': 'all declared candidates must pass; no held-out winner selection',
        'physical_clock_certified': False,
        'sensitivity_width_required': False,
    },
}


def check_operand_identity(case, *records):
    if not all(isinstance(record, dict) for record in records):
        raise ValueError("Invalid operand identity receipt")
    if case.recording_marker is not None:
        for record in records:
            if ('memory_marker' in record or 'receipt_version' in record or
                    any(record.get(k) != v for k, v in case.recording_identity.items())):
                raise ValueError('Foreign operand recording purpose or marker')
    elif any('recording_marker' in record for record in records):
        raise ValueError('Foreign marked operand evidence')
    elif case.is_memory_pilot:
        from memory_pilot import operand_identity, require_header
        expected = operand_identity(case)
        for record in records:
            require_header(case, record)
            if any(record.get(k) != v for k, v in expected.items()):
                raise ValueError('Foreign memory operand window/directory')
    elif any(any(k in record for k in ('memory_marker', 'purpose', 'receipt_version')) for record in records):
        raise ValueError('Foreign marked operand evidence')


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
    overlap_grad_reduce: bool = False
    bucket_size: int | None = None
    configuration: Path | None = None
    cp: int = 1
    # Older cases share a stem per family; a new case names its own so it cannot
    # inherit published evidence. Existing positional calls keep these last.
    timing_stem: str | None = None

    transformer_impl: str = "local"
    # A replay retry can keep the released native timing and its recording-time readiness.
    released_timing_marker: str | None = None

    context_operands: str | None = None
    operand_readiness: str | None = None
    argument_qualification: str | None = None
    pilot_steps: int | None = None

    # Names the measured witness that lets a diagnostic profile attribute schedule gaps and launch
    # ancestry for this case. A case whose replay profile has not been measured leaves it unset and
    # the diagnostic reader refuses rather than attributing another case's witness.
    diagnostic_bookkeeping: str | None = None

    memory_marker: str | None = None
    attention_deterministic: bool = False
    operand_purpose: str | None = None
    fit_depth: int | None = None

    recording_marker: str | None = None
    acceptance_contract: str | None = None

    @property
    def recording_identity(self):
        if self.recording_marker is None:
            return {}
        return dict(purpose=RECORDING_PURPOSE, recording_marker=self.recording_marker)

    def __post_init__(self):
        if self.is_memory_pilot and self.attention_deterministic:
            raise ValueError('Memory pilot requires default attention')
        if self.recording_marker is not None:
            if not (self.operand_purpose == RECORDING_PURPOSE and self.memory_marker is None
                    and self.attention_deterministic and self.name in RECORDING_CASES and self.pilot_steps == 2
                    and isinstance(self.recording_marker, str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', self.recording_marker)):
                raise ValueError('Operand recording requires a valid marker and deterministic two-step PP4 case')
        elif self.operand_purpose not in (None, MEMORY_PURPOSE) or self.is_memory_pilot != (self.memory_marker is not None):
            raise ValueError('Operand purpose and run marker disagree')

    @property
    def is_memory_pilot(self):
        return self.operand_purpose == MEMORY_PURPOSE

    @property
    def requires_attention_readback(self):
        return self.is_memory_pilot or self.attention_deterministic

    @property
    def attention_environment(self):
        return '0' if self.attention_deterministic else '1'

    @property
    def worker_environment(self):
        return {'NVTE_ALLOW_NONDETERMINISTIC_ALGO': self.attention_environment} if self.requires_attention_readback else {}

    @property
    def steps(self):
        return 15 if self.pilot_steps is None else self.pilot_steps

    def operand_window(self, steps=None, *, memory_marker=None, recording_marker=None):
        if recording_marker is not None and (steps != 2 or memory_marker is not None or self.pilot_steps is not None):
            raise ValueError('Operand recording requires its own two-step window')
        if memory_marker is not None:
            if self.attention_deterministic:
                raise ValueError("Memory pilot requires default attention")
            if self.name not in FIT_LADDER[0][1] or steps != FIT_STEPS or not isinstance(memory_marker, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", memory_marker):
                raise ValueError("Memory pilot requires a fresh marker and the full-depth two-step fit case")
        if steps is None:
            return self
        if not self.context_operands and not (self.cp == 1 and self.fit_depth is not None):
            raise ValueError(f"{self.name}: shortened operand windows require a registered fit case or CP operand protocol")
        if type(steps) is not int or not 0 < steps < 15:
            raise ValueError("An operand pilot needs between 1 and 14 training steps")
        purpose = MEMORY_PURPOSE if memory_marker is not None else None
        suffix = f"_pilot{steps}" + (f"_memory_{memory_marker}" if purpose else "")
        readiness = self.operand_readiness
        if memory_marker is not None and self.context_operands:
            readiness = f"{self.prefix}_wire_memory_{memory_marker}.json"
        if recording_marker is not None:
            purpose = RECORDING_PURPOSE
            suffix += f"_measurement_{recording_marker}"
            if self.context_operands:
                readiness = f"{self.prefix}_wire_measurement_{recording_marker}.json"
        return replace(self, pilot_steps=steps, recording_marker=recording_marker, operand_purpose=purpose, memory_marker=memory_marker,
                       native_marker=self.native_marker + suffix,
                       operand_marker=self.operand_marker + suffix,
                       argument_qualification=self.evidence()["cpu_qualification"].name,
                       operand_readiness=readiness)

    @property
    def dense_te(self):
        return self.family == "dense" and self.transformer_impl == "transformer_engine"

    @property
    def native_timing_marker(self):
        return self.released_timing_marker or self.marker

    def bucket_layout(self, rank, native_business=None):
        """Read only hash-bound native reports; capture itself never calls this."""
        if not self.overlap_grad_reduce:
            return []
        if (native_business is None or not native_business.get("execution_completed")
                or not native_business.get("qualified_native_operands")
                or native_business.get("case") != self.name):
            raise ValueError("Overlap bucket layout requires fresh native operand evidence")
        row = next(row for row in native_business["ranks"] if row["rank"] == rank)
        report_path = Path(row["report"]).resolve()
        layout = row.get("bucket_layout")
        if (not isinstance(row.get("report_sha256"), str) or len(row["report_sha256"]) != 64
                or not isinstance(layout, list) or not layout):
            raise ValueError("Native overlap report is not bound to this case and rank")
        if report_path.is_file():
            if sha256_file(report_path) != row["report_sha256"]:
                raise ValueError("Native overlap rank report changed after publication")
            report = json.loads(report_path.read_text())
            if (report.get("logical_rank") != rank or report.get("case") != self.name
                    or report.get("execution_completed") is not True
                    or report.get("overlap_grad_reduce") is not True
                    or report.get("ddp_bucket_size") != self.bucket_size
                    or report.get("bucket_layout_source") != "native_grad_data_tensor_identity"
                    or report.get("bucket_layout") != layout):
                raise ValueError("Native overlap report layout differs from its published summary")
        return layout

    @property
    def prefix(self):
        if self.timing_stem is not None:
            return self.timing_stem
        if self.family == "dense":
            return "target_dense_overlap" if self.overlap_grad_reduce else "target_dense"
        return "target_qwen_" + self.name

    def evidence(self, task=TASK):
        if self.configuration is not None:
            return {
                "native_submission": Path(task) / f"{self.native_stem}_submission_{self.native_marker}.json",
                "native_business": Path(task) / f"{self.native_stem}_business_{self.native_marker}.json",
                "native_verified": Path(task) / f"{self.native_stem}_{self.native_marker}_verified.json",
                "cpu_qualification": Path(task) / (self.argument_qualification or f"{self.operand_stem}_cpu_{self.operand_marker}.json"),
                "qualification_submission": Path(task) / f"{self.operand_stem}_qualification_submission_{self.operand_marker}.json",
                "qualification": Path(task) / f"{self.operand_stem}s_{self.operand_marker}.json",
                "readiness": Path(task) / (self.operand_readiness or f"{self.prefix}_timing_cpu_{self.native_timing_marker}.json"),
                "configuration": self.configuration,
            }
        qualification_stem = f"{self.operand_stem}_qualification" if self.family == "dense" else self.operand_stem
        qualification_name = qualification_stem if self.family == "dense" else f"{self.operand_stem}s"
        evidence = {
            "native_submission": Path(task) / f"{self.native_stem}_submission_{self.native_marker}.json",
            "native_business": Path(task) / f"{self.native_stem}_business_{self.native_marker}.json",
            "qualification_submission": Path(task) / f"{qualification_stem}_submission_{self.operand_marker}.json",
            "qualification": Path(task) / f"{qualification_name}_{self.operand_marker}.json",
            "readiness": Path(task) / (self.operand_readiness or "target_qwen_timing_replay_cpu_20261119zzdi.json"),
        }
        if self.family == "dense":
            evidence.update(
                native_verified=Path(task) / f"{self.native_stem}_{self.native_marker}_verified.json",
                cpu_qualification=Path(task) / (self.argument_qualification or f"{self.native_stem}_cpu_{self.native_marker}.json"))
        return evidence

    def qualification_directory(self):
        stem = (self.operand_stem.removesuffix("_operand") + "_qualification"
                if self.family == "dense" and self.configuration is None else self.operand_stem + "s")
        return CLOUD / f"{stem}_{self.operand_marker}"

    def native_directory(self):
        stem = self.native_stem + ("s" if self.family == "dense" and self.configuration is None else "")
        return CLOUD / f"{stem}_{self.native_marker}"

    def stage_ranks(self, stage):
        width = self.world // self.pp
        return range(stage * width, (stage + 1) * width)

    def pipeline_neighbors(self, rank):
        """Previous activation source and next output-gradient source in this lane."""
        if rank not in range(self.world):
            raise ValueError(f"{self.name}: pipeline rank {rank} outside the world")
        width = self.world // self.pp
        return (rank - width if rank >= width else None,
                rank + width if rank + width < self.world else None)

    def strict_sample_ranks(self):
        """One rank per pipeline role, retaining the last lane on the loss stage."""
        return tuple(self.stage_ranks(i)[-1 if i == self.pp - 1 else 0] for i in range(self.pp))

    def pipeline_receives_per_step(self, rank):
        return self.microbatches * sum(peer is not None for peer in self.pipeline_neighbors(rank))


CASES = {
    "dense": TimingCase("dense", "dense", 4, 1, 2, 1, 4, 8,
        "target_dense_operand", "20261207flags1", "target_dense_operand", "20261208host1", "20261119formal2",
        DENSE_PHASES, {"native": "dense", "fake": None},
        operand_readiness="target_dense_timing_cpu_20261208host1.json"),
    "expert_replicas": TimingCase("expert_replicas", "qwen", 8, 1, 2, 2, 8, 32,
        "target_qwen_native_work", "20261117x", "target_qwen_expert_operand", "20261208archive1",
        "20261120qwenformal3", DENSE_PHASES,
        {"native": TASK / "target_qwen_expert_replicas_native_residual_policy_20261120.json", "fake": None}, True, transformer_impl="transformer_engine",
        operand_readiness="target_qwen_timing_replay_cpu_20261210s1.json"),
    "tensor_parallel": TimingCase("tensor_parallel", "qwen", 8, 2, 2, 2, 8, 16,
        "target_qwen_tp_native_work", "20261118r", "target_qwen_tp_operand", "20261208archive1",
        "20261120qwenformal3", DENSE_PHASES,
        {"native": TASK / "target_qwen_tensor_parallel_native_residual_policy_20261120.json", "fake": None}, True, transformer_impl="transformer_engine",
        operand_readiness="target_qwen_timing_replay_cpu_20261210s1.json"),
}

# Each overlap case owns fresh initialization, reductions, TP/EP and PP operands.
_OVERLAP = Path(__file__).with_name("overlap_cases")
CASES.update({
    "dense_overlap": TimingCase("dense_overlap", "dense", 4, 1, 2, 1, 4, 8,
        "target_dense_overlap_native_inputs", "20261210clk2", "target_dense_overlap_operand", "20261210clk2",
        "20261121b3formal4", DENSE_PHASES, {"native": None, "fake": None},
        overlap_grad_reduce=True, bucket_size=10_000_000, configuration=_OVERLAP / "dense_overlap.json",
        operand_readiness="target_dense_overlap_timing_cpu_20261210clk2.json"),
    "expert_replicas_overlap": TimingCase("expert_replicas_overlap", "qwen", 8, 1, 2, 2, 8, 32,
        "target_qwen_expert_replicas_overlap_native_inputs", "20261210qov3",
        "target_qwen_expert_replicas_overlap_operand", "20261210qov3", "20261121b3formal",
        DENSE_PHASES, {"native": TASK / "target_qwen_expert_replicas_overlap_native_residual_policy_20261210.json",
                       "fake": TASK / "target_qwen_expert_replicas_overlap_fake_residual_policy_20261210.json"}, True, True, 40_000_000,
        _OVERLAP / "expert_replicas_overlap.json", transformer_impl="transformer_engine",
        operand_readiness="target_qwen_expert_replicas_overlap_timing_cpu_20261210qov3.json"),
})

PHASE_M_TIMING_CASES = tuple(CASES)


def dense_te_case(name, world, cp, marker, *, pp=2):
    stem = f"target_{name}"
    return TimingCase(name, "dense", world, 1, pp, 1, 4, 4,
        f"{stem}_native_inputs", marker + "inputs", f"{stem}_operand", marker + "operands",
        marker + "formal", DENSE_PHASES, {"native": None, "fake": None},
        configuration=Path(__file__).with_name("frozen_cases") / f"{name}.json",
        cp=cp, timing_stem=stem, transformer_impl="transformer_engine")


for case in (replace(dense_te_case("dense_te_cp1", 2, 1, "20261205cp1"),
                     released_timing_marker="20261125cp1formal",
                     operand_readiness="target_dense_te_cp1_timing_cpu_20261205cp1readiness.json"),
             replace(dense_te_case("dense_te_cp2", 4, 2, "20261125cp2"),
                     context_operands="p2p_causal_bf16_cp2",
                     diagnostic_bookkeeping="cp2_pilot_bookkeeping",
                     argument_qualification="target_dense_te_cp2_exchange_cpu_20261125cp2inputs.json",
                     operand_readiness="cp2_operand_path_cpu_gates_20261125.json"),
             dense_te_case("dense_te_cp1_s4096", 2, 1, "20261126cp1s4096"),
             replace(dense_te_case("dense_te_cp2_s4096", 4, 2, "20261126cp2s4096"),
                     context_operands="p2p_causal_bf16_cp2",
                     argument_qualification="target_dense_te_cp2_s4096_exchange_cpu_20261126cp2s4096inputs.json",
                     operand_readiness="target_dense_te_cp2_s4096_operand_path_cpu_gates_20261126cp2s4096inputs.json")):
    CASES[case.name] = case

# Both depths use the same four-stage topology and CP protocol under distinct identities.
for cp in (1, 2):
    for suffix, depth, deterministic in (("", 32, False), ("_l28", 28, False), ("_det", 32, True)):
        name = f"dense_te_cp{cp}_s4096_pp4{suffix}"
        marker = f"20261126cp{cp}s4096pp4{suffix.lstrip('_')}"
        case = replace(dense_te_case(name, 4 * cp, cp, marker, pp=4),
                       fit_depth=depth, attention_deterministic=deterministic,
                       acceptance_contract=next((key for key, contract in ACCEPTANCE_CONTRACTS.items()
                                                 if name in contract['cases']), None))
        if cp > 1:
            case = replace(case, context_operands="p2p_causal_bf16_cp2",
                           argument_qualification=f"{case.prefix}_exchange_cpu_{case.native_marker}.json",
                           operand_readiness=f"{case.prefix}_operand_path_cpu_gates_{case.native_marker}.json")
        CASES[name] = case

# A rung is a *pair*: the control and the CP job must fit at the same depth.
# This is a fit protocol, not a change to the ordinary 15-step operand window.
def fit_ladder(deterministic):
    cases = [c for c in CASES.values() if c.fit_depth is not None and c.attention_deterministic is deterministic]
    return tuple((depth, tuple(c.name for c in cases if c.fit_depth == depth))
                 for depth in sorted({c.fit_depth for c in cases}, reverse=True))


FIT_LADDER = fit_ladder(False)
FIT_STEPS = 2
FIT_REPETITIONS = 2
FIT_CPU_DIRECTORY = Path(__file__).with_name("fit_preparation")

for case in (dense_te_case("dense_te_cp1_s4096_l28", 2, 1, "20261126cp1s4096l28"),
             replace(dense_te_case("dense_te_cp2_s4096_l28", 4, 2, "20261126cp2s4096l28"),
                     context_operands="p2p_causal_bf16_cp2",
                     argument_qualification="target_dense_te_cp2_s4096_l28_exchange_cpu_20261126cp2s4096l28inputs.json",
                     operand_readiness="target_dense_te_cp2_s4096_l28_operand_path_cpu_gates_20261126cp2s4096l28inputs.json")):
    CASES[case.name] = case


def fit_case(name):
    case = get_case(name)
    if case.fit_depth is not None:
        return case, case.fit_depth
    raise ValueError(f"{name}: not a registered memory fit rung")


def fit_cpu_paths(name, *, memory_marker=None, recording_marker=None):
    case, _ = fit_case(name)
    # Generic CPU preparation is reusable by a pilot. It is not the additional
    # structural/wire qualification required in a CP2 operand-readiness slot.
    window = case.operand_window(FIT_STEPS, memory_marker=memory_marker, recording_marker=recording_marker)
    directory = FIT_CPU_DIRECTORY / case.name
    if recording_marker is not None:
        directory = directory / 'operand-measurement' / recording_marker
    else:
        directory = directory / "screen-memory-v1" / window.memory_marker if window.is_memory_pilot else directory / "screen-v5"
    return case.evidence(directory)["cpu_qualification"], directory / "generic_readiness.json"


CP2_OPERANDS = CASES["dense_te_cp2"]


def get_case(name="dense"):
    if isinstance(name, TimingCase):
        return name
    try:
        return CASES[name]
    except KeyError as failure:
        raise ValueError("Unregistered target timing case: " + str(name)) from failure


def recorded_window(record):
    return get_case(record['case']).operand_window(record.get('pilot_steps'), memory_marker=record.get('memory_marker'),
                                                   recording_marker=record.get('recording_marker'))


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def training_arguments(case, business):
    case = get_case(case)
    # A new case freezes its own arguments; older cases recover them from accepted native work.
    if case.configuration is not None:
        configuration = json.loads(case.configuration.read_text())
        if (configuration["case"] != case.name or configuration["bucket_size"] != case.bucket_size
                or configuration["world_size"] != case.world):
            raise ValueError("Frozen configuration differs from registry")
        arguments = configuration["arguments"]
        if arguments[arguments.index("--transformer-impl") + 1] != case.transformer_impl:
            raise ValueError("Frozen transformer implementation differs from registry")
        if case.overlap_grad_reduce and (arguments.count("--overlap-grad-reduce") != 1
                or arguments[arguments.index("--ddp-bucket-size") + 1] != str(case.bucket_size)):
            raise ValueError("Frozen overlap arguments omit overlap or explicit bucket size")
        # An absent flag means the target's own default of one; anything above one must be explicit.
        frozen_cp = (arguments[arguments.index("--context-parallel-size") + 1]
                     if "--context-parallel-size" in arguments else "1")
        if frozen_cp != str(case.cp):
            raise ValueError("Frozen arguments disagree with the registry context-parallel size")
        if case.pilot_steps is not None:
            arguments[arguments.index("--train-iters") + 1] = str(case.pilot_steps)
        if business is not None:
            row = next(row for row in business["commands"] if row.get("case") == case.name)
            command = row["training_arguments"]
            if command != arguments:
                raise ValueError("Native operands used different training arguments")
        return list(arguments)
    if case.family == "dense":
        command = business["command"]
        ranks = business["ranks"]
        if (sorted(rank["rank"] for rank in ranks) != list(range(case.world))
                or business["total_rank_steps"] != case.world * case.steps
                or any([step["step"] for step in rank["steps"]] != list(range(case.steps)) for rank in ranks)):
            raise ValueError("Accepted native rank/window differs from registry")
        capture_entry = "capture_target_native.py"
    else:
        row = next(row for row in business["commands"] if row.get("case") == case.name)
        command = row["command"]
        if row["world_size"] != case.world or row["steps"] != 15:
            raise ValueError("Accepted native rank/window differs from registry")
        capture_entry = "capture_target_qwen_parallel_inputs.py"
    position = next(index for index, argument in enumerate(command) if Path(argument).name == capture_entry)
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
        # The native Dense command uses Megatron's default EP=1 without adding a flag.
        if option == "--expert-model-parallel-size" and case.family == "dense" and case.ep == 1 and option not in arguments:
            continue
        if arguments[arguments.index(option) + 1] != str(wanted):
            raise ValueError("Accepted native arguments disagree with registry: " + option)
    return arguments


def worker_recipe(prior, temporary, cloud, cpu=8, *, case=None):
    recipe = prior["command"][2].split("exec ", 1)[0]
    lines = [line for line in recipe.splitlines() if not line.startswith((
        "mkdir ", "export TMPDIR=", "export TRITON_CACHE_DIR=", "export TORCHINDUCTOR_CACHE_DIR=",
        "export NCCL_DEBUG_FILE="))]
    if case is not None:
        for key, value in case.worker_environment.items():
            lines = [line for line in lines if not line.startswith(f'export {key}=')]
            lines.append(f'export {key}={value}')
    lines.extend((f"mkdir -p {temporary}", f"export TMPDIR={temporary}",
                  f"export TRITON_CACHE_DIR={temporary}/triton",
                  f"export TORCHINDUCTOR_CACHE_DIR={temporary}/inductor",
                  f"export NCCL_DEBUG_FILE={cloud}/nccl.%h.%p.log",
                  f"export OMP_NUM_THREADS={cpu}", f"export MKL_NUM_THREADS={cpu}"))
    return "set -euo pipefail\numask 022\n" + "\n".join(lines) + "\n"


def socket_path(temporary):
    return str(Path(temporary) / "pymp-xxxxxxxx/listener-xxxxxxxx")


# Schema 2 had no version tag. Keep its exact policy and bounds for readback only.
# Future changes add a version; changing the active version never reinterprets a plan.
_LEGACY_POLICY = {
    "limit_minutes": 105, "replacement_count": 1, "aggregate_gpu_limit": 8,
    "external_causes": ["controller_stop", "Preempted", "Evicted"],
    "pci_device_id": "0x232410DE",  # GH100 H800; exclude the PCIe and H800L device IDs.
    "runtime": {"model": "NVIDIA H800", "driver": "570.124.06", "image": IMAGE,
                "interpreter": "/data/ycfeng/envs/megatron-core020-cu130/bin/python",
                "python": "3.12.13", "libraries": {"torch": "2.11.0", "transformer-engine": "2.20.2",
                                                   "triton": "3.6.0", "numpy": "2.2.6"},
                "cpu": 8, "omp_threads": 8, "mkl_threads": 8},
}

_LEGACY_MINUTES = {"dense_te_cp1": {
    f"rank{rank}/{unit}": minutes for rank in range(2)
    for unit, minutes in (("strict", 55), ("rep0", 104), ("rep1", 104), ("rep2", 104))}}


def _cp1_bound(unit):
    # Registered operational allowances, not measured native or replay samples. Do
    # not charge startup or in-command work again on top of the observed span.
    if unit == "strict":
        parts = [(45.47, "Container start through first timed command (rank 0); includes cold strict child and input checks"),
                 (9.53, "Allowance for remaining allocation startup, rounding and strict worker publication")]
    else:
        parts = [(96, "Four cold children at the observed 16–24 minute upper end, including in-command reads/checks and profiling"),
                 (8, "Allowance for allocation startup, out-of-command checks, remaining Nsight finalization and publication")]
    return {"upper_elapsed_minutes": sum(minutes for minutes, _ in parts),
            "source": "20261126cp1formal2 operational elapsed; two repetitions took 138.86 min; conservative registration for both ranks",
            "components": [{"minutes": minutes, "evidence": evidence} for minutes, evidence in parts]}


_COLD2_REPORT_SHA256 = {
    "dense_te_cp1_s4096_pp4_det": "5d220684733cdd965b533dc5ff32d4ce1c4f7254cb428e92293f415407cd7406",
    "dense_te_cp2_s4096_pp4_det": "eed28a7de0df5d71b10770b52b8c0d3ee6db73948094e7594345a98dffd0d827",
}


def historical_cold2_report_sha256(case_name, recording_marker="op1128a"):
    """Return the archived report pin independently of the selected allocation policy."""
    if recording_marker != "op1128a":
        raise KeyError((case_name, recording_marker))
    return _COLD2_REPORT_SHA256[case_name]


def _cold_allocation_bounds(case_name, expected_sha256, marker="op1128a"):
    path = TASK / f"target_{case_name}_operand_pilot2_{marker}_cold2_bounds.json"
    if path.is_symlink():
        raise ValueError(f"{path}: cold allocation report is a symlink")
    if path.resolve().parent != TASK:
        raise ValueError(f"{path}: cold allocation report escapes active task directory")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError(f"{path}: cold allocation report SHA-256 mismatch")
    report = json.loads(raw)
    if not isinstance(report, dict) or report.get("case") != case_name or report.get("recording_marker") != marker:
        raise ValueError(f"{path}: cold allocation report case or recording marker mismatch")
    bounds = report.get("allocation_v1")
    if report.get("blockers") != {} or not isinstance(bounds, dict) or not bounds:
        raise ValueError(f"{path}: expected an unblocked, non-empty allocation_v1")
    return bounds


@dataclass(frozen=True)
class SealedAllocationBounds:
    case_name: str
    marker: str
    expected_sha256: str


def resolve_allocation_bounds(entry):
    if isinstance(entry, SealedAllocationBounds):
        return _cold_allocation_bounds(entry.case_name, entry.expected_sha256, entry.marker)
    return entry


# Evidence validation is explicit per case; registering a route supplies no elapsed bound.
ALLOCATION_EVIDENCE = {
    "dense": "operational",
    "expert_replicas": "operational",
    "tensor_parallel": "operational",
    "dense_overlap": "operational",
    "expert_replicas_overlap": "operational",
    "dense_te_cp1": "operational",
    "dense_te_cp2": "operational",
    **{name: "operand-pilot" for name in RECORDING_CASES},
}


ACTIVE_POLICY = "allocation-v1"
ALLOCATION_POLICY = {k: deepcopy(v) for k, v in _LEGACY_POLICY.items() if k != "limit_minutes"}
ALLOCATION_POLICY.update(version="allocation-v1", preemptible_minutes=120, margin_minutes=15,
                         window="Allocation startup through worker publication; excludes queue delay and post-terminal host release")
REPLAY_POLICIES = {
    "schema-2": (_LEGACY_POLICY, _LEGACY_MINUTES),
    "allocation-v1": (ALLOCATION_POLICY, {
        "dense_te_cp1": {f"rank{rank}/{unit}": _cp1_bound(unit)
                         for rank in range(2) for unit in ("strict", "rep0", "rep1", "rep2")},
        **{name: SealedAllocationBounds(name, "op1128a", digest) for name, digest in _COLD2_REPORT_SHA256.items()},
    }),
}

# Keep older immutable matrices readable under their original admission policy.
PHASE_M_POLICY = "allocation-v1-phase-m"
REPLAY_POLICIES[PHASE_M_POLICY] = (
    dict(ALLOCATION_POLICY, version=PHASE_M_POLICY, aggregate_gpu_limit=None),
    {**REPLAY_POLICIES[ACTIVE_POLICY][1],
     "expert_replicas_overlap": SealedAllocationBounds(
         "expert_replicas_overlap", "d10qov3opestimate1",
         "8c6d730f7c4dce7d334eba72d4ca37b3db7ca9c930d428f32acd5ac2cd9f67a3")},
)

def allocation_policy(case):
    return PHASE_M_POLICY if case.name in PHASE_M_TIMING_CASES else ACTIVE_POLICY
