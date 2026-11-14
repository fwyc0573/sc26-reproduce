# Target Qwen Native GPU Constructor Qualification

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-15 | Independently verified four native H800 constructors, canonical publication, terminal status and source release. |

## Result and purpose

PASS for the required GPU constructor prerequisite. The pinned target builds both original Qwen configurations at first and last pipeline stages using its native fake process groups. The native AlltoAll dispatcher creates a real CUDA stream, and each model uses TopKRouter and TEGroupedMLP with ordinary routing. The dataset and configuration readiness passed on CPU before submission. This settles reachable GPU initialization APIs without requesting the eight-GPU training allocation.

## Commands and environment

```bash
bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh /data/ycfeng/tmp/megatron-target-qwen-constructors-launch-1115gu.py
```

Worker `/data/ycfeng/tmp/megatron-target-qwen-constructors-worker-1115gu.py` runs `tests/integration/megatron_fidelity/probe_target_qwen_constructors.py`. Exact commands and prepared hashes are in `target_qwen_constructors_submission_1115gu.json` and `target_qwen_constructors_business_1115gu.json`. The preparatory SDK resource verifier originally compared serialized quantities with integers; its failure and actual submission sequence remain recorded in `target_qwen_constructors_preflight_1115gu.json`. The actual payload was independently verified, and the launcher performed its own input/source/resource checks before worker creation.

Job `exp-1115-054826-966378`, creator i-fengyicheng, codesign, one H800, eight CPU, 32000Mi. Node gpu-h800-0002. Python 3.12.13, Torch 2.11.0+cu130, CUDA13, pinned source core_v0.20.0 / 685fb8bd970185e9ac3283fe32a5d6667bf4b268. Native model execution uses the prepared locally mounted runtime. Image digest b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4. Native BF16 configuration requires NaN checking True; fake admission sets it False, so the matched native True value is restored before configuration/model creation.

| Case | Logical rank | TP / EP / expert TP | Parameters | Expected and observed | Verdict |
| --- | --- | --- | --- | --- | --- |
| expert_replicas | 0 | 1 / 2 / 1 | 232994304 | Six layers, sixteen local experts, CUDA BF16 finite, first stage | PASS |
| expert_replicas | 7 | 1 / 2 / 1 | 232995328 | Six layers, sixteen local experts, CUDA BF16 finite, last stage | PASS |
| tensor_parallel | 0 | 2 / 2 / 2 | 116602368 | Six layers, sixteen local experts, CUDA BF16 finite, first stage | PASS |
| tensor_parallel | 7 | 2 / 2 / 2 | 116603392 | Six layers, sixteen local experts, CUDA BF16 finite, last stage | PASS |

Every stage independently matches all 26 qualified core fields. Actual H800 UUID is retained in the business report. Owner session11889 exited0 and was explicitly consumed. Personal Python API inspection `current_readers_1115ha.json` verifies Succeeded, container exit0/restart0, creator, exact local NFS source and image. All1659 frozen sources match. Authenticated cloud reads independently match business/constructor contents and retain canonical hashes in `target_qwen_constructors_cloud_verified_1115ha.json`; final checks are in `target_qwen_constructors_verified_1115ha.json`. Only this finished reader is released. The two Dense GPU launchers remain alive at five total H800s.

Cloud evidence remains under `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_qwen_constructors_1115gu/`: constructors.json, constructors.log and business.json. No model checkpoints or tensor copies were retained locally.

## Verification limits

This verifies CUDA initialization and actual native constructors, not expert arithmetic, remote communication, auxiliary-loss training, strict fake state or timing. Relative compute/simulation errors are not available at this stage. Complete target Qwen audit integration remains pending until relevant source readers release; the Dense guard is preserved.
