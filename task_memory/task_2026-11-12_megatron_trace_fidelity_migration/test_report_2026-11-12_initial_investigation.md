# Initial Investigation Verification

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-12 | Recorded source/worktree checks and public metadata query results. |
| 2026-11-12 | Added Q1 decision checks and Q2 stable/main source and runtime evidence. |
| 2026-11-12 | Added Q2 acceptance and static verification of model-scope evidence for Q3. |
| 2026-11-12 | Added Q3 acceptance and Q4 model-size/configuration evidence. |
| 2026-11-12 | Added Q4 sequence verification and six CPU-only group checks supporting Q5's resource candidates. |
| 2026-11-12 | Added Q5 acceptance and two synthetic checks of existing comparison accounting for Q6. |
| 2026-11-12 | Recorded Q6 acceptance, CPU trace-control reproduction, remote image-config verification, and asset identity checks. |

## Environment

- Host: `kun-workspace-vgen2`; shell: zsh.
- Local interpreter: `/usr/bin/python3`, Python 3.10.6. No conda environment was activated.
- Original repository: `/data/ycfeng/sc26-reproduce`.
- Task worktree: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-megatron-upgrade`.
- No GPU allocation, training, simulation, image pull, or dependency installation was performed.

## Checks

| Check | Expected / passing condition | Actual | Result |
| --- | --- | --- | --- |
| `git status --short --branch` before edits | No existing modifications to disturb | Clean `sc26-ae-functional` | PASS |
| `git rev-parse HEAD` | Capture exact baseline | `f43a0510bf2468c615f53e0848041f63c1f74748` | PASS |
| `cat megatron/core/package_info.py` | Identify declared version without claiming exact ancestry | `0.7.0rc0` | PASS |
| Read timer and reference source paths in `notes.md` | Identify concrete measurement semantics and reusable components | Mixed timer paths, metadata-only communication, existing reference/extraction code | PASS, static only |
| Read `SC26-AE/evidence/INDEX.md` and fresh reports | Determine whether existing reports establish accuracy | Reports explicitly qualify only functional behavior | PASS, no fidelity result |
| `python` public API query | Obtain public metadata | `zsh: command not found: python` | FAIL, interpreter invocation only |
| Same query with `python3` | Obtain release/main identity and publication/commit timestamps | Values recorded in `notes.md` | PASS |
| `git worktree add -b trace-fidelity-megatron-upgrade /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-megatron-upgrade HEAD` | Create requested isolated branch at baseline | Git reported new branch and HEAD `f43a051` | PASS |

## Public Metadata Query

Executed from the original repository using the host Python standard library:

```bash
python3 - <<'PY'
import json, urllib.request
urls = {
 'latest_release': 'https://api.github.com/repos/NVIDIA/Megatron-LM/releases/latest',
 'main_commit': 'https://api.github.com/repos/NVIDIA/Megatron-LM/commits/main',
}
for name, url in urls.items():
    try:
        request = urllib.request.Request(url, headers={'Accept': 'application/vnd.github+json', 'User-Agent': 'megatron-migration-investigation'})
        with urllib.request.urlopen(request, timeout=20) as response:
            payload = json.load(response)
        if name == 'latest_release':
            result = {key: payload.get(key) for key in ('tag_name', 'published_at', 'prerelease', 'target_commitish', 'html_url')}
        else:
            result = {'sha': payload['sha'], 'date': payload['commit']['committer']['date'], 'message': payload['commit']['message'].splitlines()[0], 'html_url': payload['html_url']}
        print(name, json.dumps(result))
    except Exception as exc:
        print(name, type(exc).__name__, str(exc))
PY
```

## Verification Limits

No new fake or real timing measurements exist. Compute bias, end-to-end error, profiler perturbation, migration compatibility, and company image contents remain unverified. Source findings establish hypotheses, not causal performance results. Q6 fixes 5% total/phase compute and 10% whole-step error. The latest continue confirms entering the concrete B protocol; runtime and measurement qualification remain prerequisites.

## Document Verification

Executed in the task worktree:

```bash
python3 - <<'PY'
from pathlib import Path
import json
root = Path('/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-megatron-upgrade')
task = root / 'task_memory/task_2026-11-12_megatron_trace_fidelity_migration'
expected = ['requirements.md', 'plan.md', 'progress.md', 'notes.md', 'test_report_2026-11-12_initial_investigation.md']
for name in expected:
    text = (task / name).read_text()
    assert '## Modification History' in text, name
    assert '2026-11-12' in text, name
for model in ['gpt175b', 'qwen3_a30b']:
    report = json.loads((root / 'SC26-AE/evidence' / model / 'task3_fresh/report.json').read_text())
    print(model, json.dumps(report, sort_keys=True))
assert not (root / 'CONTEXT.md').exists()
assert (root / 'GLOSSARY.md').is_file()
print('PASS: task documents, history tables, glossary, and existing report reads')
PY
```

Expected and observed: five task files with history tables; glossary present; no legacy CONTEXT.md; both report JSON files readable and their numerical fields matching `notes.md`. Result: PASS. This is document verification, not a performance test.

Executed `git diff --cached --check` and inspected `git diff --cached --stat` / `git diff --cached --name-only`. Expected: no whitespace errors and only the glossary plus this task's records. Actual: no whitespace errors; six files consisting of `GLOSSARY.md` and the five task records. Result: PASS. Git's commit result and final working-tree status provide the commit evidence for this documentation step.

## Q1 Acceptance and Q2 Source Verification

The host environment remains `/usr/bin/python3` 3.10.6 in the task worktree. The public queries used `python3` heredocs with `concurrent.futures.ThreadPoolExecutor` and the exact request expressions below for the URLs archived in `upstream_metadata.json`:

```python
request = urllib.request.Request(url, headers={'User-Agent': 'megatron-migration-investigation'})
with urllib.request.urlopen(request, timeout=25) as response:
    content = response.read().decode()
```

The release/main/tag metadata queries additionally sent `Accept: application/vnd.github+json` and parsed the response with `json.load(response)`. The full release body exceeded the initial output limit; subsequent analysis used the bounded commit-subject and source-declaration selections retained in the compact evidence. No conclusion depends on omitted release text.

| Check | Passing condition | Observed result | Status |
| --- | --- | --- | --- |
| Repeated latest release/main queries | Identify current source candidates and timestamps | Same `core_v0.20.0` and main `4a9e32695e14b58e171f66048a3cad24adf31674` as the initial query | PASS |
| Resolve `git/ref/tags/core_v0.20.0` | Resolve actual tag object type/SHA | Direct commit object `685fb8bd970185e9ac3283fe32a5d6667bf4b268` | PASS |
| Read both pinned package/version files | Establish actual package requirements and source version strings | Both require Python >=3.12 and PyTorch >=2.6.0; release declares 0.20.0, main declares 0.21.0 | PASS, declarations only |
| Compare pinned candidates | Record real differences without claiming complete coverage | Diverged: 350 main-only / 11 release-only commits; 250 commit entries returned | PASS, partial comparison |
| Archive `upstream_metadata.json` | Preserve exact source URLs, identities, declarations, and coverage limits | Local assertions checked both declarations, divergent status, and three selected commit records | PASS |
| User Q1 answer | Record the actual response and only its accepted scope | `requirements.md` contains “采纳，继续”; three comparisons accepted; Q2 remains pending | PASS |

Raw downloaded files: `/data/ycfeng/tmp/megatron_trace_fidelity_migration_20261112/{release_main_compare,release_pyproject,main_pyproject,release_version,main_version}.txt`. These are read-only public-source captures; compact durable evidence lives in the task directory.

No new runtime or performance tests were run. The source requirements establish an environment mismatch with the repository's old contract, not the full contents of the company image or a tested installation recipe.

## Q2 Acceptance and Q3 Model Scope

Environment: the same task worktree and host Python 3.10.6. This phase reads existing scripts, source, and JSON manifests; it does not run training or platform commands.

The decisive source-read commands were:

```bash
sed -n '1,175p' examples/pretrain_qwen3_30b_a3b_moe.sh
sed -n '1,140p' examples/pretrain_deepseek_v3_moe.sh
sed -n '1,112p' examples/pretrain_deepseek_v3_proxy_moe.sh
sed -n '1,85p' tests/e2e/test_gpt67b_ddp_slowdown_lightweight.sh
rg -n 'MLA|multi.latent|q.lora|kv.lora|qk.nope|shared.expert|proxy|approx|surrogate|DeepSeek|Qwen|qwen' megatron/core/transformer/moe megatron/core/transformer/transformer_config.py pretrain_llama.py examples/pretrain_deepseek_v3_moe.sh examples/pretrain_deepseek_v3_moe_aligned.sh --max-count 12
```

| Check | Expected / passing condition | Observed | Result |
| --- | --- | --- | --- |
| Q2 answer | Record A and fixed exact commit without deciding other scope | `requirements.md` records “a”, core_v0.20.0, and `685fb8bd970185e9ac3283fe32a5d6667bf4b268` | PASS |
| Existing dense reference entry point | Find a concrete paired fake/real workflow | Four-GPU PP=2/TP=1/DP=2 configuration in the lightweight test script | PASS, static |
| Existing Qwen entry point | Find MoE model parameters and scaling/distributed modes | Full/smoke parameter sets, 128 experts/top-k 8 in full configuration | PASS, static |
| Existing DeepSeek path | Distinguish MLA/shared-expert implementation from simplified proxy | Full script enables MLA and shared experts; proxy explicitly simplifies MLA to MHA | PASS, static |
| AE manifest interpretation | Separate logical topology from actual capture hardware | GPT: 1024 logical ranks, one physical GPU, eight representatives; Qwen: 256 logical ranks, one physical GPU, 32 representatives | PASS, artifact read |

Limits: no claim that these scripts run unchanged, that the existing named workloads exactly match an external canonical model configuration, or that proxy tests establish MLA coverage. Q3 scope and all real allocations remain undecided.

## Q3 Acceptance and Q4 Model Size

The user subsequently selected Q3 option B. The accepted families are now GPT and Qwen; the preceding section records the earlier candidate investigation.

Key read commands in the unchanged host environment:

```bash
sed -n '90,137p' SC26-AE/lib/task1_trace.sh
sed -n '112,124p' examples/update_pretrain_gpt.sh
sed -n '62,73p' examples/realistic_run_gpt.sh
sed -n '205,257p' examples/pretrain_qwen3_30b_a3b_moe.sh
```

| Check | Passing condition | Observed result | Status |
| --- | --- | --- | --- |
| Record Q3 | Preserve B's two-family scope and keep sizes/resources pending | GPT/Qwen mandatory, DeepSeek outside acceptance; Q4 pending | PASS |
| Dense model sizes | Find existing smaller and full configurations | GPT 6.7: 32 layers/hidden 4096; GPT 175: 96 layers/hidden 12288 | PASS, source read |
| MoE model sizes | Find existing smaller and full configurations | Qwen smoke: 12 layers/32 experts/top-k 4; full: 48 layers/128 experts/top-k 8 | PASS, source read |
| Large capture evidence | Separate logical topology from real execution and memory claims | GPT: 1024 logical ranks, 55651.19 MB allocated; Qwen: 256 logical ranks, 3165.5 MB allocated; one physical GPU each | PASS, manifest read only |
| Configuration identity example | Check labels against actual fields before using them as an oracle | GPT-70 label differs between scripts: 64 versus 80 layers and heads | PASS, observed mismatch; no unrelated fix |

No new runtime tests or memory-fit claims were made. Captured fake memory does not establish real-run fit or compatibility with the new environment. Existing logical topology does not authorize physical allocation.

## Q4 Acceptance and Q5 Parallel-Group Checks

Environment: the task worktree, `/usr/bin/python3` 3.10.6, no conda activation. This check invokes only the existing pure-Python group generator; it imports neither PyTorch nor a GPU platform client.

Decisive source reads:

```bash
sed -n '210,300p' megatron/core/parallel_state.py
sed -n '410,445p' megatron/core/parallel_state.py
sed -n '650,695p' megatron/core/parallel_state.py
sed -n '1,145p' megatron/profiler/parallel_group_manager.py
sed -n '120,142p' megatron/core/distributed/distributed_data_parallel.py
sed -n '181,204p' megatron/core/distributed/distributed_data_parallel.py
rg -n 'expert_data_parallel_group=.*get_data_modulo|get_data_modulo_expert_parallel_group|expert_data_parallel_group=' megatron/training/training.py
sed -n '1,165p' examples/pretrain_qwen3_30b_a3b_moe.sh
sed -n '210,332p' examples/pretrain_qwen3_30b_a3b_moe.sh
```

Exact executed CPU check:

```bash
python3 - <<'PY'
import ast
import json
import platform
import runpy
from pathlib import Path

real = ast.parse(Path('megatron/core/parallel_state.py').read_text())
sim_path = Path('megatron/profiler/sim_parallel_state.py')
sim = ast.parse(sim_path.read_text())
for name in ('generate_masked_orthogonal_rank_groups', 'RankGenerator'):
    real_node = next(node for node in real.body if getattr(node, 'name', None) == name)
    sim_node = next(node for node in sim.body if getattr(node, 'name', None) == name)
    assert ast.dump(real_node) == ast.dump(sim_node), name

initialize = runpy.run_path(str(sim_path))['sim_initialize_model_parallel']
cases = [
    ('gpt_existing_4', 4, 1, 2, 1),
    ('qwen_existing_8', 8, 1, 4, 2),
    ('qwen_pipeline_4', 4, 1, 2, 2),
    ('qwen_expert_replica_4', 4, 1, 1, 2),
    ('qwen_combined_8', 8, 1, 2, 2),
    ('qwen_tensor_pipeline_8', 8, 2, 2, 2),
]
for name, world, tp, pp, ep in cases:
    groups = initialize(world_size=world, tensor_model_parallel_size=tp,
                        pipeline_model_parallel_size=pp, expert_model_parallel_size=ep)
    expected_sizes = {
        'tensor_model_parallel_global_ranks': tp,
        'pipeline_global_ranks': pp,
        'data_parallel_global_ranks': world // tp // pp,
        'expert_model_parallel_group': ep,
        'data_modulo_expert_parallel_group': world // tp // pp // ep,
    }
    for key, expected in expected_sizes.items():
        assert all(len(group) == expected for group in groups[key]), (name, key)
        assert sorted(rank for group in groups[key] for rank in group) == list(range(world)), (name, key)
    print(json.dumps({'case': name, 'world': world, 'tp': tp, 'pp': pp, 'dp': world // tp // pp,
                      'ep': ep, 'expert_replica_group': groups['data_modulo_expert_parallel_group']}, sort_keys=True))
print('PASS: six group layouts; real/sim rank generator ASTs match; Python ' + platform.python_version())
PY
```

| Check | Expected / passing condition | Observed result | Status |
| --- | --- | --- | --- |
| Real/sim generator comparison | Identical ASTs for `RankGenerator` and `generate_masked_orthogonal_rank_groups` | Both matched | PASS, source semantics only |
| Six candidate layouts | Every group size matches its dimension; each group family partitions ranks `0..world-1` exactly once | All six passed | PASS, CPU-only |
| Existing Qwen eight-GPU case | Expert replica groups have DP/EP = 2/2 ranks | Eight singleton groups | PASS; no cross-rank expert-gradient coverage in that layout |
| Four-GPU pipeline/expert-replica alternatives | PP=2 case has singleton expert replicas; PP=1 case has two-rank replicas | `[[0],[1],[2],[3]]` versus `[[0,2],[1,3]]` | PASS; coverage is split across layouts |
| Eight-GPU combined case | PP=2 and expert replica group size 2 | Expert replicas `[[0,2],[1,3],[4,6],[5,7]]` | PASS; supports the resource proposal |
| Q4 record | B before A; A remains unfinished; no count inferred from cluster capacity | Requirements, plan, and progress updated accordingly | PASS, document inspection |

Final stdout: `PASS: six group layouts; real/sim rank generator ASTs match; Python 3.10.6`. No numerical timing error is reported because no fake or real elapsed-time measurements exist. CPU group checks do not verify model execution, memory fit, communication, profiling, or migration. The eight/four-GPU resource candidates remain proposals awaiting the user's answer.

Document verification: `git diff --check` returned no whitespace errors; `git diff --stat` and `git status --short` showed only this task's five Markdown records. Inspection of the requirements/plan/progress diff confirmed Q4 is accepted, Q5 is pending, and A remains in the dependency graph. Result: PASS. The original branch has no tracked changes; its status lists the required `.worktrees/` directory as untracked.

## Q5 Acceptance and Q6 Accounting Examples

Environment: unchanged task worktree and `/usr/bin/python3` 3.10.6, no conda activation or GPU runtime. Q5 now accepts eight concurrent H800 GPUs across all B-stage jobs; the preceding section preserves the earlier proposal state.

Decisive source reads:

```bash
sed -n '200,275p' tests/performance/compare_qwen_nsys_compute_only.py
sed -n '299,410p' tests/performance/compare_qwen_nsys_compute_only.py
sed -n '455,545p' tests/performance/compare_qwen_nsys_compute_only.py
sed -n '179,236p' tests/performance/compare_qwen_trace_comp.py
sed -n '136,145p' tests/performance/analyze_nsys_cmd_kernel_breakdown.py
sed -n '515,555p' tests/performance/analyze_nsys_cmd_kernel_breakdown.py
sed -n '312,360p' tests/e2e/compare_ddp_slowdown_reference.py
sed -n '69,95p' megatron-sim-engine/tests/performance/p2p_alignment_suite.py
```

Exact executed check with constructed inputs:

```bash
python3 - <<'PY'
import runpy

compare = runpy.run_path('tests/performance/compare_qwen_nsys_compute_only.py')
distributed = {'compute_kernel_name_overlap_ms': {'shared_compute': 90.0, 'distributed_only_compute': 10.0}}
scaling = {'compute_kernel_name_overlap_ms': {'shared_compute': 90.0}}
shared = compare['_shared_kernel_names']([distributed], [scaling], shared_kernel_source='all')
dist_shared = compare['_shared_overlap_metric'](distributed, shared, shared_kernel_source='all')
scale_shared = compare['_shared_overlap_metric'](scaling, shared, shared_kernel_source='all')
assert shared == {'shared_compute'}
assert dist_shared == scale_shared == 90.0
full_dist = sum(distributed['compute_kernel_name_overlap_ms'].values())
full_scale = sum(scaling['compute_kernel_name_overlap_ms'].values())
print(f'SYNTHETIC shared-only: actual={dist_shared}, predicted={scale_shared}, error=0.0%')
print(f'SYNTHETIC full compute: actual={full_dist}, predicted={full_scale}, error={abs(full_scale-full_dist)/full_dist*100:.1f}%')
rows = [
    {'rank': 0, 'dist_compute_ms': 10.0, 'scale_compute_ms': 9.0},
    {'rank': 0, 'dist_compute_ms': 5.0, 'scale_compute_ms': 6.0},
]
lines, failed = compare['build_rank_total_summary'](rows, threshold_pct=5.0)
assert failed == 0
print('SYNTHETIC total cancellation: ' + lines[-1])
print('SYNTHETIC component errors: 10.0%, 20.0%')
print('PASS: existing comparison functions exhibit both synthetic accounting limits; no GPU timings measured')
PY
```

| Check | Expected / passing condition | Observed result | Status |
| --- | --- | --- | --- |
| Q5 record | Preserve A's eight-GPU total ceiling without approving A-stage resources | Requirements/plan distinguish total concurrent ceiling, smaller allocations, and pending final matrix | PASS, document inspection |
| Existing compute targets | Identify actual defaults before proposing targets | Qwen Nsight and trace comparators both default to 5% | PASS, source read |
| Existing DDP reference scope | Determine whether it gates whole-step accuracy | Selected backward/communication summaries; Nsight path retained as metadata; no whole-step threshold in main | PASS, source read |
| Constructed shared-kernel example | Shared-only view misses the supplied distributed-only compute | Shared actual/predicted 90/90 ms: 0 ms, 0%; full actual/predicted 100/90 ms: 10 ms, 10% | PASS, synthetic behavior reproduced |
| Constructed component cancellation | Equal totals can hide opposite component errors | Totals actual/predicted 15/15 ms: 0 ms, 0%; components 10/9 and 5/6 ms: each 1 ms, 10%/20% | PASS, synthetic behavior reproduced |

These checks establish analysis behavior on constructed inputs. They do not measure actual fake bias, profiler perturbation, end-to-end accuracy, repeatability, or compatibility. The 5%/10% and 5%/5% Q6 targets are proposals, not achieved results. No implementation, GPU allocation, or test framework was added.

Document checks: `git diff --check` reported no whitespace issues; `git diff --stat` / `git status --short` showed only the five current task records. The inspected requirements/plan diff records Q5 as accepted and Q6 as pending. The original branch remains free of tracked changes, with only `.worktrees/` listed as untracked. Result: PASS.


## Q6 Acceptance and Measurement Prerequisites

Environment: task worktree, `/usr/bin/python3`3.10.6; CPU standard-library mocks, no conda activation/CUDA execution/platform operation/implementation edit. Q6 bounds are accepted targets, not measured results.

Decisive reads: `sed -n '35,130p' megatron/profiler/cmd.py`, `sed -n '425,460p' megatron/profiler/cmd.py`, `sed -n '450,650p' megatron/profiler/cmd.py`, `sed -n '599,925p' megatron/training/training.py`, `sed -n '1830,1960p' megatron/training/training.py`, `cat megatron/profiler/utils.py`, `sed -n '50,118p' pretrain_llama.py`, `sed -n '130,206p' megatron/core/transformer/moe/moe_layer.py`, and `sed -n '355,455p' megatron/core/transformer/moe/token_dispatcher.py`.

Exact CPU reproduction:

```bash
python3 - <<'PY'
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

calls = Counter()
torch = ModuleType('torch')
torch.__path__ = []
torch.Size = type('Size', (tuple,), {})
cuda = ModuleType('torch.cuda')
cuda.__path__ = []
nvtx = ModuleType('torch.cuda.nvtx')
class Event:
    def __init__(self, enable_timing=True): calls['event_create'] += 1
    def record(self): calls['event_record'] += 1
    def synchronize(self): calls['event_sync'] += 1
    def elapsed_time(self, other): return 0.25
cuda.Event = Event
cuda.synchronize = lambda: calls.update(['global_sync'])
torch.cuda = cuda
cuda.nvtx = nvtx
nvtx.range_push = lambda label: None
nvtx.range_pop = lambda: None
with patch.dict(sys.modules, {'torch': torch, 'torch.cuda': cuda, 'torch.cuda.nvtx': nvtx}):
    spec = importlib.util.spec_from_file_location('investigation_cmd', 'megatron/profiler/cmd.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    CMD = module.CMD
    rows = []
    for do_trace, simu_start in [(True, True), (False, True), (False, False)]:
        calls.clear()
        trace = {}
        args = SimpleNamespace(do_trace=do_trace, is_scaling_mode=True,
                               trace_cmd_sync_mode='global', trace_subop_sync_mode='global',
                               trace_kernel_ground_truth=False)
        cmd = CMD(rank_id=0, mg_state='warmup', name_cmd='forward_step', args=args,
                  simu_start=simu_start, trace_start=2, current_iter=3,
                  stage_operations_trace_dict=trace, micro_batch_ids_dict={'forward_step': -1})
        @CMD.get_trace_decorator()
        def compute():
            calls['function_calls'] += 1
        CMD.set_current_cmd(cmd)
        with cmd:
            compute()
        result = {'do_trace': do_trace, 'simu_start': simu_start, 'calls': dict(calls),
                  'recorded_commands': len(trace.get(0, [])),
                  'recorded_suboperations': len(cmd.sub_operations),
                  'current_cmd_left_set': CMD.get_current_cmd() is not None}
        rows.append(result)
        print(json.dumps(result, sort_keys=True))
        CMD.reset_current_cmd()
    assert rows[0]['calls'] == rows[1]['calls']
    assert rows[1]['calls']['global_sync'] == 2
    assert rows[1]['recorded_commands'] == 1
    assert rows[2]['calls']['global_sync'] == 1
    assert rows[2]['current_cmd_left_set']
    result = {'kind': 'CPU mock control-flow reproduction; no CUDA execution or measured timing',
              'source_commit': 'f43a0510bf2468c615f53e0848041f63c1f74748', 'cases': rows}
    Path('/data/ycfeng/tmp/megatron_trace_fidelity_migration_20261112/cmd_trace_control_check.json').write_text(json.dumps(result, indent=2) + '\n')
print('PASS: do_trace=False does not disable CMD timing; inactive parent still times decorated suboperations')
PY
```

| Check | Expected condition | Observed | Result |
| --- | --- | --- | --- |
| Trace off control | No CMD timing/synchronization/records | Same two events/two synchronizations as trace on; one parent/one sub-operation | FAIL, CPU-reproduced control defect |
| Inactive parent control | No decorator timing; current CMD cleared | One synchronization/sub-operation; current CMD left installed | FAIL, CPU-reproduced control defect |
| Reproduction assertions | Reproduce both defects from unchanged source | All assertions passed; three records in `cmd_trace_control_check.json` | PASS, investigation only |
| Image manifest | Verify existing tag/platform identity | linux/amd64, digest in `image_metadata.json`, 24layers | PASS, remote metadata |
| Image config blob | Raw SHA256 matches manifest | Verified `sha256:ef0f22612db690c3f57f0b9561bebc33b7c239e86c37b5c06098d050362a6ebf`; old runtime build declarations | PASS, declarations only |
| Dense dependencies | Find usable existing input mechanism | GPT2files absent; existing GPT/Qwen mock paths available | PASS, source read only |
| Slowdown pair | Match model/dataset before archive scaler reuse | Both local files differ; local scaler absent | FAIL for archive-pair reuse; no substitution |

Image command: `docker manifest inspect --verbose hub.i.basemind.com/mg-echo/megatron-h800:v1.2-ae`. Python `urllib.request.urlopen` fetched the config blob under `/v2/mg-echo/megatron-h800/blobs/sha256:ef0f22612db690c3f57f0b9561bebc33b7c239e86c37b5c06098d050362a6ebf` from `hub.i.basemind.com`, followed its standard Bearer read-token challenge after HTTP401, and verified raw bytes with `hashlib.sha256`. Only allowlisted build declarations retained. Local `docker image ls` cannot connect to the daemon; RJob registry selection is independent. No pull/build/push occurred.

Asset check: read `SC26-AE/evidence/shared_task2/artifact_manifest.json` with `json.loads`, compare `hashlib.sha256(p.read_bytes()).hexdigest()` and `p.stat().st_size` against its entries. Local dataset:36,173bytes/`a685c7cba21057487fb3cd3141122ac96f8d3310a4dbd75028916aa424759e7d`, archive:39,391bytes/`3f6fd7be758f016eb32cb864611348edee0d6e08d9289bb839c57c87879d7eb3`. Local model:621,165bytes/`0e5c53c0da638f376366beb2d7a66af7889debfd7bf25d4e9cff016cef8ded07`, archive:412,174bytes/`6f9474775b1c60a0489abf1f314af1f9366a87d515bb629f9430a12dc605e06e`. These are provenance differences, not measured prediction errors.

Limits: mock event0.25ms is a placeholder. No GPU elapsed times/relative errors, memory-fit checks, optimizer equivalence, ordinary-routing qualification, or migrated runtime results exist. StepMind skill/runbook were read to prepare operations; no authentication/quota/job action occurred. The initial documentation-update command failed at shell parsing because its outer heredoc reused the embedded report's delimiter; no files were changed by that failed command. A distinct delimiter resolved it.

Document verification before the protocol commit: Python3 checked history tables in all task Markdown files, parsed the embedded Python heredocs with `ast.parse`, loaded both new evidence JSON files, checked three mock-control rows and the pinned source identity. Actual: PASS. `git diff --check`: PASS. Only task records/evidence are included; no capture implementation change in this commit.
