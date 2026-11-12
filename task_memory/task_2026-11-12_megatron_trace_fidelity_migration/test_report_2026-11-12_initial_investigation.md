# Initial Investigation Verification

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-12 | Recorded source/worktree checks and public metadata query results. |
| 2026-11-12 | Added Q1 decision checks and Q2 stable/main source and runtime evidence. |
| 2026-11-12 | Added Q2 acceptance and static verification of model-scope evidence for Q3. |
| 2026-11-12 | Added Q3 acceptance and Q4 model-size/configuration evidence. |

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

No new fake or real timing measurements exist. Compute bias, end-to-end error, profiler perturbation, migration compatibility, and company image contents remain unverified. Source findings establish hypotheses, not causal performance results. Numerical accuracy acceptance remains pending the interview.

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
