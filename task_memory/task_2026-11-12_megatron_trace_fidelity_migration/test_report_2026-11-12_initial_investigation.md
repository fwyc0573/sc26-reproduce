# Initial Investigation Verification

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-12 | Recorded source/worktree checks and public metadata query results. |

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
