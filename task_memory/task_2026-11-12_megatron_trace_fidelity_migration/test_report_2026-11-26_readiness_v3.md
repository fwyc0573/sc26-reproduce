# Fit screen CPU readiness publication — 2026-11-27 (Hong Kong)

Both fit suites pass again: **50/50**, with all four registered PP2 fallback cases reading their new `screen-v3` receipts. The exclusive producer succeeded once per case. No harness or frozen configuration was edited for this publication. These are generic CPU receipts; they do not measure GPU memory fit or qualify CP2 operand recording.

| Isolated run of both suites | Passed | Failed | Errors | Evidence |
|---|---:|---:|---:|---|
| Historical passing baseline | 50 | 0 | 0 | [PP4 qualification, criterion 7](test_report_2026-11-26_pp4_qualification.md) |
| Stale `screen-v2` binding | 25 | 8 | 17 | Same report; reader refused changed source hashes. Historical result, not rerun. |
| `screen-v3` before publication | 25 | 8 | 17 | Executed here: missing worker-readable CPU preparation, 19 warnings, 6.91 s. |
| `screen-v3` after scratch cleanup | 50 | 0 | 0 | Executed here: **18 inputs + 32 route**, no skips, 19 warnings, 8.84 s. |

The two files in each row are under `tests/integration/megatron_fidelity/fit_preparation/<case>/screen-v3/`. The first is always `generic_readiness.json`; the second is the argument file it binds by absolute path and SHA-256. All eight files have mode `0644` and every parent is world-traversable.

| Case | Bound argument filename | Sources matched / recorded | Readiness SHA-256 prefix |
|---|---|---:|---|
| `dense_te_cp1_s4096` | `target_dense_te_cp1_s4096_operand_cpu_20261126cp1s4096operands.json` | 1,703 / 1,703 | `690006cdc804` |
| `dense_te_cp2_s4096` | `target_dense_te_cp2_s4096_exchange_cpu_20261126cp2s4096inputs.json` | 1,703 / 1,703 | `6d0aa0b70d75` |
| `dense_te_cp1_s4096_l28` | `target_dense_te_cp1_s4096_l28_operand_cpu_20261126cp1s4096l28operands.json` | 1,703 / 1,703 | `9ec6db80725f` |
| `dense_te_cp2_s4096_l28` | `target_dense_te_cp2_s4096_l28_exchange_cpu_20261126cp2s4096l28inputs.json` | 1,703 / 1,703 | `84a09c1a8061` |

**Zero disagreements across 6,812 case/source entries.** Each `source_sha256` was checked against the bytes at its recorded path, including the active registry, frozen configuration, pinned target, installed dependencies and argument receipt. Nested constructor and argument source maps agreed with the corresponding top-level entries. The four probe-log digests and three report digests per aggregate also matched before cleanup. Rechecking the permanent bindings after cleanup gave identical results. The path-and-SHA-256 inventories of all 34 older files (root, `retry1`, `replicated`, `screen-v1`, `screen-v2`) were byte-identical before and after; both inventories have SHA-256 `4826ff26a26a56e4479847bb0f1babad3507fceea4ba46059094476ee5b9cb00`.

**Execution.** Branch `trace-fidelity-cp2-consolidation`, starting HEAD `3855df1148290825f36f683f2f986dbf7f58f8b2`, Python 3.12.13. The manifests name target revision `685fb8bd970185e9ac3283fe32a5d6667bf4b268`; the target directory is a source snapshot without Git metadata. The lead's existing `fit_cpu_paths` slot bump retained SHA-256 `07b147184bef2312513f647bd33e9d228719e88bafc2b6b1401d5c32fb5a1076` for `target_timing_cases.py`. An existing ticket 05 edit was present at entry; `progress.md` also changed concurrently. Neither task record was edited by this executor. `mkdir /data/ycfeng/tmp/readiness-v3-exec` returned `Read-only file system`, so all disposable output and logs used the authorized private scratch below.

Shell commands, with shared environment factored out:

```bash
umask 022
W=/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation
H=$W/tests/integration/megatron_fidelity; F=$H/fit_preparation; U=$W/tests/unit_tests/profiler
TGT=/data/ycfeng/tmp/megatron-target-685fb8b; P=/data/ycfeng/envs/megatron-core020-cu130/bin/python
R=/data/ycfeng/tmp/codex-implement/5abb4f94-0b2b-4187-8e57-29e40bf2cc73/tmp/readiness-v3
cases=(dense_te_cp1_s4096 dense_te_cp2_s4096 dense_te_cp1_s4096_l28 dense_te_cp2_s4096_l28)
mkdir "$R"; mkdir -p "$R"/{scratch,logs,tmp,cache}
export TMPDIR="$R/tmp" XDG_CACHE_HOME="$R/cache" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
export SIMULATOR_HARDWARE_TYPE=H800_SXM CUDA_VISIBLE_DEVICES=''
older() { find "$F" -type f ! -path '*/screen-v3/*' -print0 | LC_ALL=C sort -z | xargs -0 sha256sum; }
suites() {
  PYTHONPATH="$TGT:$H:$U:$W/tests/unit_tests/performance:$W/megatron-sim-engine:$W" \
    env -C "$R/scratch" "$P" -B -m pytest -c /dev/null --rootdir="$W" --noconftest \
    --import-mode=importlib --assert=plain -p no:cacheprovider -q "$@" \
    "$U/test_fit_screen_inputs.py" "$U/test_fit_screen_route.py"
}
older > "$R/logs/earlier.before.log"
suites > "$R/logs/pytest-before.log" 2>&1   # observed exit 1 with empty slots
```

Publication commands as executed (fresh temporary paths; all four exit codes 0). **Do not rerun these commands against the occupied slots.** For review, rerun the persisted checks and suites only.

```bash
pids=()
for c in "${cases[@]}"; do
  test ! -e "$R/$c" || exit 1
  XDG_CACHE_HOME="$R/cache/$c" PYTHONPATH="$TGT:$H:$W/tests/unit_tests/performance:$W/megatron-sim-engine:$W" \
    CUDA_DEVICE_MAX_CONNECTIONS=1 "$P" -B "$H/prepare_target_dense_overlap_timing_cpu.py" \
    --case "$c" --target-source "$TGT" --temporary-directory "$R/$c" --fit-preparation \
    > "$R/logs/$c.log" 2>&1 &
  pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid" || exit 1; done
```

Independent verifier used for both reads. `publication` also checks the temporary probe artifacts; `persisted` needs only the installed sources and published receipts.

```bash
cat > "$R/verify.py" <<'PY'
from hashlib import file_digest
from pathlib import Path
import json, stat, sys

mode, base, *cases = sys.argv[1:]
assert mode in {'publication', 'persisted'}
def digest(path):
    with Path(path).open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()

total = 0
for case in cases:
    slot = Path(base) / case / 'screen-v3'
    ready = slot / 'generic_readiness.json'
    report = json.loads(ready.read_bytes())
    child = report['native_cpu_preparation']
    args = Path(child['report'])
    assert args.parent == slot and args != ready and set(slot.iterdir()) == {args, ready}
    native = json.loads(args.read_bytes())
    for path, doc in [(ready, report), (args, native)]:
        assert path.is_file() and not path.is_symlink() and stat.S_IMODE(path.stat().st_mode) == 0o644
        assert all(p.stat().st_mode & stat.S_IXOTH for p in path.parents)
        assert doc['case'] == case and doc['passed'] and doc['execution_completed']
    sources = report['source_sha256']
    assert sources and sources[str(args)] == child['report_sha256'] == digest(args)
    mismatches = [p for p, expected in sources.items() if digest(p) != expected]
    assert not mismatches, (case, mismatches)
    nested = [report['constructors'], native, *native['prepared_ranks']]
    for doc in nested:
        for path, expected in doc['source_sha256'].items():
            assert sources[path] == expected, (case, path)
    if mode == 'publication':
        for probe in report['probes']:
            assert probe['returncode'] == 0 and digest(probe['log']) == probe['log_sha256'], probe['log']
        for key in ['native_cpu_preparation', 'capture_fixture', 'replay']:
            item = report[key]
            assert digest(item['report']) == item['report_sha256'], item['report']
    print(case, len(sources), 'sources,', len(mismatches), 'disagreements;', 'args', args.name, digest(args), 'readiness', digest(ready))
    total += len(sources)
print('Total case/source entries:', total)
PY
"$P" -B "$R/verify.py" publication "$F" "${cases[@]}" | tee "$R/logs/hash-publication.log"
older > "$R/logs/earlier.after.log"
cmp "$R/logs/earlier.before.log" "$R/logs/earlier.after.log"
sha256sum "$R/logs/earlier."{before,after}.log
for c in "${cases[@]}"; do
  mkdir "$R/logs/$c"; cp -p "$R/$c"/*.log "$R/logs/$c/"; rm -r -- "$R/$c"
done
"$P" -B "$R/verify.py" persisted "$F" "${cases[@]}" | tee "$R/logs/hash-persisted.log"
cmp "$R/logs/hash-persisted.log" "$R/logs/hash-publication.log"
suites -rA > "$R/logs/pytest-after.log" 2>&1
rg -c '^PASSED .*test_fit_screen_inputs.py::' "$R/logs/pytest-after.log"   # 18
rg -c '^PASSED .*test_fit_screen_route.py::' "$R/logs/pytest-after.log"    # 32
```

The retained `$R/logs/` contains the before/after suite outputs and inventories, full receipt hashes, four producer logs, and 16 probe logs copied before their temporary directories were removed. The prior PP4 report remains the historical record of the stale binding. No GPU run, submission or commit was performed.

For a read-only review, set the variables above with `R` pointing to fresh private scratch, create `$R/{scratch,logs,tmp,cache}`, and reconstruct `verify.py` from the block. Run just the `persisted` invocation and `suites -rA`. The original scratch retained only `logs/` (240 KiB); its temporary fixture reports and verifier script were removed.
