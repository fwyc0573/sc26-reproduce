# Four-stage memory fit ladder — CPU results, November 27, 2026 (Hong Kong)

The screen now admits the 32-layer PP4 control/experiment pair first and the 28-layer PP4 pair second. Both use TP1, EP1, sequence length 4,096, global batch four, and four microbatches. CP1 runs at world four and CP2 at world eight. The base configurations still specify 15 iterations; only the fit protocol selects the two-step window. CPU readiness is a prerequisite for measurement, not evidence of a GPU fit.

Branch `trace-fidelity-cp2-consolidation`; starting HEAD `3855df1148290825f36f683f2f986dbf7f58f8b2`. The November 26 geometry decision and the later “fit ladder moves onto four stages” decision in `requirements.md` supersede the older PP2 fallback in the plan. Work was confined to the worktree and private scratch. Only this report was added to the task records. At entry the lead had modified `progress.md`, `requirements.md`, ticket 05 and the registry's slot; the prior executor directory `codex-implement-5abb4f94-0b2b-4187-8e57-29e40bf2cc73/`, v3 test report and four v3 publication directories were untracked. Only the registry's slot was superseded.

**Registration and provenance.** In `tests/integration/megatron_fidelity/target_timing_cases.py`, the existing PP4 loop constructs both depths with `dense_te_case(..., pp=4)`. Each CP2 case uses the existing `p2p_causal_bf16_cp2` strategy and its own exchange, wire and pilot evidence names. The `(depth, pair)` shape and all four retired PP2 registrations are unchanged. `fit_case` admits the four names in the table below and rejects all four former names with `not a registered memory fit rung`.

Each new file in `tests/integration/megatron_fidelity/frozen_cases/` freezes seven transformer layers per stage and a private data cache. The SHA-256 is over the actual named full-depth file. `test_depth_only_and_disjoint_evidence` checks the entire training argument list, the base path and digest, private cache uniqueness, and disjoint evidence paths and markers. The persisted verifier also compares the pinned parser's resolved argument maps key for key at each CP degree.

| New file | Provenance `base` | `base_sha256` | New file SHA-256 |
|---|---|---|---|
| `dense_te_cp1_s4096_pp4_l28.json` | `dense_te_cp1_s4096_pp4.json` | `f6fcd6834d4a3d14dea8eea40c67b2eb424928e81782ddb6ff992adbd373a29f` | `d2eb1e2726161e77bef0462e363bb3aa2dec48b41c2c3e97c4523b8caa490b74` |
| `dense_te_cp2_s4096_pp4_l28.json` | `dense_te_cp2_s4096_pp4.json` | `51510be7b360d0bdc564c5b3148c4da130e3fe81a673480dfdddad54bfed7a9f` | `50c2717c7f745b819909fe18d26c4b38419da4412c21748f822027d14353f354` |

**Geometry.** `report_fit_screen_inputs.read_shape` now returns `pipeline_receives_per_rank_step` indexed by global rank. That count uses the registry's `pipeline_receives_per_step` (four microbatches per live pipeline neighbor); the existing CP byte accounting sums actual endpoint specifications from the registered protocol. The input tests verify constructor parameters without attributing either endpoint's embeddings to the interiors, compare the observed two-step replay against the per-stage PP counts, and check the CP bytes against each constructor's layer count. The route tests check each strict rank on both repetitions and preserve the success, fallback and incomplete-receipt decisions.

| Fit case | World | Layers per stage | Strict global ranks | PP receives per rank-step (global rank order) | CP receive bytes per rank-step | Two-step CP store bytes (all ranks) |
|---|---:|---:|---|---|---:|---:|
| `dense_te_cp1_s4096_pp4` | 4 | 8 | 0, 1, 2, 3 | 4, 8, 8, 4 | 0 | 0 |
| `dense_te_cp2_s4096_pp4` | 8 | 8 | 0, 2, 4, 7 | 4, 4, 8, 8, 8, 8, 4, 4 | 3,221,225,472 | 51,539,607,552 |
| `dense_te_cp1_s4096_pp4_l28` | 4 | 7 | 0, 1, 2, 3 | 4, 8, 8, 4 | 0 | 0 |
| `dense_te_cp2_s4096_pp4_l28` | 8 | 7 | 0, 2, 4, 7 | 4, 4, 8, 8, 8, 8, 4, 4 | 2,818,572,288 | 45,097,156,608 |

Across ranks, each step has **24 PP receives at CP1 and 48 at CP2**. Each of the four replay fixtures preserves `[8, 16, 16, 8]` pipeline receives over two steps by stage. Each case schedules **12 measurement children** (two timing-off, two NVTX, eight singleton strict), or **24 per paired rung**, excluding operand capture and qualification. The CP2 on-device preload is 96 or 84 receives of 32 MiB per rank-step (3 GiB or 2.625 GiB); one send copy on disk per transfer across eight ranks over two steps gives 48 GiB or 42 GiB. These are logical CP bytes only; zero for CP1 does not mean zero pipeline traffic or zero disk usage.

**Publications.** The table lists all eight new receipt files. Both files in each row are in `tests/integration/megatron_fidelity/fit_preparation/<case>/screen-v4/`. The aggregate is `generic_readiness.json`. All files are `0644` and every parent is worker-traversable. Each of the four manifests has **1,703 source hashes; all 6,812 case/source entries matched**, both before and after removing scratch. The nested prepared-rank, argument and constructor maps agree with the aggregate; all four probe logs and all recorded probe report digests were checked before cleanup. The pinned target is `/data/ycfeng/tmp/megatron-target-685fb8b`, target commit in each receipt `685fb8bd970185e9ac3283fe32a5d6667bf4b268`. The final registry SHA-256 is `c009b51b61e06511907bd93e98a8a8749a10dac8a6a5151ee54491eaf81ee4c7`.

| Case | Bound argument filename | Argument SHA-256 | Generic readiness SHA-256 |
|---|---|---|---|
| `dense_te_cp1_s4096_pp4` | `target_dense_te_cp1_s4096_pp4_operand_cpu_20261126cp1s4096pp4operands.json` | `69ce4ae1fdb2f2b37ea55d519d94dcef8d5968d270ecaef80f5667345fd10a9b` | `c31aece1f6c380ef73ab3e064d9b1fa6f0ec695a721dfcd0e542f10ed5e453f4` |
| `dense_te_cp2_s4096_pp4` | `target_dense_te_cp2_s4096_pp4_exchange_cpu_20261126cp2s4096pp4inputs.json` | `f2d3a263decce6c2787fcb12fc4c79f9e334c963ff13aef57ac52cc317f1ad8b` | `706f486c6e16c96cdee846f09a83633733268948eb3beaa2de2ebfed75d716fd` |
| `dense_te_cp1_s4096_pp4_l28` | `target_dense_te_cp1_s4096_pp4_l28_operand_cpu_20261126cp1s4096pp4l28operands.json` | `e0ec6d8ead1cdf84040575f96bf36b595518afacb03e8cc6d298550040a8c848` | `fc6b2513a8e0d6898054a3099f86e4ef724c6cd860219084ab77241aa8b32d53` |
| `dense_te_cp2_s4096_pp4_l28` | `target_dense_te_cp2_s4096_pp4_l28_exchange_cpu_20261126cp2s4096pp4l28inputs.json` | `ee2d9d01ede478166182a8210b6be070d83b8eaf95e8e7c1c1ea8745264249b2` | `3e41d806d401207182a771eb5edd4292ebaff2ca2562216e6374646cd45f8888` |

The before/after SHA-256 inventory of all **42** files outside `screen-v4` (including the untracked `screen-v3` receipts) was byte-identical: `7e24760128d3d2cd4b2b7cd9aa723f568b9d1a5ae504caded41af9a97872315b`. The old receipts retain their original source bindings.

**Verification (executed, Python 3.12.13, CPU).**

| Check | Before | After | Result |
|---|---:|---:|---|
| `test_fit_screen_inputs.py` | 18 passed | 22 passed | PASS; includes both depth/provenance checks, all four geometry readbacks and four new PP2 non-rung refusals |
| `test_fit_screen_route.py` | 32 passed | 32 passed | PASS; case plans have four sampled stages on both repetitions; production preflight still refuses missing case-bound CP2 wire readiness |
| Combined isolated suites | 50 passed, 19 warnings, 9.03 s | 54 passed, 19 warnings, 8.79 s | PASS; no skips, failures or errors |
| Registration/depth and route checks before publication | — | 13 passed, 0.27 s | PASS |
| Exclusive readiness producer | — | 4 published | PASS after one file-mode correction, detailed below |
| Persisted verifier and `report_fit_screen_inputs.py` | — | All 4 cases | PASS; topology and bytes as above; only `--num-layers` and `--data-cache-path` differed in the resolved arguments between depths at either CP degree |
| `git diff --check`, source-hash inventory and earlier-receipt inventory | — | No disagreements | PASS |
| GPU fit, structural capture, CP2 BF16 wire qualification, timing and price | — | — | NOT_RUN: outside this CPU publication |

**Reproduction.** The specified `/data/ycfeng/tmp/fit-ladder-pp4-exec/scratch` could not be created (`Read-only file system`); the executor's authorized private scratch worked. The following environment and shell functions give the commands as run. For a read-only review, use fresh writable scratch, run the **persisted** verifier and `suites`, and do not rerun `publish` against occupied slots. The baseline and production calls below document the original execution.

```bash
umask 022
W=/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation
P=/data/ycfeng/envs/megatron-core020-cu130/bin/python
TGT=/data/ycfeng/tmp/megatron-target-685fb8b
H=$W/tests/integration/megatron_fidelity; U=$W/tests/unit_tests/profiler; F=$H/fit_preparation
R=/data/ycfeng/tmp/codex-implement/aa9c5126-ea3e-4f7d-af4b-97b8256d7cd4/tmp/pp4
export SIMULATOR_HARDWARE_TYPE=H800_SXM CUDA_DEVICE_MAX_CONNECTIONS=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 TMPDIR=$R/tmp XDG_CACHE_HOME=$R/cache
export PYTHONPATH="$TGT:$H:$U:$W/tests/unit_tests/performance:$W/megatron-sim-engine:$W"
check() { env -C "$R/scratch" "$P" -B -m pytest -c /dev/null --rootdir="$W" --noconftest --import-mode=importlib --assert=plain -p no:cacheprovider -q "$@"; }
suites() { check -rA "$U/test_fit_screen_inputs.py" "$U/test_fit_screen_route.py"; }
older() { find "$F" -type f ! -path '*/screen-v4/*' -print0 | LC_ALL=C sort -z | xargs -0 sha256sum; }
publish() {
  local c=$1 tmp=$2
  test ! -e "$R/$tmp" && test ! -e "$F/$c/screen-v4" || return 1
  XDG_CACHE_HOME="$R/cache/$tmp" PYTHONPATH="$TGT:$H:$W/tests/unit_tests/performance:$W/megatron-sim-engine:$W" \
    "$P" -B "$H/prepare_target_dense_overlap_timing_cpu.py" --case "$c" --target-source "$TGT" \
    --temporary-directory "$R/$tmp" --fit-preparation > "$R/logs/$c.producer.log" 2>&1
  local rc=$?
  tail -n 2 "$R/logs/$c.producer.log"
  return $rc
}
mkdir -p "$R"/{logs,scratch,tmp,cache}
```

```bash
older > "$R/logs/older.before"
suites > "$R/logs/before.log" 2>&1                # before source edits
check "$U/test_fit_screen_inputs.py::test_depth_only_and_disjoint_evidence" \
  "$U/test_fit_screen_inputs.py::test_two_stage_cases_stay_registered_outside_ladder" \
  "$U/test_fit_screen_route.py::test_real_commands_and_pilot_slots" \
  "$U/test_fit_screen_route.py::test_controller_order_and_repetition_decisions" > "$R/logs/geometry.log" 2>&1
sha256sum "$H/target_timing_cases.py" "$H/report_fit_screen_inputs.py" "$H/frozen_cases/"*s4096_pp4*.json \
  "$U/test_fit_screen_"{inputs,route}.py > "$R/logs/final-source-hashes"

# Independent producer processes, each with an absent temporary directory:
publish dense_te_cp1_s4096_pp4 a
publish dense_te_cp2_s4096_pp4 b
publish dense_te_cp1_s4096_pp4_l28 c  # exited 1 before publishing generic_readiness.json
publish dense_te_cp2_s4096_pp4_l28 d
```

The first shallow CP1 producer completed its four probes but refused its `0600` frozen configuration at `source_manifest -> verify_readable`. The executor's initial creation umask for the two new configs differed from the publication umask. Set both new configs to `0644` before the shallow CP2 publication and retried shallow CP1. No source bytes changed; the exclusive argument file from the incomplete attempt was moved to that attempt's scratch before retrying. No completed receipt was overwritten, and no permission or hash guard was changed.

```bash
chmod 0644 "$H"/frozen_cases/dense_te_cp{1,2}_s4096_pp4_l28.json
failed=dense_te_cp1_s4096_pp4_l28
test ! -e "$F/$failed/screen-v4/generic_readiness.json" && \
  mv -T "$F/$failed/screen-v4" "$R/c/incomplete-publication" && \
  mv -T "$R/logs/$failed.producer.log" "$R/logs/$failed.first-attempt.log" && publish "$failed" e
```

<details><summary>Source, binding and geometry verifier used for the publication and persisted checks</summary>

```bash
cat > "$R/verify.py" <<'PYTHON'
from hashlib import sha256
import json
from pathlib import Path
import sys
from report_fit_screen_inputs import read_shape
from run_fit_screen_child import slots
from target_timing_cases import FIT_LADDER, FIT_STEPS, fit_case, fit_cpu_paths, get_case


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


total = 0
resolved = {}
for depth, pair in FIT_LADDER:
    for cp, name in enumerate(pair, 1):
        case, registered_depth = fit_case(name)
        assert (registered_depth, case.pp, case.cp, case.world, case.steps) == (depth, 4, cp, 4 * cp, 15)
        args, ready = fit_cpu_paths(name)
        assert ready.parent.name == 'screen-v4' and set(ready.parent.iterdir()) == {args, ready}
        for path in (args, ready):
            assert path.stat().st_mode & 0o777 == 0o644 and all(p.stat().st_mode & 1 for p in path.parents)
        report, child = (json.loads(path.read_bytes()) for path in (ready, args))
        sources = report['source_sha256']
        mismatches = [p for p, h in sources.items() if digest(p) != h]
        assert not mismatches, mismatches
        nested = [child, report['constructors'], *child['prepared_ranks']]
        assert all(sources[p] == h for r in nested for p, h in r['source_sha256'].items())
        assert report['native_cpu_preparation']['report'] == str(args)
        assert report['native_cpu_preparation']['report_sha256'] == sources[str(args)] == digest(args)
        if sys.argv[1] == 'publication':
            for r in report['probes']:
                assert r['returncode'] == 0 and digest(r['log']) == r['log_sha256']
            for field in ('native_cpu_preparation', 'capture_fixture', 'replay'):
                r = report[field]
                assert digest(r['report']) == r['report_sha256']
        shape = read_shape(name)
        resolved[cp, depth] = shape['resolved_arguments']
        pipeline = shape['pipeline_receives_per_rank_step']
        print(name, 'sources', len(sources), 'disagreements', len(mismatches), 'argument', args.name, digest(args), 'readiness', digest(ready))
        print('layers/stage', [shape['constructors'][r]['layers'] for r in case.strict_sample_ranks()], 'strict', shape['selected_ranks'], 'PP receives/rank-step', pipeline, 'PP total/step', sum(pipeline), 'CP receive B/rank-step', shape['cp_receive_bytes_per_rank_step'], 'two-step CP store B', shape['two_step_cp_store_bytes'], 'children', len(list(slots(case.operand_window(FIT_STEPS)))))
        total += len(sources)
for cp in (1, 2):
    base, shallow = (resolved[cp, depth] for depth in (32, 28))
    assert base.keys() == shallow.keys()
    delta = [k for k in base if base[k] != shallow[k]]
    assert set(delta) == {'--num-layers', '--data-cache-path'}
    print('CP', cp, 'resolved differences', {k: (base[k], shallow[k]) for k in delta})
    for suffix in ('', '_l28'):
        name = f'dense_te_cp{cp}_s4096{suffix}'
        assert get_case(name).pp == 2
        try:
            fit_case(name)
        except ValueError as e:
            assert str(e) == f'{name}: not a registered memory fit rung'
        else:
            raise AssertionError(name)
print('Total entries', total, 'disagreements 0')
PYTHON
```

</details>

```bash
env -C "$R/scratch" "$P" -B "$R/verify.py" publication > "$R/logs/hash-publication.log"
older > "$R/logs/older.after"
cmp "$R/logs/older.before" "$R/logs/older.after"
sha256sum "$R/logs/older."{before,after}
sha256sum --quiet -c "$R/logs/final-source-hashes"
for tmp in a b c d e; do
  mkdir "$R/logs/$tmp"; cp -p "$R/$tmp/"*.log "$R/logs/$tmp/"; rm -r -- "$R/$tmp"
done
env -C "$R/scratch" "$P" -B "$R/verify.py" persisted > "$R/logs/hash-persisted.log"
cmp "$R/logs/hash-publication.log" "$R/logs/hash-persisted.log"
env -C "$R/scratch" "$P" -B "$H/report_fit_screen_inputs.py" > "$R/logs/shapes.json"
suites > "$R/logs/after.log" 2>&1
rg -c '^PASSED .*test_fit_screen_inputs.py::' "$R/logs/after.log"
rg -c '^PASSED .*test_fit_screen_route.py::' "$R/logs/after.log"
git -C "$W" diff --check
```

**Review handoff.** Inspect the PP4 registration loop, `FIT_LADDER`, `fit_cpu_paths`, both new `frozen_cases/*_pp4_l28.json` provenance blocks and `report_fit_screen_inputs.read_shape`. In `tests/unit_tests/profiler/test_fit_screen_inputs.py` review the independent per-stage parameter/byte arithmetic and the retained exact argument/disjointness guard. In `test_fit_screen_route.py` compare the per-repetition strict ranks and complete/incomplete child counts. The checks above can be rerun on CPU without a new publication. No assigned implementation blocker remains; Claude owns review and any commit or GPU decision. Operationally the real CP2 recorder still needs its own structural and wire evidence before either pair can be measured. These numbers do not establish GPU memory headroom, disk capacity, or a fit verdict.
