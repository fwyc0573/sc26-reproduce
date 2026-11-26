# Ticket 03, criterion 4: where CP2 operand I/O falls on the CMD clock

**The full CPU schedule passes. A formal, all-rank H800 interval claim remains open.** At all 11,520 positions of a four-rank, 15-step operand-qualified CPU schedule the replay loaded the peer's BF16 block before the captured step and restored its bytes at the exchange. The first five steps on each rank have no timed CMD. In the following ten, every one of the 7,680 copies began and ended between the two clock reads made by the real CMD exclusion. The sum of the remaining segments agrees with each of the 320 published forward/backward CMD durations to its reporting precision. Moving one copy past the second clock read failed the check even though the native value, the number of ranges, and the number of waits were unchanged.

There is also direct **H800** evidence on disk. Eight separately launched and qualified two-step pilots retained the actual CMD event pairs for rank 0 or 3, ordinal 1. All 1,536 CP copy bounds fall within their exclusions; all 64 parents reconcile, including the 48 additional, non-CP cuts inside those parents. An independent NVTX-only diagnostic recorded **384 actual 2 MiB device-to-device transfers**, one per qualified exchange at its measured coordinates. Neither pilot has a timed observation for ranks 1 or 2 or formal ordinals 5–14. The four formal strict replays are state-equality runs. Their success supplies no missing CUDA timestamps.

**What is timed.** On a physical CMD timeline `[start,stop)`, the timed set is the union of gaps between ordered excluded intervals. `CMD._compute_elapsed_to` sums these gaps on CUDA; the CPU branch subtracts the excluded wall time. The serialized duration is rounded to 0.01 ms. `[trace.timestamp − trace.duration, trace.timestamp)` is a compressed plotting coordinate, **not** the physical timed set. A restoration is inside the raw parent envelope and outside the charged segments. The synchronized step's `wall_ms` **includes** in-step copies; subtracting them from that number would be wrong.

For example, on the H800 pilot, rank 0, step 1, first forward microbatch and invocation, times in ms from the parent's start event: the first timed piece is `[0,3.808864)`; the first exclusion is `[3.808864,4.006048)`. On the producer stream, the event after the preload wait and the event after the in-place copy bound the work by `[3.895392,3.989312]`. The next timed piece is `[4.006048,9.236448)`. After all 16 cuts the last timed piece is `[67.711327,70.573410)`; the CMD reports **69.19 ms**. The preload-ready event is **−9.607488 ms** relative to this CMD. Section D gives these cuts for **every** observed parent, including additional I/O with no CP exchange. An enclosing stream interval includes submission gaps and is not a DMA price.

## Coverage and non-vacuity

| Path | Why the work cannot enter a timed CP parent; what was observed |
|---|---|
| Native recording: even send→receive, odd receive→send; forward KV, backward KV and final dKV | `capture_target_native.py:67,186,206`: `--audit-work` requires `--timing-mode off` and installs `NativeWorkAudit`, instead of `CoarseCapture`. In `ContextOperands.exchange` (`context_operand_runtime.py:225`) the native branch waits for the real batch, snapshots **both** endpoints, hashes all wire bytes, and writes the **send only**. The final odd dKV still gets a full native wire digest. Formal receipt: 192 nonempty files and 402,653,184 CP bytes per rank-step, 24,159,191,040 CP bytes in total. All receive identities belong to that same timing-off process. The 60 step envelopes and writer times in A are measured; the timed set *in that process* is empty by construction. The full receipt has cumulative writer seconds, **not** timestamps for each individual snapshot or write. B gives the individual write pairs measured on CPU. |
| Preload: all replay modes, including warmups and timing off | `ContextOperands.installed.step` calls `begin` **before** the wrapped train step. `begin` checks the inventory, `preload` joins `ThreadPoolExecutor.map(self.load, wanted)`, verifies the full file extent and SHA, and calls `stage` for receives; the CUDA preload-ready event follows staging. The captured step synchronizes before its own clock starts. No CMD is active. The CPU test observed both sides of every load and staging call, checked the exact multiset of filenames/directions and payload counts, then read the capture's existing step-clock boundaries. C gives the conservative common bound `[0,stepEnter)` for every worker and staged block in a rank-step; it is **not** the sum of worker lifetimes. D gives the measured pilot preload host bracket and the ready event relative to each parent. |
| Strict-only send checks | Strict preload also reads each recorded local send and derives its defined-byte digest. `check_local_send` snapshots the actual local send at post; only the registered half-lane exception applies. Strict installs the work audit with no CMD timing; its restoration calls `replay_io_range(None)`. On the small qualification, each rank-step read three sends + three receives, staged only the three receives, checked three local send snapshots and restored three destinations. A timed rank-step read **no** local sends and took **no** local-send snapshots. Formal strict content was also rechecked by the matrix suite. |
| Restoration: all timed CP receives | The ordinary producer constructs `ReplayOperands` with `cmd.replay_io_range(capture.cmd_args)` (`target_dense_fake_work.py:262–277`). There is one registered batched primitive, one receive per batch; invalid primitives/layouts/peers/rounds refuse. Both endpoint orders and all three pass/round/role combinations converge on `ordered_copy` (`context_operand_runtime.py:65,245`). Inside the range: on CUDA wait for preload and retain the source on the producer stream; `destination.copy_(block)` on both devices; record the copy-ready event on CUDA. At later waits the consumer orders its own stream; the shared completion retires the receive once. Consumer waits, validation/transport and the optional surplus fake-Work drain are **not** byte loads or copies. The ordinary runtime returns all Works; the selective diagnostic uses native-batch mode and its `release(producer)` callback at the same point *inside* the range. Unit suite `test_context_attention_landmarks` also exercises those branches. |
| Pre-existing pipeline, reduction and state paths in this same executable | `target_dense_replay.py:102–140`: both pipeline activation and gradient use `receive → copy_receive → load_pipeline/check_pipeline/copy_pipeline` under the same supplied replay range. A terminal `None` returns without reading or copying; the outer PP wrapper runs before the captured schedule parent. `replay_dense_steps` restores checkpoint/RNG at step zero and opens each rank's collective inventory **before** entering the inner captured step. This CP2 registration has `overlap_grad_reduce=False`: active reductions do local snapshot, source loads, reconstruction/device transfer, in-place update and checks under one `replay_range()`; the underlying fake collective is outside it. The separate qualified-overlap branch encloses reconstruction and the final original-buffer copy separately; it is not selected by `dense_te_cp2`. The native pipeline/collective/checkpoint writers run under the same timing-off audit. Existing pinned-target CPU probe: both pipeline stages, nonterminal and empty boundaries, original objects/values preserved, both reduction branches passed. Pilot `other` cuts and `outside` rows in D are kept rather than mislabelled as CP copies: outside-attention rows lack an enclosing optimizer/finalize CMD epoch. These structural and probe checks do not supply a full formal GPU ledger for non-CP I/O either. |

The brief's statement that **both** the CP block load and copy are wrapped by `replay_io_range` is incorrect. The registered design (`design_context_parallel.md`, “Operand qualification of context-parallel exchanges”) places preload outside *every* CMD, and native recording in a different invocation with timing disabled. Neither has an active CMD from which to subtract time. There was **no missing exclusion to repair** on these paths. The CPU tests exercise the injected callback and real wrappers, with `ContextOperands` for strict and `ReplayOperands` for timed replay. They do not run the one-GPU-only training entry point; its callback selection is source evidence. The selective pilot is independent evidence from actual device execution. No instrumentation was added to the producer; no timer, range stack, receipt schema, admission rule, protocol, price, or budget changed. No native acceptance durations were used for calibration. The architectural limit is that the ordinary CPU CMD retains an excluded sum, the ordinary CUDA CMD retains event pairs only in memory, and the formal strict reports have no timed pairs at all.

## Checks, changes and review

| Acceptance item | Expected | Observed |
|---|---|---|
| Exclusion coverage | Every CP operand at the registered pass/round, both endpoint orders | **PASS**: all 60 full CPU rank-steps, 192 batches/step, 11,520 real peer file loads, SHA checks, stages and in-place restores (64 bytes each), verified against declared receive digests. Four separately tested small native/strict/timed ranks. No foreign admission. |
| Containment | Ordered cuts enclosing work, disjoint from kept pieces, consistent with reported duration | **PASS on CPU**: 20 warmup rank-steps with empty timed sets; 40 measured rank-steps, 7,680 cuts, 320 CMDs. **PASS on observed H800 cells**: 2 ranks × 4 selective slots × 8 parents, 1,536 CP + 48 other cuts. **NOT ESTABLISHED on formal H800**: 4 ranks × 10 measured steps × 192 exchanges lack a released full-window timed interval witness here. Native formal disjointness is demonstrable by process/mode, not a timestamped per-write GPU reconstruction. |
| Non-vacuity | Measurable work and correct data, not just range calls | **PASS**: real wire files / destination digests; CPU cuts **0.0097–4.1011 ms** in this full-schedule test. H800 selective CP cuts **0.048704–0.214752 ms**; the independent within-cut copy envelopes were positive. The formal native recorder spent **169.102 summed rank-seconds** in its writes, 1.851–4.280 s per rank-step (not elapsed wall time of the job). See actual CUPTI bytes below. |
| Broken control | A valid value copied outside a valid range fails on the offending exchange | **PASS**: the normal test expects the specific refusal. In a separate unprotected call: **1 failed**, exit 1, `AssertionError: rank 3 step 14 backward mb 0 inv 0 round 1: ['clock', 'clock', 'copy begin', 'copy end']`. The real copy was deferred until `ordered_copy` returned, **before** waits and the destination SHA check. Both CMD samples were present; the digest still matched. |
| Regression / scope | 8 + 15 + 49 + 406 unchanged | **PASS**: 478 distinct existing cases, plus 13 new cases = **491 passing**. No GPU/job, install, network/cloud write, cloud read, Git mutation, task-record edit, or sibling-tree write. |

The diagnostic CUPTI join is a separate measurement, not a way to align clocks from different jobs. For each qualified `(rank,1,phase,mb,invocation,round)` it finds the post within that invocation, the matching rank's replay NVTX range on that thread, the runtime API inside it, and the actual GPU memcpy via process and correlation ID. Each rank had **192/192**, 402,653,184 bytes, all `CUDA_MEMCPY_KIND_DTOD`. Device durations were 2,304–3,936 ns (rank 0) and 2,336–3,808 ns (rank 3). First rank-0 NVTX host `[247480202575,247480357426)`, API `[247480284362,247480312116)`, device `[247480312176,247480315056)` ns. First rank-3 NVTX `[258741995418,258742179320)`, API `[258742105501,258742137858)`, device `[258742137211,258742140027)` ns. A host annotation in that NVTX-only run is not a timed CUDA event cut. No physical DMA interval from it is superimposed on a selective-run CMD.

**Sources and path bindings.** Clean intake on `trace-fidelity-cp2-consolidation`, actual HEAD `42500290cf19515ee9bff8f0d1825dfeac1fd57e`. Only `progress.md` (the lead's assignment log) intervened since the specified `658e22f`; left untouched. The canonical simulator checkout was at `658e22f`; budgets was at `94ad829`. The formal CP2 qualification SHA is `64c0fda779718b27a4b7642661a3506734cc0cce41b47b8560131d91002b3469`, manifest seal `4637b62c10bc31fc5069832a1df3abb45fb84f13bd71771d9239f6977fed7dae`, native business SHA `2b4c2ad3aeabc0962b1a65eb3bc3895746d36a69e3ac56dff55d98bab2a61014`. Their original configuration, four strict reports and the v2 pilot plan refer to `trace-fidelity-cp2-simulator`. The pilot qualification `f62bcb487ce1f9773ebf1f8e2182c00160245032cfdc76fb910c581cd986e50c` is a *different release*. The scaled CPU archive freezes its own `fixture.json` under `/data/ycfeng/tmp/ds4_runs/cp2-operands-verify-1125/scratch/gates` (business SHA `cc09a91f5c3e9b90335d4071547a396cb480782cf5231085fc27199df9e5971d`). It was requalified there, without materializing or changing its payloads. The earlier structural CP2 receipt names `trace-fidelity-cp2-exchanges`; early CP1 receipts name `trace-fidelity-context-parallel`, CP1 `20261126cp1formal4` names the consolidation checkout, and dense/Qwen overlap CPU receipts name `trace-fidelity-target-reductions`. These are not sources of formal CP2 replay intervals.

The present simulator reader **refused** the selective pilot with `changed instrument source .../context_operand_runtime.py`. Both that file and `target_dense_fake_work.py` differ from the instrument recorded in the pilot. As in the placement study, ran the **unmodified** reader in a private mount namespace with the original `033893b` bytes at the original two absolute paths, both read-only. SHA-256 `1067039ad4b82d2125e0beb641d606842f0e392cf4418edec57e32816e4e8459` and `61ae90f9b391bca580307e893c529d20bf28d775df518d4fac8b38c6d6cbd68f`, respectively. `read_plan`, `read_business` (including release, source, configuration and slot checks), `read_sidecar` and `decoded` all ran. No path/digest predicate was patched, no sibling file was replaced, and the current runtime is the one exercised by the CPU tests. No input required a bypass.

**Files to review.** `tests/unit_tests/profiler/test_context_operand_refusals.py:82` exposes its existing world qualification and keeps the original rank-zero fixture/8 cases. New `tests/unit_tests/profiler/test_context_io_intervals.py` runs the real installed CP and coarse-capture wrappers with CPU tensors and transport/schedule stand-ins. `check_copy` observes call order; `exercise` forwards existing clock reads, checks load/stage inventory, accounts native writer calls, verifies restored digests and reconciles actual CMD cuts. `test_copy_after_range_is_detected` is the regression control. New `tests/integration/megatron_fidelity/report_context_io_intervals.py` only reads receipts and prints the interval tables: `parent_intervals` joins the sealed exchange and producer markers to each original CMD cut; `report_recording` validates the separate released native run; `report` checks and prints the selective slots. This new report is the sole task-directory change.

**Decision for the lead.** CPU and archived-evidence work is complete. Do not use the pilot as a formal measurement or promote its rejected pricing instrument. If criterion 4 requires formal **device** containment rather than structural exclusion plus the CPU and pilot witnesses, leave it open. What is missing is the ordered start/stop of each formal parent, its actual CMD cuts bound to exchange/stream and to the formal manifest, and evidence of the copy within each cut for ranks 0–3, ordinals 5–14. First look for an already retained formal timed artifact with those fields. A plain CMD trace, a replay-cost total, the synchronized step wall clock or another strict replay cannot reconstruct the missing endpoints. Obtaining them from a future device execution would require a separate lead decision; no run is requested or authorized here.

## Commands as run

All new execution was on the CPU host, Python 3.12.13, PyTorch 2.11.0+cu130, `CUDA_VISIBLE_DEVICES=`. Use bash for the shell helpers below; their bodies are included so the scratch paths are not a prerequisite for understanding the checks. Each pytest invocation starts in its own scratch directory, ahead of which no checkout appears on `sys.path`; the pinned target is first in `PYTHONPATH`. Paths passed to pytest are absolute. `--assert=plain` leaves the recorded Python assertion text intact.

```bash
S=/data/ycfeng/tmp/codex-implement/b5cd4b8f-e939-426c-858b-0b265f62b94f/tmp
W=/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation
B=${W%/*}/trace-fidelity-cp2-simulator
H=tests/integration/megatron_fidelity
T=/data/ycfeng/tmp/megatron-target-685fb8b
P=/data/ycfeng/envs/megatron-core020-cu130/bin/python
bash "$S/check" refusals-final test_context_operand_refusals.py
bash "$S/check" exchanges test_context_exchanges.py
bash "$S/check" replay test_replay_costs.py test_work_audit_optimizer.py test_work_audit_moe_snapshot.py test_work_audit_tensor_identity.py test_context_attention_landmarks.py
bash "$S/check" matrix test_target_dense_timing_matrix.py test_target_overlap_operands.py test_target_timing_cases.py
bash "$S/check" intervals-wiring -s test_context_io_intervals.py
bash "$S/check" red-wiring "$S/test_unprotected.py"    # expected exit 1
bash "$S/runpy" "$S/archive.py" > "$S/archive-wiring.log" 2>&1
bash "$S/runpy" "$W/$H/probe_target_dense_replay.py" --target-source "$T" --directory "$S/dense-state" --output "$S/pp-reduction.json"
bash "$S/pilot-read" recording > "$S/formal.md"
bash "$S/pilot-read" present    # expected refusal at the changed instrument hash
bash "$S/pilot-read" > "$S/pilot-final.md"
(
  cd "$S/py"
  export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 SIMULATOR_HARDWARE_TYPE=H800_SXM OMP_NUM_THREADS=2
  export TMPDIR=$S/py XDG_CACHE_HOME=$S/py/cache MPLCONFIGDIR=$S/py/mpl
  PYTHONPATH="$T:$B/$H:$B/megatron-sim-engine" "$P" -B "$S/copies.py"
)
```

In command order, pytest reported **8, 15, 49, 406, 13 passed; 1 failed as intended**. The full archived schedule emitted **60** `CPU_IO` rows; the PP/reduction probe emitted `TARGET_DENSE_NATIVE_REPLAY_CPU_PASS 2` (use fresh directory/output names on rerun). The formal recording reader emitted **60** rows. The present-source pilot invocation refused; the historical-source pilot reader succeeded with **8** slots and **64** parents. The SQLite check returned **192** matching transfers per observed rank. A first development run of the new suite failed because the fake batch callable lacked the registered name `batch_isend_irecv`; the stand-in now has the right name and the existing primitive checks are intact. An initial PP probe command lacking `--directory` failed argument parsing before execution; the command above passed. The formal timed CUDA run was **NOT_RUN**; no GPU, cloud payloads or new acceptance data were needed for the other checks.

<details><summary>Exact shell helpers and scratch drivers</summary>

`$S/check`

```bash
#!/bin/bash
set -eu
W=/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation
U=$W/tests/unit_tests/profiler
S=/data/ycfeng/tmp/codex-implement/b5cd4b8f-e939-426c-858b-0b265f62b94f/tmp
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export SIMULATOR_HARDWARE_TYPE=H800_SXM OMP_NUM_THREADS=2 MASTER_ADDR=127.0.0.1
export TMPDIR=$S/$1; shift
export XDG_CACHE_HOME=$TMPDIR/cache MPLCONFIGDIR=$TMPDIR/mpl TORCH_HOME=$TMPDIR/torch TRITON_CACHE_DIR=$TMPDIR/triton NUMBA_CACHE_DIR=$TMPDIR/numba
export PYTHONPATH=/data/ycfeng/tmp/megatron-target-685fb8b:$W/tests/integration/megatron_fidelity:$U:$W/tests/unit_tests/performance:$W/megatron-sim-engine:$W
mkdir -p "$TMPDIR"; cd "$TMPDIR"; umask 022
files=(); for a in "$@"; do case "$a" in test_*.py*) files+=("$U/$a");; *) files+=("$a");; esac; done
exec /data/ycfeng/envs/megatron-core020-cu130/bin/python -B -m pytest -c /dev/null --rootdir="$W" --noconftest --import-mode=importlib --assert=plain -p no:cacheprovider -q "${files[@]}"
```

`$S/runpy`

```bash
#!/bin/bash
set -eu
W=/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation
S=/data/ycfeng/tmp/codex-implement/b5cd4b8f-e939-426c-858b-0b265f62b94f/tmp
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export SIMULATOR_HARDWARE_TYPE=H800_SXM OMP_NUM_THREADS=2 MASTER_ADDR=127.0.0.1
export TMPDIR=$S/py XDG_CACHE_HOME=$S/py/cache MPLCONFIGDIR=$S/py/mpl TORCH_HOME=$S/py/torch TRITON_CACHE_DIR=$S/py/triton NUMBA_CACHE_DIR=$S/py/numba
export PYTHONPATH=/data/ycfeng/tmp/megatron-target-685fb8b:$W/tests/integration/megatron_fidelity:$W/tests/unit_tests/profiler:$W/tests/unit_tests/performance:$W/megatron-sim-engine:$W
mkdir -p "$TMPDIR"; cd "$TMPDIR"; umask 022
exec /data/ycfeng/envs/megatron-core020-cu130/bin/python -B "$@"
```

`$S/pilot-read`

```bash
#!/bin/bash
set -eu
W=/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation
B=${W%/*}/trace-fidelity-cp2-simulator
S=/data/ycfeng/tmp/codex-implement/b5cd4b8f-e939-426c-858b-0b265f62b94f/tmp
H=tests/integration/megatron_fidelity
D=/data/ycfeng/tmp/cp2-obs-pilot-20261126b
P=/data/ycfeng/envs/megatron-core020-cu130/bin/python
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 SIMULATOR_HARDWARE_TYPE=H800_SXM OMP_NUM_THREADS=2
export TMPDIR=$S/pilot XDG_CACHE_HOME=$S/pilot/cache MPLCONFIGDIR=$S/pilot/mpl
export PYTHONPATH=/data/ycfeng/tmp/megatron-target-685fb8b:$B/$H:$B/megatron-sim-engine:$W/$H
mkdir -p "$TMPDIR"; cd "$TMPDIR"; umask 022
if [[ ${1-} == recording ]]; then exec "$P" -B -m report_context_io_intervals --recording; fi
if [[ ${1-} == present ]]; then exec "$P" -B -m report_context_io_intervals --pilot "$D"; fi
mounts=()
for f in context_operand_runtime.py target_dense_fake_work.py; do
  git -C "$W" show "033893b:$H/$f" > "$TMPDIR/$f"
  mounts+=(--ro-bind "$TMPDIR/$f" "$B/$H/$f")
done
exec bwrap --ro-bind / / --dev /dev --proc /proc --bind "$TMPDIR" "$TMPDIR" "${mounts[@]}" "$P" -B -m report_context_io_intervals --pilot "$D"
```

`$S/test_unprotected.py`

```python
from test_context_io_intervals import exercise, small_world_qualification

def test_late(small_world_qualification, monkeypatch, tmp_path):
    exercise(small_world_qualification, 3, 'timed', monkeypatch, tmp_path, late=True)
```

`$S/archive.py`

```python
"""Read the previously qualified full CP schedule at its bound original fixture path."""
import json
from pathlib import Path
from pytest import MonkeyPatch
from test_context_io_intervals import exercise
from probe_context_operands import fixture
from context_operands import qualify
from target_dense_timing_matrix import sha256

root = Path('/data/ycfeng/tmp/ds4_runs/cp2-operands-verify-1125/scratch/gates')
case = fixture(root)
business = json.loads((root/'business.json').read_bytes())
qualified = json.loads((root/'qualification.json').read_bytes())
digest = sha256(root/'business.json')
audits = {}
for row in business['ranks']:
    rank = row['rank']
    path = root/f'rank{rank}.json'
    assert sha256(path) == row['report_sha256']
    audits[rank] = json.loads(path.read_bytes())
cert, _ = qualify(case, business, audits, root/'context', digest)
assert cert == qualified['context_manifest']
q = case, root/'context', business, qualified, digest, audits
for rank in range(case.world):
    with MonkeyPatch.context() as mp:
        exercise(q, rank, 'timed', mp, None)
```

`$S/copies.py`

```python
from pathlib import Path
import hashlib, json, sqlite3
from context_budget import diagnostic_input, source_snapshot
from context_operands import protocol
from target_timing_cases import get_case

sql = '''select inv.text, post.text, io.start, io.end, a.start, a.end, m.start, m.end, m.bytes
from NVTX_EVENTS inv join NVTX_EVENTS post on post.globalTid=inv.globalTid and post.start>=inv.start and post.end<=inv.end
join NVTX_EVENTS io on io.globalTid=post.globalTid and io.start>=post.start and io.end<=post.end
join CUPTI_ACTIVITY_KIND_RUNTIME a on a.globalTid=io.globalTid and a.start>=io.start and a.end<=io.end
join CUPTI_ACTIVITY_KIND_MEMCPY m on m.correlationId=a.correlationId and m.globalPid=(a.globalTid>>24)<<24
join ENUM_CUDA_MEMCPY_OPER kind on m.copyKind=kind.id
where inv.text like 'cp-launch-budget-v1|event=invocation|%' and post.text like 'cp-launch-budget-v1|event=post|%'
and io.text=? and kind.name='CUDA_MEMCPY_KIND_DTOD' order by io.start'''
for rank in (0,3):
    root = Path(f'/data/ycfeng/tmp/cp2-pilot-20261125/diag/rank{rank}')
    db = root/'diagnostic.sqlite'
    case = get_case('dense_te_cp2')
    case, _, receipt, _ = diagnostic_input(case, root/'samples/business.json', db, *source_snapshot(case), report_only=True)
    previous = json.loads(Path(f'/data/ycfeng/tmp/codex-implement/c0ff149b-a1d9-49ef-981c-9ecb2005a4de/tmp/diag{rank}.json').read_bytes())
    assert previous['business_sha256'] == receipt['business_sha256'] and previous['sqlite_sha256'] == hashlib.sha256(db.read_bytes()).hexdigest()
    with sqlite3.connect(db.as_uri()+'?mode=ro&immutable=1',uri=True) as conn:
        rows = list(conn.execute(sql,(f'scaling_replay_io|rank={rank}',)))
    spec = protocol(case)
    keys={(ep['pass'],mb,ep['invocation'],ep['round']):ep['payload_bytes'] for phase in spec.rounds for mb in range(case.microbatches) for ep in spec.expected(rank,1,phase,mb) if ep['comm_func']=='irecv'}
    for inv, post, io0, io1, a0, a1, m0, m1, n in rows:
        tags=dict(kv.split('=',1) for kv in inv.split('|')[1:]); key=tags['phase'],int(tags['mb']),int(tags['inv']),int(post.split('=')[-1]); assert tags['run']==receipt['run'] and tags['step']=='1' and int(tags['rank'])==rank
        assert keys.pop(key)==n and m1>m0 and io0<=a0<a1<=io1
    assert not keys
    print(rank,len(rows),sum(r[-1] for r in rows),min(r[-2]-r[-3] for r in rows),max(r[-2]-r[-3] for r in rows),sum(r[-2]>r[3] for r in rows),'first',rows[0][2:])
```

</details>

## A. Formal native writer: every rank and step

Seconds from the native recorder's step entry. Each row means `rank, ordinal, step stop, summed CP file-write seconds, CP bytes`; the writer's containing step is `[0,stop)` and the timed CMD set is empty throughout. Each row accounts for 192 sends and their matching receive snapshots. The receipt does not locate individual writes within that envelope; `summed` must not be treated as an endpoint. Native and replay rows come from separate processes and have no common timestamp zero.

```text
0 0 226.408512 2.259535 402653184
0 1 167.986715 2.901040 402653184
0 2 165.872467 2.347411 402653184
0 3 166.041399 2.669821 402653184
0 4 166.292992 2.610137 402653184
0 5 170.694158 3.434401 402653184
0 6 169.847335 3.523760 402653184
0 7 171.127607 3.045515 402653184
0 8 169.985978 2.993868 402653184
0 9 170.725532 2.850203 402653184
0 10 170.931966 3.036785 402653184
0 11 168.965819 2.719701 402653184
0 12 170.026801 2.960544 402653184
0 13 169.249542 2.682268 402653184
0 14 170.310279 2.459470 402653184
1 0 225.393284 2.399651 402653184
1 1 167.413051 2.718559 402653184
1 2 165.721451 2.853544 402653184
1 3 166.289809 2.631549 402653184
1 4 166.300990 2.559831 402653184
1 5 170.537822 2.454667 402653184
1 6 169.847000 3.084251 402653184
1 7 171.851537 2.608315 402653184
1 8 169.944240 2.576329 402653184
1 9 170.481123 2.863190 402653184
1 10 170.558590 2.781871 402653184
1 11 168.941929 3.154422 402653184
1 12 169.642667 2.635710 402653184
1 13 169.536417 2.815930 402653184
1 14 169.955495 3.212170 402653184
2 0 226.416951 1.850876 402653184
2 1 167.997678 2.849279 402653184
2 2 165.858296 3.303969 402653184
2 3 166.294553 2.917979 402653184
2 4 166.312905 2.580998 402653184
2 5 170.703370 2.756737 402653184
2 6 169.859850 2.660705 402653184
2 7 171.864137 2.468720 402653184
2 8 169.992364 2.375350 402653184
2 9 170.773130 2.884177 402653184
2 10 170.945797 3.207219 402653184
2 11 168.975961 2.939254 402653184
2 12 170.039971 2.697508 402653184
2 13 169.545523 3.060797 402653184
2 14 170.322377 2.943934 402653184
3 0 226.416877 2.536177 402653184
3 1 167.996147 3.058915 402653184
3 2 165.857171 2.657520 402653184
3 3 166.294237 3.000889 402653184
3 4 166.314027 2.675828 402653184
3 5 170.703031 4.280139 402653184
3 6 169.859430 3.063884 402653184
3 7 171.863501 2.695246 402653184
3 8 169.990481 2.419806 402653184
3 9 170.772470 2.759494 402653184
3 10 170.945834 3.158786 402653184
3 11 168.972911 2.671263 402653184
3 12 170.110070 2.746488 402653184
3 13 169.550720 2.988493 402653184
3 14 170.323216 3.047085 402653184
```

## B. Four-rank native CPU fixture: individual send writes

Milliseconds from `ContextOperands.begin` (`live.started`), rounded to four decimals for display. `rank step native_step_stop | F_KV_start F_KV_stop B_KV_start B_KV_stop B_dKV_start B_dKV_stop`. These are the existing clock samples immediately around actual file writes. The timed interval set is empty. The test also observed both send and receive snapshots outside any CMD and verified sender file contents against the qualification; the recorder does not clock each snapshot/hash separately. This fixture has one microbatch and one invocation; it is not the full-size native capture in A.

```text
0 0 2.0213 | 0.9863 1.0582 1.5035 1.5760 1.8509 1.9132
0 1 1.1571 | 0.3542 0.4065 0.6943 0.7588 1.0018 1.0601
0 2 1.0698 | 0.3303 0.3830 0.6434 0.7066 0.9267 0.9805
0 3 1.0619 | 0.2953 0.3518 0.6160 0.6798 0.9125 0.9707
0 4 1.0028 | 0.2875 0.3348 0.5834 0.6406 0.8596 0.9157
0 5 1.0154 | 0.2986 0.3472 0.5977 0.6562 0.8723 0.9286
0 6 1.0721 | 0.3251 0.3788 0.6380 0.7044 0.9263 0.9829
0 7 0.9945 | 0.2812 0.3331 0.5819 0.6376 0.8530 0.9086
0 8 1.0881 | 0.2995 0.3527 0.6454 0.7068 0.9396 0.9985
0 9 1.1010 | 0.3074 0.3622 0.6241 0.6799 0.9021 0.9608
0 10 1.1045 | 0.3342 0.3888 0.6612 0.7247 0.9578 1.0146
0 11 1.0603 | 0.2966 0.3565 0.6275 0.6905 0.9128 0.9713
0 12 1.1466 | 0.3383 0.4049 0.7012 0.7654 0.9949 1.0547
0 13 1.1410 | 0.2872 0.3445 0.6862 0.7469 0.9900 1.0475
0 14 1.0767 | 0.3077 0.3574 0.6390 0.7011 0.9299 0.9878
1 0 1.3394 | 0.4939 0.5553 0.8849 0.9543 1.2075 1.2696
1 1 1.0792 | 0.3378 0.3892 0.6639 0.7234 0.9579 1.0150
1 2 1.0291 | 0.3062 0.3615 0.6293 0.6923 0.9122 0.9673
1 3 1.0611 | 0.3314 0.3852 0.6509 0.7115 0.9402 0.9982
1 4 0.9974 | 0.3021 0.3534 0.6001 0.6591 0.8728 0.9337
1 5 1.0693 | 0.3245 0.3784 0.6365 0.7165 0.9489 1.0055
1 6 1.0370 | 0.3022 0.3523 0.6330 0.6943 0.9156 0.9735
1 7 1.0198 | 0.3045 0.3587 0.6188 0.6789 0.9010 0.9572
1 8 1.0180 | 0.3038 0.3534 0.5988 0.6615 0.8958 0.9529
1 9 1.0643 | 0.3003 0.3558 0.6126 0.6724 0.9388 1.0008
1 10 0.9947 | 0.3103 0.3625 0.6084 0.6654 0.8790 0.9347
1 11 1.1924 | 0.3233 0.3789 0.7406 0.8044 1.0506 1.1224
1 12 1.0405 | 0.3042 0.3553 0.6039 0.6624 0.9151 0.9758
1 13 1.0258 | 0.3137 0.3662 0.6242 0.6827 0.9052 0.9616
1 14 0.9828 | 0.3021 0.3514 0.5912 0.6490 0.8650 0.9216
2 0 1.4550 | 0.5077 0.5716 0.9531 1.0271 1.2919 1.3545
2 1 1.1196 | 0.3345 0.3914 0.6784 0.7401 0.9742 1.0301
2 2 1.0262 | 0.2976 0.3533 0.6097 0.6707 0.8900 0.9418
2 3 1.0276 | 0.2832 0.3358 0.5949 0.6586 0.8837 0.9408
2 4 1.0191 | 0.2795 0.3288 0.5971 0.6585 0.8779 0.9345
2 5 1.0263 | 0.2939 0.3466 0.6099 0.6685 0.8857 0.9409
2 6 0.9751 | 0.2795 0.3296 0.5723 0.6263 0.8383 0.8919
2 7 0.9841 | 0.2701 0.3207 0.5581 0.6140 0.8454 0.8997
2 8 1.0859 | 0.3081 0.3622 0.6500 0.7158 0.9449 1.0006
2 9 0.9662 | 0.2744 0.3215 0.5653 0.6193 0.8340 0.8829
2 10 1.0184 | 0.2739 0.3213 0.5827 0.6419 0.8645 0.9191
2 11 1.0308 | 0.2809 0.3307 0.5770 0.6326 0.8836 0.9421
2 12 1.0323 | 0.2926 0.3471 0.6089 0.6694 0.8897 0.9454
2 13 1.1130 | 0.3675 0.4194 0.6854 0.7497 0.9686 1.0255
2 14 1.0896 | 0.3112 0.3626 0.6261 0.6881 0.9321 0.9937
3 0 1.2998 | 0.4633 0.5187 0.8388 0.9034 1.1665 1.2273
3 1 1.0692 | 0.3196 0.3736 0.6317 0.7119 0.9489 1.0045
3 2 1.0506 | 0.3273 0.3822 0.6487 0.7081 0.9324 0.9870
3 3 1.0106 | 0.3059 0.3551 0.6035 0.6606 0.8777 0.9349
3 4 1.0350 | 0.3025 0.3515 0.6008 0.6607 0.9074 0.9657
3 5 1.0029 | 0.3125 0.3607 0.6077 0.6652 0.8842 0.9393
3 6 0.9807 | 0.2998 0.3454 0.5881 0.6444 0.8624 0.9182
3 7 1.0433 | 0.3379 0.3857 0.6429 0.7014 0.9230 0.9770
3 8 1.0101 | 0.3158 0.3626 0.6098 0.6679 0.8872 0.9459
3 9 1.0863 | 0.3311 0.3839 0.6740 0.7339 0.9644 1.0209
3 10 1.0310 | 0.3270 0.3763 0.6298 0.6869 0.9100 0.9675
3 11 1.0327 | 0.3143 0.3652 0.6171 0.6787 0.9120 0.9665
3 12 1.1381 | 0.3168 0.3639 0.7131 0.7756 1.0172 1.0725
3 13 1.0841 | 0.3471 0.4011 0.6694 0.7292 0.9573 1.0168
3 14 1.0333 | 0.3337 0.3843 0.6327 0.6949 0.9143 0.9670
```

## C. Full CPU exchange schedule: all preloads, CMDs and cuts

`rank step` identifies a separate step-local clock. Each header gives `[0,stepEnter)` containing all 192 qualified reads and stages and `[stepEnter,stepExit)` for the capture's step wall clock. Each indented parent gives its raw `[start,stop)`, **reported** CMD duration, and disjoint `start/stop` cuts in posting order, in ms from `ContextOperands.begin`. For a parent the kept intervals are exactly `[start,a₀), [b₀,a₁), …, [b_last,stop)`, where each listed cut is `[a,b)`. E.g., rank 0, step 5, F0 starts at 182.6480: its first two kept segments are `[182.6480,183.1427)` and `[183.1883,183.5305)`. The first removed copy is within `[183.1427,183.1883)`. Numbers printed to four decimals; tests compare before display rounding.

`F0` … `F3` and `B0` … `B3` are the four fixture microbatches. The 16 forward cuts are KV, invocations 0–15. The 32 backward cuts alternate KV/dKV at invocations 0–15. Lines break after eight cuts without resetting the index. This enumerates the registered coordinates, using 64-byte BF16 blocks, serial rank execution, fake transport and a CPU schedule that drives the actual installed wrappers. Warmup runs the same copies with no active CMD. Host task order and these wall times are not native TE scheduling or CUDA pricing.

<details><summary>CPU rank 0: steps 0–14</summary>

```text
rank 0 step 0: preload [0,176.1476) step [176.1476,204.5135) timed {}
rank 0 step 1: preload [0,186.8021) step [186.8021,212.6783) timed {}
rank 0 step 2: preload [0,147.2572) step [147.2572,172.8226) timed {}
rank 0 step 3: preload [0,138.0684) step [138.0684,163.9706) timed {}
rank 0 step 4: preload [0,139.3644) step [139.3644,164.9362) timed {}
rank 0 step 5: preload [0,182.4888) step [182.4888,222.3083)
  F0 [182.6480,186.5993) CMD 3.72
    183.1427/183.1883 183.5305/183.5460 183.7656/183.7792 184.0126/184.0260 184.2218/184.2336 184.4238/184.4346 184.6133/184.6251 185.0256/185.0444
    185.2569/185.2694 185.4477/185.4595 185.6338/185.6453 185.8169/185.8288 186.0000/186.0113 186.1829/186.1943 186.3625/186.3738 186.5447/186.5558
  B0 [186.8064,192.6658) CMD 5.50
    187.0203/187.0371 187.2405/187.2524 187.4326/187.4442 187.6126/187.6235 187.7922/187.8030 187.9972/188.0095 188.1814/188.1928 188.3574/188.3678
    188.5334/188.5447 188.7061/188.7172 188.8864/188.8979 189.0615/189.0720 189.2383/189.2492 189.4131/189.4242 189.5898/189.6006 189.7622/189.7728
    189.9379/189.9484 190.1087/190.1195 190.2854/190.2956 190.4564/190.4670 190.6337/190.6447 190.8221/190.8339 191.0063/191.0170 191.1792/191.1900
    191.3573/191.3679 191.5318/191.5423 191.7081/191.7189 191.9035/191.9170 192.0913/192.1024 192.2651/192.2761 192.4406/192.4515 192.6130/192.6239
  F1 [192.8858,195.9360) CMD 2.86
    193.0887/193.1056 193.3110/193.3230 193.5013/193.5131 193.6839/193.6953 193.8624/193.8736 194.0454/194.0578 194.2266/194.2381 194.4042/194.4153
    194.5799/194.5902 194.7721/194.7841 194.9597/194.9712 195.1396/195.1507 195.3162/195.3275 195.4961/195.5070 195.6734/195.6844 195.8769/195.8903
  B1 [196.0877,201.8083) CMD 5.37
    196.2613/196.2762 196.4581/196.4693 196.6385/196.6496 196.8115/196.8221 196.9869/196.9977 197.1712/197.1826 197.3532/197.3640 197.5266/197.5370
    197.7024/197.7131 197.8757/197.8864 198.0547/198.0651 198.2271/198.2380 198.4021/198.4124 198.5759/198.5871 198.7687/198.7809 198.9464/198.9573
    199.1212/199.1323 199.2918/199.3026 199.4663/199.4779 199.6377/199.6479 199.8156/199.8261 200.0226/200.0342 200.2014/200.2121 200.3730/200.3837
    200.5487/200.5593 200.7182/200.7288 200.8931/200.9041 201.0636/201.0752 201.2384/201.2494 201.4106/201.4216 201.5865/201.5974 201.7579/201.7686
  F2 [202.0124,204.9736) CMD 2.78
    202.1860/202.2002 202.3844/202.3959 202.5633/202.5745 202.7522/202.7647 202.9347/202.9458 203.1120/203.1227 203.2874/203.2988 203.4639/203.4752
    203.6411/203.6519 203.8169/203.8282 204.0322/204.0437 204.2116/204.2230 204.3888/204.3996 204.5720/204.5827 204.7472/204.7572 204.9239/204.9345
  B2 [205.1181,210.9424) CMD 5.47
    205.2928/205.3076 205.4863/205.4978 205.6675/205.6788 205.8402/205.8507 206.0157/206.0264 206.1859/206.1961 206.3599/206.3703 206.5312/206.5418
    206.7063/206.7166 206.9006/206.9115 207.0763/207.0870 207.2497/207.2602 207.4285/207.4393 207.6002/207.6113 207.7782/207.7892 208.0069/208.0206
    208.2057/208.2169 208.3920/208.4027 208.5704/208.5811 208.7426/208.7528 208.9218/208.9326 209.1065/209.1178 209.2904/209.3014 209.4634/209.4740
    209.6387/209.6495 209.8104/209.8211 209.9924/210.0040 210.1674/210.1779 210.3447/210.3554 210.5168/210.5276 210.6932/210.7043 210.8868/210.8989
  F3 [211.1479,214.7186) CMD 3.35
    211.3242/211.3387 211.5215/211.5328 211.7060/211.7169 211.9331/211.9471 212.1398/212.1525 212.4280/212.4463 212.7347/212.7552 212.9809/212.9979
    213.1996/213.2129 213.4220/213.4375 213.6439/213.6567 213.8427/213.8541 214.0223/214.0335 214.2167/214.2287 214.4232/214.4364 214.6530/214.6681
  B3 [214.8904,222.1448) CMD 6.82
    215.1770/215.1974 215.4943/215.5117 215.7841/215.8034 216.0752/216.0904 216.3883/216.4059 216.6481/216.6619 216.9059/216.9214 217.2039/217.2206
    217.5004/217.5177 217.7752/217.7915 218.0240/218.0407 218.2864/218.3075 218.5341/218.5481 218.7752/218.7906 219.0057/219.0195 219.2058/219.2177
    219.3910/219.4019 219.5653/219.5763 219.7500/219.7620 219.9582/219.9708 220.1472/220.1585 220.3229/220.3337 220.5013/220.5124 220.6797/220.6910
    220.8601/220.8707 221.0323/221.0434 221.2108/221.2214 221.3829/221.3932 221.5671/221.5784 221.7449/221.7555 221.9210/221.9315 222.0938/222.1040
rank 0 step 6: preload [0,162.3216) step [162.3216,203.6822)
  F0 [162.4762,166.3640) CMD 3.66
    162.9113/162.9538 163.3066/163.3231 163.5408/163.5536 163.9547/163.9722 164.1904/164.2032 164.4233/164.4374 164.6272/164.6383 164.8188/164.8297
    165.0082/165.0193 165.1934/165.2047 165.3839/165.3951 165.5731/165.5843 165.7600/165.7714 165.9435/165.9545 166.1250/166.1360 166.3090/166.3204
  B0 [166.5373,172.4465) CMD 5.54
    166.7295/166.7442 166.9372/166.9489 167.1269/167.1379 167.3216/167.3335 167.5103/167.5214 167.6878/167.6995 167.8674/167.8780 168.0418/168.0528
    168.2202/168.2314 168.4232/168.4364 168.6144/168.6254 168.7918/168.8032 168.9712/168.9821 169.1482/169.1591 169.3271/169.3381 169.5014/169.5124
    169.6817/169.6925 169.8553/169.8663 170.0317/170.0426 170.2055/170.2164 170.3983/170.4103 170.5814/170.5930 170.7601/170.7706 170.9318/170.9426
    171.1098/171.1203 171.2975/171.3094 171.4799/171.4910 171.6537/171.6649 171.8333/171.8442 172.0081/172.0196 172.1867/172.1981 172.3853/172.3986
  F1 [172.6796,175.7509) CMD 2.88
    172.8844/172.9003 173.1071/173.1188 173.2971/173.3088 173.4817/173.4930 173.6662/173.6779 173.8503/173.8622 174.0324/174.0429 174.2150/174.2261
    174.3982/174.4091 174.5767/174.5878 174.7576/174.7684 174.9366/174.9482 175.1177/175.1294 175.3161/175.3288 175.5023/175.5136 175.6967/175.7086
  B1 [175.8984,181.7973) CMD 5.54
    176.0730/176.0869 176.2666/176.2782 176.5013/176.5147 176.6865/176.6980 176.8705/176.8813 177.0473/177.0582 177.2264/177.2374 177.4045/177.4155
    177.5857/177.5967 177.7605/177.7720 177.9368/177.9476 178.1127/178.1236 178.2962/178.3080 178.4745/178.4853 178.6560/178.6673 178.8297/178.8417
    179.0091/179.0203 179.1823/179.1939 179.3830/179.3946 179.5594/179.5703 179.7414/179.7520 179.9147/179.9254 180.0929/180.1036 180.2673/180.2779
    180.4813/180.4934 180.6609/180.6721 180.8425/180.8538 181.0243/181.0365 181.2103/181.2213 181.3911/181.4025 181.5715/181.5822 181.7456/181.7565
  F2 [182.0261,185.1239) CMD 2.91
    182.2198/182.2364 182.4284/182.4404 182.6138/182.6255 182.7937/182.8046 182.9745/182.9858 183.1538/183.1644 183.3499/183.3612 183.5324/183.5436
    183.7104/183.7216 183.8952/183.9071 184.0795/184.0905 184.2585/184.2691 184.4728/184.4897 184.6946/184.7064 184.8840/184.8957 185.0712/185.0827
  B2 [185.2704,192.6289) CMD 6.85
    185.4626/185.4777 185.6738/185.6857 185.8633/185.8744 186.0412/186.0525 186.2293/186.2417 186.4095/186.4207 186.5883/186.5991 186.7606/186.7714
    186.9377/186.9489 187.1121/187.1233 187.3045/187.3167 187.4835/187.4940 187.6602/187.6825 187.8911/187.9073 188.0988/188.1106 188.2938/188.3336
    188.5719/188.5893 188.8388/188.8554 189.1201/189.1407 189.3960/189.4158 189.6409/189.6615 189.9152/189.9338 190.2068/190.2249 190.4235/190.4361
    190.6125/190.6247 190.7903/190.8016 191.0017/191.0235 191.3533/191.3716 191.6502/191.6693 191.9437/191.9613 192.2320/192.2481 192.5393/192.5571
  F3 [192.8873,197.1785) CMD 3.99
    193.1680/193.1899 193.4821/193.5016 193.7388/193.7550 193.9505/193.9631 194.1393/194.1506 194.3513/194.3698 194.6290/194.6525 194.9119/194.9288
    195.1864/195.2158 195.4633/195.4812 195.7049/195.7197 195.9460/195.9656 196.2583/196.2804 196.5776/196.5935 196.8006/196.8153 197.0808/197.1060
  B3 [197.4042,203.5177) CMD 5.74
    197.6598/197.6794 197.9206/197.9350 198.1329/198.1448 198.3207/198.3318 198.5057/198.5167 198.6827/198.6943 198.8716/198.8839 199.0536/199.0644
    199.2473/199.2595 199.4322/199.4436 199.6136/199.6244 199.8031/199.8148 199.9882/200.0000 200.1772/200.1883 200.3848/200.3979 200.5731/200.5839
    200.7637/200.7755 200.9467/200.9573 201.1276/201.1389 201.3034/201.3145 201.4853/201.4969 201.6636/201.6745 201.8468/201.8573 202.0227/202.0339
    202.2037/202.2147 202.3808/202.3921 202.5606/202.5721 202.7346/202.7456 202.9153/202.9265 203.0880/203.0996 203.2828/203.2950 203.4650/203.4762
rank 0 step 7: preload [0,152.9802) step [152.9802,191.6277)
  F0 [153.1159,157.0388) CMD 3.69
    153.5589/153.6040 153.9347/153.9493 154.1549/154.1672 154.3819/154.3950 154.5736/154.5849 154.7589/154.7699 154.9431/154.9543 155.1277/155.1386
    155.3713/155.3911 155.8329/155.8503 156.0651/156.0780 156.2568/156.2680 156.4387/156.4496 156.6190/156.6301 156.8001/156.8112 156.9841/156.9950
  B0 [157.2187,163.0557) CMD 5.48
    157.4080/157.4229 157.6232/157.6350 157.8147/157.8268 157.9933/158.0047 158.1737/158.1845 158.3705/158.3821 158.5496/158.5608 158.7223/158.7337
    158.8990/158.9099 159.0713/159.0821 159.2515/159.2620 159.4816/159.4951 159.6759/159.6873 159.8519/159.8625 160.0270/160.0378 160.2002/160.2109
    160.3766/160.3874 160.5491/160.5601 160.7258/160.7362 160.8954/160.9063 161.0735/161.0840 161.2461/161.2565 161.4226/161.4335 161.5933/161.6039
    161.7694/161.7801 161.9400/161.9510 162.1146/162.1257 162.3013/162.3134 162.4842/162.4956 162.6576/162.6680 162.8328/162.8441 163.0039/163.0150
  F1 [163.2776,166.4056) CMD 2.94
    163.5333/163.5529 163.7763/163.7892 163.9739/163.9858 164.1617/164.1728 164.3441/164.3551 164.5222/164.5330 164.7012/164.7115 164.8777/164.8887
    165.0558/165.0665 165.2472/165.2592 165.4306/165.4422 165.6087/165.6194 165.7841/165.7950 165.9623/165.9739 166.1416/166.1527 166.3480/166.3604
  B1 [166.5591,172.5415) CMD 5.61
    166.7593/166.7754 166.9770/166.9895 167.1688/167.1804 167.3896/167.4053 167.5972/167.6092 167.7752/167.7862 167.9540/167.9651 168.1289/168.1398
    168.3075/168.3183 168.4806/168.4914 168.6601/168.6711 168.8327/168.8441 169.0115/169.0232 169.1881/169.1990 169.3660/169.3768 169.5480/169.5594
    169.7293/169.7401 169.9015/169.9125 170.0790/170.0900 170.2656/170.2776 170.4627/170.4745 170.6430/170.6540 170.8221/170.8330 170.9955/171.0062
    171.1724/171.1838 171.3868/171.4025 171.5897/171.6010 171.7676/171.7785 171.9481/171.9588 172.1239/172.1349 172.3110/172.3229 172.4894/172.5014
  F2 [172.7670,175.8603) CMD 2.90
    172.9465/172.9614 173.1520/173.1638 173.3407/173.3528 173.5271/173.5388 173.7045/173.7157 173.8831/173.8950 174.0657/174.0772 174.2657/174.2783
    174.4536/174.4645 174.6335/174.6451 174.8157/174.8265 174.9966/175.0076 175.1835/175.1952 175.4185/175.4350 175.6259/175.6380 175.8082/175.8195
  B2 [176.0101,181.8440) CMD 5.48
    176.1838/176.1983 176.3762/176.3873 176.5666/176.5784 176.7425/176.7530 176.9170/176.9277 177.0924/177.1032 177.2707/177.2819 177.4504/177.4614
    177.6301/177.6413 177.8052/177.8160 177.9842/177.9952 178.1575/178.1678 178.3593/178.3721 178.5390/178.5493 178.7164/178.7273 178.8903/178.9013
    179.0681/179.0784 179.2539/179.2654 179.4852/179.4992 179.6710/179.6824 179.8543/179.8653 180.0296/180.0402 180.2114/180.2224 180.3833/180.3943
    180.5586/180.5690 180.7345/180.7452 180.9126/180.9231 181.0872/181.0981 181.2649/181.2757 181.4404/181.4518 181.6175/181.6283 181.7927/181.8034
  F3 [182.0545,185.1750) CMD 2.93
    182.2464/182.2620 182.4563/182.4677 182.6370/182.6481 182.8161/182.8273 182.9956/183.0062 183.1786/183.1894 183.4054/183.4214 183.6142/183.6260
    183.7993/183.8104 183.9775/183.9884 184.1624/184.1733 184.3431/184.3538 184.5225/184.5337 184.7040/184.7151 184.8840/184.8950 185.1034/185.1194
  B3 [185.3289,191.4485) CMD 5.74
    185.5102/185.5252 185.7086/185.7204 185.8922/185.9035 186.0665/186.0769 186.2584/186.2714 186.4422/186.4533 186.6206/186.6310 186.7966/186.8071
    186.9756/186.9862 187.1633/187.1754 187.4017/187.4187 187.6145/187.6268 187.8014/187.8130 187.9901/188.0010 188.1825/188.1950 188.3646/188.3750
    188.5907/188.6077 188.7966/188.8085 188.9796/188.9905 189.1644/189.1763 189.3545/189.3662 189.5293/189.5405 189.7065/189.7177 189.8786/189.8897
    190.0635/190.0758 190.2574/190.2695 190.4434/190.4546 190.6198/190.6307 190.7975/190.8082 190.9707/190.9817 191.1562/191.1680 191.3784/191.3940
rank 0 step 8: preload [0,142.4355) step [142.4355,184.3590)
  F0 [142.5547,146.2937) CMD 3.52
    142.9626/143.0024 143.3204/143.3351 143.5539/143.5675 143.7758/143.7880 143.9736/143.9856 144.1670/144.1784 144.3521/144.3631 144.5339/144.5447
    144.7164/144.7276 145.0840/145.1004 145.3222/145.3360 145.5183/145.5299 145.7017/145.7128 145.8837/145.8945 146.0607/146.0713 146.2413/146.2520
  B0 [146.4962,152.4272) CMD 5.55
    146.7244/146.7437 146.9578/146.9706 147.1556/147.1668 147.3331/147.3443 147.5140/147.5252 147.6878/147.6986 147.8662/147.8771 148.0392/148.0501
    148.2152/148.2257 148.3885/148.3994 148.5669/148.5775 148.7375/148.7479 148.9126/148.9231 149.0840/149.0947 149.2605/149.2853 149.4560/149.4671
    149.6345/149.6454 149.8063/149.8169 149.9830/149.9933 150.1533/150.1646 150.3321/150.3430 150.5850/150.5996 150.7824/150.7943 150.9613/150.9717
    151.1402/151.1519 151.3143/151.3249 151.4932/151.5046 151.6694/151.6804 151.8468/151.8584 152.0202/152.0313 152.1988/152.2102 152.3743/152.3852
  F1 [152.6582,157.7974) CMD 4.79
    152.9111/152.9376 153.2768/153.3020 153.6055/153.6239 153.9462/153.9715 154.2740/154.2984 154.6483/154.6718 155.0040/155.0263 155.3474/155.3711
    155.6832/155.7069 156.0093/156.0279 156.2365/156.2484 156.4464/156.4647 156.7812/156.8084 157.0726/157.0876 157.3890/157.4114 157.7033/157.7228
  B1 [158.0089,165.4050) CMD 6.92
    158.3138/158.3399 158.6974/158.7231 159.0626/159.0873 159.3993/159.4225 159.7428/159.7665 160.0961/160.1213 160.3957/160.4109 160.5982/160.6100
    160.7861/160.7973 160.9627/160.9742 161.1433/161.1546 161.4251/161.4525 161.7709/161.7922 162.0134/162.0263 162.2087/162.2206 162.4228/162.4377
    162.6305/162.6427 162.8097/162.8213 162.9919/163.0032 163.1691/163.1804 163.3520/163.3631 163.5289/163.5398 163.7101/163.7212 163.8935/163.9049
    164.0766/164.0881 164.2516/164.2625 164.4306/164.4414 164.6075/164.6181 164.7906/164.8020 164.9744/164.9859 165.1557/165.1666 165.3468/165.3589
  F2 [165.6562,168.7660) CMD 2.92
    165.8627/165.8796 166.0872/166.0996 166.2795/166.2907 166.5038/166.5190 166.7039/166.7151 166.9003/166.9121 167.0837/167.0944 167.2636/167.2746
    167.4422/167.4531 167.6210/167.6320 167.8059/167.8175 167.9872/167.9981 168.1639/168.1745 168.3513/168.3625 168.5299/168.5410 168.7113/168.7227
  B2 [168.9232,174.9464) CMD 5.65
    169.1046/169.1184 169.3165/169.3293 169.5080/169.5192 169.6863/169.6972 169.8655/169.8765 170.0454/170.0564 170.2277/170.2385 170.4390/170.4540
    170.6438/170.6558 170.8240/170.8353 171.0069/171.0178 171.1829/171.1939 171.3633/171.3743 171.5369/171.5479 171.7153/171.7259 171.8890/171.9004
    172.0669/172.0776 172.2519/172.2624 172.4306/172.4416 172.6031/172.6136 172.7815/172.7926 172.9557/172.9664 173.1346/173.1456 173.3245/173.3363
    173.5080/173.5187 173.6910/173.7028 173.8753/173.8873 174.0488/174.0594 174.2252/174.2357 174.4435/174.4621 174.6956/174.7098 174.8910/174.9021
  F3 [175.1667,178.1580) CMD 2.81
    175.3494/175.3643 175.5519/175.5632 175.7434/175.7549 175.9260/175.9365 176.1031/176.1138 176.2854/176.2965 176.4622/176.4734 176.6469/176.6579
    176.8278/176.8383 177.0061/177.0171 177.1873/177.1984 177.3822/177.3941 177.5717/177.5833 177.7542/177.7651 177.9327/177.9434 178.1082/178.1187
  B3 [178.3052,184.1915) CMD 5.52
    178.5126/178.5311 178.7231/178.7346 178.9131/178.9249 179.0928/179.1038 179.2711/179.2820 179.4435/179.4541 179.6195/179.6300 179.7961/179.8075
    179.9774/179.9885 180.1536/180.1642 180.3315/180.3427 180.5062/180.5167 180.6872/180.6986 180.8697/180.8806 181.0462/181.0569 181.2175/181.2284
    181.4116/181.4234 181.5873/181.5980 181.7687/181.7792 181.9428/181.9538 182.1287/182.1410 182.3112/182.3227 182.5364/182.5501 182.7243/182.7355
    182.9052/182.9163 183.0800/183.0910 183.2609/183.2720 183.4332/183.4443 183.6139/183.6249 183.7880/183.7995 183.9657/183.9765 184.1406/184.1514
rank 0 step 9: preload [0,171.1151) step [171.1151,211.4087)
  F0 [171.2443,175.0349) CMD 3.57
    171.6592/171.6996 172.0215/172.0357 172.2378/172.2501 172.4344/172.4459 172.6230/172.6343 172.8552/172.8725 173.0705/173.0821 173.2643/173.2753
    173.4546/173.4655 173.8412/173.8582 174.0707/174.0827 174.2572/174.2681 174.4387/174.4499 174.6179/174.6295 174.7964/174.8072 174.9802/174.9919
  B0 [175.2112,181.1852) CMD 5.61
    175.4047/175.4193 175.6039/175.6149 175.8075/175.8190 175.9847/175.9957 176.1629/176.1734 176.3334/176.3443 176.5106/176.5212 176.6818/176.6926
    176.9065/176.9209 177.0982/177.1095 177.2809/177.2916 177.4556/177.4668 177.6336/177.6446 177.8063/177.8174 177.9835/177.9943 178.1566/178.1674
    178.3334/178.3449 178.5081/178.5190 178.6842/178.6949 178.8563/178.8673 179.0371/179.0482 179.2125/179.2233 179.3900/179.4009 179.5622/179.5726
    179.7766/179.7925 179.9799/179.9913 180.1624/180.1737 180.3360/180.3470 180.5140/180.5253 180.7134/180.7253 180.9504/180.9629 181.1314/181.1427
  F1 [181.3929,184.3727) CMD 2.80
    181.5790/181.5941 181.7957/181.8078 181.9833/181.9939 182.1620/182.1729 182.3405/182.3513 182.5178/182.5285 182.6926/182.7033 182.8678/182.8785
    183.0439/183.0546 183.2207/183.2310 183.3973/183.4077 183.5846/183.5959 183.7876/183.7993 183.9699/183.9805 184.1451/184.1554 184.3218/184.3322
  B1 [184.5255,190.3870) CMD 5.50
    184.6971/184.7114 184.9393/184.9532 185.1282/185.1395 185.3038/185.3147 185.4824/185.4935 185.6549/185.6665 185.8395/185.8519 186.0161/186.0268
    186.1934/186.2038 186.3652/186.3762 186.5414/186.5522 186.7276/186.7393 186.9115/186.9230 187.0868/187.0980 187.2643/187.2752 187.4360/187.4467
    187.6188/187.6302 187.8159/187.8279 187.9960/188.0070 188.1688/188.1801 188.3472/188.3581 188.5188/188.5300 188.6954/188.7060 188.9132/188.9271
    189.1023/189.1132 189.2764/189.2875 189.4548/189.4654 189.6273/189.6381 189.8042/189.8147 189.9756/189.9865 190.1541/190.1656 190.3338/190.3451
  F2 [190.6024,193.6637) CMD 2.87
    190.7791/190.7942 190.9822/190.9945 191.1646/191.1759 191.3485/191.3603 191.5291/191.5406 191.7230/191.7348 191.9060/191.9172 192.0856/192.0966
    192.2676/192.2787 192.4488/192.4599 192.6319/192.6431 192.8499/192.8649 193.0518/193.0630 193.2476/193.2593 193.4335/193.4447 193.6121/193.6230
  B2 [193.8054,199.7107) CMD 5.55
    193.9760/193.9905 194.1720/194.1834 194.3551/194.3658 194.5392/194.5508 194.7227/194.7340 194.8997/194.9103 195.0778/195.0885 195.2519/195.2626
    195.4326/195.4437 195.6103/195.6217 195.8168/195.8287 195.9972/196.0087 196.1772/196.1883 196.3552/196.3663 196.5365/196.5472 196.7128/196.7237
    196.9483/196.9619 197.1439/197.1553 197.3263/197.3374 197.5001/197.5109 197.6823/197.6932 197.8584/197.8688 198.0374/198.0480 198.2125/198.2228
    198.3930/198.4035 198.5684/198.5790 198.7587/198.7700 198.9334/198.9442 199.1115/199.1226 199.2847/199.2952 199.4653/199.4760 199.6547/199.6672
  F3 [199.9197,203.0844) CMD 2.97
    200.1332/200.1510 200.3670/200.3788 200.5603/200.5717 200.7810/200.8010 201.0068/201.0189 201.2068/201.2188 201.3947/201.4061 201.5776/201.5883
    201.7560/201.7673 201.9360/201.9470 202.1223/202.1333 202.3039/202.3147 202.4832/202.4944 202.6624/202.6738 202.8448/202.8554 203.0315/203.0432
  B3 [203.2366,211.2215) CMD 7.45
    203.4349/203.4515 203.6697/203.6828 203.8717/203.8837 204.0564/204.0672 204.2397/204.2511 204.4274/204.4388 204.6129/204.6246 204.8168/204.8296
    205.0058/205.0174 205.1840/205.1959 205.3729/205.3852 205.5546/205.5657 205.7682/205.7882 206.1008/206.1240 206.4373/206.4577 206.7717/206.7977
    207.1263/207.1527 207.4552/207.4812 207.8308/207.8568 208.1958/208.2208 208.5603/208.5855 208.9299/208.9543 209.2788/209.3019 209.6073/209.6349
    209.8820/209.8958 210.0825/210.0946 210.2719/210.2828 210.4506/210.4617 210.6309/210.6420 210.8071/210.8185 210.9907/211.0019 211.1691/211.1801
rank 0 step 10: preload [0,138.5938) step [138.5938,176.6300)
  F0 [138.7191,142.4927) CMD 3.55
    139.1341/139.1756 139.4905/139.5055 139.7151/139.7286 139.9306/139.9422 140.1707/140.1876 140.3881/140.3998 140.5771/140.5882 140.7580/140.7694
    140.9390/140.9501 141.3048/141.3219 141.5265/141.5381 141.7159/141.7266 141.8979/141.9091 142.0790/142.0903 142.2598/142.2702 142.4392/142.4503
  B0 [142.6643,148.6833) CMD 5.66
    142.8730/142.8877 143.1068/143.1193 143.3021/143.3134 143.4811/143.4917 143.6643/143.6754 143.8425/143.8538 144.0216/144.0325 144.2507/144.2647
    144.4424/144.4536 144.6177/144.6289 144.7971/144.8086 144.9727/144.9833 145.1505/145.1615 145.3238/145.3345 145.5001/145.5111 145.6718/145.6823
    145.8494/145.8603 146.0220/146.0324 146.1996/146.2106 146.3731/146.3841 146.5538/146.5648 146.7279/146.7387 146.9070/146.9178 147.1221/147.1349
    147.3183/147.3296 147.4982/147.5095 147.6792/147.6900 147.8563/147.8670 148.0346/148.0457 148.2633/148.2763 148.4507/148.4618 148.6286/148.6399
  F1 [148.8931,151.8640) CMD 2.79
    149.0732/149.0878 149.2779/149.2904 149.4613/149.4723 149.6398/149.6510 149.8184/149.8304 150.0002/150.0113 150.1802/150.1912 150.3591/150.3699
    150.5373/150.5485 150.7142/150.7252 150.8943/150.9051 151.0892/151.1007 151.2725/151.2838 151.4531/151.4642 151.6350/151.6456 151.8136/151.8240
  B1 [152.0153,157.9659) CMD 5.56
    152.2385/152.2576 152.4566/152.4686 152.6442/152.6558 152.8243/152.8355 153.0073/153.0184 153.1847/153.1958 153.3647/153.3760 153.5433/153.5547
    153.7252/153.7364 153.8996/153.9110 154.0776/154.0888 154.2530/154.2641 154.4316/154.4425 154.6071/154.6177 154.7872/154.7979 154.9605/154.9854
    155.1592/155.1701 155.3334/155.3443 155.5114/155.5220 155.6993/155.7117 155.8830/155.8944 156.0837/156.1026 156.3011/156.3128 156.4823/156.4941
    156.6770/156.6893 156.8568/156.8678 157.0366/157.0475 157.2095/157.2201 157.3868/157.3973 157.5624/157.5732 157.7409/157.7520 157.9147/157.9255
  F2 [158.1860,161.2585) CMD 2.88
    158.3649/158.3795 158.5725/158.5848 158.7574/158.7686 158.9380/158.9493 159.1373/159.1503 159.3206/159.3319 159.5053/159.5165 159.6850/159.6958
    159.8629/159.8743 160.0405/160.0515 160.2827/160.2955 160.4751/160.4874 160.6600/160.6709 160.8489/160.8602 161.0301/161.0414 161.2074/161.2189
  B2 [161.4060,167.2634) CMD 5.48
    161.5810/161.5950 161.7728/161.7844 161.9537/161.9645 162.1283/162.1391 162.3104/162.3224 162.4879/162.4987 162.6660/162.6770 162.8404/162.8517
    163.0337/163.0453 163.2129/163.2237 163.3908/163.4019 163.5635/163.5740 163.7397/163.7614 163.9269/163.9374 164.1426/164.1591 164.3447/164.3559
    164.5255/164.5367 164.7137/164.7249 164.8926/164.9035 165.0661/165.0771 165.2510/165.2620 165.4270/165.4378 165.6036/165.6144 165.7752/165.7864
    165.9522/165.9632 166.1251/166.1363 166.3025/166.3135 166.4747/166.4855 166.6514/166.6624 166.8268/166.8375 167.0192/167.0312 167.2099/167.2217
  F3 [167.4638,170.4396) CMD 2.80
    167.6386/167.6527 167.8367/167.8480 168.0153/168.0264 168.2324/168.2452 168.4193/168.4304 168.6023/168.6135 168.7815/168.7921 168.9586/168.9696
    169.1396/169.1504 169.3203/169.3306 169.4987/169.5095 169.6741/169.6849 169.8491/169.8597 170.0335/170.0445 170.2131/170.2239 170.3902/170.4008
  B3 [170.5867,176.4645) CMD 5.52
    170.7548/170.7687 170.9444/170.9561 171.1446/171.1561 171.3262/171.3376 171.5054/171.5164 171.6804/171.6912 171.8565/171.8675 172.0282/172.0393
    172.2446/172.2572 172.4229/172.4339 172.6007/172.6117 172.7732/172.7841 172.9504/172.9608 173.1368/173.1479 173.3215/173.3323 173.4966/173.5072
    173.6723/173.6827 173.8446/173.8550 174.0269/174.0380 174.2043/174.2155 174.3859/174.3970 174.5624/174.5730 174.7391/174.7497 174.9179/174.9297
    175.1167/175.1284 175.2956/175.3070 175.4766/175.4876 175.6497/175.6606 175.8351/175.8469 176.0134/176.0248 176.2268/176.2404 176.4111/176.4225
rank 0 step 11: preload [0,145.0742) step [145.0742,183.0518)
  F0 [145.2145,148.9891) CMD 3.55
    145.6040/145.6422 145.9448/145.9589 146.1599/146.1719 146.4133/146.4289 146.6172/146.6294 146.8086/146.8211 146.9942/147.0058 147.1770/147.1882
    147.3594/147.3703 147.7347/147.7533 147.9941/148.0065 148.2001/148.2119 148.3894/148.4012 148.5740/148.5853 148.7559/148.7669 148.9351/148.9459
  B0 [149.1784,155.1257) CMD 5.58
    149.3924/149.4098 149.6204/149.6327 149.8160/149.8271 149.9963/150.0070 150.1740/150.1847 150.4062/150.4198 150.5944/150.6058 150.7680/150.7789
    150.9425/150.9530 151.1143/151.1250 151.2930/151.3038 151.4637/151.4743 151.6386/151.6493 151.8123/151.8233 151.9905/152.0014 152.1632/152.1739
    152.3401/152.3510 152.5272/152.5390 152.7077/152.7189 152.8819/152.8924 153.0588/153.0696 153.2509/153.2626 153.4324/153.4436 153.6067/153.6171
    153.7822/153.7929 153.9568/153.9671 154.1322/154.1430 154.3429/154.3578 154.5424/154.5541 154.7208/154.7319 154.9005/154.9119 155.0748/155.0855
  F1 [155.3310,158.3147) CMD 2.80
    155.5065/155.5219 155.7072/155.7189 155.8920/155.9027 156.0716/156.0824 156.2495/156.2606 156.4298/156.4405 156.6089/156.6194 156.7871/156.7982
    156.9633/156.9739 157.1515/157.1639 157.3352/157.3461 157.5101/157.5211 157.6872/157.6978 157.8635/157.8739 158.0382/158.0487 158.2471/158.2626
  B1 [158.4668,164.2890) CMD 5.46
    158.6478/158.6618 158.8452/158.8569 159.0268/159.0381 159.2011/159.2118 159.3777/159.3883 159.5494/159.5595 159.7258/159.7366 159.8982/159.9086
    160.0732/160.0843 160.2467/160.2575 160.4262/160.4369 160.6010/160.6116 160.7877/160.7993 160.9657/160.9763 161.1601/161.1718 161.3375/161.3483
    161.5146/161.5253 161.6887/161.6995 161.8649/161.8759 162.0388/162.0497 162.2519/162.2678 162.4577/162.4689 162.6443/162.6557 162.8208/162.8314
    162.9994/163.0106 163.1726/163.1832 163.3491/163.3607 163.5319/163.5434 163.7131/163.7246 163.8887/163.8998 164.0656/164.0759 164.2396/164.2497
  F2 [164.4996,167.5512) CMD 2.87
    164.6816/164.6967 164.8856/164.8973 165.0680/165.0792 165.2674/165.2786 165.4511/165.4616 165.6300/165.6406 165.8080/165.8183 165.9841/165.9945
    166.1604/166.1705 166.3927/166.4068 166.5902/166.6014 166.7692/166.7803 166.9478/166.9589 167.1335/167.1442 167.3165/167.3281 167.5005/167.5113
  B2 [167.6964,173.4700) CMD 5.42
    167.8680/167.8822 168.0593/168.0704 168.2357/168.2466 168.4075/168.4184 168.5923/168.6038 168.7685/168.7794 168.9470/168.9573 169.1301/169.1421
    169.3135/169.3242 169.4877/169.4984 169.6629/169.6739 169.8349/169.8455 170.0105/170.0209 170.1814/170.1922 170.4254/170.4388 170.6082/170.6194
    170.7851/170.7959 170.9600/170.9708 171.1362/171.1466 171.3051/171.3150 171.4779/171.4890 171.6502/171.6604 171.8253/171.8358 171.9954/172.0067
    172.1732/172.1837 172.3448/172.3554 172.5210/172.5315 172.6907/172.7012 172.8670/172.8776 173.0464/173.0574 173.2419/173.2538 173.4193/173.4301
  F3 [173.6759,176.7755) CMD 2.91
    173.8728/173.8891 174.1017/174.1141 174.3388/174.3552 174.5491/174.5616 174.7338/174.7448 174.9181/174.9291 175.1007/175.1119 175.2807/175.2910
    175.4598/175.4710 175.6378/175.6492 175.8185/175.8297 176.0028/176.0145 176.1867/176.1976 176.3664/176.3769 176.5437/176.5546 176.7247/176.7358
  B3 [176.9218,182.8839) CMD 5.60
    177.1234/177.1405 177.3565/177.3692 177.5537/177.5647 177.7327/177.7436 177.9125/177.9236 178.0859/178.0963 178.2974/178.3114 178.4900/178.5014
    178.6736/178.6846 178.8483/178.8600 179.0290/179.0400 179.2079/179.2189 179.3892/179.4008 179.5726/179.5835 179.7537/179.7651 179.9303/179.9409
    180.1137/180.1247 180.2933/180.3042 180.4749/180.4855 180.6516/180.6623 180.8338/180.8447 181.0120/181.0225 181.2074/181.2191 181.3868/181.3976
    181.5648/181.5755 181.7395/181.7504 181.9193/181.9306 182.0935/182.1042 182.2953/182.3076 182.4786/182.4895 182.6584/182.6687 182.8335/182.8440
rank 0 step 12: preload [0,147.8169) step [147.8169,186.1496)
  F0 [147.9384,151.7066) CMD 3.54
    148.3420/148.3830 148.6995/148.7136 148.9336/148.9473 149.1392/149.1512 149.3313/149.3432 149.5172/149.5284 149.7041/149.7165 149.8902/149.9011
    150.1177/150.1355 150.5217/150.5389 150.7462/150.7593 150.9356/150.9471 151.1169/151.1288 151.2966/151.3077 151.4760/151.4869 151.6534/151.6644
  B0 [151.8803,157.7743) CMD 5.52
    152.0897/152.1061 152.3120/152.3241 152.5077/152.5195 152.6908/152.7018 152.8746/152.9005 153.0729/153.0839 153.2507/153.2612 153.4229/153.4338
    153.6002/153.6105 153.7717/153.7819 153.9476/153.9581 154.1946/154.2089 154.3831/154.3947 154.5587/154.5694 154.7365/154.7471 154.9097/154.9202
    155.0854/155.0960 155.2567/155.2674 155.4346/155.4458 155.6089/155.6194 155.7848/155.7956 155.9565/155.9674 156.1324/156.1428 156.3045/156.3152
    156.4801/156.4912 156.6526/156.6637 156.8284/156.8391 157.0172/157.0289 157.1996/157.2107 157.3724/157.3836 157.5510/157.5620 157.7236/157.7342
  F1 [158.0109,161.1081) CMD 2.91
    158.2327/158.2507 158.4740/158.4865 158.6757/158.6877 158.8631/158.8742 159.0469/159.0582 159.2276/159.2386 159.4064/159.4177 159.5856/159.5961
    159.7647/159.7761 159.9487/159.9593 160.1294/160.1402 160.3082/160.3190 160.4883/160.4992 160.6650/160.6757 160.8432/160.8538 161.0522/161.0645
  B1 [161.2598,167.1713) CMD 5.54
    161.4412/161.4556 161.6395/161.6511 161.8203/161.8316 162.0295/162.0456 162.2391/162.2514 162.4174/162.4291 162.5961/162.6074 162.7717/162.7835
    162.9491/162.9600 163.1209/163.1315 163.2973/163.3081 163.4693/163.4805 163.6476/163.6589 163.8270/163.8382 164.0074/164.0187 164.1902/164.2021
    164.3741/164.3850 164.5484/164.5595 164.7252/164.7361 164.9093/164.9212 165.1014/165.1128 165.2809/165.2916 165.4600/165.4707 165.6348/165.6465
    165.8143/165.8248 166.0200/166.0357 166.2282/166.2395 166.4040/166.4151 166.5819/166.5929 166.7581/166.7689 166.9433/166.9548 167.1198/167.1305
  F2 [167.3880,170.5704) CMD 2.99
    167.5923/167.6086 167.8196/167.8328 168.0285/168.0408 168.2181/168.2292 168.3984/168.4088 168.5771/168.5876 168.7551/168.7659 168.9578/168.9707
    169.1460/169.1570 169.3246/169.3355 169.5037/169.5149 169.6812/169.6917 169.8593/169.8701 170.1054/170.1249 170.3273/170.3393 170.5168/170.5276
  B2 [170.7170,176.5473) CMD 5.48
    170.8971/170.9118 171.0949/171.1058 171.2855/171.2977 171.4639/171.4745 171.6435/171.6544 171.8174/171.8283 171.9932/172.0040 172.1716/172.1828
    172.3638/172.3752 172.5383/172.5489 172.7153/172.7260 172.9045/172.9160 173.0962/173.1079 173.2746/173.2853 173.4517/173.4625 173.6260/173.6361
    173.8035/173.8140 174.0155/174.0306 174.2233/174.2344 174.3992/174.4096 174.5794/174.5901 174.7518/174.7623 174.9278/174.9382 175.0998/175.1102
    175.2759/175.2866 175.4454/175.4561 175.6220/175.6327 175.7964/175.8071 175.9735/175.9841 176.1498/176.1610 176.3269/176.3373 176.4969/176.5075
  F3 [176.7505,179.8787) CMD 2.94
    176.9647/176.9811 177.1949/177.2066 177.3865/177.3977 177.5675/177.5785 177.7580/177.7700 177.9469/177.9574 178.1839/178.1978 178.3718/178.3824
    178.5537/178.5645 178.7412/178.7531 178.9251/178.9362 179.1053/179.1163 179.2851/179.2961 179.4614/179.4724 179.6442/179.6556 179.8274/179.8386
  B3 [180.0275,185.9509) CMD 5.56
    180.2095/180.2252 180.4128/180.4241 180.5994/180.6103 180.7775/180.7881 180.9819/180.9940 181.1659/181.1766 181.3480/181.3592 181.5212/181.5314
    181.6975/181.7084 181.8779/181.8894 182.1048/182.1210 182.3074/182.3186 182.4898/182.5008 182.6719/182.6831 182.8576/182.8692 183.0350/183.0458
    183.2116/183.2227 183.3856/183.3964 183.5663/183.5769 183.7452/183.7565 183.9269/183.9380 184.1002/184.1109 184.2809/184.2923 184.4572/184.4679
    184.6389/184.6504 184.8172/184.8278 185.0111/185.0230 185.1916/185.2019 185.3696/185.3806 185.5451/185.5563 185.7256/185.7367 185.9000/185.9106
rank 0 step 13: preload [0,138.9032) step [138.9032,177.1127)
  F0 [139.0314,142.8305) CMD 3.55
    139.4403/139.4813 139.8000/139.8156 140.0247/140.0378 140.2265/140.2387 140.4174/140.4290 140.6143/140.6267 140.8027/140.8142 140.9846/140.9954
    141.1659/141.1776 141.5530/141.5866 141.8061/141.8192 141.9962/142.0075 142.1779/142.1889 142.3572/142.3681 142.5379/142.5491 142.7588/142.7755
  B0 [143.0144,149.0434) CMD 5.66
    143.2207/143.2368 143.4417/143.4544 143.6386/143.6508 143.8211/143.8324 144.0016/144.0131 144.1888/144.2002 144.3697/144.3810 144.5443/144.5557
    144.7209/144.7327 144.8981/144.9087 145.0776/145.0890 145.2876/145.3031 145.5146/145.5274 145.7164/145.7279 145.8990/145.9100 146.0781/146.0890
    146.2715/146.2835 146.4544/146.4651 146.6330/146.6435 146.8586/146.8721 147.0462/147.0569 147.2215/147.2328 147.3995/147.4103 147.5731/147.5838
    147.7526/147.7637 147.9303/147.9416 148.1113/148.1224 148.2855/148.2965 148.4635/148.4747 148.6361/148.6475 148.8163/148.8278 148.9905/149.0017
  F1 [149.2719,152.3730) CMD 2.91
    149.4656/149.4823 149.7063/149.7198 149.9045/149.9163 150.0881/150.0991 150.2662/150.2776 150.4489/150.4602 150.6282/150.6395 150.8657/150.8797
    151.0586/151.0705 151.2399/151.2516 151.4219/151.4329 151.6018/151.6127 151.7821/151.7930 151.9625/151.9740 152.1418/152.1533 152.3213/152.3321
  B1 [152.5325,158.3538) CMD 5.46
    152.7123/152.7274 152.9124/152.9247 153.0988/153.1103 153.2794/153.2906 153.4598/153.4706 153.6501/153.6620 153.8342/153.8454 154.0082/154.0189
    154.1871/154.1979 154.3607/154.3717 154.5394/154.5501 154.7358/154.7487 154.9234/154.9349 155.1014/155.1125 155.2813/155.2924 155.4537/155.4649
    155.6300/155.6410 155.8040/155.8146 155.9798/155.9909 156.1529/156.1639 156.3328/156.3441 156.5070/156.5177 156.6826/156.6934 156.8638/156.8753
    157.0445/157.0557 157.2191/157.2298 157.3958/157.4066 157.5810/157.5934 157.7724/157.7841 157.9500/157.9604 158.1278/158.1388 158.3033/158.3141
  F2 [158.5769,161.7238) CMD 2.96
    158.8091/158.8274 159.0501/159.0627 159.2490/159.2613 159.4367/159.4477 159.6183/159.6292 159.8116/159.8237 159.9992/160.0104 160.1792/160.1899
    160.3572/160.3682 160.5359/160.5470 160.7254/160.7368 160.9144/160.9257 161.0973/161.1084 161.2869/161.2981 161.4681/161.4794 161.6670/161.6794
  B2 [161.8779,167.7069) CMD 5.48
    162.0602/162.0743 162.2572/162.2680 162.4514/162.4629 162.6294/162.6400 162.8427/162.8545 163.0200/163.0308 163.1978/163.2088 163.3705/163.3818
    163.5484/163.5593 163.7230/163.7334 163.8993/163.9099 164.0700/164.0805 164.2449/164.2552 164.4180/164.4284 164.5952/164.6060 164.7693/164.7797
    164.9454/164.9567 165.1296/165.1402 165.3067/165.3175 165.4791/165.4896 165.6736/165.6856 165.8544/165.8650 166.0335/166.0445 166.2071/166.2178
    166.3859/166.3967 166.5623/166.5728 166.7638/166.7761 166.9508/166.9616 167.1316/167.1424 167.3050/167.3155 167.4838/167.4943 167.6557/167.6662
  F3 [167.9142,170.9407) CMD 2.84
    168.0937/168.1087 168.2982/168.3093 168.4946/168.5064 168.6793/168.6903 168.8583/168.8694 169.0429/169.0540 169.2201/169.2309 169.4042/169.4158
    169.5995/169.6119 169.7849/169.7958 169.9635/169.9741 170.1404/170.1516 170.3238/170.3355 170.5059/170.5165 170.7047/170.7171 170.8889/170.8996
  B3 [171.0915,176.9404) CMD 5.49
    171.2697/171.2843 171.4743/171.4863 171.6673/171.6790 171.8470/171.8578 172.0265/172.0368 172.1983/172.2091 172.3741/172.3846 172.5527/172.5634
    172.7331/172.7443 172.9060/172.9167 173.0859/173.0972 173.2596/173.2702 173.4488/173.4604 173.6520/173.6641 173.8393/173.8506 174.0157/174.0268
    174.1940/174.2049 174.3707/174.3817 174.5518/174.5629 174.7525/174.7668 174.9472/174.9591 175.1266/175.1378 175.3065/175.3174 175.4786/175.4896
    175.6581/175.6692 175.8333/175.8437 176.0136/176.0252 176.1881/176.1990 176.3657/176.3771 176.5378/176.5491 176.7168/176.7278 176.8889/176.8993
rank 0 step 14: preload [0,148.3156) step [148.3156,188.0497)
  F0 [148.4450,152.1787) CMD 3.51
    148.8522/148.8899 149.2062/149.2214 149.4269/149.4397 149.6293/149.6414 149.8278/149.8401 150.0262/150.0379 150.2111/150.2228 150.3944/150.4055
    150.5730/150.5846 150.9548/150.9724 151.1992/151.2128 151.3940/151.4057 151.5736/151.5845 151.7503/151.7612 151.9255/151.9368 152.1235/152.1355
  B0 [152.3895,158.2979) CMD 5.54
    152.6158/152.6339 152.8482/152.8606 153.0404/153.0516 153.2181/153.2290 153.3972/153.4077 153.5693/153.5799 153.7470/153.7578 153.9218/153.9327
    154.0973/154.1083 154.2718/154.2828 154.4489/154.4598 154.6201/154.6311 154.7968/154.8078 154.9708/154.9815 155.1654/155.1782 155.3485/155.3594
    155.5281/155.5390 155.7032/155.7141 155.8801/155.8918 156.0528/156.0636 156.2584/156.2753 156.4705/156.4824 156.6545/156.6661 156.8306/156.8419
    157.0120/157.0236 157.1882/157.1994 157.3700/157.3811 157.5444/157.5548 157.7238/157.7350 157.8968/157.9074 158.0746/158.0856 158.2467/158.2574
  F1 [158.5394,161.6553) CMD 2.92
    158.7469/158.7631 158.9783/158.9909 159.1856/159.1982 159.3741/159.3859 159.5564/159.5676 159.7366/159.7479 159.9142/159.9255 160.0939/160.1055
    160.3091/160.3250 160.5139/160.5254 160.6966/160.7077 160.8853/160.8979 161.0717/161.0829 161.2491/161.2609 161.4269/161.4378 161.6038/161.6151
  B1 [161.8178,167.6821) CMD 5.50
    161.9947/162.0092 162.1917/162.2036 162.3725/162.3836 162.5469/162.5582 162.7249/162.7358 162.8998/162.9108 163.0879/163.0998 163.2883/163.3004
    163.4713/163.4824 163.6452/163.6557 163.8210/163.8319 163.9988/164.0099 164.1814/164.1922 164.4008/164.4154 164.5958/164.6074 164.7703/164.7813
    164.9546/164.9663 165.1300/165.1413 165.3080/165.3193 165.4812/165.4924 165.6605/165.6715 165.8350/165.8460 166.0132/166.0249 166.1862/166.1975
    166.3646/166.3755 166.5369/166.5475 166.7132/166.7239 166.8833/166.8936 167.0597/167.0704 167.2546/167.2664 167.4378/167.4483 167.6264/167.6379
  F2 [167.9156,170.9799) CMD 2.87
    168.0974/168.1127 168.3406/168.3575 168.5459/168.5583 168.7354/168.7476 168.9235/168.9346 169.1058/169.1170 169.2824/169.2931 169.4625/169.4737
    169.6431/169.6542 169.8245/169.8352 170.0066/170.0179 170.1872/170.1979 170.3822/170.3942 170.5688/170.5798 170.7491/170.7604 170.9296/170.9401
  B2 [171.1498,177.0895) CMD 5.57
    171.3365/171.3518 171.5355/171.5464 171.7177/171.7287 171.9004/171.9120 172.0818/172.0938 172.2916/172.3073 172.5016/172.5134 172.6829/172.6943
    172.8683/172.8795 173.0474/173.0582 173.2297/173.2411 173.4058/173.4174 173.5853/173.6044 173.7708/173.7817 173.9512/173.9623 174.1258/174.1367
    174.3034/174.3144 174.4900/174.5008 174.6690/174.6795 174.8420/174.8534 175.0192/175.0297 175.2052/175.2169 175.3892/175.4003 175.5625/175.5731
    175.7408/175.7517 175.9117/175.9220 176.0894/176.1000 176.2935/176.3075 176.5008/176.5126 176.6809/176.6918 176.8609/176.8717 177.0378/177.0482
  F3 [177.3110,180.4042) CMD 2.90
    177.5095/177.5259 177.7293/177.7418 177.9156/177.9268 178.0943/178.1054 178.2719/178.2831 178.4663/178.4782 178.6502/178.6608 178.8298/178.8411
    179.0081/179.0192 179.2036/179.2165 179.3995/179.4116 179.5827/179.5943 179.7601/179.7709 179.9376/179.9489 180.1137/180.1246 180.3355/180.3515
  B3 [180.5667,187.8615) CMD 6.82
    180.7469/180.7625 180.9466/180.9581 181.1276/181.1387 181.3030/181.3145 181.4853/181.4966 181.6677/181.6788 181.8514/181.8629 182.0272/182.0375
    182.2062/182.2171 182.3807/182.3914 182.5625/182.5739 182.7372/182.7482 182.9161/182.9265 183.2242/183.2527 183.5744/183.5952 183.8825/183.9032
    184.2067/184.2485 184.5594/184.5798 184.8912/184.9121 185.2192/185.2396 185.5516/185.5723 185.8757/185.8957 186.1312/186.1448 186.3198/186.3312
    186.5067/186.5179 186.6877/186.6980 186.8697/186.8808 187.0481/187.0589 187.2553/187.2686 187.4444/187.4553 187.6272/187.6379 187.8080/187.8190
```

</details>

<details><summary>CPU rank 1: steps 0–14</summary>

```text
rank 1 step 0: preload [0,185.3895) step [185.3895,213.4949) timed {}
rank 1 step 1: preload [0,133.3372) step [133.3372,159.0636) timed {}
rank 1 step 2: preload [0,146.2592) step [146.2592,171.8230) timed {}
rank 1 step 3: preload [0,242.0918) step [242.0918,267.8981) timed {}
rank 1 step 4: preload [0,144.4062) step [144.4062,170.1461) timed {}
rank 1 step 5: preload [0,225.0673) step [225.0673,263.9933)
  F0 [225.2063,229.1848) CMD 3.74
    225.6401/225.6833 226.0184/226.0343 226.2480/226.2608 226.4534/226.4651 226.6475/226.6593 226.8398/226.8515 227.0591/227.0721 227.4472/227.4650
    227.6753/227.6878 227.8655/227.8824 228.1711/228.1892 228.3922/228.4045 228.5791/228.5906 228.7643/228.7752 228.9454/228.9560 229.1287/229.1399
  B0 [229.3901,235.4222) CMD 5.66
    229.6083/229.6259 229.8386/229.8512 230.0400/230.0521 230.2273/230.2387 230.4109/230.4218 230.5873/230.5981 230.7665/230.7775 230.9543/230.9674
    231.1445/231.1552 231.3211/231.3328 231.5051/231.5166 231.6844/231.6956 231.8642/231.8752 232.0712/232.0885 232.3011/232.3141 232.4900/232.5018
    232.6721/232.6841 232.8514/232.8630 233.0330/233.0444 233.2124/233.2233 233.3955/233.4065 233.5729/233.5840 233.7534/233.7642 233.9260/233.9369
    234.1052/234.1161 234.2800/234.2908 234.4583/234.4694 234.6355/234.6466 234.8153/234.8261 235.0045/235.0165 235.1922/235.2037 235.3688/235.3795
  F1 [235.6642,238.7698) CMD 2.91
    235.8730/235.8910 236.1466/236.1641 236.3690/236.3815 236.5583/236.5697 236.7407/236.7519 236.9249/236.9360 237.1056/237.1171 237.2848/237.2956
    237.4638/237.4750 237.6441/237.6554 237.8252/237.8364 238.0056/238.0170 238.1851/238.1963 238.3662/238.3774 238.5437/238.5547 238.7192/238.7299
  B1 [238.9298,244.9752) CMD 5.67
    239.1544/239.1713 239.3851/239.3982 239.5853/239.5970 239.7710/239.7823 239.9541/239.9653 240.1757/240.1921 240.3862/240.3976 240.5654/240.5768
    240.7577/240.7697 240.9374/240.9481 241.1181/241.1296 241.2944/241.3057 241.4740/241.4845 241.6473/241.6584 241.8263/241.8381 242.0008/242.0117
    242.1780/242.1889 242.3513/242.3625 242.5298/242.5413 242.7065/242.7177 242.8881/242.8989 243.0801/243.0921 243.2628/243.2739 243.4382/243.4491
    243.6194/243.6308 243.7975/243.8083 243.9734/243.9837 244.1905/244.2058 244.3916/244.4029 244.5700/244.5808 244.7483/244.7588 244.9236/244.9345
  F2 [245.1938,248.3133) CMD 2.93
    245.3780/245.3943 245.5869/245.5982 245.7671/245.7792 245.9500/245.9612 246.1299/246.1405 246.3083/246.3193 246.4847/246.4953 246.6598/246.6705
    246.8342/246.8452 247.0267/247.0382 247.2114/247.2225 247.3896/247.4007 247.5721/247.5828 247.7611/247.7720 247.9535/247.9655 248.2273/248.2482
  B2 [248.4716,254.4550) CMD 5.61
    248.6591/248.6746 248.8608/248.8722 249.0455/249.0571 249.2220/249.2332 249.4072/249.4191 249.5862/249.5973 249.7653/249.7761 249.9389/249.9493
    250.1187/250.1295 250.3002/250.3114 250.4804/250.4911 250.6550/250.6659 250.8327/250.8444 251.0247/251.0368 251.2155/251.2274 251.3966/251.4074
    251.5767/251.5879 251.7636/251.7749 251.9432/251.9540 252.1623/252.1789 252.3736/252.3854 252.5531/252.5640 252.7329/252.7438 252.9078/252.9186
    253.0917/253.1034 253.2699/253.2806 253.4475/253.4584 253.6230/253.6339 253.8457/253.8590 254.0392/254.0511 254.2255/254.2372 254.4016/254.4125
  F3 [254.6582,257.7367) CMD 2.89
    254.8371/254.8526 255.0654/255.0788 255.2582/255.2698 255.4417/255.4527 255.6209/255.6316 255.8040/255.8153 255.9915/256.0033 256.2210/256.2344
    256.4149/256.4266 256.5989/256.6100 256.7814/256.7923 256.9685/256.9795 257.1509/257.1623 257.3297/257.3410 257.5072/257.5186 257.6858/257.6966
  B3 [257.8848,263.8284) CMD 5.58
    258.0615/258.0765 258.2670/258.2791 258.4565/258.4673 258.6341/258.6452 258.8137/258.8245 259.0167/259.0293 259.2135/259.2244 259.3926/259.4030
    259.5696/259.5799 259.7430/259.7539 259.9206/259.9314 260.1391/260.1553 260.3501/260.3613 260.5411/260.5533 260.7311/260.7425 260.9074/260.9184
    261.0965/261.1079 261.2742/261.2847 261.4522/261.4632 261.6250/261.6358 261.8028/261.8135 261.9854/261.9968 262.1708/262.1815 262.3449/262.3556
    262.5214/262.5319 262.6940/262.7053 262.8757/262.8866 263.0655/263.0773 263.2498/263.2603 263.4243/263.4351 263.6033/263.6137 263.7772/263.7877
rank 1 step 6: preload [0,182.1906) step [182.1906,223.9087)
  F0 [182.3101,186.2446) CMD 3.70
    182.7215/182.7622 183.1396/183.1595 183.3867/183.4002 183.8054/183.8260 184.0740/184.0878 184.2893/184.3014 184.5035/184.5177 184.7010/184.7121
    184.8854/184.8968 185.0684/185.0798 185.2516/185.2630 185.4339/185.4451 185.6171/185.6288 185.8181/185.8309 186.0068/186.0184 186.1894/186.2013
  B0 [186.4440,192.4686) CMD 5.62
    186.6490/186.6659 186.8603/186.9044 187.1225/187.1361 187.3096/187.3210 187.4927/187.5037 187.6689/187.6800 187.8505/187.8616 188.0297/188.0406
    188.2097/188.2210 188.3861/188.3974 188.5659/188.5768 188.7416/188.7523 188.9211/188.9319 189.0968/189.1084 189.2769/189.2880 189.4514/189.4619
    189.6316/189.6424 189.8198/189.8318 190.0084/190.0194 190.1856/190.1962 190.3637/190.3744 190.5394/190.5508 190.7241/190.7355 190.9484/190.9653
    191.1664/191.1778 191.3470/191.3583 191.5291/191.5395 191.7041/191.7151 191.8843/191.8956 192.0587/192.0690 192.2385/192.2493 192.4140/192.4247
  F1 [192.7249,195.9661) CMD 3.02
    192.9299/192.9475 193.1540/193.1660 193.3460/193.3572 193.5358/193.5486 193.7231/193.7345 193.9292/193.9406 194.1158/194.1273 194.3001/194.3112
    194.4856/194.4966 194.6677/194.6787 194.8533/194.8897 195.1635/195.1795 195.3656/195.3776 195.5492/195.5607 195.7315/195.7430 195.9134/195.9243
  B1 [196.1468,202.1964) CMD 5.68
    196.3314/196.3470 196.5392/196.5513 196.7377/196.7491 196.9187/196.9296 197.1013/197.1129 197.2785/197.2894 197.4581/197.4685 197.6328/197.6444
    197.8307/197.8435 198.0150/198.0269 198.1971/198.2084 198.3735/198.3840 198.5533/198.5643 198.7323/198.7438 198.9667/198.9833 199.1808/199.1927
    199.3674/199.3787 199.5454/199.5566 199.7284/199.7396 199.9073/199.9182 200.0890/200.1002 200.2643/200.2752 200.4448/200.4565 200.6527/200.6640
    200.8363/200.8473 201.0271/201.0394 201.2155/201.2265 201.3910/201.4018 201.5706/201.5817 201.7487/201.7596 201.9586/201.9709 202.1427/202.1538
  F2 [202.4358,205.5678) CMD 2.94
    202.6528/202.6706 202.9260/202.9440 203.1556/203.1675 203.3460/203.3580 203.5315/203.5426 203.7131/203.7240 203.8928/203.9035 204.0709/204.0820
    204.2498/204.2604 204.4280/204.4386 204.6083/204.6190 204.7883/204.7992 204.9682/204.9799 205.1591/205.1703 205.3381/205.3493 205.5168/205.5277
  B2 [205.7275,213.1770) CMD 6.91
    205.9257/205.9413 206.1295/206.1414 206.3148/206.3262 206.4979/206.5094 206.6814/206.6923 206.8583/206.9319 207.1595/207.1732 207.3448/207.3561
    207.5259/207.5368 207.7026/207.7135 207.8839/207.8951 208.0629/208.0740 208.2424/208.2535 208.4195/208.4301 208.5980/208.6088 208.7716/208.7825
    208.9518/208.9627 209.1394/209.1510 209.3213/209.3321 209.4957/209.5068 209.6776/209.6882 209.8686/209.8809 210.0546/210.0655 210.2284/210.2396
    210.5263/210.5544 210.9208/210.9472 211.3023/211.3284 211.6570/211.6818 212.0095/212.0346 212.3576/212.3842 212.7220/212.7471 213.0715/213.0939
  F3 [213.4931,217.3872) CMD 3.64
    213.8455/213.8776 214.2489/214.2790 214.6299/214.6577 214.9984/215.0211 215.2493/215.2628 215.4544/215.4667 215.6448/215.6565 215.8290/215.8399
    216.0091/216.0203 216.1941/216.2060 216.3841/216.3960 216.5736/216.5849 216.7590/216.7707 216.9413/216.9528 217.1300/217.1421 217.3321/217.3433
  B3 [217.5517,223.7257) CMD 5.77
    217.7418/217.7568 217.9695/217.9822 218.1596/218.1714 218.3437/218.3549 218.5347/218.5464 218.7159/218.7269 218.9410/218.9583 219.1558/219.1673
    219.3417/219.3527 219.5260/219.5375 219.7134/219.7242 219.8928/219.9037 220.0730/220.0844 220.2620/220.2734 220.4510/220.4627 220.6336/220.6448
    220.8164/220.8280 220.9973/221.0087 221.1770/221.1891 221.3630/221.3752 221.5527/221.5643 221.7360/221.7472 221.9449/221.9565 222.1295/222.1405
    222.3187/222.3297 222.5011/222.5123 222.6851/222.6961 222.8625/222.9035 223.1114/223.1240 223.3043/223.3162 223.4918/223.5026 223.6716/223.6830
rank 1 step 7: preload [0,159.9294) step [159.9294,199.5601)
  F0 [160.0649,163.9901) CMD 3.69
    160.4758/160.5146 160.8729/160.8890 161.1014/161.1144 161.3020/161.3141 161.4912/161.5025 161.7247/161.7413 161.9425/161.9543 162.1338/162.1453
    162.3186/162.3301 162.7091/162.7273 162.9753/162.9888 163.1891/163.2011 163.3838/163.3947 163.5688/163.5802 163.7510/163.7624 163.9361/163.9468
  B0 [164.1839,170.2053) CMD 5.65
    164.3887/164.4054 164.6235/164.6374 164.8265/164.8382 165.0098/165.0215 165.1929/165.2040 165.3683/165.3786 165.5466/165.5584 165.7673/165.7825
    165.9711/165.9826 166.1504/166.1608 166.3303/166.3415 166.5066/166.5173 166.6870/166.6978 166.8613/166.8720 167.0415/167.0523 167.2168/167.2274
    167.3967/167.4077 167.5728/167.5838 167.7541/167.7656 167.9289/167.9400 168.1093/168.1204 168.2857/168.2966 168.4636/168.4742 168.6575/168.6691
    168.8395/168.8499 169.0147/169.0255 169.1953/169.2065 169.3707/169.3818 169.5497/169.5603 169.7668/169.7827 169.9722/169.9833 170.1497/170.1610
  F1 [170.4525,173.5705) CMD 2.93
    170.6688/170.6863 170.9045/170.9174 171.1045/171.1161 171.2940/171.3050 171.4769/171.4882 171.6753/171.6866 171.8576/171.8685 172.0374/172.0490
    172.2165/172.2280 172.3978/172.4090 172.5954/172.6078 172.7833/172.7948 172.9777/172.9897 173.1597/173.1707 173.3404/173.3513 173.5195/173.5303
  B1 [173.7676,179.7943) CMD 5.65
    173.9897/174.0087 174.2236/174.2365 174.4223/174.4339 174.6088/174.6204 174.7914/174.8027 174.9702/174.9811 175.1492/175.1601 175.3242/175.3354
    175.5033/175.5144 175.6774/175.6879 175.8550/175.8663 176.0285/176.0395 176.2061/176.2173 176.3928/176.4048 176.5957/176.6082 176.7787/176.7904
    176.9604/176.9720 177.1349/177.1459 177.3209/177.3321 177.4960/177.5075 177.7322/177.7486 177.9398/177.9517 178.1251/178.1362 178.3028/178.3141
    178.4856/178.4974 178.6653/178.6769 178.8470/178.8583 179.0226/179.0337 179.2038/179.2149 179.3809/179.3922 179.5641/179.5757 179.7411/179.7521
  F2 [180.0266,183.1662) CMD 2.95
    180.2244/180.2415 180.4466/180.4588 180.6533/180.6657 180.8406/180.8511 181.0212/181.0326 181.2019/181.2126 181.3800/181.3917 181.5593/181.5704
    181.7856/181.8000 181.9873/181.9993 182.1825/182.1943 182.3678/182.3790 182.5494/182.5608 182.7430/182.7548 182.9254/182.9367 183.1109/183.1230
  B2 [183.3221,189.2738) CMD 5.59
    183.5066/183.5214 183.7149/183.7264 183.9026/183.9135 184.0816/184.0927 184.2601/184.2715 184.4460/184.4576 184.6474/184.6599 184.8289/184.8400
    185.0109/185.0226 185.1887/185.1994 185.3748/185.3865 185.5537/185.5647 185.7768/185.7927 185.9758/185.9871 186.1592/186.1707 186.3374/186.3484
    186.5157/186.5261 186.7026/186.7135 186.8839/186.8951 187.0592/187.0704 187.2390/187.2501 187.4143/187.4253 187.5940/187.6055 187.7703/187.7816
    187.9495/187.9603 188.1268/188.1377 188.3059/188.3164 188.4837/188.4949 188.6874/188.6987 188.8678/188.8792 189.0483/189.0595 189.2230/189.2339
  F3 [189.4902,192.6517) CMD 2.97
    189.7331/189.7541 189.9863/189.9994 190.1982/190.2114 190.3904/190.4019 190.5739/190.5851 190.7603/190.7717 190.9427/190.9541 191.1293/191.1415
    191.3098/191.3214 191.4983/191.5090 191.6812/191.6925 191.8604/191.8717 192.0454/192.0571 192.2260/192.2374 192.4034/192.4141 192.5965/192.6088
  B3 [192.8076,199.3834) CMD 6.18
    193.0037/193.0193 193.2186/193.2304 193.4154/193.4274 193.5993/193.6109 193.8408/193.8541 194.0259/194.0373 194.2060/194.2174 194.3898/194.4016
    194.5720/194.5827 194.7451/194.7560 194.9238/194.9347 195.0999/195.1112 195.2839/195.2961 195.4708/195.4819 195.6515/195.6623 195.8277/195.8383
    196.0064/196.0170 196.1889/196.2003 196.3714/196.3828 196.5621/196.5739 196.7501/196.7614 196.9293/196.9402 197.1445/197.1584 197.3364/197.3475
    197.5187/197.5297 198.0991/198.1270 198.3754/198.3891 198.5855/198.5984 198.7842/198.7967 198.9684/198.9794 199.1506/199.1618 199.3288/199.3407
rank 1 step 8: preload [0,136.8902) step [136.8902,175.9298)
  F0 [137.0250,140.8546) CMD 3.60
    137.4472/137.4889 137.8075/137.8220 138.0233/138.0354 138.2233/138.2351 138.4231/138.4356 138.6199/138.6316 138.8127/138.8238 139.0007/139.0116
    139.1839/139.1952 139.5834/139.6018 139.8353/139.8497 140.0324/140.0445 140.2170/140.2289 140.4017/140.4129 140.5834/140.5943 140.7647/140.7758
  B0 [141.0479,147.0326) CMD 5.62
    141.2723/141.2905 141.5021/141.5144 141.6996/141.7110 141.8816/141.8925 142.0609/142.0716 142.2384/142.2496 142.4209/142.4316 142.5962/142.6071
    142.7742/142.7854 142.9490/142.9598 143.1260/143.1368 143.3001/143.3112 143.4786/143.4895 143.6529/143.6634 143.8491/143.8611 144.0289/144.0397
    144.2069/144.2175 144.3803/144.3910 144.5572/144.5686 144.7335/144.7441 144.9577/144.9734 145.1593/145.1711 145.3459/145.3573 145.5201/145.5310
    145.6979/145.7084 145.8871/145.9001 146.0842/146.0956 146.2651/146.2765 146.4482/146.4597 146.6235/146.6346 146.8041/146.8152 146.9775/146.9889
  F1 [147.2761,150.4014) CMD 2.91
    147.4642/147.4792 147.6703/147.6820 147.8754/147.8872 148.0580/148.0693 148.2368/148.2475 148.4173/148.4282 148.6082/148.6195 148.7892/148.8355
    149.0631/149.0776 149.2583/149.2695 149.4450/149.4561 149.6275/149.6383 149.8065/149.8171 149.9878/149.9987 150.1662/150.1769 150.3477/150.3591
  B1 [150.5695,156.5028) CMD 5.57
    150.7474/150.7624 150.9468/150.9586 151.1315/151.1427 151.3084/151.3197 151.4849/151.4955 151.6598/151.6711 151.8620/151.8736 152.0406/152.0519
    152.2185/152.2293 152.3938/152.4043 152.5747/152.5853 152.7507/152.7610 152.9922/153.0078 153.1981/153.2099 153.3838/153.3957 153.5625/153.5737
    153.7440/153.7551 153.9193/153.9302 154.0964/154.1072 154.2708/154.2812 154.4506/154.4614 154.6354/154.6480 154.8225/154.8334 154.9980/155.0086
    155.1781/155.1888 155.3529/155.3636 155.5367/155.5482 155.7277/155.7396 155.9146/155.9256 156.0924/156.1035 156.2730/156.2842 156.4494/156.4603
  F2 [156.7435,159.8779) CMD 2.95
    156.9959/157.0160 157.2449/157.2578 157.4465/157.4579 157.6338/157.6450 157.8172/157.8283 157.9965/158.0071 158.1760/158.1869 158.3545/158.3656
    158.5352/158.5464 158.7158/158.7269 158.8960/158.9070 159.0773/159.0881 159.2576/159.2687 159.4469/159.4590 159.6273/159.6384 159.8221/159.8338
  B2 [160.0380,166.1031) CMD 5.69
    160.2377/160.2538 160.4532/160.4649 160.6446/160.6559 160.8639/160.8826 161.0859/161.0980 161.2685/161.2792 161.4496/161.4610 161.6264/161.6377
    161.8076/161.8179 161.9826/161.9933 162.1608/162.1714 162.3360/162.3466 162.5177/162.5285 162.6953/162.7060 162.8784/162.8895 163.0522/163.0631
    163.2276/163.2387 163.4129/163.4239 163.5914/163.6023 163.7827/163.7947 163.9729/163.9836 164.1514/164.1626 164.3340/164.3447 164.5204/164.5322
    164.7050/164.7156 164.9296/164.9455 165.1373/165.1491 165.3201/165.3312 165.5064/165.5181 165.6886/165.6996 165.8722/165.8835 166.0504/166.0613
  F3 [166.3300,169.5687) CMD 3.04
    166.5503/166.5677 166.7865/166.8000 166.9863/166.9979 167.1861/167.1980 167.3730/167.3841 167.5656/167.5779 167.7647/167.7772 167.9523/167.9638
    168.1331/168.1438 168.3129/168.3241 168.5007/168.5125 168.6866/168.6975 168.9172/168.9342 169.1384/169.1502 169.3225/169.3332 169.5144/169.5261
  B3 [169.7374,175.7512) CMD 5.64
    169.9221/169.9361 170.1217/170.1334 170.3066/170.3170 170.4840/170.4951 170.6650/170.6758 170.8498/170.8621 171.0349/171.0462 171.2119/171.2230
    171.3927/171.4038 171.5688/171.5793 171.7746/171.7874 171.9619/171.9737 172.1433/172.1542 172.3283/172.3396 172.5083/172.5191 172.6882/172.7000
    172.9251/172.9420 173.1407/173.1540 173.3341/173.3456 173.5109/173.5219 173.6991/173.7105 173.8787/173.8900 174.0592/174.0702 174.2347/174.2461
    174.4158/174.4270 174.5970/174.6082 174.7787/174.7895 174.9562/174.9674 175.1395/175.1503 175.3158/175.3265 175.5005/175.5117 175.6820/175.6931
rank 1 step 9: preload [0,133.2724) step [133.2724,172.2664)
  F0 [133.4054,137.2173) CMD 3.56
    133.7998/133.8366 134.1446/134.1599 134.3750/134.3886 134.6107/134.6244 134.8119/134.8234 134.9996/135.0116 135.1845/135.1964 135.3656/135.3772
    135.5466/135.5896 136.0168/136.0344 136.2464/136.2590 136.4361/136.4479 136.6197/136.6315 136.8026/136.8136 136.9824/136.9931 137.1629/137.1744
  B0 [137.4004,143.7438) CMD 5.94
    137.6129/137.6296 137.8348/137.8467 138.0288/138.0397 138.2093/138.2202 138.3904/138.4016 138.5822/138.5948 138.7661/138.7765 138.9408/138.9516
    139.1184/139.1292 139.2933/139.3038 139.4707/139.4820 139.7286/139.7485 139.9508/139.9631 140.1307/140.1419 140.3115/140.3220 140.4891/140.5001
    140.6694/140.6800 140.8455/140.8561 141.0358/141.0475 141.2686/141.2886 141.4997/141.5129 141.6853/141.6962 141.8672/141.8786 142.0441/142.0549
    142.2344/142.2464 142.4839/142.5057 142.7156/142.7283 142.8991/142.9110 143.0831/143.0939 143.2595/143.2702 143.4404/143.4512 143.6706/143.6875
  F1 [143.9861,147.0218) CMD 2.85
    144.1924/144.2084 144.4133/144.4258 144.6070/144.6189 144.7907/144.8021 144.9724/144.9835 145.1552/145.1667 145.3359/145.3471 145.5144/145.5259
    145.6945/145.7052 145.8693/145.8801 146.0482/146.0590 146.2259/146.2373 146.4058/146.4170 146.6032/146.6157 146.7866/146.7978 146.9684/146.9800
  B1 [147.1934,153.1725) CMD 5.60
    147.3691/147.3833 147.6071/147.6276 147.8317/147.8442 148.0153/148.0262 148.1995/148.2108 148.3761/148.3870 148.5539/148.5647 148.7281/148.7388
    148.9067/148.9182 149.0823/149.0930 149.2610/149.2716 149.4364/149.4477 149.6168/149.6281 149.7929/149.8033 149.9705/149.9815 150.1442/150.1547
    150.3220/150.3324 150.5092/150.5213 150.6958/150.7070 150.8731/150.8844 151.0534/151.0642 151.2268/151.2375 151.4058/151.4170 151.6268/151.6426
    151.8428/151.8548 152.0276/152.0390 152.2105/152.2222 152.3886/152.3998 152.5682/152.5794 152.7565/152.7693 152.9429/152.9545 153.1204/153.1314
  F2 [153.4135,156.5343) CMD 2.93
    153.5941/153.6097 153.8112/153.8238 153.9991/154.0104 154.1811/154.1928 154.3633/154.3745 154.5602/154.5719 154.7514/154.7631 154.9381/154.9497
    155.1199/155.1310 155.2996/155.3103 155.4794/155.4902 155.7147/155.7318 155.9255/155.9377 156.1229/156.1343 156.3044/156.3149 156.4830/156.4935
  B2 [156.6933,162.6322) CMD 5.57
    156.8722/156.8873 157.0780/157.0901 157.2655/157.2764 157.4415/157.4525 157.6224/157.6333 157.7963/157.8067 157.9791/157.9902 158.1567/158.1681
    158.3353/158.3471 158.5232/158.5352 158.7057/158.7167 158.8853/158.8959 159.0633/159.0738 159.2391/159.2499 159.4179/159.4285 159.6378/159.6547
    159.8513/159.8630 160.0431/160.0543 160.2263/160.2375 160.4021/160.4128 160.5831/160.5945 160.7597/160.7707 160.9380/160.9491 161.1145/161.1250
    161.2941/161.3049 161.4683/161.4789 161.6472/161.6575 161.8218/161.8330 162.0005/162.0111 162.1921/162.2033 162.3746/162.3855 162.5739/162.5862
  F3 [162.8404,165.9082) CMD 2.88
    163.0204/163.0352 163.2233/163.2349 163.4061/163.4171 163.6292/163.6451 163.8413/163.8527 164.0325/164.0441 164.2123/164.2233 164.3907/164.4018
    164.5777/164.5899 164.7636/164.7743 164.9478/164.9589 165.1294/165.1401 165.3108/165.3217 165.4943/165.5057 165.6757/165.6866 165.8567/165.8675
  B3 [166.0596,172.1032) CMD 5.65
    166.2379/166.2527 166.4376/166.4489 166.6398/166.6511 166.8245/166.8362 167.0102/167.0209 167.1870/167.1972 167.3638/167.3743 167.5374/167.5719
    167.7873/167.8021 167.9732/167.9844 168.1550/168.1658 168.3319/168.3426 168.5130/168.5239 168.7083/168.7203 168.8950/168.9060 169.0725/169.0832
    169.2554/169.2667 169.4336/169.4448 169.6212/169.6327 169.8010/169.8116 169.9815/169.9920 170.1567/170.1676 170.3358/170.3466 170.5324/170.5449
    170.7220/170.7333 170.8974/170.9079 171.0756/171.0867 171.2524/171.2635 171.4396/171.4511 171.6646/171.6814 171.8710/171.8824 172.0504/172.0615
rank 1 step 10: preload [0,143.0676) step [143.0676,182.3896)
  F0 [143.1984,147.0798) CMD 3.63
    143.6016/143.6419 143.9561/143.9707 144.1753/144.1871 144.3758/144.3870 144.5656/144.5769 144.7667/144.7793 144.9813/144.9946 145.1818/145.1934
    145.5516/145.5687 145.7734/145.7855 145.9670/145.9783 146.2113/146.2284 146.4258/146.4376 146.6160/146.6451 146.8336/146.8456 147.0239/147.0349
  B0 [147.2674,153.6740) CMD 6.04
    147.4583/147.4737 147.6645/147.6756 147.8500/147.8614 148.0266/148.0371 148.2067/148.2176 148.3828/148.3933 148.5621/148.5728 148.7368/148.7476
    148.9134/148.9244 149.1080/149.1188 149.2890/149.3003 149.4649/149.4752 149.6425/149.6537 149.8162/149.8269 149.9937/150.0045 150.6039/150.6235
    150.8550/150.8679 151.0493/151.0610 151.2385/151.2495 151.4174/151.4286 151.6025/151.6137 151.7830/151.7939 151.9648/151.9758 152.1420/152.1525
    152.3207/152.3323 152.5004/152.5113 152.7076/152.7193 152.8894/152.9005 153.0857/153.0970 153.2651/153.2762 153.4469/153.4578 153.6223/153.6331
  F1 [153.8980,157.0468) CMD 2.96
    154.1396/154.1609 154.3962/154.4092 154.5966/154.6082 154.7850/154.7962 154.9672/154.9782 155.1504/155.1613 155.3314/155.3429 155.5117/155.5228
    155.7111/155.7236 155.8991/155.9101 156.0784/156.0898 156.2575/156.2685 156.4351/156.4461 156.6149/156.6260 156.7948/156.8057 156.9903/157.0027
  B1 [157.2116,163.2748) CMD 5.69
    157.3966/157.4118 157.5999/157.6115 157.7909/157.8022 157.9720/157.9829 158.2424/158.2605 158.4606/158.4723 158.6487/158.6601 158.8279/158.8387
    159.0088/159.0197 159.1859/159.1973 159.3680/159.3790 159.5457/159.5570 159.7256/159.7366 159.9027/159.9134 160.0821/160.0933 160.2594/160.2701
    160.4385/160.4501 160.6258/160.6374 160.8114/160.8226 161.0009/161.0129 161.1888/161.2003 161.3652/161.3766 161.5523/161.5639 161.7329/161.7439
    161.9123/161.9230 162.1235/162.1391 162.3311/162.3437 162.5092/162.5205 162.6890/162.7001 162.8673/162.8782 163.0489/163.0601 163.2230/163.2343
  F2 [163.5001,166.6957) CMD 3.00
    163.7126/163.7305 163.9486/163.9614 164.1484/164.1601 164.3379/164.3493 164.5214/164.5327 164.7043/164.7155 164.8851/164.8961 165.0835/165.0951
    165.2687/165.2791 165.4486/165.4595 165.6305/165.6414 165.8104/165.8213 165.9902/166.0007 166.2433/166.2591 166.4527/166.4646 166.6423/166.6541
  B2 [166.8488,172.8066) CMD 5.59
    167.0329/167.0483 167.2388/167.2508 167.4296/167.4413 167.6112/167.6221 167.7952/167.8067 167.9739/167.9850 168.1533/168.1639 168.3289/168.3395
    168.5067/168.5176 168.6905/168.7018 168.8756/168.8865 169.0688/169.0806 169.2511/169.2624 169.4262/169.4376 169.6104/169.6220 169.7894/169.8004
    169.9709/169.9821 170.2161/170.2329 170.4274/170.4387 170.6056/170.6167 170.7863/170.7974 170.9614/170.9716 171.1410/171.1512 171.3271/171.3382
    171.5132/171.5237 171.6894/171.7006 171.8706/171.8817 172.0461/172.0566 172.2260/172.2370 172.4004/172.4110 172.5804/172.5913 172.7555/172.7659
  F3 [173.0383,176.0953) CMD 2.87
    173.2258/173.2409 173.4351/173.4466 173.6246/173.6355 173.8069/173.8176 173.9868/173.9975 174.2012/174.2137 174.4010/174.4133 174.5890/174.6003
    174.7714/174.7823 174.9510/174.9620 175.1337/175.1446 175.3196/175.3313 175.5031/175.5141 175.6822/175.6931 175.8623/175.8730 176.0435/176.0544
  B3 [176.2505,182.2196) CMD 5.61
    176.4283/176.4433 176.6323/176.6444 176.8190/176.8299 177.0111/177.0233 177.1973/177.2087 177.3757/177.3870 177.5628/177.5745 177.7432/177.7539
    177.9222/177.9332 178.1180/178.1307 178.3119/178.3232 178.5016/178.5131 178.6897/178.7012 178.8797/178.8915 179.0601/179.0716 179.2376/179.2482
    179.4232/179.4344 179.6049/179.6157 179.7865/179.7973 179.9630/179.9735 180.1437/180.1537 180.3247/180.3356 180.5095/180.5198 180.6856/180.6963
    180.8633/180.8740 181.0553/181.0670 181.2464/181.2575 181.4260/181.4370 181.6051/181.6159 181.7821/181.7920 181.9633/181.9737 182.1616/182.1737
rank 1 step 11: preload [0,141.8763) step [141.8763,180.4855)
  F0 [142.0132,145.9076) CMD 3.66
    142.4490/142.4952 142.8452/142.8610 143.0789/143.0923 143.2926/143.3045 143.4902/143.5020 143.6857/143.6980 143.8761/143.8876 144.0604/144.0713
    144.2437/144.2546 144.6221/144.6401 144.8765/144.8904 145.0820/145.0935 145.2722/145.2840 145.4845/145.4965 145.6727/145.6838 145.8531/145.8647
  B0 [146.0954,152.0304) CMD 5.57
    146.2836/146.2980 146.5268/146.5429 146.7399/146.7516 146.9200/146.9311 147.1000/147.1109 147.2787/147.2895 147.4590/147.4700 147.6343/147.6453
    147.8128/147.8237 147.9870/147.9980 148.1665/148.1775 148.3386/148.3495 148.5159/148.5267 148.6891/148.6998 148.8666/148.8778 149.0395/149.0497
    149.2154/149.2260 149.4033/149.4156 149.5859/149.5968 149.7586/149.7692 149.9577/149.9698 150.1337/150.1447 150.3114/150.3222 150.5382/150.5553
    150.7486/150.7603 150.9264/150.9377 151.1045/151.1155 151.2788/151.2896 151.4549/151.4660 151.6281/151.6390 151.8049/151.8157 151.9782/151.9889
  F1 [152.2543,155.3341) CMD 2.89
    152.4385/152.4535 152.6515/152.6627 152.8345/152.8456 153.0159/153.0266 153.1947/153.2062 153.3916/153.4038 153.5779/153.5893 153.7568/153.7676
    153.9333/153.9440 154.1111/154.1219 154.2916/154.3025 154.5223/154.5393 154.7352/154.7473 154.9204/154.9314 155.1009/155.1122 155.2814/155.2928
  B1 [155.5042,161.4211) CMD 5.56
    155.6841/155.6984 155.8798/155.8911 156.0630/156.0742 156.2393/156.2507 156.4181/156.4290 156.5920/156.6031 156.7701/156.7808 156.9442/156.9553
    157.1239/157.1349 157.2977/157.3085 157.4965/157.5078 157.6752/157.6853 157.8543/157.8655 158.0321/158.0427 158.2105/158.2214 158.3866/158.3970
    158.6283/158.6418 158.8091/158.8200 158.9883/158.9995 159.1642/159.1751 159.3462/159.3571 159.5205/159.5309 159.7015/159.7125 159.8782/159.8897
    160.0592/160.0704 160.2539/160.2661 160.4425/160.4533 160.6214/160.6323 160.8017/160.8132 160.9798/160.9908 161.1653/161.1774 161.3629/161.3760
  F2 [161.6480,164.7025) CMD 2.87
    161.8301/161.8457 162.0438/162.0553 162.2299/162.2408 162.4415/162.4580 162.6591/162.6707 162.8464/162.8577 163.0254/163.0368 163.2059/163.2168
    163.3871/163.3982 163.5649/163.5753 163.7454/163.7562 163.9258/163.9369 164.1053/164.1161 164.2938/164.3050 164.4732/164.4839 164.6508/164.6612
  B2 [164.8574,170.8680) CMD 5.66
    165.0530/165.0680 165.2647/165.2760 165.4752/165.4863 165.6567/165.6676 165.8377/165.8484 166.0123/166.0233 166.1906/166.2015 166.3671/166.3776
    166.5977/166.6111 166.7861/166.7971 166.9654/166.9766 167.1422/167.1524 167.3199/167.3307 167.4993/167.5099 167.6765/167.6869 167.8528/167.8631
    168.0308/168.0417 168.2268/168.2382 168.4093/168.4204 168.5839/168.5946 168.7612/168.7715 168.9346/168.9451 169.1140/169.1244 169.2874/169.2976
    169.4844/169.4953 169.6621/169.6723 169.8421/169.8531 170.0169/170.0271 170.1956/170.2059 170.3737/170.3843 170.6259/170.6403 170.8144/170.8256
  F3 [171.0816,174.1455) CMD 2.88
    171.2712/171.2870 171.4763/171.4879 171.6626/171.6739 171.8429/171.8534 172.0458/172.0592 172.2461/172.2567 172.4294/172.4404 172.6088/172.6195
    172.7884/172.7995 172.9723/172.9836 173.1556/173.1666 173.3511/173.3635 173.5427/173.5537 173.7242/173.7353 173.9115/173.9234 174.0944/174.1056
  B3 [174.3003,180.3124) CMD 5.64
    174.5558/174.5768 174.7873/174.7999 174.9771/174.9889 175.1573/175.1684 175.3464/175.3588 175.5280/175.5389 175.7101/175.7212 175.8874/175.8979
    176.0641/176.0750 176.2459/176.2568 176.4294/176.4404 176.6066/176.6175 176.7853/176.7962 176.9691/176.9807 177.1564/177.1685 177.3510/177.3632
    177.5368/177.5479 177.7130/177.7238 177.8902/177.9014 178.0712/178.0834 178.2594/178.2711 178.4617/178.4749 178.6533/178.6647 178.8304/178.8412
    179.0146/179.0262 179.1939/179.2048 179.3719/179.3824 179.5436/179.5543 179.7223/179.7341 179.9028/179.9145 180.0848/180.0960 180.2602/180.2708
rank 1 step 12: preload [0,262.1366) step [262.1366,301.6682)
  F0 [262.2832,266.1894) CMD 3.67
    262.7036/262.7462 263.0856/263.1019 263.3369/263.3513 263.5492/263.5616 263.7694/263.7821 263.9676/263.9801 264.1611/264.1726 264.3504/264.3612
    264.5310/264.5422 264.9695/264.9912 265.2163/265.2292 265.4083/265.4191 265.5902/265.6016 265.7739/265.7844 265.9533/265.9640 266.1338/266.1447
  B0 [266.3788,272.4085) CMD 5.66
    266.5889/266.6061 266.8173/266.8300 267.0139/267.0258 267.1960/267.2070 267.3778/267.3887 267.5539/267.5650 267.7540/267.7654 267.9304/267.9413
    268.1088/268.1198 268.2835/268.2951 268.4622/268.4735 268.6356/268.6466 268.9217/268.9367 269.1177/269.1295 269.3165/269.3281 269.4954/269.5066
    269.6764/269.6876 269.8514/269.8624 270.0316/270.0432 270.2068/270.2182 270.3882/270.3998 270.5632/270.5743 270.7423/270.7532 270.9169/270.9281
    271.0957/271.1064 271.2699/271.2805 271.4469/271.4578 271.6374/271.6495 271.8234/271.8343 271.9978/272.0089 272.1764/272.1877 272.3552/272.3663
  F1 [272.6459,275.9627) CMD 3.12
    273.0371/273.0658 273.3174/273.3318 273.5207/273.5329 273.7081/273.7190 273.8920/273.9032 274.0731/274.0843 274.2535/274.2648 274.4348/274.4454
    274.6141/274.6248 274.7924/274.8034 274.9735/274.9847 275.1560/275.1669 275.3394/275.3503 275.5209/275.5324 275.7233/275.7349 275.9089/275.9212
  B1 [276.1282,282.3618) CMD 5.86
    276.3146/276.3293 276.5231/276.5356 276.7504/276.7664 276.9556/276.9674 277.1412/277.1530 277.3194/277.3303 277.4994/277.5102 277.6729/277.6841
    277.8539/277.8650 278.0312/278.0424 278.2105/278.2222 278.3902/278.4017 278.5748/278.5857 278.7693/278.7814 278.9586/278.9697 279.1344/279.1453
    279.3175/279.3286 279.4918/279.5025 279.7208/279.7344 279.9067/279.9178 280.0887/280.1004 280.2807/280.2933 280.4673/280.4782 280.6491/280.6603
    281.0269/281.0428 281.2207/281.2332 281.4046/281.4160 281.5815/281.5931 281.7714/281.7829 281.9528/281.9635 282.1327/282.1438 282.3105/282.3213
  F2 [282.5978,285.8020) CMD 3.01
    282.8215/282.8393 283.0613/283.0741 283.2638/283.2752 283.4550/283.4662 283.6540/283.6667 283.8492/283.8614 284.0348/284.0456 284.2139/284.2246
    284.3915/284.4023 284.5712/284.5814 284.7952/284.8107 285.0010/285.0130 285.1854/285.1972 285.3780/285.3897 285.5612/285.5723 285.7492/285.7608
  B2 [285.9599,291.9128) CMD 5.59
    286.1418/286.1560 286.3416/286.3528 286.5258/286.5367 286.7005/286.7115 286.8790/286.8904 287.0697/287.0823 287.2559/287.2673 287.4333/287.4445
    287.6297/287.6416 287.8098/287.8221 287.9945/288.0061 288.1892/288.2012 288.3720/288.3831 288.5469/288.5579 288.7757/288.7923 288.9974/289.0098
    289.1891/289.2000 289.3740/289.3857 289.5549/289.5661 289.7270/289.7379 289.9095/289.9203 290.0853/290.0966 290.2634/290.2740 290.4396/290.4506
    290.6178/290.6282 290.7912/290.8015 290.9674/290.9779 291.1416/291.1527 291.3197/291.3306 291.4925/291.5033 291.6842/291.6959 291.8625/291.8732
  F3 [292.1320,295.2286) CMD 2.91
    292.3116/292.3263 292.5142/292.5263 292.7808/292.7998 293.0027/293.0152 293.1870/293.1983 293.3733/293.3848 293.5531/293.5643 293.7411/293.7526
    293.9230/293.9339 294.1026/294.1136 294.2817/294.2920 294.4595/294.4701 294.6437/294.6552 294.8251/294.8360 295.0014/295.0120 295.1787/295.1891
  B3 [295.4031,301.4821) CMD 5.70
    295.6006/295.6163 295.8079/295.8196 296.0008/296.0128 296.1814/296.1925 296.3616/296.3725 296.5385/296.5491 296.7607/296.7767 296.9832/296.9958
    297.1741/297.1853 297.3519/297.3627 297.5311/297.5429 297.7088/297.7201 297.8928/297.9043 298.0799/298.0916 298.2603/298.2710 298.4331/298.4443
    298.6116/298.6231 298.7928/298.8041 298.9731/298.9842 299.1487/299.1596 299.3291/299.3410 299.5040/299.5153 299.7051/299.7171 299.8860/299.8971
    300.0671/300.0785 300.2462/300.2574 300.4299/300.4408 300.6124/300.6242 300.8661/300.8808 301.0682/301.0801 301.2517/301.2629 301.4298/301.4415
rank 1 step 13: preload [0,168.2726) step [168.2726,207.1790)
  F0 [168.3966,172.3202) CMD 3.69
    168.8296/168.8726 169.2037/169.2185 169.4231/169.4349 169.6181/169.6290 169.8563/169.8745 170.0790/170.0908 170.2645/170.2756 170.4492/170.4610
    170.6313/170.6427 171.0270/171.0441 171.2709/171.2830 171.4942/171.5097 171.7104/171.7220 171.9002/171.9113 172.0832/172.0942 172.2654/172.2761
  B0 [172.5116,178.4569) CMD 5.58
    172.7201/172.7360 172.9295/172.9414 173.1144/173.1253 173.2903/173.3010 173.4676/173.4782 173.6412/173.6524 173.8589/173.8747 174.0589/174.0702
    174.2566/174.2683 174.4349/174.4461 174.6184/174.6294 174.7935/174.8046 174.9743/174.9853 175.1498/175.1609 175.3276/175.3386 175.5008/175.5113
    175.6776/175.6885 175.8520/175.8625 176.0296/176.0402 176.2020/176.2128 176.3804/176.3912 176.5561/176.5666 176.7479/176.7598 176.9259/176.9363
    177.1029/177.1135 177.2773/177.2876 177.4551/177.4657 177.6287/177.6395 177.8455/177.8615 178.0447/178.0567 178.2290/178.2403 178.4035/178.4148
  F1 [178.6868,181.7003) CMD 2.83
    178.8699/178.8853 179.0744/179.0859 179.2589/179.2702 179.4387/179.4495 179.6171/179.6285 179.7956/179.8063 179.9749/179.9863 180.1545/180.1658
    180.3343/180.3448 180.5108/180.5215 180.7045/180.7164 180.8885/180.8997 181.0676/181.0788 181.2437/181.2546 181.4198/181.4304 181.6329/181.6481
  B1 [181.8984,187.8941) CMD 5.61
    182.1058/182.1222 182.3169/182.3282 182.5031/182.5140 182.6791/182.6899 182.8578/182.8690 183.0325/183.0445 183.2139/183.2249 183.3907/183.4012
    183.5716/183.5824 183.7430/183.7537 183.9201/183.9314 184.0945/184.1048 184.2737/184.2848 184.4491/184.4600 184.6266/184.6500 184.8225/184.8337
    185.0041/185.0149 185.2043/185.2196 185.4108/185.4227 185.5894/185.6006 185.8184/185.8350 186.0358/186.0485 186.2303/186.2416 186.4114/186.4221
    186.5905/186.6017 186.7650/186.7758 186.9496/186.9609 187.1275/187.1386 187.3066/187.3172 187.4844/187.4948 187.6656/187.6766 187.8425/187.8532
  F2 [188.1193,191.1803) CMD 2.87
    188.3018/188.3168 188.5035/188.5150 188.6996/188.7109 188.8839/188.8945 189.0625/189.0733 189.2400/189.2511 189.4175/189.4284 189.5957/189.6068
    189.8130/189.8299 190.0312/190.0435 190.2191/190.2306 190.4024/190.4137 190.5811/190.5922 190.7709/190.7820 190.9516/190.9624 191.1296/191.1401
  B2 [191.3343,197.3924) CMD 5.69
    191.5092/191.5235 191.7043/191.7153 191.8891/191.9000 192.0659/192.0773 192.2480/192.2588 192.4316/192.4428 192.6111/192.6220 192.8095/192.8209
    192.9898/193.0004 193.1639/193.1745 193.3417/193.3524 193.5157/193.5263 193.6924/193.7032 193.9325/193.9474 194.1339/194.1453 194.3168/194.3279
    194.4989/194.5102 194.6853/194.6963 194.8663/194.8772 195.0430/195.0542 195.2331/195.2529 195.4666/195.4790 195.6552/195.6661 195.8434/195.8549
    196.0297/196.0402 196.2066/196.2176 196.4090/196.4214 196.5960/196.6067 196.8037/196.8156 196.9859/196.9970 197.1650/197.1761 197.3410/197.3513
  F3 [197.6168,200.8154) CMD 3.00
    197.8970/197.9194 198.1564/198.1699 198.3582/198.3699 198.5467/198.5582 198.7294/198.7406 198.9240/198.9354 199.1089/199.1198 199.2873/199.2981
    199.4651/199.4760 199.6427/199.6536 199.8299/199.8414 200.0181/200.0296 200.1980/200.2091 200.3772/200.3894 200.5573/200.5684 200.7572/200.7699
  B3 [200.9741,207.0099) CMD 5.67
    201.1687/201.1843 201.3812/201.3929 201.5724/201.5834 201.8119/201.8268 202.0200/202.0314 202.2086/202.2210 202.3940/202.4053 202.5727/202.5839
    202.7528/202.7636 202.9262/202.9373 203.1111/203.1233 203.2931/203.3043 203.4762/203.4873 203.6625/203.6742 203.8427/203.8535 204.0241/204.0357
    204.2044/204.2154 204.3784/204.3894 204.5556/204.5664 204.7454/204.7570 204.9370/204.9490 205.1166/205.1277 205.2961/205.3075 205.4697/205.4803
    205.6488/205.6599 205.8566/205.8695 206.0470/206.0583 206.2237/206.2345 206.4041/206.4147 206.5813/206.5923 206.7757/206.7882 206.9577/206.9687
rank 1 step 14: preload [0,149.5415) step [149.5415,189.1735)
  F0 [149.6908,153.6467) CMD 3.72
    150.1076/150.1483 150.4735/150.4888 150.6998/150.7128 150.9110/150.9230 151.1167/151.1289 151.3173/151.3292 151.5094/151.5216 151.6982/151.7095
    152.1379/152.1581 152.3982/152.4115 152.5952/152.6068 152.7775/152.7886 152.9604/152.9724 153.1463/153.1579 153.3644/153.3806 153.5872/153.5992
  B0 [153.8470,159.8669) CMD 5.65
    154.0474/154.0620 154.2531/154.2650 154.4501/154.4623 154.6298/154.6409 154.8095/154.8208 154.9881/154.9992 155.1680/155.1791 155.3445/155.3559
    155.5243/155.5356 155.7007/155.7121 155.8834/155.8946 156.0603/156.0715 156.2608/156.2730 156.4446/156.4558 156.6294/156.6409 156.8066/156.8179
    156.9899/157.0011 157.1732/157.1851 157.4268/157.4459 157.6443/157.6563 157.8316/157.8435 158.0115/158.0229 158.1978/158.2089 158.3747/158.3860
    158.5557/158.5666 158.7324/158.7437 158.9152/158.9260 159.0924/159.1033 159.2725/159.2840 159.4522/159.4631 159.6345/159.6452 159.8128/159.8241
  F1 [160.1203,163.3058) CMD 2.99
    160.3307/160.3479 160.5453/160.5568 160.7329/160.7448 160.9162/160.9269 161.0965/161.1073 161.2808/161.2917 161.5432/161.5585 161.7409/161.7529
    161.9489/161.9625 162.1416/162.1529 162.3271/162.3388 162.5145/162.5269 162.6987/162.7104 162.8826/162.8944 163.0682/163.0793 163.2521/163.2634
  B1 [163.4798,169.6592) CMD 5.79
    163.6692/163.6843 163.8706/163.8822 164.0575/164.0686 164.2495/164.2625 164.4388/164.4504 164.6158/164.6274 164.7943/164.8060 164.9700/164.9822
    165.1512/165.1627 165.4331/165.4551 165.6896/165.7028 165.8839/165.8957 166.0719/166.0839 166.2522/166.2640 166.4409/166.4527 166.6219/166.6333
    166.8050/166.8167 166.9835/166.9948 167.1632/167.1748 167.3393/167.3502 167.5232/167.5344 167.6985/167.7095 167.8789/167.8900 168.0548/168.0658
    168.2505/168.2626 168.4353/168.4466 168.6178/168.6289 168.7943/168.8055 168.9953/169.0086 169.1834/169.1949 169.4029/169.4179 169.6041/169.6162
  F2 [169.8995,173.0022) CMD 2.92
    170.1074/170.1238 170.3395/170.3519 170.5379/170.5492 170.7223/170.7333 170.9052/170.9167 171.0880/171.0990 171.2698/171.2804 171.4497/171.4609
    171.6307/171.6418 171.8081/171.8188 171.9904/172.0012 172.1789/172.1903 172.3853/172.3973 172.5783/172.5899 172.7603/172.7713 172.9494/172.9610
  B2 [173.1600,179.2638) CMD 5.73
    173.4340/173.4553 173.6943/173.7078 173.9053/173.9183 174.0975/174.1094 174.2836/174.2951 174.4616/174.4722 174.6490/174.6607 174.8271/174.8379
    175.0055/175.0172 175.1825/175.1935 175.3602/175.3713 175.5352/175.5460 175.7137/175.7247 175.8892/175.9004 176.0683/176.0793 176.2625/176.2754
    176.4537/176.4653 176.6448/176.6561 176.8254/176.8364 177.0019/177.0130 177.1842/177.1951 177.4015/177.4175 177.6100/177.6220 177.7891/177.8000
    177.9697/177.9805 178.1457/178.1564 178.3230/178.3343 178.4997/178.5103 178.6785/178.6895 178.8543/178.8651 179.0346/179.0456 179.2109/179.2220
  F3 [179.4862,182.6943) CMD 3.01
    179.6746/179.6898 179.8879/179.8995 180.0748/180.0862 180.2789/180.2921 180.4701/180.4815 180.6749/180.6878 180.8653/180.8765 181.0441/181.0553
    181.2289/181.2401 181.4731/181.4907 181.6914/181.7038 181.8766/181.8873 182.0593/182.0706 182.2471/182.2593 182.4559/182.4679 182.6415/182.6523
  B3 [182.8581,188.9837) CMD 5.75
    183.0635/183.0798 183.2842/183.2964 183.4823/183.4933 183.6716/183.6831 183.8590/183.8704 184.0357/184.0477 184.2321/184.2445 184.4166/184.4277
    184.6035/184.6154 184.7837/184.7951 184.9670/184.9780 185.1460/185.1575 185.4247/185.4433 185.6584/185.6714 185.8471/185.8587 186.0281/186.0386
    186.2104/186.2212 186.3878/186.3986 186.5725/186.5837 186.7541/186.7645 186.9372/186.9487 187.1151/187.1259 187.2958/187.3068 187.4763/187.4872
    187.6591/187.6700 187.8334/187.8438 188.0120/188.0231 188.1879/188.1992 188.3969/188.4090 188.5787/188.5895 188.7573/188.7679 188.9322/188.9423
```

</details>

<details><summary>CPU rank 2: steps 0–14</summary>

```text
rank 2 step 0: preload [0,156.9688) step [156.9688,183.3503) timed {}
rank 2 step 1: preload [0,165.8084) step [165.8084,191.9305) timed {}
rank 2 step 2: preload [0,213.7633) step [213.7633,241.2278) timed {}
rank 2 step 3: preload [0,131.1379) step [131.1379,157.2275) timed {}
rank 2 step 4: preload [0,163.4589) step [163.4589,190.0806) timed {}
rank 2 step 5: preload [0,174.0911) step [174.0911,213.2932)
  F0 [174.2224,178.1463) CMD 3.69
    174.6512/174.6943 175.0288/175.0453 175.2685/175.2829 175.4933/175.5061 175.7184/175.7316 175.9163/175.9279 176.1059/176.1168 176.4916/176.5089
    176.7619/176.7804 176.9864/176.9992 177.1761/177.1878 177.3635/177.3748 177.5460/177.5571 177.7274/177.7382 177.9124/177.9230 178.0927/178.1031
  B0 [178.3500,184.2999) CMD 5.58
    178.5446/178.5606 178.7533/178.7650 178.9384/178.9493 179.1177/179.1287 179.2984/179.3090 179.4719/179.4826 179.6656/179.6775 179.8468/179.8580
    180.0273/180.0386 180.2023/180.2130 180.3833/180.3940 180.5602/180.5714 180.7912/180.8076 181.0173/181.0296 181.2080/181.2194 181.3868/181.3977
    181.5671/181.5786 181.7433/181.7544 181.9220/181.9332 182.0961/182.1068 182.2773/182.2884 182.4541/182.4658 182.6362/182.6471 182.8118/182.8228
    182.9927/183.0040 183.1703/183.1815 183.3484/183.3593 183.5214/183.5324 183.7194/183.7311 183.8963/183.9070 184.0727/184.0839 184.2465/184.2572
  F1 [184.5469,187.6854) CMD 2.95
    184.7980/184.8195 185.0485/185.0621 185.2466/185.2581 185.4315/185.4428 185.6120/185.6231 185.7944/185.8056 185.9738/185.9849 186.1534/186.1640
    186.3324/186.3434 186.5134/186.5242 186.6962/186.7069 186.8733/186.8842 187.0520/187.0623 187.2289/187.2397 187.4344/187.4464 187.6306/187.6421
  B1 [187.8516,193.9544) CMD 5.72
    188.0452/188.0613 188.2575/188.2697 188.4474/188.4587 188.6230/188.6341 188.9044/188.9205 189.1052/189.1172 189.2900/189.3015 189.4657/189.4770
    189.6456/189.6574 189.8211/189.8322 189.9998/190.0112 190.1913/190.2031 190.3730/190.3850 190.5501/190.5610 190.7278/190.7387 190.9031/190.9143
    191.1047/191.1176 191.2871/191.2984 191.4691/191.4799 191.6560/191.6680 191.8406/191.8518 192.0154/192.0264 192.1940/192.2057 192.3692/192.3800
    192.5462/192.5567 192.7904/192.8081 193.0092/193.0210 193.1874/193.1984 193.3685/193.3801 193.5451/193.5564 193.7264/193.7380 193.9015/193.9125
  F2 [194.1794,197.3353) CMD 2.97
    194.4095/194.4281 194.6490/194.6613 194.8444/194.8555 195.0259/195.0367 195.2047/195.2153 195.3828/195.3934 195.5616/195.5723 195.7633/195.7742
    195.9412/195.9524 196.1205/196.1313 196.3003/196.3111 196.4769/196.4879 196.6562/196.6670 196.9143/196.9287 197.1021/197.1140 197.2831/197.2945
  B2 [197.4903,203.3837) CMD 5.53
    197.6678/197.6829 197.8664/197.8779 198.0508/198.0620 198.2233/198.2345 198.4030/198.4138 198.5813/198.5917 198.7598/198.7705 198.9341/198.9445
    199.1137/199.1243 199.2877/199.2984 199.4665/199.4771 199.6567/199.6682 199.8406/199.8517 200.0135/200.0247 200.1904/200.2011 200.3632/200.3739
    200.5402/200.5511 200.7948/200.8140 201.0185/201.0310 201.2000/201.2111 201.3822/201.3926 201.5570/201.5677 201.7436/201.7552 201.9207/201.9313
    202.0987/202.1097 202.2721/202.2831 202.4487/202.4590 202.6251/202.6358 202.8085/202.8190 202.9825/202.9934 203.1615/203.1721 203.3334/203.3440
  F3 [203.6154,206.7242) CMD 2.91
    203.8323/203.8506 204.0648/204.0776 204.2570/204.2689 204.4406/204.4519 204.6199/204.6375 204.8519/204.8642 205.0394/205.0503 205.2213/205.2324
    205.4011/205.4119 205.5817/205.5928 205.7623/205.7734 205.9427/205.9536 206.1229/206.1344 206.3045/206.3153 206.4900/206.5016 206.6729/206.6840
  B3 [206.8774,213.1207) CMD 5.83
    207.0773/207.0932 207.3131/207.3253 207.5327/207.5496 207.8032/207.8183 208.0150/208.0266 208.1991/208.2099 208.3812/208.3921 208.5575/208.5685
    208.8272/208.8445 209.0418/209.0544 209.2327/209.2441 209.4092/209.4196 209.5891/209.5997 209.7686/209.7798 209.9547/209.9661 210.1327/210.1440
    210.3114/210.3227 210.4845/210.4952 210.6663/210.6770 210.8456/210.8568 211.0343/211.0455 211.2096/211.2203 211.3890/211.4003 211.5658/211.5888
    211.7744/211.7866 211.9563/211.9674 212.1369/212.1477 212.3110/212.3215 212.4881/212.4989 212.6642/212.6970 212.8856/212.8973 213.0675/213.0787
rank 2 step 6: preload [0,144.6633) step [144.6633,183.7767)
  F0 [144.7897,148.7856) CMD 3.76
    145.2255/145.2673 145.5903/145.6065 145.8185/145.8314 146.3581/146.3899 146.6729/146.6876 146.8926/146.9046 147.0897/147.1011 147.2781/147.2893
    147.4626/147.4739 147.6456/147.6562 147.8277/147.8389 148.0083/148.0191 148.1903/148.2011 148.3698/148.3811 148.5509/148.5615 148.7310/148.7424
  B0 [148.9730,154.9444) CMD 5.61
    149.1904/149.2074 149.4007/149.4123 149.5866/149.5981 149.7647/149.7759 149.9447/149.9553 150.1577/150.1741 150.3723/150.3842 150.5543/150.5652
    150.7357/150.7466 150.9143/150.9247 151.0974/151.1084 151.2719/151.2825 151.4506/151.4609 151.6244/151.6355 151.8033/151.8138 151.9754/151.9860
    152.1526/152.1634 152.3254/152.3360 152.5022/152.5131 152.6748/152.6852 152.8530/152.8638 153.0426/153.0547 153.2316/153.2428 153.4071/153.4179
    153.5830/153.5936 153.7577/153.7681 153.9355/153.9463 154.1425/154.1580 154.3531/154.3648 154.5338/154.5445 154.7130/154.7238 154.8917/154.9019
  F1 [155.1843,158.2429) CMD 2.87
    155.3770/155.3934 155.5862/155.5983 155.7707/155.7816 155.9507/155.9621 156.1324/156.1434 156.3140/156.3249 156.4938/156.5047 156.6727/156.6838
    156.8544/156.8651 157.0509/157.0629 157.2382/157.2493 157.4173/157.4281 157.5960/157.6071 157.7754/157.7865 157.9532/157.9642 158.1726/158.1891
  B1 [158.4101,164.3271) CMD 5.56
    158.6009/158.6163 158.8008/158.8124 158.9839/158.9951 159.1697/159.1815 159.3531/159.3640 159.5399/159.5508 159.7226/159.7336 159.8971/159.9080
    160.0856/160.0968 160.2645/160.2755 160.4434/160.4546 160.6180/160.6289 160.8004/160.8113 160.9771/160.9887 161.1829/161.1942 161.3599/161.3708
    161.5400/161.5505 161.7132/161.7237 161.8907/161.9016 162.0641/162.0746 162.3084/162.3228 162.4912/162.5029 162.6732/162.6848 162.8504/162.8613
    163.0314/163.0424 163.2066/163.2174 163.3876/163.3982 163.5632/163.5742 163.7445/163.7554 163.9212/163.9320 164.1010/164.1123 164.2757/164.2861
  F2 [164.5470,167.7059) CMD 2.95
    164.7593/164.7768 164.9904/165.0160 165.2077/165.2193 165.3947/165.4061 165.5770/165.5881 165.7570/165.7681 165.9353/165.9461 166.1502/166.1672
    166.3619/166.3742 166.5458/166.5574 166.7303/166.7415 166.9096/166.9212 167.0885/167.0999 167.2797/167.2920 167.4637/167.4746 167.6518/167.6635
  B2 [167.8582,173.9974) CMD 5.76
    168.0489/168.0645 168.2593/168.2706 168.4665/168.4797 168.6557/168.6667 168.8382/168.8490 169.0352/169.0483 169.2286/169.2400 169.4054/169.4164
    169.5839/169.5946 169.7614/169.7726 169.9451/169.9560 170.2157/170.2363 170.4494/170.4621 170.6365/170.6483 170.8227/170.8336 171.0071/171.0193
    171.1950/171.2067 171.3923/171.4037 171.5771/171.5886 171.7556/171.7669 171.9462/171.9580 172.1286/172.1394 172.3091/172.3197 172.4840/172.4951
    172.6620/172.6742 172.8397/172.8515 173.0373/173.0492 173.2196/173.2304 173.4013/173.4119 173.5780/173.5887 173.7665/173.7784 173.9454/173.9563
  F3 [174.2450,177.3775) CMD 2.94
    174.4765/174.4954 174.7141/174.7264 174.9149/174.9265 175.1057/175.1176 175.2889/175.3007 175.4801/175.4915 175.6625/175.6738 175.8489/175.8602
    176.0303/176.0414 176.2088/176.2194 176.3947/176.4057 176.5784/176.5892 176.7663/176.7782 176.9477/176.9585 177.1460/177.1576 177.3270/177.3379
  B3 [177.5374,183.6015) CMD 5.68
    177.7420/177.7590 177.9650/177.9773 178.2033/178.2182 178.4021/178.4132 178.5881/178.5994 178.7636/178.7744 178.9439/178.9545 179.1315/179.1429
    179.3184/179.3289 179.4966/179.5073 179.6788/179.6898 179.8554/179.8673 180.0449/180.0561 180.2313/180.2430 180.4161/180.4271 180.5914/180.6022
    180.7727/180.7835 180.9605/180.9724 181.1670/181.1787 181.3463/181.3570 181.5322/181.5435 181.7175/181.7282 181.8996/181.9104 182.0765/182.1078
    182.3023/182.3141 182.4807/182.4915 182.6621/182.6729 182.8369/182.8472 183.0172/183.0276 183.1903/183.2015 183.3708/183.3821 183.5488/183.5596
rank 2 step 7: preload [0,145.6321) step [145.6321,184.5651)
  F0 [145.7622,149.6170) CMD 3.61
    146.1832/146.2251 146.5532/146.5682 146.7789/146.7915 146.9801/146.9918 147.1708/147.1821 147.3604/147.3716 147.5473/147.5589 147.7337/147.7445
    147.9179/147.9450 148.3284/148.3467 148.5604/148.5727 148.7512/148.7621 148.9346/148.9455 149.1621/149.1791 149.3744/149.3864 149.5614/149.5725
  B0 [149.8149,155.7423) CMD 5.57
    150.0124/150.0279 150.2178/150.2302 150.4129/150.4238 150.5940/150.6051 150.7802/150.7909 150.9567/150.9678 151.1372/151.1483 151.3133/151.3237
    151.4944/151.5052 151.6707/151.6820 151.8502/151.8607 152.0414/152.0528 152.2225/152.2337 152.3968/152.4078 152.5756/152.5867 152.7506/152.7620
    152.9309/152.9420 153.1512/153.1670 153.3608/153.3721 153.5416/153.5527 153.7261/153.7367 153.9044/153.9149 154.0858/154.0968 154.2622/154.2732
    154.4443/154.4548 154.6213/154.6325 154.8035/154.8142 154.9796/154.9902 155.1597/155.1704 155.3334/155.3442 155.5138/155.5246 155.6893/155.7006
  F1 [155.9962,159.1661) CMD 2.95
    156.2204/156.2388 156.4525/156.4650 156.6462/156.6574 156.8327/156.8436 157.0143/157.0587 157.2694/157.2813 157.4574/157.4686 157.6395/157.6504
    157.8196/157.8310 158.0036/158.0144 158.1876/158.1989 158.3705/158.3808 158.5503/158.5609 158.7326/158.7437 158.9121/158.9233 159.1104/159.1220
  B1 [159.3196,165.3965) CMD 5.70
    159.5223/159.5388 159.7459/159.7588 159.9575/159.9698 160.1446/160.1560 160.3298/160.3416 160.5089/160.5201 160.6905/160.7013 160.8660/160.8767
    161.0827/161.0996 161.2933/161.3050 161.4774/161.4889 161.6686/161.6806 161.8556/161.8664 162.0310/162.0419 162.2090/162.2191 162.3824/162.3932
    162.5675/162.5795 162.7462/162.7569 162.9284/162.9404 163.1049/163.1162 163.2892/163.3002 163.4671/163.4780 163.6469/163.6577 163.8242/163.8350
    164.0183/164.0303 164.1981/164.2091 164.3799/164.3916 164.5582/164.5694 164.7399/164.7511 164.9187/164.9300 165.1384/165.1540 165.3413/165.3531
  F2 [165.6264,168.6743) CMD 2.86
    165.8155/165.8315 166.0268/166.0384 166.2105/166.2216 166.4002/166.4124 166.5881/166.5992 166.7697/166.7803 166.9494/166.9607 167.1320/167.1430
    167.3143/167.3253 167.4951/167.5066 167.6745/167.6855 167.8543/167.8653 168.0542/168.0663 168.2578/168.2701 168.4442/168.4552 168.6233/168.6342
  B2 [168.8272,174.8605) CMD 5.64
    169.0075/169.0504 169.2691/169.2824 169.4609/169.4722 169.6488/169.6604 169.8333/169.8446 170.0095/170.0203 170.1928/170.2034 170.3682/170.3785
    170.5551/170.5665 170.7348/170.7457 170.9169/170.9280 171.0939/171.1045 171.2748/171.2857 171.4525/171.4633 171.6335/171.6444 171.8113/171.8220
    172.0064/172.0176 172.2021/172.2134 172.3859/172.3963 172.5607/172.5718 172.7422/172.7525 172.9166/172.9274 173.1366/173.1519 173.3455/173.3584
    173.5357/173.5472 173.7145/173.7260 173.8970/173.9074 174.0710/174.0819 174.2663/174.2789 174.4499/174.4616 174.6314/174.6427 174.8066/174.8175
  F3 [175.0780,178.2766) CMD 3.00
    175.2854/175.3024 175.5155/175.5280 175.7079/175.7194 175.8881/175.8989 176.0897/176.1014 176.2929/176.3053 176.4799/176.4907 176.6638/176.6747
    176.8459/176.8568 177.0595/177.0765 177.2877/177.3003 177.4780/177.4890 177.6742/177.6862 177.8594/177.8707 178.0391/178.0501 178.2238/178.2347
  B3 [178.4303,184.3933) CMD 5.60
    178.6074/178.6221 178.8037/178.8150 178.9869/178.9977 179.1614/179.1725 179.3396/179.3509 179.5157/179.5259 179.6927/179.7039 179.8677/179.8783
    180.0631/180.0744 180.2398/180.2508 180.4294/180.4411 180.6141/180.6248 180.7943/180.8048 180.9801/180.9916 181.2257/181.2397 181.4234/181.4355
    181.6124/181.6231 181.7897/181.8014 181.9726/181.9839 182.1482/182.1587 182.3388/182.3500 182.5195/182.5307 182.7012/182.7118 182.8772/182.8879
    183.0589/183.0698 183.2412/183.2525 183.4302/183.4411 183.6069/183.6178 183.7885/183.8000 183.9773/183.9891 184.1647/184.1752 184.3406/184.3518
rank 2 step 8: preload [0,310.3916) step [310.3916,399.9905)
  F0 [310.6342,318.6154) CMD 7.46
    311.3345/311.4056 312.0022/312.0374 312.4294/312.4483 312.8907/312.9141 313.3276/313.3544 313.6887/313.7058 314.1093/314.1439 314.5465/314.5734
    314.9507/314.9770 315.8446/315.8870 316.3589/316.4052 316.8896/316.9322 317.2357/317.2698 317.6252/317.6558 318.0724/318.0901 318.4686/318.4977
  B0 [318.9278,335.8514) CMD 11.87
    319.3194/319.3549 319.8074/319.8271 320.1193/320.1359 320.3995/320.4252 320.8090/320.8383 321.1157/321.1443 321.5053/321.5303 321.8693/321.8860
    322.2674/322.3024 322.6949/322.7320 323.1804/327.2815 327.8765/327.9237 328.3639/328.3916 328.7600/328.7913 329.0877/329.1139 329.4998/329.5178
    329.8535/329.8881 330.1682/330.1920 330.6293/330.6487 330.9451/330.9728 331.4206/331.4660 331.8196/331.8426 332.1529/332.1878 332.4654/332.5098
    332.9229/332.9464 333.3881/333.4148 333.7028/333.7196 334.0867/334.1271 334.4593/334.4891 334.8529/334.8861 335.1863/335.2631 335.6906/335.7274
  F1 [336.2482,346.0438) CMD 9.30
    336.5845/336.6043 336.9865/337.0181 337.3219/337.3522 337.7611/337.7942 338.2155/338.2349 338.5245/338.5871 338.9720/338.9900 342.2423/342.2770
    342.6940/342.7178 343.2281/343.2659 343.7784/343.8167 344.1826/344.2216 344.7040/344.7220 345.1554/345.2005 345.5302/345.5573 345.9488/345.9682
  B1 [346.3604,363.5612) CMD 16.29
    346.7175/346.7593 351.2955/351.3414 351.9138/351.9427 352.3626/352.3953 352.7523/352.7803 353.1854/353.2033 353.6725/353.6987 354.1584/354.1967
    354.5346/354.5552 354.9301/354.9630 355.2749/355.2951 355.6623/355.6892 356.0586/356.0872 356.4479/356.4710 356.8536/356.8861 357.2254/357.2436
    357.6064/357.6241 357.9767/357.9935 358.3451/358.3749 358.7463/358.7730 359.2482/359.2977 359.7486/359.7669 360.0979/360.1418 360.5234/360.5499
    360.9393/360.9702 361.2309/361.2491 361.5550/361.5849 361.8926/361.9280 362.2800/362.3049 362.7278/362.7541 363.0976/363.1161 363.4330/363.4662
  F2 [363.9267,369.9779) CMD 5.65
    364.2708/364.3070 364.6658/364.6833 364.9520/364.9965 365.4451/365.4679 365.7308/365.7479 366.0310/366.0473 366.3651/366.3917 366.7332/366.7570
    367.0840/367.1134 367.5127/367.5339 367.9302/367.9484 368.2618/368.2855 368.6623/368.6819 369.0712/369.0895 369.4292/369.4509 369.8095/369.8520
  B2 [370.2158,381.9181) CMD 10.87
    370.5443/370.5749 371.0332/371.0682 371.4159/371.4502 371.7491/371.7675 372.0481/372.0851 372.4783/372.5005 372.8952/372.9225 373.3016/373.3403
    373.6426/373.6589 373.9514/373.9789 374.3781/374.4187 374.8052/374.8366 375.2182/375.2574 375.5330/375.5554 375.9193/375.9516 376.2594/376.2857
    376.6752/376.7146 377.0242/377.0397 377.3422/377.3590 377.6689/377.6910 377.9603/377.9768 378.3545/378.3735 378.6479/378.6733 379.0566/379.0746
    379.4377/379.4569 379.7443/379.7654 380.1301/380.1676 380.4521/380.4691 380.7954/380.8123 381.0436/381.0591 381.4493/381.4721 381.7947/381.8238
  F3 [382.2915,388.5412) CMD 5.85
    382.5966/382.6473 383.0308/383.0542 383.3856/383.4061 383.7879/383.8224 384.1136/384.1308 384.4363/384.4557 384.8364/384.8595 385.2147/385.2318
    385.6524/385.6688 385.9206/385.9357 386.3097/386.3274 386.6767/386.7001 387.0916/387.1178 387.6524/387.6796 387.9878/388.0340 388.4177/388.4439
  B3 [388.7708,399.7790) CMD 10.25
    389.0727/389.1018 389.4531/389.4706 389.7484/389.7644 390.0488/390.0665 390.3856/390.4033 390.6810/390.7046 390.9978/391.0267 391.3645/391.3845
    391.7072/391.7388 392.1332/392.1694 392.5042/392.5211 392.8308/392.8612 393.1356/393.1653 393.4876/393.5223 393.9018/393.9358 394.2647/394.2817
    394.5919/394.6145 394.9658/394.9834 395.4317/395.4519 395.8126/395.8451 396.1236/396.1413 396.4439/396.4809 396.8404/396.8574 397.1117/397.1360
    397.4123/397.4318 397.7379/397.7540 398.1122/398.1453 398.4613/398.4778 398.7428/398.7696 399.0251/399.0431 399.4137/399.4354 399.6752/399.6948
rank 2 step 9: preload [0,328.0875) step [328.0875,414.3734)
  F0 [328.3528,336.9973) CMD 8.09
    329.1311/329.1990 329.8864/329.9226 330.4079/330.4441 330.9446/330.9942 331.4776/331.4949 331.9021/331.9344 332.3414/332.3859 332.7565/332.7752
    333.2449/333.3184 334.2044/334.2271 334.7108/334.7452 335.1580/335.1881 335.5634/335.5803 335.9773/336.0082 336.4401/336.4577 336.8935/336.9155
  B0 [337.3138,351.4643) CMD 13.22
    337.7147/337.7360 338.1937/338.2259 338.6072/338.6499 339.0928/339.1098 339.5460/339.5633 339.8514/339.8682 340.2636/340.2872 340.7292/340.7598
    341.3612/341.4007 341.7742/341.8079 342.2592/342.2981 342.7438/342.7831 343.2614/343.2923 343.7120/343.7374 344.1598/344.2120 344.5507/344.5673
    344.9540/344.9990 345.4597/345.4911 345.9313/345.9738 346.3088/346.3383 346.7118/346.7447 347.2068/347.2235 347.6203/347.6369 348.0088/348.0413
    348.4032/348.4295 348.8011/348.8235 349.1979/349.2282 349.6280/349.6521 350.0242/350.0643 350.3721/350.3921 350.8586/350.8887 351.3110/351.3277
  F1 [351.9211,358.5975) CMD 6.23
    352.3747/352.3967 352.7861/352.8259 353.2033/353.2449 353.6960/353.7132 354.1348/354.1716 354.4622/354.5020 354.8342/354.8507 355.2198/355.2458
    355.6465/355.6834 356.1182/356.1582 356.5414/356.5587 356.8480/356.8637 357.2004/357.2383 357.8051/357.8264 358.1051/358.1212 358.4710/358.4969
  B1 [358.9121,371.9458) CMD 12.15
    359.2554/359.3039 359.7269/359.7428 360.1922/360.2240 360.6404/360.6734 361.0843/361.1107 361.5122/361.5321 361.8947/361.9129 362.3199/362.3369
    362.7137/362.7534 363.1435/363.1655 363.5716/363.5902 363.9467/363.9807 364.3662/364.4043 364.6976/364.7281 365.1491/365.1941 365.6203/365.6549
    366.0581/366.0884 366.5059/366.5334 366.9696/366.9912 367.2670/367.2817 367.5777/367.6098 367.8985/367.9235 368.3116/368.3419 368.6920/368.7178
    369.1115/369.1295 369.5037/369.5314 369.8986/369.9419 370.3064/370.3266 370.6609/370.6772 370.9851/371.0118 371.4344/371.4639 371.8172/371.8341
  F2 [372.3927,379.5202) CMD 6.69
    372.8494/372.8862 373.3913/373.4226 373.8606/373.8910 374.3389/374.3560 374.7371/374.7671 375.1062/375.1282 375.4466/375.4726 375.8997/375.9243
    376.2648/376.3107 376.7867/376.8069 377.1440/377.1614 377.6976/377.7309 378.1437/378.1806 378.6253/378.6486 378.9975/379.0130 379.3654/379.3908
  B2 [379.7964,393.0591) CMD 12.34
    380.2166/380.2576 380.6436/380.6819 381.1278/381.1698 381.6676/381.6992 382.0801/382.0972 382.4701/382.5084 382.8746/382.8941 383.1853/383.2039
    383.5779/383.5950 383.9271/383.9587 384.4329/384.4713 384.8303/384.8633 385.1956/385.2107 385.6906/385.7267 386.1187/386.1553 386.5651/386.5823
    386.9903/387.0070 387.4140/387.4481 387.8573/387.8898 388.3095/388.3372 388.7241/388.7656 389.1194/389.1358 389.4977/389.5299 389.9442/389.9702
    390.2926/390.3278 390.6704/390.7047 391.0234/391.0387 391.3820/391.4099 391.7305/391.7671 392.0919/392.1203 392.5084/392.5256 392.9320/392.9614
  F3 [393.5083,400.2591) CMD 6.23
    393.8555/393.8999 394.3465/394.3648 394.6952/394.7316 395.0271/395.0572 395.4112/395.4482 395.8121/395.8418 396.2092/396.2374 396.6983/396.7241
    397.0888/397.1162 397.5058/397.5548 398.0678/398.1102 398.5282/398.5526 398.9569/398.9863 399.2640/399.2999 399.6440/399.6863 400.1043/400.1209
  B3 [400.5103,414.0247) CMD 12.51
    400.8247/400.8518 401.3181/401.3485 401.7875/401.8181 402.2134/402.2466 402.6863/402.7131 403.1495/403.1856 403.5895/403.6321 403.9258/403.9413
    404.2669/404.3079 404.6226/404.6512 404.9927/405.0269 405.3669/405.3880 405.7152/405.7324 406.1019/406.1285 406.4735/406.5106 406.8591/406.8758
    407.2465/407.2865 407.6483/407.6733 407.9869/408.0188 408.4087/408.4316 408.8592/408.8774 409.2868/409.3382 409.7777/409.8243 410.2367/410.2761
    410.6970/410.7299 411.1090/411.1386 411.5665/411.6021 412.0567/412.0824 412.5080/412.5255 412.9126/412.9490 413.3922/413.4364 413.8650/413.9052
rank 2 step 10: preload [0,296.4221) step [296.4221,349.2456)
  F0 [296.5580,300.5086) CMD 3.72
    297.0331/297.0754 297.3965/297.4110 297.6145/297.6265 297.8210/297.8341 298.0167/298.0285 298.2068/298.2179 298.3956/298.4072 298.5903/298.6016
    298.7749/298.7863 299.2612/299.2836 299.5094/299.5223 299.7229/299.7351 299.9103/299.9213 300.0930/300.1040 300.2729/300.2836 300.4548/300.4655
  B0 [300.7399,308.1669) CMD 7.01
    301.0133/301.0353 301.2703/301.2839 301.4757/301.4872 301.6626/301.6736 301.8459/301.8575 302.0227/302.0344 302.2055/302.2167 302.3800/302.3912
    302.5594/302.5704 302.8000/302.8146 303.0428/303.0559 303.2745/303.2872 303.5116/303.5240 303.7676/303.7813 304.0069/304.0196 304.2373/304.2508
    304.4753/304.4883 304.7452/304.7617 304.9999/305.0134 305.2351/305.2481 305.4770/305.4901 305.7087/305.7222 305.9443/305.9566 306.1738/306.1862
    306.4083/306.4209 306.6371/306.6500 306.8746/306.8877 307.1043/307.1171 307.3397/307.3521 307.6203/307.6355 307.8695/307.8825 308.1026/308.1159
  F1 [308.4830,312.4107) CMD 3.71
    308.7349/308.7536 309.0082/309.0228 309.2501/309.2628 309.4875/309.5004 309.7247/309.7374 309.9638/309.9767 310.1965/310.2089 310.4290/310.4413
    310.6630/310.6759 310.8978/310.9107 311.1358/311.1489 311.3721/311.3850 311.6238/311.6376 311.8657/311.8786 312.1024/312.1150 312.3456/312.3597
  B1 [316.6563,324.4235) CMD 7.34
    316.9315/316.9512 317.2162/317.2305 317.4665/317.4807 317.7028/317.7158 317.9400/317.9529 318.1716/318.1853 318.4098/318.4226 318.6399/318.6531
    318.8741/318.8873 319.1066/319.1193 319.3425/319.3557 319.5906/319.6046 319.8308/319.8438 320.0621/320.0752 320.2997/320.3122 320.5274/320.5400
    320.8113/320.8288 321.0634/321.0770 321.3050/321.3186 321.5365/321.5496 321.7744/321.7870 322.0062/322.0193 322.2429/322.2555 322.4744/322.4878
    322.7090/322.7217 322.9376/322.9502 323.1738/323.1871 323.4016/323.4140 323.6585/323.6729 323.8953/323.9080 324.1307/324.1435 324.3616/324.3746
  F2 [324.7752,328.7637) CMD 3.77
    325.0172/325.0357 325.2878/325.3015 325.5415/325.5547 325.7843/325.7975 326.0223/326.0350 326.2581/326.2715 326.4930/326.5055 326.7353/326.7491
    326.9750/326.9875 327.2133/327.2262 327.4491/327.4623 327.7023/327.7162 327.9454/327.9583 328.1934/328.2069 328.4292/328.4421 328.6949/328.7103
  B2 [328.9761,336.7309) CMD 7.30
    329.2009/329.2170 329.4513/329.4645 329.6894/329.7025 329.9214/329.9344 330.1580/330.1710 330.3908/330.4044 330.6293/330.6425 330.8693/330.8825
    331.1080/331.1211 331.3384/331.3515 331.5952/331.6095 331.8339/331.8463 332.0767/332.0900 332.3111/332.3236 332.5460/332.5590 332.8033/332.8189
    333.0498/333.0627 333.3010/333.3145 333.5412/333.5539 333.7702/333.7827 334.0083/334.0213 334.2395/334.2524 334.4782/334.4908 334.7112/334.7238
    334.9466/334.9591 335.1773/335.1901 335.4273/335.4406 335.6840/335.6976 335.9273/335.9407 336.1573/336.1698 336.3939/336.4072 336.6244/336.6735
  F3 [337.0373,341.0163) CMD 3.76
    337.2716/337.2886 337.5327/337.5461 337.7710/337.7836 338.0073/338.0199 338.2547/338.2678 338.4951/338.5082 338.7329/338.7455 338.9683/338.9811
    339.2021/339.2148 339.4469/339.4601 339.7129/339.7268 339.9547/339.9674 340.1911/340.2044 340.4291/340.4423 340.6966/340.7136 340.9540/340.9678
  B3 [341.2256,348.9911) CMD 7.34
    341.4596/341.4759 341.7228/341.7364 341.9682/341.9813 342.2014/342.2143 342.4467/342.4598 342.6803/342.6930 342.9168/342.9295 343.1486/343.1621
    343.3847/343.3972 343.6336/343.6477 343.8793/343.8923 344.1124/344.1248 344.3459/344.3589 344.5877/344.6017 344.8659/344.8810 345.1063/345.1194
    345.3446/345.3574 345.5734/345.5860 345.8084/345.8210 346.0379/346.0503 346.2760/346.2889 346.5095/346.5225 346.7454/346.7583 346.9760/346.9892
    347.2107/347.2234 347.4398/347.4526 347.6942/347.7081 347.9317/347.9444 348.1788/348.1935 348.4235/348.4369 348.6839/348.6988 348.9271/348.9408
rank 2 step 11: preload [0,205.0672) step [205.0672,243.0810)
  F0 [205.1982,209.0338) CMD 3.61
    205.6434/205.6873 206.0348/206.0503 206.2609/206.2738 206.4584/206.4696 206.6442/206.6553 206.8285/206.8396 207.0171/207.0289 207.2008/207.2117
    207.3803/207.3913 207.7474/207.7645 208.0052/208.0179 208.2174/208.2298 208.4233/208.4356 208.6136/208.6244 208.7961/208.8067 208.9801/208.9910
  B0 [209.2202,215.1086) CMD 5.53
    209.4107/209.4251 209.6669/209.6807 209.8706/209.8823 210.0545/210.0661 210.2397/210.2506 210.4172/210.4281 210.5949/210.6055 210.7668/210.7771
    210.9436/210.9541 211.1159/211.1264 211.2935/211.3045 211.4661/211.4768 211.6437/211.6542 211.8169/211.8271 211.9919/212.0021 212.1636/212.1743
    212.3381/212.3487 212.5296/212.5407 212.7074/212.7182 212.8780/212.8885 213.0551/213.0653 213.2267/213.2367 213.3998/213.4099 213.6390/213.6536
    213.8366/213.8480 214.0123/214.0236 214.1896/214.2006 214.3619/214.3725 214.5392/214.5500 214.7107/214.7219 214.8862/214.8967 215.0581/215.0686
  F1 [215.3223,218.3759) CMD 2.87
    215.5216/215.5373 215.7453/215.7574 215.9355/215.9462 216.1155/216.1262 216.2929/216.3031 216.4887/216.4998 216.6688/216.6792 216.8463/216.8571
    217.0228/217.0330 217.1962/217.2063 217.3737/217.3842 217.5901/217.6053 217.7913/217.8020 217.9730/217.9836 218.1494/218.1602 218.3254/218.3354
  B1 [218.5381,224.2798) CMD 5.39
    218.7094/218.7242 218.9051/218.9167 219.0899/219.1009 219.2656/219.2770 219.4442/219.4550 219.6184/219.6294 219.7958/219.8062 219.9694/219.9796
    220.1470/220.1576 220.3182/220.3287 220.5120/220.5231 220.6849/220.6955 220.8611/220.8718 221.0346/221.0453 221.2099/221.2203 221.3781/221.3885
    221.5946/221.6097 221.7887/221.7999 221.9679/221.9786 222.1389/222.1495 222.3166/222.3272 222.4892/222.5001 222.6654/222.6761 222.8379/222.8488
    223.0121/223.0227 223.1826/223.1930 223.3565/223.3670 223.5261/223.5362 223.7071/223.7185 223.8823/223.8926 224.0593/224.0698 224.2295/224.2398
  F2 [224.5066,227.5853) CMD 2.89
    224.7115/224.7289 224.9351/224.9467 225.1262/225.1375 225.3081/225.3183 225.5207/225.5365 225.7303/225.7427 225.9148/225.9258 226.0944/226.1052
    226.2736/226.2841 226.4519/226.4622 226.6349/226.6460 226.8142/226.8253 226.9900/227.0007 227.1730/227.1835 227.3502/227.3610 227.5339/227.5449
  B2 [227.7293,233.6139) CMD 5.53
    227.9008/227.9146 228.0940/228.1048 228.2724/228.2829 228.4630/228.4744 228.6429/228.6533 228.8242/228.8354 229.0033/229.0142 229.1750/229.1860
    229.3525/229.3631 229.5594/229.5739 229.7656/229.7772 229.9455/229.9565 230.1257/230.1365 230.2982/230.3092 230.4766/230.4872 230.6544/230.6658
    230.8388/230.8495 231.0143/231.0251 231.1917/231.2024 231.3648/231.3751 231.5634/231.5751 231.7426/231.7534 231.9187/231.9292 232.0914/232.1019
    232.2679/232.2789 232.4604/232.4727 232.6480/232.6588 232.8196/232.8303 232.9961/233.0067 233.1654/233.1755 233.3434/233.3539 233.5503/233.5649
  F3 [233.8175,236.8135) CMD 2.81
    233.9993/234.0139 234.2087/234.2198 234.4028/234.4150 234.5888/234.5999 234.7670/234.7779 234.9518/234.9622 235.1304/235.1411 235.3109/235.3221
    235.4940/235.5053 235.6714/235.6824 235.8489/235.8599 236.0261/236.0367 236.2052/236.2167 236.3975/236.4098 236.5831/236.5939 236.7638/236.7746
  B3 [236.9620,242.9116) CMD 5.58
    237.1380/237.1523 237.3317/237.3429 237.5827/237.6005 237.7983/237.8103 237.9844/237.9956 238.1606/238.1715 238.3382/238.3494 238.5183/238.5295
    238.6976/238.7086 238.8715/238.8830 239.0515/239.0625 239.2293/239.2401 239.4120/239.4242 239.6005/239.6116 239.7805/239.7916 239.9552/239.9665
    240.1362/240.1474 240.3152/240.3262 240.5144/240.5261 240.6922/240.7032 240.8738/240.8853 241.0491/241.0600 241.2288/241.2396 241.4046/241.4159
    241.6136/241.6261 241.7955/241.8067 241.9745/241.9854 242.1498/242.1605 242.3290/242.3403 242.5075/242.5183 242.6876/242.6980 242.8604/242.8707
rank 2 step 12: preload [0,130.0676) step [130.0676,168.3314)
  F0 [130.1966,134.0936) CMD 3.66
    130.5989/130.6405 130.9599/130.9748 131.1847/131.1983 131.3841/131.3952 131.5906/131.6053 131.7969/131.8087 131.9822/131.9932 132.1805/132.1924
    132.3664/132.3773 132.8275/132.8478 133.0703/133.0827 133.2975/133.3132 133.4978/133.5100 133.6831/133.6939 133.8618/133.8719 134.0403/134.0509
  B0 [134.2864,140.2088) CMD 5.56
    134.5001/134.5168 134.7240/134.7357 134.9486/134.9636 135.1505/135.1619 135.3345/135.3450 135.5077/135.5184 135.6823/135.6927 135.8537/135.8641
    136.0321/136.0433 136.2222/136.2336 136.4027/136.4132 136.5737/136.5842 136.7485/136.7582 136.9169/136.9272 137.0920/137.1026 137.3028/137.3180
    137.5073/137.5191 137.7142/137.7267 137.8979/137.9094 138.0718/138.0829 138.2480/138.2588 138.4180/138.4285 138.5945/138.6053 138.7645/138.7748
    138.9375/138.9479 139.1070/139.1173 139.2817/139.2917 139.4507/139.4612 139.6242/139.6353 139.7942/139.8042 139.9682/139.9783 140.1537/140.1653
  F1 [140.4229,143.5437) CMD 2.94
    140.6025/140.6168 140.8024/140.8141 140.9827/140.9945 141.1597/141.1704 141.4856/141.5008 141.7069/141.7204 141.8970/141.9082 142.0787/142.0893
    142.2592/142.2701 142.4370/142.4472 142.6152/142.6259 142.7911/142.8017 142.9661/142.9770 143.1413/143.1514 143.3182/143.3288 143.4935/143.5039
  B1 [143.7033,149.5599) CMD 5.50
    143.8767/143.8918 144.0716/144.0830 144.2689/144.2803 144.4437/144.4547 144.6217/144.6330 144.7936/144.8042 144.9698/144.9806 145.1402/145.1509
    145.3642/145.3780 145.5548/145.5658 145.7362/145.7469 145.9197/145.9309 146.1027/146.1133 146.2768/146.2870 146.4538/146.4644 146.6253/146.6359
    146.8089/146.8203 146.9825/146.9937 147.1589/147.1690 147.3301/147.3414 147.5065/147.5170 147.6791/147.6899 147.8548/147.8658 148.0295/148.0401
    148.2247/148.2359 148.4009/148.4113 148.5777/148.5888 148.7497/148.7603 148.9248/148.9357 149.0984/149.1093 149.3113/149.3266 149.5070/149.5178
  F2 [149.7765,152.7752) CMD 2.82
    149.9509/149.9654 150.1493/150.1603 150.3298/150.3407 150.5155/150.5268 150.6936/150.7043 150.8716/150.8821 151.0472/151.0577 151.2225/151.2331
    151.3968/151.4075 151.5741/151.5849 151.7795/151.7933 151.9796/151.9904 152.1753/152.1870 152.3679/152.3787 152.5462/152.5570 152.7248/152.7359
  B2 [152.9251,158.8310) CMD 5.55
    153.1050/153.1195 153.3406/153.3552 153.5442/153.5567 153.7339/153.7450 153.9167/153.9274 154.0904/154.1006 154.2674/154.2781 154.4421/154.4526
    154.6248/154.6362 154.8022/154.8126 154.9804/154.9912 155.1515/155.1622 155.3291/155.3399 155.5016/155.5121 155.6915/155.7028 155.8658/155.8762
    156.0457/156.0567 156.2398/156.2513 156.4265/156.4377 156.6021/156.6124 156.7796/156.7904 156.9508/156.9615 157.1277/157.1384 157.3447/157.3600
    157.5447/157.5557 157.7202/157.7309 157.8981/157.9088 158.0723/158.0831 158.2551/158.2663 158.4309/158.4418 158.6086/158.6192 158.7807/158.7914
  F3 [159.0367,162.1592) CMD 2.93
    159.2365/159.2526 159.4530/159.4646 159.6416/159.6531 159.8221/159.8334 159.9998/160.0108 160.2025/160.2152 160.3907/160.4017 160.5684/160.5790
    160.7459/160.7568 160.9248/160.9361 161.1098/161.1217 161.3271/161.3421 161.5282/161.5391 161.7180/161.7306 161.9172/161.9295 162.1063/162.1176
  B3 [162.3131,168.1727) CMD 5.50
    162.4974/162.5120 162.6976/162.7088 162.8885/162.8992 163.0632/163.0738 163.2406/163.2520 163.4145/163.4250 163.5917/163.6024 163.7624/163.7727
    163.9386/163.9495 164.1249/164.1364 164.3159/164.3273 164.4933/164.5035 164.6694/164.6799 164.8505/164.8612 165.0254/165.0356 165.2325/165.2527
    165.4532/165.4655 165.6315/165.6426 165.8101/165.8206 165.9820/165.9922 166.1687/166.1800 166.3478/166.3587 166.5251/166.5360 166.6991/166.7096
    166.8766/166.8872 167.0551/167.0654 167.2344/167.2451 167.4098/167.4200 167.5867/167.5973 167.7595/167.7694 167.9356/167.9461 168.1196/168.1308
rank 2 step 13: preload [0,141.0713) step [141.0713,193.4920)
  F0 [141.2053,145.5020) CMD 4.05
    141.6003/141.6394 141.9508/141.9649 142.1760/142.1894 142.3727/142.3842 142.5760/142.5890 142.7852/142.7969 142.9774/142.9885 143.1906/143.2060
    143.4447/143.4579 143.9531/143.9736 144.2427/144.2570 144.4863/144.4994 144.7251/144.7387 144.9647/144.9775 145.2013/145.2145 145.4386/145.4512
  B0 [145.7526,156.6466) CMD 10.47
    146.0016/146.0183 146.2696/146.2829 146.5153/146.5283 146.7716/146.7847 147.0113/147.0245 147.2433/147.2567 147.4814/147.4941 150.8507/150.8689
    151.1180/151.1307 151.3531/151.3660 151.5942/151.6070 151.8708/151.8852 152.1174/152.1304 152.3481/152.3606 152.5806/152.5932 152.8088/152.8210
    153.0443/153.0569 153.2738/153.2859 153.5090/153.5214 153.7354/153.7476 153.9717/153.9847 154.2027/154.2150 154.4362/154.4489 154.6814/154.6946
    154.9206/154.9331 155.1512/155.1643 155.3871/155.3997 155.6159/155.6286 155.8852/155.8992 156.1192/156.1321 156.3535/156.3665 156.5832/156.5958
  F1 [156.9751,161.0013) CMD 3.81
    157.2310/157.2498 157.5153/157.5299 157.7663/157.7794 158.0044/158.0173 158.2426/158.2555 158.4798/158.4923 158.7355/158.7494 158.9764/158.9886
    159.2123/159.2252 159.4497/159.4622 159.7200/159.7360 159.9707/159.9835 160.2101/160.2231 160.4467/160.4589 160.7000/160.7133 160.9400/160.9525
  B1 [161.2196,168.9146) CMD 7.28
    161.4409/161.4567 161.6936/161.7069 161.9328/161.9459 162.1646/162.1770 162.4084/162.4219 162.6592/162.6728 162.9024/162.9152 163.1320/163.1438
    163.3635/163.3762 163.5923/163.6045 163.8592/163.8740 164.0960/164.1088 164.3288/164.3419 164.5590/164.5719 164.7940/164.8062 165.0231/165.0354
    165.2569/165.2693 165.4860/165.4984 165.7218/165.7347 165.9527/165.9655 166.1910/166.2040 166.4206/166.4338 166.6774/166.6911 166.9132/166.9258
    167.1473/167.1600 167.3778/167.3903 167.6126/167.6252 167.8887/167.9027 168.1295/168.1424 168.3617/168.3778 168.6186/168.6316 168.8531/168.8654
  F2 [169.2346,173.1552) CMD 3.71
    169.4606/169.4770 169.7201/169.7335 169.9597/169.9727 170.1955/170.2089 170.4312/170.4437 170.6792/170.6937 170.9215/170.9342 171.1567/171.1693
    171.3902/171.4027 171.6229/171.6356 171.8964/171.9103 172.1425/172.1556 172.3827/172.3948 172.6268/172.6390 172.8617/172.8747 173.0963/173.1083
  B2 [173.3532,181.0615) CMD 7.29
    173.5713/173.5869 173.8261/173.8395 174.0669/174.0795 174.2952/174.3079 174.5279/174.5405 174.7828/174.7961 175.0201/175.0329 175.2479/175.2602
    175.4932/175.5072 175.7639/175.7792 176.0133/176.0262 176.2494/176.2621 176.4888/176.5023 176.7211/176.7338 176.9561/176.9694 177.1871/177.1995
    177.4251/177.4387 177.6669/177.6799 177.9042/177.9171 178.1340/178.1470 178.3710/178.3835 178.6188/178.6328 178.8633/178.8762 179.0944/179.1074
    179.3288/179.3417 179.5598/179.5719 179.8261/179.8412 180.0673/180.0801 180.3055/180.3180 180.5332/180.5459 180.7671/180.7796 180.9991/181.0118
  F3 [181.3639,185.3044) CMD 3.73
    181.5951/181.6115 181.8547/181.8680 182.0939/182.1065 182.3332/182.3465 182.5918/182.6054 182.8381/182.8514 183.0762/183.0887 183.3086/183.3211
    183.5417/183.5543 183.8147/183.8308 184.0659/184.0787 184.3021/184.3149 184.5363/184.5492 184.7756/184.7888 185.0119/185.0249 185.2448/185.2572
  B3 [185.5089,193.2402) CMD 7.31
    185.7312/185.7473 185.9845/185.9978 186.2234/186.2362 186.4619/186.4752 186.7152/186.7292 186.9520/186.9647 187.1865/187.1991 187.4140/187.4264
    187.6756/187.6918 187.9256/187.9386 188.1633/188.1768 188.3959/188.4085 188.6337/188.6468 188.8991/188.9128 189.1371/189.1503 189.3697/189.3827
    189.6067/189.6192 189.8363/189.8487 190.0727/190.0856 190.3019/190.3145 190.5417/190.5548 190.7966/190.8100 191.0337/191.0469 191.2654/191.2777
    191.5004/191.5130 191.7655/191.7802 192.0140/192.0269 192.2444/192.2571 192.4801/192.4931 192.7127/192.7256 192.9506/192.9630 193.1794/193.1918
rank 2 step 14: preload [0,208.8972) step [208.8972,248.0211)
  F0 [209.0391,213.1214) CMD 3.84
    209.4714/209.5156 209.8499/209.8651 210.0740/210.0879 210.2744/210.2868 210.4660/210.4775 210.6538/210.6657 210.8502/210.8614 211.0369/211.0488
    211.2466/211.2589 211.7373/211.7608 212.0295/212.0437 212.2861/212.3038 212.5104/212.5230 212.7005/212.7118 212.8854/212.8963 213.0673/213.0779
  B0 [213.3157,219.2551) CMD 5.58
    213.5221/213.5389 213.7427/213.7548 213.9356/213.9468 214.1157/214.1266 214.2958/214.3061 214.4798/214.4910 214.6586/214.6694 214.8328/214.8435
    215.0160/215.0268 215.2101/215.2218 215.3944/215.4053 215.5671/215.5776 215.7442/215.7542 215.9157/215.9263 216.0920/216.1026 216.3108/216.3264
    216.5188/216.5306 216.6998/216.7110 216.8812/216.8915 217.0598/217.0704 217.2423/217.2531 217.4187/217.4294 217.5980/217.6086 217.7720/217.7825
    217.9508/217.9613 218.1263/218.1368 218.3082/218.3192 218.4813/218.4920 218.6591/218.6698 218.8318/218.8420 219.0080/219.0185 219.1986/219.2105
  F1 [219.5005,222.5887) CMD 2.90
    219.6981/219.7143 219.9224/219.9345 220.1089/220.1202 220.3469/220.3618 220.5514/220.5626 220.7354/220.7464 220.9168/220.9274 221.0967/221.1080
    221.2786/221.2896 221.4575/221.4682 221.6382/221.6490 221.8182/221.8290 221.9981/222.0089 222.1766/222.1879 222.3564/222.3673 222.5359/222.5468
  B1 [222.7615,228.8672) CMD 5.73
    222.9719/222.9891 223.2143/223.2276 223.4173/223.4285 223.6005/223.6116 223.7848/223.7961 223.9632/223.9738 224.1429/224.1544 224.3990/224.4141
    224.5946/224.6063 224.7709/224.7821 224.9533/224.9643 225.1282/225.1394 225.3162/225.3281 225.4963/225.5072 225.6747/225.6859 225.8512/225.8622
    226.0329/226.0440 226.2092/226.2201 226.3893/226.4007 226.5653/226.5765 226.7477/226.7590 226.9219/226.9333 227.1169/227.1292 227.2993/227.3106
    227.4835/227.4949 227.6590/227.6702 227.8383/227.8492 228.0168/228.0272 228.2335/228.2503 228.4488/228.4611 228.6368/228.6482 228.8142/228.8250
  F2 [229.1080,232.2006) CMD 2.91
    229.3077/229.3250 229.5251/229.5369 229.7098/229.7202 229.8893/229.9002 230.0767/230.0879 230.2614/230.2722 230.4383/230.4486 230.6152/230.6260
    230.7936/230.8042 230.9763/230.9879 231.1785/231.1910 231.3651/231.3767 231.5459/231.5565 231.7415/231.7533 231.9349/231.9463 232.1194/232.1302
  B2 [232.3833,238.3678) CMD 5.62
    232.5919/232.6091 232.8073/232.8193 233.0057/233.0173 233.1838/233.1951 233.3709/233.3822 233.5499/233.5607 233.7262/233.7366 233.9017/233.9119
    234.0765/234.0868 234.2554/234.2669 234.4387/234.4493 234.6109/234.6216 234.7902/234.8013 234.9619/234.9724 235.1623/235.1749 235.3496/235.3605
    235.5339/235.5444 235.7220/235.7332 235.9011/235.9113 236.0794/236.0905 236.3153/236.3337 236.5257/236.5374 236.7128/236.7238 236.8887/236.8995
    237.0761/237.0878 237.2552/237.2659 237.4343/237.4458 237.6090/237.6197 237.7893/237.7999 237.9648/237.9750 238.1430/238.1537 238.3155/238.3267
  F3 [238.5882,241.6969) CMD 2.92
    238.7827/238.7995 239.0007/239.0130 239.2022/239.2145 239.3921/239.4040 239.5751/239.5865 239.7630/239.7738 239.9578/239.9693 240.1421/240.1529
    240.3614/240.3728 240.5436/240.5544 240.7273/240.7386 240.9165/240.9287 241.1021/241.1130 241.2845/241.2959 241.4666/241.4775 241.6459/241.6567
  B3 [241.8584,247.8513) CMD 5.62
    242.0573/242.0731 242.2761/242.2881 242.4718/242.4823 242.6511/242.6616 242.8318/242.8427 243.0082/243.0194 243.2182/243.2313 243.4062/243.4174
    243.5891/243.6001 243.7679/243.7794 243.9533/243.9644 244.1352/244.1467 244.3531/244.3649 244.5437/244.5549 244.7234/244.7340 244.8990/244.9096
    245.0853/245.0966 245.2641/245.2749 245.4433/245.4542 245.6193/245.6296 245.8004/245.8110 245.9827/245.9940 246.1661/246.1769 246.3426/246.3534
    246.5318/246.5429 246.7118/246.7238 246.8946/246.9058 247.0716/247.0962 247.2715/247.2827 247.4461/247.4570 247.6244/247.6352 247.7992/247.8095
```

</details>

<details><summary>CPU rank 3: steps 0–14</summary>

```text
rank 3 step 0: preload [0,149.3922) step [149.3922,180.9704) timed {}
rank 3 step 1: preload [0,148.9217) step [148.9217,175.1214) timed {}
rank 3 step 2: preload [0,160.8730) step [160.8730,186.6913) timed {}
rank 3 step 3: preload [0,262.5832) step [262.5832,288.9682) timed {}
rank 3 step 4: preload [0,144.5444) step [144.5444,172.2797) timed {}
rank 3 step 5: preload [0,135.3094) step [135.3094,176.3838)
  F0 [135.4424,139.2753) CMD 3.60
    135.8642/135.9073 136.2554/136.2720 136.4902/136.5034 136.6901/136.7019 136.8807/136.8924 137.0673/137.0780 137.2520/137.2632 137.7070/137.7287
    137.9502/137.9627 138.1379/138.1494 138.3225/138.3338 138.5034/138.5144 138.6822/138.6930 138.8597/138.8704 139.0401/139.0509 139.2201/139.2310
  B0 [139.4872,145.4056) CMD 5.53
    139.6818/139.6979 139.8880/139.8992 140.0709/140.0815 140.2577/140.2692 140.4457/140.4562 140.6179/140.6288 140.7965/140.8073 140.9704/140.9816
    141.1480/141.1588 141.3571/141.3736 141.5861/141.5979 141.7698/141.7810 141.9497/141.9606 142.1249/142.1360 142.3024/142.3133 142.4760/142.4865
    142.6546/142.6651 142.8258/142.8366 143.0032/143.0142 143.1749/143.1853 143.3544/143.3655 143.5289/143.5393 143.7048/143.7151 143.8784/143.8889
    144.0570/144.0677 144.2431/144.2548 144.4288/144.4402 144.6026/144.6135 144.7815/144.7928 144.9543/144.9647 145.1319/145.1424 145.3049/145.3477
  F1 [145.6548,148.6939) CMD 2.86
    145.8750/145.8925 146.1091/146.1216 146.3024/146.3131 146.4852/146.4960 146.6639/146.6752 146.8441/146.8553 147.0207/147.0314 147.1975/147.2084
    147.3753/147.3862 147.5538/147.5646 147.7333/147.7439 147.9088/147.9192 148.0860/148.0971 148.2800/148.2914 148.4652/148.4758 148.6421/148.6528
  B1 [148.8529,154.9121) CMD 5.70
    149.0523/149.0681 149.2670/149.2789 149.5115/149.5249 149.7009/149.7125 149.8815/149.8921 150.0529/150.0638 150.2301/150.2403 150.4211/150.4338
    150.6076/150.6196 150.7802/150.7910 150.9593/150.9699 151.1326/151.1427 151.3082/151.3188 151.4826/151.4931 151.6755/151.6867 151.8496/151.8604
    152.0273/152.0378 152.1983/152.2091 152.3952/152.4061 152.5681/152.5786 152.7456/152.7565 152.9193/152.9300 153.0981/153.1088 153.2727/153.2837
    153.5904/153.6057 153.7832/153.7946 153.9622/153.9734 154.1374/154.1480 154.3275/154.3389 154.5077/154.5187 154.6879/154.6988 154.8607/154.8716
  F2 [155.1316,158.2602) CMD 2.94
    155.3396/155.3559 155.5680/155.5799 155.7593/155.7703 155.9390/155.9501 156.1171/156.1278 156.3175/156.3302 156.5050/156.5162 156.6834/156.6943
    156.8601/156.8712 157.0374/157.0481 157.2200/157.2309 157.4392/157.4551 157.6430/157.6552 157.8398/157.8511 158.0236/158.0345 158.2072/158.2186
  B2 [158.4163,164.3251) CMD 5.54
    158.5978/158.6121 158.7973/158.8093 158.9812/158.9921 159.1581/159.1694 159.3355/159.3462 159.5154/159.5267 159.6967/159.7072 159.8692/159.8800
    160.0461/160.0571 160.2320/160.2443 160.4242/160.4366 160.6014/160.6120 160.7769/160.7876 160.9477/160.9588 161.1245/161.1349 161.3364/161.3560
    161.5737/161.5858 161.7725/161.7839 161.9535/161.9641 162.1275/162.1386 162.3151/162.3268 162.4921/162.5029 162.6689/162.6798 162.8414/162.8518
    163.0162/163.0272 163.1933/163.2046 163.3753/163.3865 163.5495/163.5603 163.7260/163.7367 163.8974/163.9087 164.0792/164.0900 164.2694/164.2819
  F3 [164.5362,167.6796) CMD 2.95
    164.7136/164.7281 164.9175/164.9295 165.1041/165.1158 165.2919/165.3029 165.6156/165.6307 165.8136/165.8251 165.9973/166.0086 166.1842/166.1962
    166.3666/166.3777 166.5443/166.5551 166.7236/166.7348 166.9047/166.9162 167.0932/167.1050 167.2735/167.2854 167.4513/167.4623 167.6294/167.6405
  B3 [167.8368,176.1866) CMD 7.93
    168.0132/168.0285 168.2114/168.2377 168.4244/168.4362 168.6042/168.6152 168.7825/168.7935 168.9570/168.9678 169.1339/169.1447 169.3384/169.3564
    169.5737/169.5861 169.7563/169.7672 169.9355/169.9465 170.1235/170.1350 170.3044/170.3153 170.4818/170.4929 170.6590/170.6697 170.8334/170.8445
    171.0109/171.0217 171.1848/171.1955 171.3635/171.3741 171.5354/171.5459 171.7134/171.7242 171.8872/171.8979 172.0653/172.0757 172.2531/172.2650
    172.4363/172.4472 172.6111/172.6221 172.7886/172.7996 172.9692/172.9803 173.1518/173.1626 175.5201/175.5617 175.8762/175.8915 176.1207/176.1341
rank 3 step 6: preload [0,185.7414) step [185.7414,223.7968)
  F0 [185.8986,189.8563) CMD 3.70
    186.3427/186.3859 186.7432/186.7598 186.9813/186.9945 187.4034/187.4221 187.6638/187.6999 187.9079/187.9198 188.1001/188.1111 188.2899/188.3056
    188.5213/188.5335 188.7180/188.7297 188.9060/188.9168 189.0863/189.0970 189.2639/189.2747 189.4439/189.4550 189.6225/189.6332 189.8015/189.8120
  B0 [190.0518,195.9270) CMD 5.50
    190.2615/190.2777 190.4741/190.4861 190.6753/190.6878 190.8580/190.8689 191.0394/191.0505 191.2144/191.2248 191.3937/191.4044 191.5668/191.5773
    191.7727/191.7852 191.9577/191.9682 192.1399/192.1513 192.3145/192.3250 192.4916/192.5024 192.6657/192.6762 192.8404/192.8508 193.0127/193.0237
    193.1891/193.1995 193.3631/193.3738 193.5398/193.5506 193.7133/193.7234 193.8895/193.8999 194.0626/194.0732 194.2415/194.2527 194.4164/194.4269
    194.6039/194.6152 194.7848/194.7952 194.9604/194.9710 195.1331/195.1432 195.3108/195.3213 195.4868/195.4977 195.6650/195.6984 195.8737/195.8841
  F1 [196.1560,199.1261) CMD 2.79
    196.3435/196.3584 196.5509/196.5621 196.7325/196.7428 196.9120/196.9228 197.0893/197.0999 197.2673/197.2777 197.4434/197.4545 197.6217/197.6321
    197.8004/197.8113 197.9760/197.9866 198.1553/198.1656 198.3405/198.3521 198.5231/198.5335 198.7165/198.7274 198.8969/198.9073 199.0749/199.0853
  B1 [199.2834,205.1420) CMD 5.50
    199.4746/199.4889 199.7050/199.7184 199.9039/199.9153 200.0797/200.0903 200.2559/200.2663 200.4282/200.4394 200.6139/200.6254 200.7888/200.7994
    200.9767/200.9883 201.1520/201.1624 201.3304/201.3410 201.5027/201.5136 201.6779/201.6891 201.8513/201.8622 202.0275/202.0382 202.1997/202.2105
    202.3825/202.3941 202.5588/202.5696 202.7545/202.7658 202.9288/202.9394 203.1081/203.1188 203.2878/203.2994 203.4704/203.4812 203.6435/203.6542
    203.8549/203.8659 204.0301/204.0410 204.2147/204.2256 204.3899/204.4005 204.5674/204.5777 204.7413/204.7522 204.9193/204.9301 205.0916/205.1021
  F2 [205.3684,208.3845) CMD 2.84
    205.5484/205.5636 205.7522/205.7631 205.9345/205.9455 206.1140/206.1250 206.2925/206.3030 206.4702/206.4807 206.6610/206.6721 206.8435/206.8544
    207.0201/207.0306 207.1959/207.2065 207.3734/207.3845 207.5539/207.5645 207.7699/207.7828 207.9747/207.9858 208.1559/208.1667 208.3334/208.3441
  B2 [208.5342,214.3627) CMD 5.48
    208.7099/208.7236 208.9041/208.9153 209.0871/209.0979 209.2756/209.2870 209.4587/209.4699 209.6316/209.6426 209.8075/209.8188 209.9790/209.9893
    210.1606/210.1718 210.3381/210.3486 210.5149/210.5260 210.7029/210.7149 210.8830/210.8940 211.0608/211.0719 211.2418/211.2525 211.4155/211.4261
    211.5944/211.6050 211.8138/211.8262 212.0124/212.0239 212.1919/212.2024 212.3714/212.3825 212.5471/212.5578 212.7254/212.7360 212.9040/212.9146
    213.0840/213.0948 213.2573/213.2675 213.4330/213.4436 213.6058/213.6164 213.7881/213.7990 213.9649/213.9752 214.1414/214.1519 214.3133/214.3237
  F3 [214.5870,217.6008) CMD 2.83
    214.7793/214.7954 214.9930/215.0044 215.1745/215.1853 215.3550/215.3657 215.5329/215.5438 215.7440/215.7570 215.9358/215.9470 216.1149/216.1261
    216.2924/216.3036 216.4712/216.4821 216.6499/216.6612 216.8365/216.8475 217.0162/217.0273 217.1949/217.2061 217.3735/217.3847 217.5497/217.5607
  B3 [217.7473,223.6086) CMD 5.51
    217.9250/217.9393 218.1206/218.1320 218.3029/218.3137 218.4794/218.4902 218.6723/218.6846 218.8663/218.8781 219.0515/219.0623 219.2265/219.2370
    219.4113/219.4221 219.5863/219.5966 219.7945/219.8071 219.9797/219.9909 220.1587/220.1695 220.3384/220.3491 220.5165/220.5273 220.6896/220.7001
    220.8667/220.8774 221.0429/221.0535 221.2191/221.2299 221.3912/221.4015 221.5751/221.5863 221.7515/221.7628 221.9290/221.9399 222.1021/222.1129
    222.2802/222.2908 222.4606/222.4721 222.6563/222.6682 222.8366/222.8477 223.0149/223.0256 223.1940/223.2049 223.3809/223.3921 223.5577/223.5686
rank 3 step 7: preload [0,214.1456) step [214.1456,256.2554)
  F0 [214.2850,218.0458) CMD 3.54
    214.7144/214.7569 215.0835/215.0984 215.3045/215.3172 215.5069/215.5188 215.7039/215.7159 215.8996/215.9112 216.0914/216.1021 216.2763/216.2872
    216.4589/216.4699 216.8364/216.8536 217.0643/217.0762 217.2507/217.2622 217.4342/217.4451 217.6260/217.6377 217.8101/217.8213 217.9918/218.0029
  B0 [218.2286,224.1646) CMD 5.55
    218.4409/218.4573 218.6644/218.6981 218.8964/218.9082 219.0772/219.0883 219.2596/219.2708 219.4347/219.4456 219.6138/219.6242 219.7876/219.7982
    219.9632/219.9736 220.1354/220.1455 220.3108/220.3215 220.4825/220.4929 220.6574/220.6683 220.8284/220.8392 221.0049/221.0156 221.1780/221.1888
    221.3528/221.3634 221.5240/221.5344 221.7143/221.7256 221.8922/221.9033 222.0696/222.0804 222.2431/222.2537 222.4182/222.4289 222.5898/222.6001
    222.7916/222.8070 223.0061/223.0185 223.1927/223.2037 223.3695/223.3801 223.5458/223.5564 223.7188/223.7300 223.9083/223.9258 224.1104/224.1213
  F1 [224.3913,227.3731) CMD 2.80
    224.5752/224.5905 224.7809/224.7925 224.9631/224.9741 225.1392/225.1498 225.3152/225.3259 225.4937/225.5050 225.6861/225.6975 225.8679/225.8788
    226.0440/226.0546 226.2192/226.2307 226.3985/226.4091 226.5770/226.5877 226.7777/226.7902 226.9640/226.9750 227.1438/227.1547 227.3229/227.3332
  B1 [227.5267,233.3052) CMD 5.43
    227.6990/227.7127 227.8923/227.9033 228.0791/228.0896 228.2520/228.2624 228.4414/228.4530 228.6167/228.6275 228.7914/228.8021 228.9614/228.9721
    229.1360/229.1464 229.3128/229.3238 229.4902/229.5006 229.6783/229.6905 229.8623/229.8732 230.0343/230.0445 230.2188/230.2301 230.3956/230.4062
    230.5728/230.5834 230.7722/230.7840 230.9569/230.9680 231.1364/231.1473 231.3174/231.3280 231.4937/231.5042 231.6714/231.6822 231.8450/231.8555
    232.0270/232.0380 232.2017/232.2126 232.3778/232.3880 232.5485/232.5595 232.7245/232.7355 232.9033/232.9140 233.0825/233.0934 233.2547/233.2653
  F2 [233.5183,236.5975) CMD 2.89
    233.7336/233.7515 233.9696/233.9822 234.1642/234.1751 234.3486/234.3597 234.5260/234.5364 234.7353/234.7488 234.9360/234.9472 235.1157/235.1262
    235.2930/235.3036 235.4692/235.4805 235.6498/235.6607 235.8299/235.8409 236.0078/236.0183 236.1927/236.2034 236.3690/236.3798 236.5478/236.5585
  B2 [236.7378,242.5339) CMD 5.44
    236.9085/236.9219 237.1099/237.1217 237.2947/237.3059 237.4681/237.4791 237.6571/237.6685 237.8317/237.8422 238.0161/238.0274 238.1916/238.2019
    238.3662/238.3768 238.5367/238.5475 238.7347/238.7471 238.9230/238.9339 239.1013/239.1120 239.2732/239.2834 239.4468/239.4576 239.6196/239.6305
    239.8142/239.8261 240.0080/240.0187 240.1850/240.1958 240.3564/240.3673 240.5345/240.5448 240.7131/240.7243 240.8900/240.9007 241.0598/241.0701
    241.2370/241.2475 241.4097/241.4198 241.6042/241.6165 241.7849/241.7956 241.9613/241.9720 242.1318/242.1423 242.3062/242.3171 242.4827/242.4939
  F3 [246.8042,250.1456) CMD 3.13
    247.0247/247.0426 247.2453/247.2575 247.4372/247.4488 247.6327/247.6445 247.8162/247.8275 247.9989/248.0099 248.1775/248.1887 248.3570/248.3678
    248.5381/248.5494 248.7170/248.7278 248.9320/248.9501 249.1659/249.1826 249.4086/249.4227 249.6607/249.6768 249.8839/249.8971 250.0889/250.1014
  B3 [250.2896,256.0956) CMD 5.46
    250.4632/250.4774 250.6581/250.6692 250.8740/250.8858 251.0519/251.0627 251.2284/251.2389 251.3994/251.4099 251.5729/251.5838 251.7453/251.7559
    251.9257/251.9362 252.1026/252.1131 252.2797/252.2898 252.4532/252.4636 252.6331/252.6438 252.8155/252.8264 252.9928/253.0031 253.1621/253.1728
    253.3373/253.3477 253.5072/253.5174 253.6975/253.7090 253.8746/253.8854 254.0556/254.0663 254.2307/254.2411 254.4079/254.4187 254.5966/254.6080
    254.8024/254.8142 254.9824/254.9928 255.1604/255.1711 255.3341/255.3446 255.5172/255.5289 255.6945/255.7054 255.8718/255.8826 256.0444/256.0557
rank 3 step 8: preload [0,160.5599) step [160.5599,199.6699)
  F0 [160.7051,164.5768) CMD 3.64
    161.1502/161.1964 161.5794/161.5972 161.8069/161.8196 162.0046/162.0168 162.1942/162.2058 162.3915/162.4043 162.5858/162.5977 162.7752/162.7866
    162.9578/162.9690 163.3660/163.3827 163.5933/163.6049 163.7808/163.7920 163.9613/163.9726 164.1548/164.1670 164.3411/164.3518 164.5211/164.5320
  B0 [164.7814,170.7443) CMD 5.60
    164.9762/164.9915 165.1915/165.2037 165.4418/165.4561 165.6293/165.6405 165.8093/165.8205 165.9843/165.9953 166.1646/166.1757 166.3404/166.3514
    166.5196/166.5310 166.6960/166.7066 166.8762/166.8877 167.0527/167.0638 167.2297/167.2407 167.4063/167.4177 167.5850/167.5956 167.7590/167.7704
    167.9388/167.9498 168.1105/168.1212 168.3094/168.3205 168.4867/168.4986 168.6693/168.6804 168.8460/168.8567 169.0250/169.0354 169.1993/169.2100
    169.4418/169.4555 169.6257/169.6380 169.8083/169.8196 169.9819/169.9927 170.1617/170.1724 170.3345/170.3452 170.5159/170.5266 170.6899/170.7008
  F1 [171.0097,174.2014) CMD 3.00
    171.2290/171.2469 171.4687/171.4816 171.6679/171.6793 171.8536/171.8653 172.0361/172.0472 172.2350/172.2464 172.4193/172.4303 172.6004/172.6116
    172.7817/172.7922 172.9613/172.9726 173.1426/173.1533 173.3721/173.3889 173.6015/173.6138 173.7871/173.7984 173.9672/173.9790 174.1484/174.1594
  B1 [174.3730,180.2853) CMD 5.55
    174.5741/174.5898 174.7929/174.8047 174.9860/174.9972 175.1672/175.1789 175.3481/175.3593 175.5225/175.5334 175.7020/175.7133 175.8773/175.8885
    176.0562/176.0674 176.2481/176.2594 176.4321/176.4432 176.6077/176.6191 176.7851/176.7960 176.9610/176.9721 177.1411/177.1520 177.3563/177.3725
    177.5613/177.5735 177.7383/177.7495 177.9179/177.9290 178.0914/178.1020 178.2727/178.2840 178.4500/178.4612 178.6288/178.6397 178.8042/178.8156
    178.9825/178.9930 179.1530/179.1638 179.3289/179.3398 179.5057/179.5168 179.6847/179.6953 179.8584/179.8691 180.0384/180.0496 180.2289/180.2412
  F2 [180.5224,183.5999) CMD 2.89
    180.7192/180.7352 180.9300/180.9420 181.1124/181.1237 181.3350/181.3498 181.5449/181.5567 181.7299/181.7418 181.9104/181.9213 182.0871/182.0982
    182.2655/182.2765 182.4482/182.4600 182.6311/182.6421 182.8103/182.8218 182.9898/183.0009 183.1789/183.1904 183.3654/183.3771 183.5471/183.5585
  B2 [183.7632,189.7312) CMD 5.59
    183.9421/183.9572 184.1541/184.1667 184.3403/184.3515 184.5162/184.5272 184.7001/184.7114 184.8762/184.8873 185.0570/185.0678 185.2578/185.2753
    185.4733/185.4849 185.6581/185.6695 185.8405/185.8517 186.0158/186.0269 186.1952/186.2062 186.3691/186.3802 186.5542/186.5657 186.7311/186.7428
    186.9105/186.9212 187.0989/187.1100 187.2768/187.2877 187.4557/187.4672 187.6386/187.6495 187.8131/187.8239 187.9905/188.0013 188.1745/188.1861
    188.3638/188.3752 188.5400/188.5508 188.7175/188.7287 188.8928/188.9037 189.0705/189.0809 189.2829/189.2994 189.4986/189.5103 189.6777/189.6895
  F3 [189.9898,193.1187) CMD 2.94
    190.2195/190.2388 190.4647/190.4778 190.6606/190.6721 190.8434/190.8547 191.0259/191.0372 191.2124/191.2237 191.3925/191.4037 191.5905/191.6020
    191.7728/191.7845 191.9644/191.9761 192.1625/192.1746 192.3552/192.3674 192.5392/192.5503 192.7170/192.7281 192.8930/192.9037 193.0683/193.0794
  B3 [193.3113,199.4772) CMD 5.78
    193.5283/193.5463 193.7653/193.7782 193.9626/193.9746 194.1462/194.1573 194.3283/194.3391 194.5026/194.5139 194.6866/194.6983 194.8632/194.8735
    195.0401/195.0508 195.2132/195.2248 195.3910/195.4017 195.5652/195.5757 195.7447/195.7558 195.9690/195.9865 196.1951/196.2069 196.3780/196.3897
    196.5804/196.5930 196.7642/196.7748 196.9427/196.9537 197.1197/197.1302 197.3948/197.4129 197.6193/197.6313 197.8061/197.8164 197.9831/197.9948
    198.1629/198.1738 198.3385/198.3495 198.5231/198.5354 198.7029/198.7137 198.8880/198.8996 199.0637/199.0749 199.2435/199.2550 199.4228/199.4345
rank 3 step 9: preload [0,146.3472) step [146.3472,185.0452)
  F0 [146.4913,150.4545) CMD 3.73
    146.9098/146.9527 147.2901/147.3072 147.5285/147.5425 147.7549/147.7682 147.9684/147.9803 148.1709/148.1827 148.4093/148.4253 148.6191/148.6306
    148.8121/148.8244 149.2114/149.2283 149.4586/149.4714 149.6600/149.6714 149.8458/149.8574 150.0369/150.0486 150.2212/150.2323 150.4008/150.4122
  B0 [150.6396,156.6128) CMD 5.61
    150.8294/150.8433 151.0339/151.0460 151.2384/151.2511 151.4209/151.4315 151.5976/151.6083 151.7721/151.7827 151.9503/151.9611 152.1225/152.1330
    152.3439/152.3604 152.5652/152.5773 152.7564/152.7677 152.9347/152.9459 153.1138/153.1247 153.2880/153.2983 153.4646/153.4751 153.6396/153.6505
    153.8175/153.8279 153.9911/154.0019 154.1711/154.1823 154.3470/154.3578 154.5272/154.5383 154.7012/154.7119 154.8806/154.8912 155.0543/155.0653
    155.2504/155.2629 155.4360/155.4469 155.6150/155.6267 155.7898/155.8008 155.9656/155.9764 156.1415/156.1524 156.3566/156.3724 156.5562/156.5680
  F1 [156.8587,159.9165) CMD 2.87
    157.0661/157.0829 157.2932/157.3058 157.4898/157.5009 157.6715/157.6824 157.8532/157.8639 158.0343/158.0452 158.2236/158.2348 158.4034/158.4144
    158.5824/158.5939 158.7614/158.7724 158.9427/158.9537 159.1229/159.1345 159.3257/159.3371 159.5079/159.5185 159.6868/159.6979 159.8649/159.8756
  B1 [160.0844,166.0114) CMD 5.56
    160.2993/160.3184 160.5242/160.5360 160.7123/160.7244 160.8899/160.9008 161.0663/161.0773 161.2405/161.2514 161.4200/161.4310 161.5946/161.6050
    161.7746/161.7859 161.9511/161.9618 162.1302/162.1416 162.3040/162.3145 162.4815/162.4923 162.6558/162.6665 162.8336/162.8442 163.0116/163.0229
    163.2046/163.2163 163.3843/163.3954 163.5636/163.5742 163.7387/163.7500 163.9279/163.9401 164.1083/164.1198 164.3239/164.3391 164.5221/164.5342
    164.7042/164.7155 164.8865/164.8982 165.0716/165.0831 165.2467/165.2578 165.4267/165.4378 165.5993/165.6111 165.7849/165.7965 165.9609/165.9713
  F2 [166.2440,169.3245) CMD 2.89
    166.4259/166.4416 166.6340/166.6454 166.8273/166.8391 167.0126/167.0242 167.2045/167.2163 167.3920/167.4029 167.5721/167.5826 167.7543/167.7659
    167.9351/167.9458 168.1122/168.1230 168.3272/168.3427 168.5338/168.5456 168.7213/168.7326 168.9143/168.9259 169.0964/169.1074 169.2727/169.2839
  B2 [169.4810,175.3963) CMD 5.54
    169.6556/169.6702 169.8508/169.8622 170.0393/170.0509 170.2156/170.2266 170.3930/170.4039 170.5668/170.5777 170.7435/170.7542 170.9211/170.9322
    171.1021/171.1133 171.2923/171.3038 171.4724/171.4837 171.6493/171.6598 171.8320/171.8436 172.0085/172.0193 172.1863/172.1977 172.4041/172.4195
    172.6054/172.6168 172.8025/172.8148 172.9856/172.9966 173.1603/173.1714 173.3414/173.3521 173.5148/173.5256 173.6990/173.7104 173.8734/173.8845
    174.0520/174.0629 174.2252/174.2359 174.4033/174.4141 174.5985/174.6112 174.7898/174.8010 174.9681/174.9792 175.1475/175.1730 175.3442/175.3548
  F3 [175.6132,178.7347) CMD 2.91
    175.8236/175.8400 176.0498/176.0623 176.2421/176.2824 176.4922/176.5045 176.6864/176.6975 176.8718/176.8830 177.0557/177.0667 177.2348/177.2459
    177.4139/177.4251 177.5964/177.6082 177.7826/177.7939 177.9630/177.9742 178.1406/178.1514 178.3177/178.3287 178.5020/178.5139 178.6831/178.6939
  B3 [178.8918,184.8777) CMD 5.62
    179.0687/179.0825 179.2797/179.2930 179.4755/179.4866 179.6534/179.6647 179.8410/179.8529 180.0219/180.0331 180.2010/180.2116 180.4233/180.4369
    180.6145/180.6263 180.7955/180.8070 180.9767/180.9882 181.1532/181.1644 181.3318/181.3479 181.5247/181.5360 181.7144/181.7260 181.8911/181.9020
    182.0700/182.0807 182.2445/182.2555 182.4235/182.4345 182.5982/182.6089 182.7788/182.7903 182.9542/182.9649 183.1319/183.1428 183.3267/183.3377
    183.5129/183.5242 183.6924/183.7033 183.8715/183.8823 184.0464/184.0569 184.2270/184.2378 184.4622/184.4750 184.6474/184.6581 184.8246/184.8358
rank 3 step 10: preload [0,133.7788) step [133.7788,171.8223)
  F0 [133.8987,137.6195) CMD 3.50
    134.3330/134.3731 134.6923/134.7062 134.9081/134.9202 135.1049/135.1163 135.2928/135.3042 135.4778/135.4891 135.6622/135.6738 135.8447/135.8554
    136.0254/136.0362 136.4002/136.4171 136.6296/136.6421 136.8198/136.8313 137.0235/137.0356 137.2090/137.2201 137.3870/137.3979 137.5662/137.5769
  B0 [137.8046,143.6705) CMD 5.51
    138.0293/138.0483 138.2710/138.2838 138.4653/138.4762 138.6420/138.6527 138.8211/138.8318 138.9938/139.0045 139.1697/139.1807 139.3421/139.3525
    139.5173/139.5282 139.6930/139.7032 139.8692/139.8798 140.0417/140.0523 140.2158/140.2263 140.3849/140.3955 140.5594/140.5696 140.7321/140.7423
    140.9228/140.9349 141.1015/141.1121 141.2763/141.2873 141.4479/141.4582 141.6252/141.6362 141.7962/141.8067 142.0071/142.0225 142.2098/142.2207
    142.3889/142.3994 142.5634/142.5741 142.7389/142.7498 142.9125/142.9239 143.0903/143.1012 143.2642/143.2749 143.4453/143.4560 143.6192/143.6298
  F1 [143.9038,147.0151) CMD 2.92
    144.0967/144.1126 144.3035/144.3149 144.5234/144.5402 144.7360/144.7476 144.9353/144.9471 145.1196/145.1306 145.2999/145.3109 145.4763/145.4870
    145.6531/145.6639 145.8288/145.8391 146.0464/146.0620 146.2510/146.2623 146.4323/146.4429 146.6097/146.6207 146.7871/146.7990 146.9660/146.9767
  B1 [147.1751,153.0267) CMD 5.50
    147.3740/147.3895 147.5919/147.6038 147.7833/147.7946 147.9589/147.9696 148.1384/148.1490 148.3115/148.3223 148.4890/148.5003 148.6609/148.6718
    148.8376/148.8480 149.0307/149.0418 149.2075/149.2182 149.3774/149.3878 149.5519/149.5623 149.7240/149.7347 149.8975/149.9077 150.1201/150.1340
    150.3151/150.3266 150.4882/150.4993 150.6642/150.6747 150.8347/150.8454 151.0147/151.0260 151.1880/151.1990 151.3667/151.3772 151.5402/151.5511
    151.7179/151.7293 151.8906/151.9013 152.0673/152.0783 152.2408/152.2513 152.4287/152.4407 152.6082/152.6187 152.7854/152.7963 152.9730/152.9844
  F2 [153.2495,156.2903) CMD 2.86
    153.4377/153.4535 153.6441/153.6557 153.8247/153.8357 154.0407/154.0558 154.2440/154.2555 154.4406/154.4527 154.6241/154.6351 154.8019/154.8125
    154.9814/154.9917 155.1587/155.1694 155.3383/155.3486 155.5142/155.5252 155.6911/155.7021 155.8757/155.8866 156.0549/156.0654 156.2392/156.2502
  B2 [156.4405,162.5089) CMD 5.68
    156.6348/156.6509 156.8519/156.8767 157.0639/157.0752 157.2413/157.2523 157.4199/157.4303 157.6021/157.6140 157.7848/157.7957 157.9857/158.0011
    158.1964/158.2084 158.3736/158.3843 158.5572/158.5687 158.7351/158.7457 158.9124/158.9236 159.0865/159.0969 159.2617/159.2725 159.4369/159.4477
    159.6153/159.6260 159.7992/159.8102 159.9784/159.9893 160.1530/160.1632 160.3362/160.3475 160.5186/160.5353 160.7520/160.7649 160.9480/160.9599
    161.1317/161.1422 161.3104/161.3216 161.4886/161.4993 161.6608/161.6712 161.8410/161.8518 162.0654/162.0814 162.2774/162.2895 162.4564/162.4669
  F3 [162.7036,165.6765) CMD 2.79
    162.8856/162.9000 163.0915/163.1031 163.2743/163.2855 163.4580/163.4691 163.6370/163.6479 163.8207/163.8316 163.9985/164.0097 164.1786/164.1895
    164.3570/164.3683 164.5356/164.5461 164.7130/164.7235 164.9044/164.9165 165.0968/165.1086 165.2764/165.2876 165.4520/165.4626 165.6269/165.6372
  B3 [165.8260,171.6584) CMD 5.48
    166.0392/166.0574 166.2559/166.2679 166.4485/166.4603 166.6275/166.6387 166.8051/166.8166 166.9778/166.9882 167.1529/167.1637 167.3249/167.3354
    167.4993/167.5099 167.6694/167.6797 167.8436/167.8546 168.0141/168.0249 168.1962/168.2070 168.3796/168.3904 168.5561/168.5668 168.7270/168.7374
    168.9169/168.9281 169.0997/169.1107 169.2819/169.2927 169.4566/169.4675 169.6358/169.6465 169.8118/169.8220 170.0163/170.0293 170.2029/170.2142
    170.3820/170.3924 170.5533/170.5638 170.7291/170.7402 170.9072/170.9180 171.0881/171.0989 171.2610/171.2722 171.4374/171.4482 171.6088/171.6189
rank 3 step 11: preload [0,154.3289) step [154.3289,502.7250)
  F0 [154.4598,468.3668) CMD 313.59
    154.8840/154.9260 155.2590/155.2740 155.4866/155.4992 155.6837/155.6954 155.8983/155.9126 156.0987/156.1100 156.2836/156.2948 156.4665/156.4776
    156.6470/156.6579 466.5066/466.5965 467.1109/467.1288 467.4069/467.4225 467.6501/467.6639 467.8884/467.9036 468.1129/468.1248 468.3084/468.3195
  B0 [468.5615,474.6028) CMD 5.67
    468.7669/468.7827 469.0164/469.0313 469.2319/469.2436 469.4205/469.4317 469.6066/469.6173 469.7843/469.7951 469.9672/469.9787 470.1471/470.1584
    470.3293/470.3411 470.5080/470.5195 470.6886/470.6998 470.8654/470.8765 471.0439/471.0547 471.2165/471.2274 471.3956/471.4067 471.5695/471.5805
    471.7483/471.7595 471.9372/471.9495 472.1377/472.1497 472.3185/472.3299 472.5235/472.5349 472.7021/472.7131 472.8819/472.8928 473.0902/473.1036
    473.2838/473.2951 473.4683/473.4795 473.6617/473.6737 473.8412/473.8530 474.0230/474.0342 474.1980/474.2088 474.3774/474.3881 474.5507/474.5617
  F1 [474.8252,477.9246) CMD 2.90
    475.0148/475.0296 475.2303/475.2416 475.4221/475.4338 475.6077/475.6186 475.8093/475.8220 476.0198/476.0316 476.2114/476.2224 476.3918/476.4031
    476.5714/476.5824 476.7519/476.7625 476.9337/476.9651 477.1520/477.1638 477.3325/477.3433 477.5091/477.5195 477.6920/477.7029 477.8729/477.8842
  B1 [478.0838,483.9776) CMD 5.53
    478.2705/478.2853 478.4783/478.4898 478.6778/478.6889 478.8632/478.8746 479.0479/479.0588 479.2259/479.2364 479.4056/479.4160 479.5774/479.5883
    479.7558/479.7667 479.9450/479.9567 480.1319/480.1429 480.3079/480.3190 480.4886/480.4997 480.6621/480.6729 480.8415/480.8524 481.0417/481.0549
    481.2316/481.2425 481.4065/481.4176 481.5856/481.5967 481.7599/481.7708 481.9413/481.9517 482.1155/482.1256 482.2931/482.3041 482.4661/482.4772
    482.6465/482.6576 482.8383/482.8500 483.0171/483.0283 483.1926/483.2037 483.3728/483.3836 483.5491/483.5601 483.7329/483.7444 483.9215/483.9336
  F2 [484.1827,487.2648) CMD 2.90
    484.3930/484.4092 484.6301/484.6424 484.8294/484.8414 485.0446/485.0580 485.2374/485.2487 485.4189/485.4295 485.5983/485.6092 485.7753/485.7858
    485.9527/485.9635 486.1311/486.1419 486.3099/486.3214 486.4903/486.5011 486.6696/486.6804 486.8572/486.8686 487.0373/487.0479 487.2135/487.2243
  B2 [487.4091,493.3581) CMD 5.59
    487.6108/487.6257 487.8315/487.8434 488.0468/488.0582 488.2305/488.2414 488.4113/488.4218 488.5870/488.5986 488.7713/488.7825 488.9670/488.9805
    489.1597/489.1711 489.3385/489.3491 489.5191/489.5299 489.6953/489.7055 489.8738/489.8848 490.0490/490.0599 490.2280/490.2388 490.4026/490.4135
    490.5794/490.5905 490.7632/490.7749 490.9418/490.9521 491.1152/491.1257 491.2949/491.3060 491.4696/491.4799 491.6493/491.6597 491.8305/491.8420
    492.0307/492.0421 492.2057/492.2165 492.3832/492.3940 492.5572/492.5681 492.7365/492.7477 492.9116/492.9227 493.1249/493.1373 493.3046/493.3152
  F3 [493.5684,496.5739) CMD 2.82
    493.7470/493.7619 493.9575/493.9699 494.1456/494.1571 494.3280/494.3388 494.5070/494.5181 494.6949/494.7065 494.8839/494.8951 495.0648/495.0759
    495.2437/495.2546 495.4230/495.4339 495.6041/495.6155 495.7826/495.7935 495.9767/495.9881 496.1583/496.1691 496.3368/496.3481 496.5219/496.5331
  B3 [496.7224,502.5622) CMD 5.49
    496.9009/496.9150 497.1306/497.1437 497.3201/497.3317 497.4984/497.5092 497.6756/497.6861 497.8518/497.8625 498.0335/498.0445 498.2099/498.2209
    498.3893/498.4007 498.5643/498.5747 498.7426/498.7536 498.9153/498.9261 499.0927/499.1036 499.2783/499.2888 499.4574/499.4685 499.6334/499.6446
    499.8115/499.8226 500.0021/500.0135 500.1815/500.1924 500.3562/500.3665 500.5357/500.5464 500.7096/500.7198 500.8868/500.8977 501.0858/501.0977
    501.2732/501.2846 501.4527/501.4638 501.6341/501.6454 501.8093/501.8203 501.9877/501.9985 502.1600/502.1702 502.3377/502.3486 502.5109/502.5212
rank 3 step 12: preload [0,172.6167) step [172.6167,211.7671)
  F0 [172.7568,176.6625) CMD 3.68
    173.2151/173.2584 173.5957/173.6102 173.8220/173.8344 174.0278/174.0395 174.2232/174.2345 174.4152/174.4262 174.6019/174.6133 174.7896/174.8006
    175.1826/175.1999 175.4403/175.4537 175.6509/175.6624 175.8433/175.8547 176.0533/176.0652 176.2441/176.2552 176.4258/176.4365 176.6081/176.6190
  B0 [176.8537,183.0861) CMD 5.86
    177.1576/177.1799 177.4254/177.4392 177.6382/177.6500 177.8287/177.8401 178.0174/178.0286 178.1997/178.2109 178.3825/178.3930 178.5607/178.5712
    178.7419/178.7530 178.9227/178.9335 179.1038/179.1147 179.2940/179.3055 179.4802/179.4915 179.6611/179.6725 179.8428/179.8538 180.0365/180.0485
    180.2248/180.2356 180.3998/180.4105 180.5834/180.5938 180.7593/180.7702 180.9543/180.9658 181.1860/181.1999 181.3866/181.3980 181.5670/181.5786
    181.7766/181.7891 181.9612/181.9727 182.1402/182.1516 182.3159/182.3269 182.4970/182.5079 182.6748/182.6859 182.8567/182.8679 183.0321/183.0432
  F1 [183.3140,186.4654) CMD 2.97
    183.5288/183.5456 183.7682/183.7806 183.9860/183.9983 184.1850/184.1973 184.3746/184.3856 184.5596/184.5702 184.7422/184.7529 184.9252/184.9360
    185.1333/185.1459 185.3232/185.3342 185.5088/185.5198 185.6901/185.7011 185.8712/185.8819 186.0506/186.0613 186.2308/186.2420 186.4137/186.4247
  B1 [186.6326,192.8526) CMD 5.84
    186.8195/186.8339 187.0247/187.0362 187.2115/187.2228 187.4648/187.4792 187.6637/187.6753 187.8432/187.8544 188.0397/188.0517 188.2229/188.2338
    188.5002/188.5165 188.7151/188.7267 188.9032/188.9148 189.1665/189.1813 189.3721/189.3841 189.5577/189.5690 189.7419/189.7531 189.9194/189.9303
    190.1013/190.1122 190.2781/190.2895 190.4592/190.4704 190.6378/190.6484 190.8171/190.8286 190.9926/191.0036 191.1736/191.1845 191.3488/191.3599
    191.5298/191.5409 191.7049/191.7158 191.8831/191.8938 192.0738/192.0863 192.2587/192.2700 192.4384/192.4495 192.6194/192.6307 192.7989/192.8096
  F2 [193.1050,196.1797) CMD 2.88
    193.3207/193.3387 193.5568/193.5691 193.7539/193.7649 193.9383/193.9487 194.1184/194.1288 194.3002/194.3109 194.4795/194.4897 194.6588/194.6696
    194.8384/194.8489 195.0162/195.0271 195.1991/195.2098 195.3807/195.3914 195.5597/195.5700 195.7465/195.7575 195.9271/195.9503 196.1276/196.1386
  B2 [196.3409,202.2036) CMD 5.51
    196.5189/196.5333 196.7196/196.7311 196.9036/196.9145 197.1068/197.1199 197.3030/197.3140 197.4806/197.4912 197.6600/197.6704 197.8366/197.8473
    198.0166/198.0273 198.1917/198.2025 198.3741/198.3854 198.5487/198.5595 198.7268/198.7380 198.9003/198.9111 199.0781/199.0889 199.2499/199.2612
    199.4279/199.4385 199.6171/199.6287 199.7983/199.8096 199.9864/199.9981 200.1737/200.1845 200.3482/200.3591 200.5261/200.5369 200.7006/200.7109
    200.8784/200.8892 201.0728/201.0859 201.2630/201.2739 201.4397/201.4503 201.6190/201.6300 201.7961/201.8066 201.9746/201.9851 202.1528/202.1633
  F3 [202.4142,205.5562) CMD 2.95
    202.6202/202.6366 202.8533/202.8660 203.0534/203.0656 203.2426/203.2539 203.4297/203.4406 203.6168/203.6286 203.7995/203.8109 204.0003/204.0134
    204.1915/204.2026 204.3771/204.3882 204.5598/204.5706 204.7389/204.7494 204.9226/204.9333 205.1257/205.1388 205.3220/205.3329 205.5046/205.5150
  B3 [205.7122,211.5973) CMD 5.53
    205.8930/205.9069 206.0935/206.1057 206.2814/206.2922 206.4593/206.4702 206.6394/206.6500 206.8148/206.8254 206.9948/207.0066 207.1727/207.1834
    207.3521/207.3627 207.5268/207.5377 207.7049/207.7155 207.8796/207.8904 208.0772/208.0891 208.2697/208.2807 208.4659/208.4786 208.6517/208.6629
    208.8326/208.8435 209.0081/209.0190 209.2256/209.2377 209.4058/209.4171 209.5879/209.5992 209.7663/209.7772 209.9482/209.9591 210.1243/210.1354
    210.3053/210.3162 210.4782/210.4893 210.6592/210.6700 210.8337/210.8444 211.0144/211.0248 211.1881/211.1988 211.3673/211.3782 211.5458/211.5567
rank 3 step 13: preload [0,168.9068) step [168.9068,206.9329)
  F0 [169.0638,172.9885) CMD 3.69
    169.4773/169.5178 169.8328/169.8476 170.0511/170.0633 170.2465/170.2578 170.4367/170.4490 170.6273/170.6393 170.8192/170.8308 171.0236/171.0372
    171.2227/171.2339 171.7157/171.7378 171.9692/171.9818 172.1914/172.2044 172.3870/172.3979 172.5714/172.5824 172.7531/172.7635 172.9344/172.9452
  B0 [173.1744,179.0058) CMD 5.47
    173.3783/173.3937 173.6005/173.6124 173.7946/173.8059 173.9746/173.9858 174.1547/174.1660 174.3268/174.3377 174.5033/174.5143 174.6758/174.6868
    174.8510/174.8615 175.0397/175.0513 175.2231/175.2338 175.3950/175.4055 175.5728/175.5841 175.7459/175.7562 175.9347/175.9459 176.1365/176.1486
    176.3228/176.3330 176.4947/176.5049 176.6732/176.6839 176.8481/176.8583 177.0244/177.0351 177.1979/177.2082 177.3758/177.3862 177.5459/177.5559
    177.7193/177.7297 177.8897/177.8996 178.0656/178.0759 178.2382/178.2484 178.4200/178.4307 178.5915/178.6018 178.7671/178.7771 178.9381/178.9617
  F1 [179.2231,182.1893) CMD 2.79
    179.4078/179.4226 179.6105/179.6218 179.7933/179.8040 179.9722/179.9827 180.1825/180.1950 180.3713/180.3820 180.5517/180.5626 180.7304/180.7408
    180.9057/180.9165 181.0803/181.0907 181.2575/181.2687 181.4339/181.4446 181.6101/181.6208 181.7870/181.7974 181.9634/181.9740 182.1389/182.1494
  B1 [182.3439,188.3355) CMD 5.63
    182.5350/182.5507 182.7506/182.7618 182.9402/182.9632 183.1349/183.1460 183.3159/183.3268 183.4882/183.4985 183.6631/183.6731 183.8351/183.8453
    184.0104/184.0206 184.2153/184.2264 184.3949/184.4062 184.5691/184.5796 184.7455/184.7560 184.9198/184.9300 185.0950/185.1053 185.2652/185.2752
    185.4415/185.4520 185.6151/185.6254 185.9086/185.9243 186.1095/186.1205 186.2949/186.3057 186.4710/186.4821 186.6504/186.6606 186.8242/186.8348
    187.0171/187.0284 187.1951/187.2053 187.3716/187.3824 187.5433/187.5538 187.7214/187.7320 187.8940/187.9049 188.0941/188.1063 188.2835/188.2941
  F2 [188.5513,191.5123) CMD 2.78
    188.7328/188.7475 188.9377/188.9486 189.1197/189.1306 189.2969/189.3077 189.4750/189.4851 189.6513/189.6620 189.8288/189.8397 190.0077/190.0185
    190.1867/190.1974 190.3664/190.3770 190.5456/190.5565 190.7234/190.7341 190.9007/190.9114 191.1024/191.1143 191.2844/191.2951 191.4626/191.4730
  B2 [191.6538,197.4689) CMD 5.47
    191.8338/191.8482 192.0615/192.0750 192.2595/192.2701 192.4353/192.4458 192.6105/192.6207 192.7829/192.7931 192.9584/192.9687 193.1294/193.1397
    193.3044/193.3150 193.4758/193.4863 193.6524/193.6630 193.8366/193.8481 194.0169/194.0280 194.1915/194.2021 194.3682/194.3785 194.5395/194.5503
    194.7161/194.7266 194.8937/194.9042 195.0909/195.1027 195.2689/195.2793 195.4480/195.4588 195.6204/195.6310 195.7956/195.8063 195.9698/195.9807
    196.1746/196.1866 196.3563/196.3669 196.5350/196.5458 196.7072/196.7171 196.8841/196.8949 197.0577/197.0685 197.2395/197.2496 197.4167/197.4269
  F3 [197.6727,200.8250) CMD 2.97
    197.8498/197.8642 198.0576/198.0689 198.2383/198.2488 198.4198/198.4305 198.5968/198.6074 198.7783/198.7890 199.0362/199.0502 199.2297/199.2404
    199.4108/199.4213 199.5873/199.5981 199.7665/199.7776 200.0125/200.0276 200.2359/200.2476 200.4192/200.4294 200.5989/200.6092 200.7750/200.7853
  B3 [200.9811,206.7651) CMD 5.44
    201.1542/201.1682 201.3524/201.3639 201.5333/201.5439 201.7078/201.7186 201.8858/201.8966 202.0600/202.0702 202.2366/202.2472 202.4079/202.4181
    202.5857/202.5960 202.7585/202.7686 202.9334/202.9436 203.1283/203.1391 203.3075/203.3180 203.4925/203.5036 203.6732/203.6837 203.8475/203.8580
    204.0263/204.0365 204.2388/204.2502 204.4187/204.4295 204.5939/204.6045 204.7762/204.7867 204.9514/204.9624 205.1281/205.1385 205.3002/205.3107
    205.4789/205.4891 205.6519/205.6627 205.8300/205.8405 206.0032/206.0139 206.1854/206.1956 206.3609/206.3717 206.5405/206.5512 206.7147/206.7255
rank 3 step 14: preload [0,271.1963) step [271.1963,309.9905)
  F0 [271.3283,275.2496) CMD 3.68
    271.7551/271.7996 272.1837/272.2030 272.4250/272.4384 272.6337/272.6455 272.8373/272.8497 273.0379/273.0501 273.2312/273.2435 273.4171/273.4285
    273.5989/273.6106 274.0179/274.0362 274.2472/274.2595 274.4383/274.4496 274.6236/274.6359 274.8237/274.8366 275.0136/275.0249 275.1952/275.2064
  B0 [275.4461,281.4741) CMD 5.66
    275.6622/275.6793 275.9251/275.9423 276.1522/276.1646 276.3418/276.3525 276.5259/276.5370 276.7038/276.7147 276.8844/276.8954 277.0578/277.0682
    277.2523/277.2642 277.4340/277.4446 277.6138/277.6245 277.7876/277.7983 277.9653/277.9765 278.1393/278.1501 278.3150/278.3257 278.4887/278.5000
    278.6662/278.6767 278.8543/278.8668 279.0442/279.0552 279.2188/279.2295 279.3999/279.4115 279.5748/279.5856 279.7536/279.7640 279.9692/279.9851
    280.1766/280.1882 280.3547/280.3663 280.5358/280.5469 280.7113/280.7220 280.8916/280.9028 281.0674/281.0787 281.2488/281.2595 281.4218/281.4325
  F1 [281.7064,284.7981) CMD 2.90
    281.9002/281.9153 282.1098/282.1222 282.2957/282.3070 282.4757/282.4870 282.6556/282.6664 282.8549/282.8669 283.0457/283.0574 283.2316/283.2432
    283.4125/283.4236 283.5905/283.6012 283.7697/283.7808 283.9928/284.0095 284.2011/284.2127 284.3832/284.3950 284.5658/284.5771 284.7464/284.7575
  B1 [284.9739,290.9836) CMD 5.64
    285.1884/285.2047 285.4180/285.4308 285.6203/285.6316 285.8054/285.8165 285.9874/285.9990 286.1637/286.1747 286.3433/286.3548 286.5202/286.5309
    286.7010/286.7123 286.8961/286.9080 287.0836/287.0948 287.2595/287.2710 287.4383/287.4487 287.6111/287.6217 287.7873/287.7983 288.0094/288.0253
    288.2286/288.2405 288.4133/288.4246 288.5936/288.6053 288.7703/288.7812 288.9529/288.9644 289.1301/289.1418 289.3115/289.3231 289.4861/289.4974
    289.6675/289.6796 289.8440/289.8551 290.0238/290.0357 290.1967/290.2073 290.3780/290.3887 290.5538/290.5654 290.7337/290.7450 290.9281/290.9395
  F2 [291.2171,294.2928) CMD 2.89
    291.4043/291.4198 291.6171/291.6288 291.8080/291.8198 292.0427/292.0566 292.2431/292.2551 292.4277/292.4385 292.6094/292.6201 292.7874/292.7985
    292.9665/292.9775 293.1464/293.1573 293.3271/293.3381 293.5086/293.5197 293.6887/293.7005 293.8813/293.8925 294.0616/294.0731 294.2413/294.2522
  B2 [294.4578,300.4718) CMD 5.64
    294.6367/294.6509 294.8521/294.8651 295.0459/295.0570 295.2251/295.2362 295.4066/295.4175 295.5925/295.6037 295.7757/295.7871 295.9934/296.0095
    296.2007/296.2123 296.3808/296.3920 296.5624/296.5736 296.7375/296.7483 296.9198/296.9312 297.0993/297.1101 297.2829/297.2940 297.4599/297.4715
    297.6388/297.6496 297.8225/297.8337 298.0018/298.0127 298.1756/298.1864 298.3569/298.3684 298.5319/298.5426 298.7115/298.7229 298.9036/298.9153
    299.0904/299.1016 299.2681/299.2789 299.4491/299.4606 299.6234/299.6337 299.8036/299.8145 300.0322/300.0483 300.2392/300.2506 300.4175/300.4290
  F3 [300.6881,303.6928) CMD 2.82
    300.8710/300.8860 301.0853/301.0977 301.2724/301.2840 301.4546/301.4658 301.6333/301.6446 301.8206/301.8321 302.0012/302.0124 302.1791/302.1898
    302.3598/302.3709 302.5385/302.5497 302.7228/302.7338 302.9215/302.9335 303.1043/303.1157 303.2828/303.2935 303.4634/303.4737 303.6421/303.6529
  B3 [303.8526,309.8121) CMD 5.59
    304.0799/304.0962 304.2885/304.3005 304.4750/304.4860 304.6534/304.6647 304.8342/304.8448 305.0135/305.0250 305.1956/305.2062 305.3698/305.3806
    305.5506/305.5620 305.7288/305.7398 305.9106/305.9214 306.0851/306.0959 306.2635/306.2743 306.4397/306.4505 306.6177/306.6283 306.8042/306.8160
    306.9880/306.9987 307.1636/307.1745 307.3404/307.3516 307.5154/307.5263 307.6953/307.7065 307.9048/307.9207 308.1254/308.1377 308.3125/308.3238
    308.4982/308.5095 308.6783/308.6895 308.8633/308.8742 309.0416/309.0526 309.2237/309.2353 309.4009/309.4115 309.5833/309.5939 309.7600/309.7711
```

</details>

## D. Qualified H800 selective pilot: original CUDA event intervals

One block per independently launched slot. `preload host ns` is the absolute host bracket. `outside` items give host enter/exit in ns from that bracket's entry, then stream duration in ms; their host ranges are outside all listed attention parents. They have no parent-relative device timestamps. Each parent gives phase, microbatch, host start/stop in ns from that same entry, raw stop in **ms from the CUDA CMD start (0)**, reported CMD duration, and the preload-ready device event's offset from that start. Each CP item is `a/lo/hi/b`: `[a,b)` is an original CMD cut; `[lo,hi]` is the producer-stream bracket from `preload.return` to `copy.ready`. Forward CP items are invocations 0–15, round 0. Backward CP items alternate rounds 0/1 per invocation. `other:a/b` is a real CMD cut with no CP exchange. Take the complement of **all** cuts within `[0,raw)` to read the timed intervals. Host and CUDA domains are not subtracted from each other. Wrapped lines continue the same parent or outside row.

<details><summary>rank 0, slot 03a1d151d220421fa323357662819acb, step 1</summary>

```text
rank 0, slot 03a1d151d220421fa323357662819acb, step 1; preload host ns [6067325928085506,6067326113289513)
outside (ns from preload entry; stream ms):
  190889366/190909105/0.002944 265977274/265991555/0.010976 333199563/338140497/4.944128 400965072/400976388/0.009632
  465523872/469940676/4.418944 530200769/530215393/0.009568 594520226/598709750/4.191584 659747241/663702050/3.955648
  761170214/69839776159/69070.179688 69845585802/74076061807/4230.478027 74079522423/74088573596/9.049408 74094113154/74099502299/1.522304
  74208632866/74211676587/3.046112 74211858510/74214372701/2.517184
forward 0 host 194785912/265305241 raw 70.573410 CMD 69.19 ready -9.607488:
  3.808864/3.895392/3.989312/4.006048 9.236448/9.267936/9.300672/9.311552 13.100896/13.132160/13.174240/13.187104 16.810911/16.843519/16.873280/16.884705
  20.539425/20.569857/20.600256/20.611649 24.379360/24.409697/24.441376/24.453407 29.280640/29.313601/29.353727/29.365185 33.973633/34.049664/34.084190/34.096642
  38.791168/38.824192/38.858944/38.870975 43.976959/44.008640/44.040607/44.052448 48.073151/48.103745/48.134560/48.146049 52.245823/52.279041/52.308929/52.320000
  56.175297/56.206718/56.236385/56.247265 59.887840/59.918369/59.947231/59.964577 63.945633/63.976063/64.005310/64.016960 67.639969/67.670845/67.700157/67.711327
forward 1 host 267537515/332522193 raw 65.042786 CMD 63.76 ready -82.354942:
  1.995680/2.070688/2.152064/2.167744 6.469824/6.501600/6.531776/6.543648 10.258880/10.289664/10.322304/10.333728 15.316320/15.349280/15.384352/15.396800
  19.100672/19.131519/19.161600/19.173376 23.191648/23.221985/23.251776/23.263777 26.914688/26.945503/26.981312/26.992479 30.606239/30.637632/30.669056/30.681055
  34.733311/34.764160/34.794434/34.805695 38.471554/38.504192/38.533409/38.545696 42.725407/42.756031/42.789280/42.801216 46.547134/46.578400/46.608768/46.619362
  50.306271/50.337055/50.367393/50.378754 54.365696/54.396351/54.426624/54.439072 58.110687/58.141632/58.172352/58.184418 62.160160/62.191360/62.222206/62.232769
backward 0 host 338271972/399653846 raw 62.292961 CMD 60.33 ready -153.086334:
  3.033888/3.064704/3.090720/3.102464 4.274720/4.298176/4.318144/4.328192 7.556256/7.586656/7.610880/7.621312 8.447584/8.469952/8.488992/8.498016
  11.225216/11.259232/11.286048/11.298688 12.109920/12.134368/12.153888/12.163200 14.891520/14.922368/14.947200/14.957792 15.770304/15.792608/15.812160/15.822400
  18.559423/18.589600/18.613855/18.625025 19.419905/19.443169/19.462112/19.471552 22.199265/22.229984/22.254721/22.267200 23.058752/23.081951/23.101473/23.110657
  25.836992/25.868641/25.893536/25.904385 26.722080/26.745249/26.764544/26.776129 29.482912/29.516928/29.541088/29.552000 30.403263/30.428864/30.448223/30.458719
  33.161121/33.191391/33.215744/33.226433 34.037407/34.061184/34.082943/34.093407 36.786175/36.815777/36.880638/36.893471 37.721889/37.745377/37.765568/37.775681
  40.469090/40.498528/40.522655/40.533409 41.321568/41.345310/41.364674/41.374176 44.084511/44.113377/44.138977/44.150303 44.956257/44.979969/44.998913/45.009663
  47.727360/47.758465/47.784927/47.795902 48.599873/48.623520/48.643009/48.652927 51.412991/51.442913/51.469566/51.479649 52.413025/52.437183/52.458687/52.468193
  55.186592/55.217281/55.241119/55.252064 56.057758/56.083714/56.102528/56.112576 58.829281/58.859329/58.885506/58.896545 59.686848/59.710430/59.728577/59.738400
forward 2 host 402642552/464604017 raw 62.017406 CMD 60.73 ready -217.461700:
  2.664992/2.729760/2.785696/2.834240 6.883584/6.917504/6.948096/6.959744 10.648256/10.679680/10.710304/10.722048 14.359872/14.392064/14.421664/14.433824
  18.150976/18.183201/18.215584/18.227520 22.016544/22.048191/22.079041/22.090849 25.700512/25.731936/25.761824/25.773312 29.559168/29.590273/29.619808/29.631041
  33.247391/33.280159/33.317886/33.329727 36.943710/36.974560/37.006432/37.017921 40.741119/40.773247/40.804382/40.816002 44.420258/44.450497/44.480671/44.492352
  48.144993/48.177761/48.207199/48.219360 51.838753/51.869793/51.899200/51.910751 55.509857/55.542946/55.573887/55.586334 59.419903/59.450977/59.484287/59.496193
backward 1 host 470059971/528857807 raw 59.737759 CMD 57.79 ready -284.877380:
  2.037856/2.073824/2.101664/2.112992 2.940160/2.962720/2.982752/2.992256 5.671776/5.703040/5.725984/5.738208 6.570272/6.593504/6.612256/6.623168
  9.338976/9.369504/9.395328/9.406368 10.219360/10.242592/10.261600/10.272512 12.992576/13.027136/13.051680/13.064608 13.861472/13.892448/13.912000/13.922912
  16.645216/16.676064/16.700928/16.712831 17.507744/17.530209/17.550465/17.558975 20.272032/20.302849/20.326944/20.338305 21.137440/21.160704/21.180063/21.188608
  23.871361/23.904224/23.927200/23.938240 24.717407/24.740736/24.760576/24.771296 27.469984/27.500608/27.525473/27.536640 28.318945/28.343008/28.363264/28.372608
  31.070080/31.099680/31.123232/31.133760 31.919264/31.944897/31.964479/31.974592 34.663551/34.693665/34.720768/34.731232 35.494209/35.516033/35.535007/35.543743
  38.167168/38.196735/38.221569/38.232063 39.027199/39.050945/39.069153/39.079426 41.747871/41.777985/41.802464/41.813793 42.640961/42.664673/42.686623/42.697502
  45.437634/45.468449/45.493919/45.505344 46.308449/46.332191/46.351871/46.362656 49.023647/49.052994/49.076767/49.087070 49.878239/49.908897/49.929089/49.938560
  52.633793/52.663136/52.688030/52.698303 53.748798/53.774559/53.799423/53.810719 56.527744/56.557442/56.581184/56.591167 57.361633/57.386082/57.406208/57.416576
forward 3 host 531855343/593577846 raw 61.775230 CMD 60.55 ready -346.677948:
  2.232160/2.291904/2.326880/2.342016 6.470368/6.504384/6.535296/6.546624 10.203872/10.235392/10.266656/10.278880 14.164800/14.197248/14.230048/14.241760
  17.902431/17.933376/17.963648/17.975519 21.714081/21.745279/21.775681/21.787169 25.389088/25.420128/25.451967/25.463392 29.107103/29.137823/29.168192/29.179775
  33.003967/33.036255/33.068672/33.080257 36.743458/36.774399/36.808159/36.819584 40.457054/40.488384/40.517952/40.529919 44.179710/44.209728/44.239742/44.250912
  47.877186/47.908417/47.938400/47.950302 51.711296/51.743488/51.774914/51.786625 55.431969/55.462238/55.491039/55.501759 59.177696/59.207840/59.237888/59.258785
backward 2 host 598831164/657842655 raw 59.945759 CMD 58.02 ready -413.647949:
  2.115552/2.146144/2.170816/2.181856 2.993280/3.018272/3.039264/3.048896 5.758176/5.788096/5.811968/5.822944 6.619008/6.642912/6.661760/6.671648
  9.379904/9.411136/9.435648/9.446688 10.239456/10.262624/10.281568/10.291104 12.948672/12.978464/13.001888/13.013824 13.844128/13.868896/13.890400/13.900544
  16.628193/16.658815/16.682816/16.693920 17.493792/17.518751/17.538849/17.549601 20.246752/20.276129/20.301409/20.311905 21.101631/21.134815/21.154913/21.165792
  23.812033/23.841568/23.866144/23.876127 24.651264/24.673887/24.691744/24.701729 27.389791/27.419329/27.442560/27.454559 28.244831/28.268543/28.286655/28.296961
  31.027008/31.056480/31.081984/31.092735 31.909727/31.932096/31.951073/31.961151 34.676319/34.706303/34.731262/34.742111 35.549152/35.572514/35.592354/35.603615
  38.317986/38.347614/38.371807/38.383648 39.180161/39.204224/39.224960/39.235359 41.949055/41.978462/42.002399/42.013088 42.785538/42.808254/42.830143/42.839775
  45.514336/45.545666/45.572514/45.585182 46.368225/46.390816/46.409824/46.419521 49.152512/49.183681/49.212128/49.222527 50.031170/50.054913/50.073792/50.084255
  52.770111/52.799969/52.823711/52.834431 53.949696/53.975872/54.000416/54.011456 56.749439/56.779518/56.803905/56.814785 57.633217/57.656769/57.677631/57.688576
backward 3 host 663819591/722138403 raw 59.255135 CMD 57.36 ready -478.640778:
  1.822528/1.852928/1.876768/1.888032 2.674144/2.698848/2.718240/2.728416 5.409664/5.440576/5.464832/5.475712 6.266912/6.293344/6.311712/6.322080
  9.026176/9.055680/9.079872/9.090848 9.942528/9.966688/9.987008/9.998080 12.711392/12.742080/12.766016/12.776544 13.569600/13.592544/13.610240/13.620608
  16.318304/16.348127/16.373535/16.383488 17.175072/17.197824/17.216543/17.226784 19.922655/19.952385/19.976896/19.987360 20.797407/20.821472/20.840256/20.850689
  23.503073/23.534176/23.558048/23.568544 24.360096/24.385376/24.405279/24.416096 27.122208/27.151615/27.174368/27.186304 27.972639/27.996321/28.015327/28.025215
  30.713057/30.741280/30.765472/30.777023 31.569920/31.593088/31.611551/31.622208 34.309090/34.338528/34.362976/34.372929 35.169247/35.192352/35.211327/35.221600
  37.921825/37.951424/37.975040/37.983967 38.771584/38.796478/38.816673/38.827553 41.563393/41.593151/41.617214/41.626911 42.400352/42.423328/42.441311/42.452030
  45.153599/45.183231/45.206783/45.217026 45.987648/46.010143/46.028641/46.038815 48.834209/48.865311/48.891682/48.902241 49.697567/49.720097/49.739807/49.749695
  52.492897/52.523743/52.549438/52.559711 53.349918/53.372223/53.391422/53.401470 56.070526/56.100098/56.132416/56.143936 56.950657/56.974880/56.994049/57.004608
```

</details>

<details><summary>rank 0, slot 630361cd91524f5289aca72ed41eaa7d, step 1</summary>

```text
rank 0, slot 630361cd91524f5289aca72ed41eaa7d, step 1; preload host ns [6067861365093835,6067861496035180)
outside (ns from preload entry; stream ms):
  133773878/133794297/0.002944 203552755/203566282/0.010816 269703311/273814880/4.114368 337014646/337027036/0.009408
  401861583/404937112/3.077408 467426018/467439549/0.010176 547567293/550681407/3.116544 612425461/615360873/2.935200
  694381793/59290109531/58587.214844 59291215235/62945837491/3654.618164 62949297241/62955832077/6.533664 62958533757/62964395301/1.184128
  63020601852/63022880382/2.283104 63023064376/63024920878/1.858656
forward 0 host 137714954/202878734 raw 65.230942 CMD 63.98 ready -6.797600:
  3.330336/3.401760/3.470528/3.486624 8.384032/8.416864/8.447840/8.459648 12.149888/12.180320/12.213728/12.225952 15.886336/15.918336/15.947840/15.959808
  19.579103/19.609823/19.639393/19.650721 23.526592/23.557823/23.590624/23.602079 27.622561/27.653152/27.686687/27.698656 31.368000/31.399328/31.428320/31.440384
  35.062943/35.093441/35.122337/35.133598 39.197922/39.228191/39.257793/39.269535 42.886658/42.916351/42.946144/42.958050 46.931904/46.967007/46.995937/47.007809
  50.837856/50.868832/50.897442/50.908737 54.552799/54.582912/54.612160/54.623936 58.576385/58.606560/58.635265/58.646305 62.271839/62.301983/62.330017/62.341888
forward 1 host 205060709/269038918 raw 64.036446 CMD 62.81 ready -74.142593:
  1.855936/1.925184/1.957280/1.972000 6.280640/6.310240/6.340576/6.352256 9.980064/10.010432/10.040352/10.051744 14.953664/14.985312/15.019904/15.031872
  18.672705/18.703232/18.732512/18.743999 22.724129/22.754593/22.784224/22.795328 26.409632/26.442335/26.471489/26.483616 30.089985/30.121408/30.151552/30.166336
  34.127071/34.157600/34.187008/34.198177 37.796833/37.828255/37.857121/37.876255 41.995617/42.027264/42.060383/42.071903 45.671776/45.702110/45.733856/45.749058
  49.394402/49.425953/49.455551/49.467327 53.422848/53.453568/53.483936/53.495777 57.153248/57.183998/57.213470/57.225151 61.211327/61.241730/61.270817/61.282303
backward 0 host 273941985/335701416 raw 62.675648 CMD 60.74 ready -143.019104:
  3.036064/3.067808/3.096512/3.107680 4.287424/4.310912/4.331392/4.342272 7.557056/7.587872/7.613728/7.624160 8.481504/8.505536/8.526592/8.536640
  11.298432/11.332704/11.357120/11.368128 12.183936/12.207008/12.226688/12.236384 15.014528/15.044096/15.068000/15.078432 15.874400/15.898944/15.919008/15.929440
  18.656033/18.688929/18.712160/18.722816 19.514879/19.538336/19.557600/19.566816 22.307327/22.341087/22.366272/22.376736 23.173824/23.196417/23.215904/23.225409
  26.012672/26.044031/26.069248/26.080095 26.897921/26.920416/26.940161/26.949856 29.715263/29.745249/29.769217/29.779232 30.584097/30.607073/30.625248/30.636448
  33.362465/33.392895/33.415810/33.426655 34.234432/34.258080/34.278240/34.288448 37.012447/37.043392/37.068382/37.080128 37.909599/37.933056/37.953918/37.963871
  40.701183/40.731873/40.755264/40.765888 41.587646/41.612064/41.633247/41.643230 44.407936/44.439007/44.464287/44.474911 45.297440/45.321121/45.338879/45.349567
  48.089729/48.120609/48.146656/48.157375 48.969566/49.001282/49.026142/49.036575 51.767647/51.797054/51.820961/51.831009 52.646626/52.670689/52.691936/52.702785
  55.453026/55.483170/55.507263/55.517857 56.307678/56.333473/56.352959/56.362240 59.153217/59.183937/59.207233/59.218719 60.044319/60.067936/60.088928/60.099136
forward 2 host 338630617/400817924 raw 62.246113 CMD 61.02 ready -207.714554:
  2.554016/2.619008/2.658400/2.687424 6.979008/7.011712/7.041632/7.053376 10.717984/10.748928/10.779648/10.791328 14.470976/14.502016/14.531936/14.543264
  18.206944/18.238367/18.269184/18.281824 22.086016/22.116705/22.147327/22.159552 25.912001/25.942881/25.972288/25.983969 29.609983/29.640192/29.668545/29.679680
  33.337536/33.368065/33.398655/33.408928 37.029152/37.059967/37.088799/37.100544 40.875488/40.907169/40.938335/40.949440 44.590496/44.620319/44.649761/44.661503
  48.305950/48.339935/48.369247/48.381344 52.000511/52.031521/52.060673/52.072193 55.762081/55.794624/55.823902/55.835648 59.606785/59.637856/59.670338/59.682274
backward 1 host 405060598/466061797 raw 61.921089 CMD 59.94 ready -274.139069:
  2.212224/2.245856/2.272224/2.284480 3.126528/3.151360/3.175968/3.190240 6.007808/6.038720/6.062208/6.073504 6.896064/6.919008/6.939680/6.949152
  9.720512/9.750784/9.774816/9.788128 10.621600/10.644704/10.663584/10.674208 13.417376/13.447392/13.472096/13.482144 14.327296/14.350144/14.370208/14.379584
  17.156416/17.187872/17.213217/17.225504 18.067488/18.096992/18.120064/18.129824 20.979136/21.010689/21.035681/21.047935 21.866049/21.899263/21.919552/21.928928
  24.713375/24.744287/24.769407/24.779873 25.604481/25.627905/25.647232/25.658848 28.468704/28.500929/28.531136/28.541697 29.385471/29.409824/29.431295/29.441984
  32.197502/32.232063/32.256416/32.269470 33.100769/33.124702/33.144928/33.154655 35.957088/35.986591/36.012959/36.022751 36.815166/36.837666/36.856319/36.866047
  39.719551/39.751423/39.776096/39.787743 40.639008/40.664768/40.685726/40.696865 43.479584/43.510143/43.537601/43.547775 44.379711/44.403648/44.424351/44.434464
  47.235935/47.267426/47.293503/47.304737 48.101727/48.125378/48.144863/48.153694 50.929569/50.960255/50.984737/50.995487 51.822655/51.845631/51.867359/51.876385
  54.688866/54.720097/54.745728/54.756767 55.861534/55.886368/55.909695/55.921345 58.680161/58.710720/58.736065/58.745823 59.554943/59.577793/59.597279/59.607105
forward 3 host 469161248/546518109 raw 77.414177 CMD 76.17 ready -338.244873:
  2.208640/2.264960/2.336480/2.359456 6.666304/6.703424/6.733984/6.745952 10.362848/10.393376/10.422720/10.434368 14.204832/14.236224/14.268704/14.280544
  17.915232/17.945856/17.976448/17.987743 21.617088/21.649055/21.678017/21.690559 25.425119/25.456640/25.486143/25.498783 29.203615/29.234560/29.264383/29.277311
  33.155167/33.186081/33.216831/33.228321 36.898785/36.929119/36.958847/36.970081 40.617950/40.648319/40.677761/40.689281 44.312992/44.343201/44.371777/44.383362
  48.006496/48.036961/48.066784/48.078430 67.410370/67.442078/67.473412/67.485184 71.146301/71.177696/71.206947/71.219330 74.810333/74.840958/74.870018/74.882240
backward 2 host 550824881/610508990 raw 60.623039 CMD 58.72 ready -419.897247:
  2.280704/2.312032/2.336896/2.348544 3.192768/3.214688/3.234816/3.244160 6.066688/6.097248/6.122528/6.133344 6.936864/6.959136/6.977184/6.987488
  9.733920/9.763712/9.787264/9.797536 10.587744/10.611360/10.630944/10.641536 13.343744/13.373024/13.395968/13.407616 14.195136/14.216704/14.234752/14.244544
  16.920576/16.950880/16.976225/16.989887 17.797119/17.820704/17.840033/17.850657 20.608641/20.639711/20.666464/20.676865 21.470720/21.494465/21.514273/21.529345
  24.282848/24.313120/24.338177/24.348703 25.134592/25.156799/25.174721/25.185760 27.917728/27.947519/27.970465/27.982080 28.779648/28.802849/28.821793/28.832031
  31.542368/31.571680/31.595615/31.605984 32.405727/32.427872/32.445889/32.456257 35.179264/35.209473/35.233505/35.244385 36.042881/36.065922/36.084320/36.094337
  38.801346/38.830528/38.853920/38.864223 39.673599/39.696609/39.716290/39.726719 42.461601/42.494591/42.518242/42.529728 43.305950/43.329086/43.348095/43.360416
  46.029568/46.063358/46.087646/46.098431 46.891422/46.914207/46.932384/46.942913 49.688095/49.718559/49.743999/49.754017 50.576992/50.600288/50.619743/50.629601
  53.382721/53.412319/53.436352/53.446976 54.567135/54.591808/54.616192/54.627522 57.413120/57.444607/57.468224/57.481503 58.288223/58.312096/58.331871/58.342014
backward 3 host 615477358/674326328 raw 59.787552 CMD 57.89 ready -484.561462:
  1.857824/1.888480/1.912320/1.922912 2.746880/2.770592/2.790432/2.800384 5.519648/5.549728/5.573280/5.583968 6.370528/6.394464/6.413152/6.423616
  9.163296/9.197824/9.221440/9.231648 10.101696/10.127488/10.148160/10.158464 12.909248/12.940192/12.964320/12.975520 13.768384/13.792640/13.810912/13.821344
  16.568289/16.598751/16.622849/16.633087 17.420832/17.443552/17.461985/17.472704 20.187551/20.217920/20.242016/20.252577 21.056768/21.079264/21.097471/21.107328
  23.853632/23.884417/23.909184/23.919168 24.710913/24.732639/24.751328/24.762209 27.484640/27.517376/27.542721/27.553663 28.359648/28.384224/28.406336/28.416672
  31.149857/31.180161/31.203840/31.214464 32.030849/32.053921/32.073406/32.083359 34.772095/34.802273/34.826817/34.836674 35.641537/35.663616/35.682114/35.692032
  38.419903/38.450527/38.474689/38.485760 39.282207/39.304447/39.322689/39.332607 42.059456/42.089439/42.112865/42.122593 42.914368/42.936993/42.957024/42.966881
  45.680351/45.709698/45.732704/45.743458 46.542240/46.566498/46.587296/46.597183 49.321503/49.351456/49.374912/49.385441 50.166336/50.189758/50.208897/50.220097
  52.926975/52.957088/52.980896/52.991360 53.804352/53.826366/53.846241/53.856194 56.570881/56.601215/56.623711/56.635967 57.448448/57.471905/57.494976/57.507614
```

</details>

<details><summary>rank 0, slot 83a3c032bf07480aa047acc55e76f099, step 1</summary>

```text
rank 0, slot 83a3c032bf07480aa047acc55e76f099, step 1; preload host ns [6069642611157884,6069642744171857)
outside (ns from preload entry; stream ms):
  135828695/135854452/0.002976 206379011/206392971/0.011520 273012081/276835516/3.837984 339657780/339670293/0.011392
  405370854/408547561/3.173856 469670416/469683268/0.010144 548144443/551207766/3.065376 613073623/616232622/3.159200
  695544348/57439893243/56735.816406 57441019419/61285123241/3844.100342 61288864827/61296366548/7.499424 61299152626/61305047346/1.243328
  61361260875/61363977090/2.718592 61364170205/61366123852/1.956160
forward 0 host 139705649/205694915 raw 66.051132 CMD 64.80 ready -6.711264:
  3.659008/3.726752/3.808864/3.831616 9.005952/9.039520/9.072032/9.084032 12.819808/12.850560/12.881760/12.893216 16.554976/16.585953/16.615200/16.626593
  20.300097/20.329760/20.359776/20.371168 24.199200/24.230495/24.262848/24.274496 28.265728/28.296064/28.328735/28.339296 32.029282/32.058849/32.088287/32.099937
  35.795391/35.825535/35.854782/35.865791 39.953663/39.983871/40.013214/40.024223 43.671329/43.700703/43.731071/43.741600 47.758175/47.788258/47.817535/47.829376
  51.618111/51.648575/51.676609/51.687489 55.332737/55.362144/55.393120/55.403328 59.398079/59.427521/59.456287/59.467361 63.110943/63.139969/63.169281/63.180225
forward 1 host 207951833/272324475 raw 64.431747 CMD 63.21 ready -74.959938:
  1.968128/2.065152/2.103904/2.119712 6.292768/6.321760/6.349952/6.361312 10.002944/10.033024/10.063104/10.073984 15.048832/15.079744/15.113536/15.125024
  18.803007/18.832960/18.862560/18.873728 22.865152/22.895041/22.924095/22.935167 26.576960/26.607904/26.636671/26.648001 30.306944/30.336576/30.366688/30.377537
  34.331230/34.361279/34.390270/34.401665 38.029919/38.060062/38.087936/38.099777 42.273792/42.304447/42.337440/42.348831 46.002590/46.031391/46.061375/46.071777
  49.738911/49.767616/49.796993/49.807743 53.832031/53.863522/53.894112/53.905216 57.563934/57.594753/57.624031/57.635487 61.620289/61.650784/61.680096/61.691616
backward 0 host 276979945/338328870 raw 62.254528 CMD 60.37 ready -143.983109:
  3.037184/3.067936/3.093856/3.103680 4.327360/4.352064/4.377408/4.390528 7.707840/7.737440/7.761856/7.772032 8.618336/8.641152/8.660064/8.671200
  11.419232/11.452000/11.476800/11.487488 12.330400/12.353568/12.373056/12.383744 15.105792/15.135424/15.160128/15.170144 15.977600/16.000704/16.021120/16.030880
  18.768160/18.797279/18.821695/18.832767 19.621311/19.642656/19.660959/19.670689 22.367680/22.397152/22.420609/22.431616 23.228992/23.251968/23.269983/23.280672
  26.000864/26.030560/26.054016/26.065281 26.865313/26.888865/26.909920/26.920927 29.674080/29.703327/29.727585/29.737791 30.538752/30.561504/30.580128/30.590401
  33.291039/33.321472/33.345215/33.356449 34.173950/34.196991/34.216190/34.226559 36.941216/36.969791/36.993633/37.004448 37.789505/37.812160/37.831329/37.841599
  40.568512/40.597759/40.621922/40.631870 41.418785/41.441406/41.461025/41.471489 44.166687/44.195999/44.220001/44.229473 45.005470/45.028606/45.046432/45.056030
  47.740032/47.769760/47.795616/47.805664 48.610081/48.631809/48.650242/48.660030 51.393375/51.423489/51.447937/51.458496 52.270657/52.294624/52.313824/52.324577
  55.065247/55.094879/55.120354/55.130817 55.966209/55.989601/56.009983/56.019585 58.743393/58.772926/58.797279/58.809406 59.592545/59.615807/59.633793/59.644958
forward 2 host 341408425/404332587 raw 62.989281 CMD 61.74 ready -208.410721:
  2.850912/2.949280/3.000896/3.020064 7.509760/7.540352/7.571008/7.582336 11.276224/11.305408/11.335904/11.346912 15.028512/15.059104/15.088896/15.099872
  18.771135/18.800640/18.831360/18.842848 22.648993/22.678656/22.709663/22.721344 26.397921/26.427776/26.457344/26.468737 30.105024/30.134209/30.162912/30.174047
  33.839008/33.869888/33.900993/33.912735 37.575745/37.606304/37.635551/37.646816 41.491039/41.521954/41.552513/41.564224 45.225376/45.255840/45.284161/45.295902
  48.966591/48.998688/49.027168/49.039455 52.690559/52.721375/52.750431/52.761696 56.400127/56.433247/56.464481/56.476128 60.323647/60.354111/60.386337/60.398079
backward 1 host 408669413/468314669 raw 60.545666 CMD 58.68 ready -275.676453:
  2.256448/2.290144/2.315648/2.325952 3.180320/3.203904/3.225536/3.236800 6.027392/6.057856/6.082752/6.092576 6.904608/6.929184/6.949440/6.959360
  9.706752/9.734880/9.759040/9.768928 10.566560/10.589216/10.607680/10.616992 13.382656/13.411232/13.434976/13.445184 14.239680/14.261856/14.279872/14.289856
  17.034208/17.063776/17.088512/17.098463 17.892481/17.915615/17.933825/17.944544 20.657185/20.685760/20.709503/20.719936 21.516352/21.538624/21.556704/21.566719
  24.282593/24.312384/24.338240/24.348415 25.147072/25.168608/25.185984/25.195776 27.921215/27.952385/27.976255/27.986977 28.801504/28.824032/28.841921/28.851551
  31.569984/31.598560/31.621599/31.631168 32.442337/32.465599/32.485664/32.496288 35.194817/35.226048/35.250942/35.260769 36.043777/36.065472/36.083488/36.093761
  38.820705/38.849697/38.872738/38.883137 39.688351/39.711266/39.728737/39.738785 42.446751/42.476192/42.500767/42.510914 43.319008/43.341503/43.360386/43.370785
  46.089951/46.119583/46.142944/46.154079 46.955711/46.978657/46.996990/47.007038 49.699711/49.728863/49.752064/49.762718 50.548897/50.572479/50.590881/50.600704
  53.310818/53.339970/53.364799/53.375679 54.465473/54.492577/54.519264/54.530594 57.331264/57.360386/57.384865/57.397087 58.208832/58.230976/58.249374/58.259583
forward 3 host 471400558/547097695 raw 75.755165 CMD 74.50 ready -338.410706:
  2.278144/2.361920/2.409664/2.424512 6.773344/6.803552/6.833408/6.845984 10.506208/10.536736/10.565728/10.577664 14.412672/14.445536/14.476992/14.488928
  18.153248/18.184864/18.215073/18.226591 21.914623/21.944351/21.974592/21.986879 25.617825/25.648479/25.678944/25.691999 29.326080/29.355904/29.385281/29.397024
  33.238590/33.270466/33.305984/33.318783 37.030880/37.061089/37.090111/37.101982 40.746368/40.776642/40.805855/40.817631 58.179745/58.209663/58.238750/58.250687
  61.897888/61.929790/61.959137/61.971905 65.737373/65.768448/65.801247/65.814140 69.446144/69.490402/69.520638/69.532990 73.142242/73.171425/73.200706/73.212189
backward 2 host 551331434/611105170 raw 60.682369 CMD 58.81 ready -418.338989:
  2.229696/2.260672/2.283744/2.295456 3.144192/3.167488/3.188544/3.198176 6.000896/6.030080/6.055232/6.064576 6.862656/6.885536/6.903552/6.913696
  9.636416/9.665312/9.689600/9.699232 10.514496/10.537504/10.558080/10.567200 13.255904/13.284544/13.308416/13.318400 14.157632/14.183104/14.205504/14.215168
  16.915808/16.945312/16.968096/16.978945 17.774977/17.797279/17.817984/17.827393 20.539104/20.568064/20.591425/20.601919 21.385664/21.408159/21.426497/21.436064
  24.125919/24.154144/24.178335/24.188704 24.970848/24.992607/25.010880/25.019968 27.908800/27.937952/27.960993/27.971807 28.754047/28.776096/28.795263/28.803871
  31.592512/31.622272/31.649632/31.660255 32.456673/32.479519/32.498016/32.507198 35.217087/35.246975/35.270882/35.281567 36.084290/36.107296/36.125759/36.135937
  38.838818/38.868031/38.895935/38.906879 39.717758/39.741600/39.762047/39.771774 42.508415/42.537663/42.561344/42.572098 43.364735/43.386974/43.406303/43.418270
  46.141697/46.171551/46.196064/46.207809 47.010624/47.033409/47.053665/47.063423 49.786465/49.815456/49.841183/49.851265 50.662239/50.686783/50.706753/50.717567
  53.425632/53.454529/53.477409/53.487648 54.625313/54.649952/54.674686/54.685024 57.417377/57.447071/57.470783/57.481247 58.354656/58.378208/58.398434/58.407681
backward 3 host 616351783/675321882 raw 59.881729 CMD 58.01 ready -483.361603:
  2.058560/2.089280/2.114592/2.125472 2.956384/2.979904/2.999776/3.009344 5.757280/5.787072/5.811520/5.821120 6.620448/6.646848/6.665248/6.676256
  9.425888/9.455360/9.478496/9.488960 10.336160/10.361664/10.384224/10.394304 13.180032/13.209312/13.232736/13.242720 14.010656/14.033024/14.050656/14.060800
  16.767521/16.797119/16.823616/16.833792 17.609695/17.631071/17.650848/17.659201 20.378912/20.408159/20.433151/20.443840 21.264671/21.287041/21.305664/21.315807
  24.001345/24.029984/24.053823/24.064159 24.860512/24.883072/24.902975/24.912928 27.649088/27.679487/27.703136/27.713696 28.490656/28.513920/28.546528/28.557728
  31.284288/31.313313/31.335968/31.346144 32.124512/32.147648/32.167934/32.177505 34.915264/34.944286/34.967999/34.977665 35.772129/35.794334/35.812641/35.822754
  38.546658/38.574879/38.598370/38.608513 39.399136/39.423233/39.443871/39.453823 42.209728/42.239456/42.262657/42.272415 43.059616/43.082623/43.101280/43.110306
  45.838367/45.868000/45.891392/45.901951 46.693375/46.715809/46.734913/46.743969 49.458015/49.487873/49.510880/49.520386 50.313568/50.336384/50.354591/50.365025
  53.091713/53.121441/53.145409/53.155167 53.939522/53.961536/53.981663/53.990849 56.681057/56.710274/56.732288/56.743137 57.539360/57.561790/57.579041/57.592510
```

</details>

<details><summary>rank 0, slot f1b287162fe5436cb62806ce6166cc1c, step 1</summary>

```text
rank 0, slot f1b287162fe5436cb62806ce6166cc1c, step 1; preload host ns [6070162616557948,6070162755429375)
outside (ns from preload entry; stream ms):
  142691967/142711369/0.002976 212985644/213000062/0.011424 279945017/284079092/4.136352 346935675/346947009/0.009312
  413286301/417000428/3.714784 478439927/478453405/0.010656 544140542/547602515/3.464416 609249653/612743444/3.493824
  692011284/58714119632/58013.597656 58715234010/62497246590/3782.008789 62500777099/62509731293/8.949312 62512456681/62518588149/1.455616
  62574689133/62577864700/3.174848 62578034159/62580846695/2.813984
forward 0 host 146602292/212294167 raw 65.751297 CMD 64.51 ready -7.750304:
  3.497856/3.549760/3.613632/3.628768 8.688544/8.719584/8.750848/8.762080 12.509600/12.543136/12.578240/12.591264 16.274303/16.305599/16.335392/16.347712
  20.008673/20.039167/20.068447/20.079489 23.876703/23.909952/23.942911/23.954048 27.974016/28.005184/28.038431/28.049856 31.714785/31.745440/31.775265/31.786880
  35.389183/35.420033/35.449215/35.460415 39.537151/39.567806/39.597759/39.610016 43.266273/43.296703/43.329311/43.340481 47.336704/47.368896/47.400288/47.411617
  51.249119/51.280064/51.309311/51.320961 55.009918/55.040833/55.072449/55.084225 59.096542/59.126846/59.156128/59.167198 62.855808/62.886398/62.915649/62.926655
forward 1 host 214626879/279248032 raw 64.680801 CMD 63.45 ready -75.775230:
  2.125696/2.191264/2.242624/2.257184 6.519296/6.549024/6.578912/6.591296 10.239168/10.270080/10.300864/10.313664 15.316960/15.349120/15.383072/15.395168
  19.058081/19.089697/19.119265/19.130783 23.168097/23.198496/23.230688/23.242176 26.844288/26.874241/26.903936/26.915327 30.588415/30.619553/30.648577/30.660160
  34.698143/34.729183/34.759106/34.770561 38.471584/38.502560/38.532639/38.544640 42.676224/42.706944/42.739136/42.750431 46.387424/46.419071/46.450912/46.461697
  50.088001/50.117920/50.148640/50.159649 54.176193/54.206432/54.237888/54.249504 57.847458/57.877762/57.907455/57.919071 61.865025/61.895294/61.925152/61.936447
backward 0 host 284203974/345605626 raw 62.312702 CMD 60.34 ready -145.350311:
  2.982912/3.013568/3.039872/3.052288 4.251488/4.276320/4.298304/4.308640 7.598976/7.629504/7.655776/7.667776 8.502240/8.529024/8.550944/8.561184
  11.309376/11.343328/11.367808/11.381632 12.211680/12.234912/12.254624/12.264896 15.008512/15.043904/15.072224/15.083776 15.920992/15.944544/15.969696/15.980032
  18.682465/18.713888/18.738976/18.749952 19.545824/19.568672/19.588257/19.598240 22.293921/22.325632/22.350048/22.362047 23.163328/23.186880/23.206593/23.216768
  25.918913/25.952065/25.976831/25.988192 26.793535/26.818209/26.838207/26.848255 29.550337/29.581951/29.605663/29.617056 30.403616/30.428480/30.449440/30.460287
  33.231743/33.261986/33.285217/33.295841 34.078175/34.102463/34.123615/34.133282 36.810112/36.839905/36.864674/36.876320 37.683968/37.706402/37.726048/37.736607
  40.516319/40.547295/40.573120/40.583935 41.398209/41.420895/41.441151/41.450432 44.181023/44.211712/44.236546/44.247009 45.039711/45.063007/45.082561/45.093025
  47.820450/47.852863/47.878178/47.888481 48.691486/48.715298/48.735710/48.746078 51.460735/51.491550/51.517281/51.528641 52.336414/52.362015/52.383648/52.394432
  55.124001/55.154945/55.178848/55.189026 55.999905/56.025215/56.047489/56.057217 58.853409/58.884224/58.908798/58.920769 59.713055/59.736130/59.755424/59.765663
forward 2 host 348622974/412176885 raw 63.613312 CMD 62.15 ready -209.773209:
  2.669280/2.750368/2.820000/2.835872 7.131712/7.164768/7.197120/7.208704 10.873728/10.971520/11.074432/11.088480 14.712256/14.744288/14.775008/14.787008
  18.406528/18.438305/18.468672/18.480352 22.248064/22.282272/22.321089/22.338079 25.983936/26.014496/26.044704/26.058208 29.705889/29.735935/29.766081/29.778528
  33.371456/33.402306/33.431713/33.444191 37.098465/37.128799/37.158463/37.170914 41.000191/41.032192/41.066273/41.077759 44.679329/44.710209/44.740002/44.752514
  48.457760/48.488384/48.517857/48.530655 52.247486/52.277218/52.306911/52.318111 56.104446/56.137791/56.167839/56.180256 60.586079/60.625473/60.669281/60.685726
backward 1 host 417132465/477066684 raw 60.854561 CMD 58.90 ready -278.278015:
  2.255392/2.290240/2.318144/2.328544 3.191136/3.213952/3.232864/3.243328 5.969664/6.000224/6.024608/6.034752 6.869376/6.894016/6.914016/6.925120
  9.738560/9.768736/9.795136/9.806272 10.644672/10.668928/10.689184/10.700896 13.436480/13.466496/13.491488/13.502016 14.300352/14.324352/14.352416/14.362592
  17.086111/17.116096/17.140127/17.151552 17.969215/17.992352/18.012545/18.022144 20.758207/20.787905/20.811808/20.823135 21.624319/21.648161/21.667936/21.678240
  24.432480/24.462112/24.486624/24.499201 25.349249/25.374399/25.394560/25.405985 28.155745/28.185505/28.210592/28.221600 29.017920/29.040928/29.061632/29.071264
  31.804895/31.836288/31.861376/31.873119 32.654846/32.680321/32.698849/32.708992 35.412895/35.442558/35.467457/35.478111 36.272865/36.296288/36.316288/36.325535
  39.055679/39.085697/39.109631/39.120895 39.904064/39.927872/39.946590/39.956577 42.650558/42.679970/42.704800/42.715519 43.511295/43.535679/43.554943/43.565472
  46.271233/46.301727/46.324928/46.336929 47.146912/47.172447/47.192417/47.202686 49.980736/50.010239/50.035999/50.046528 50.853344/50.877823/50.897793/50.907681
  53.624126/53.654495/53.679169/53.690048 54.768833/54.796864/54.823681/54.835072 57.611137/57.643551/57.668961/57.679073 58.476673/58.503586/58.523361/58.532543
forward 3 host 480242072/543163716 raw 62.976639 CMD 61.68 ready -341.393311:
  2.221184/2.286176/2.348576/2.369280 6.740064/6.771904/6.801984/6.814080 10.458560/10.490176/10.520192/10.532192 14.414208/14.447008/14.480128/14.492384
  18.210209/18.241535/18.278879/18.290880 21.937729/21.976929/22.013504/22.028608 25.765472/25.797089/25.827040/25.839008 29.539648/29.572577/29.603041/29.614689
  33.554081/33.585442/33.617474/33.629631 37.440033/37.471809/37.503967/37.516289 41.252480/41.285023/41.318783/41.331039 45.067490/45.097664/45.127361/45.138657
  48.860161/48.891266/48.924225/48.935551 52.782112/52.813728/52.845119/52.856831 56.628990/56.659714/56.689121/56.700958 60.334625/60.366177/60.398209/60.409534
backward 2 host 547729299/607291444 raw 60.486080 CMD 58.54 ready -408.876953:
  2.038432/2.071424/2.096672/2.108288 2.939904/2.962272/2.983648/2.993184 5.778400/5.809696/5.834752/5.844992 6.647616/6.671520/6.690048/6.700832
  9.460992/9.492384/9.517184/9.528160 10.344608/10.368064/10.388608/10.398560 13.119872/13.149888/13.173056/13.182912 13.963072/13.987840/14.007872/14.018880
  16.740671/16.770624/16.794912/16.805664 17.571648/17.594240/17.613567/17.625856 20.362528/20.392927/20.422367/20.433216 21.221632/21.245056/21.263807/21.274113
  24.011999/24.042976/24.067616/24.079201 24.876385/24.899744/24.919456/24.929089 27.627199/27.657185/27.680767/27.690496 28.483936/28.507999/28.529024/28.538752
  31.232321/31.264065/31.288160/31.298304 32.083874/32.107742/32.127838/32.137375 34.826305/34.857121/34.881599/34.893185 35.697952/35.721058/35.739265/35.758430
  38.505569/38.536160/38.560287/38.570686 39.402527/39.425793/39.446274/39.456223 42.213280/42.244545/42.268833/42.280479 43.092705/43.115231/43.135426/43.150143
  45.945312/45.975266/45.998688/46.009602 46.814816/46.839394/46.861023/46.870399 49.632706/49.663746/49.688255/49.698914 50.506367/50.530785/50.551456/50.562016
  53.284096/53.314014/53.337406/53.348129 54.458561/54.485249/54.513920/54.524960 57.305119/57.335838/57.358719/57.369633 58.144382/58.166561/58.184769/58.195423
backward 3 host 612862487/671951275 raw 60.010208 CMD 58.07 ready -474.013947:
  1.874272/1.907904/1.934176/1.945728 2.784192/2.809504/2.830816/2.840992 5.629984/5.661088/5.686624/5.697280 6.498752/6.523904/6.542912/6.553728
  9.276736/9.306848/9.331136/9.341920 10.191808/10.217216/10.239488/10.249856 13.030944/13.061280/13.085056/13.096960 13.896992/13.921120/13.938752/13.949696
  16.664991/16.695488/16.719936/16.731104 17.537151/17.560448/17.580448/17.590303 20.332800/20.363136/20.387648/20.398657 21.182400/21.205791/21.224257/21.234625
  23.964672/23.995008/24.020161/24.031776 24.817856/24.841663/24.861984/24.873217 27.602495/27.634785/27.659712/27.670143 28.492096/28.517088/28.539455/28.549536
  31.279039/31.308865/31.332993/31.343872 32.131649/32.155903/32.177441/32.187454 34.891777/34.921471/34.945953/34.956703 35.743774/35.767967/35.788383/35.799103
  38.562176/38.592384/38.625057/38.635487 39.432480/39.455040/39.473888/39.483807 42.197056/42.227360/42.251392/42.262272 43.069057/43.092480/43.112766/43.121792
  45.829762/45.859200/45.884193/45.894688 46.701057/46.723488/46.742847/46.752575 49.460510/49.490143/49.513920/49.523937 50.317791/50.340961/50.359711/50.369919
  53.121857/53.153503/53.177982/53.188320 54.018658/54.043522/54.066624/54.078049 56.791584/56.822369/56.845055/56.856449 57.647263/57.670464/57.690689/57.700928
```

</details>

<details><summary>rank 3, slot 79ba5c1dc57b4da89ba7c2a84d286da8, step 1</summary>

```text
rank 3, slot 79ba5c1dc57b4da89ba7c2a84d286da8, step 1; preload host ns [26287511958679169,26287512092284736)
outside (ns from preload entry; stream ms):
  140953843/145658283/4.706208 250099214/250114736/0.012416 316160547/320341892/4.183872 399426447/399439904/0.011072
  462315723/465997471/3.683552 547727192/547740972/0.011680 611519392/615537636/4.020032 695193193/695206123/0.010816
  763135516/69065871055/68294.031250 69067085109/73233357775/4166.251465 73237114952/73246400020/9.282400 73249550549/73259533991/5.771712
  73316001169/73319657393/3.655680 73319876520/73322553464/2.679328 73322867612/73325293798/2.428064
forward 0 host 148423998/228381996 raw 80.174500 CMD 74.52 ready -14.680032:
  3.638688/3.740480/3.825504/3.843392 9.703488/9.738656/9.775264/9.789696 14.058496/14.094496/14.129600/14.143360 18.812193/18.849279/18.883265/18.897856
  23.151264/23.185408/23.221184/23.234560 27.705343/27.738752/27.770624/27.784384 31.801504/31.836416/31.868896/31.882496 35.867233/35.904095/35.936382/35.951103
  40.383583/40.420769/40.454113/40.467777 44.438240/44.472607/44.503712/44.517471 48.897537/48.930752/48.962624/48.975903 53.178368/53.214336/53.247616/53.261185
  57.202049/57.235935/57.270111/57.286079 61.689758/61.723457/61.755295/61.768799 65.673630/65.706207/65.738495/65.751587 70.072739/70.106369/70.137726/70.152130
  other:74.548286/76.349953 other:77.178879/78.496864 other:78.729378/79.834755
backward 0 host 250240018/315157501 raw 65.073341 CMD 62.85 ready -116.651970:
  4.727680/4.773696/4.809376/4.824352 5.953664/5.982592/6.006528/6.020608 9.408256/9.445376/9.475936/9.491296 10.426016/10.454624/10.480000/10.494656
  13.380704/13.414720/13.442080/13.455872 14.362912/14.390208/14.415136/14.427520 17.281313/17.314592/17.342815/17.356544 18.278976/18.307297/18.330656/18.343777
  21.120993/21.154272/21.181984/21.196032 22.088575/22.115808/22.138912/22.151232 24.919617/24.952065/24.980480/24.993759 25.887808/25.914751/25.937376/25.949375
  28.747776/28.783264/28.810368/28.823936 29.706976/29.736736/29.760256/29.772800 32.536480/32.569534/32.596031/32.609665 33.510654/33.537247/33.559425/33.571041
  36.322784/36.355873/36.384193/36.397182 37.273857/37.300385/37.322655/37.335262 40.101791/40.135712/40.164288/40.177727 41.042049/41.067490/41.087936/41.100033
  43.851681/43.884449/43.911007/43.924030 44.796001/44.821377/44.843842/44.854847 47.575489/47.607937/47.635010/47.648193 48.534145/48.559486/48.580673/48.593086
  51.322464/51.355778/51.382526/51.396767 52.299839/52.325375/52.346241/52.359039 55.145535/55.179550/55.209698/55.223778 56.127136/56.154465/56.177120/56.190144
  58.946209/58.982334/59.008926/59.022945 59.942337/59.970081/59.992577/60.005630 62.758175/62.790047/62.816513/62.830753 63.715328/63.740864/63.763744/63.775425
forward 1 host 322495514/397783364 raw 75.344032 CMD 68.39 ready -188.913666:
  2.301888/2.399328/2.442208/2.461152 7.398464/7.435968/7.468640/7.482048 11.576800/11.610816/11.642848/11.656544 15.695744/15.730432/15.763872/15.778432
  19.801121/19.835552/19.868992/19.883295 24.565697/24.600128/24.637665/24.651552 28.638880/28.671616/28.703585/28.716864 32.669441/32.702785/32.735134/32.749313
  36.703232/36.736416/36.768478/36.781471 40.689758/40.722366/40.753407/40.766239 44.856640/44.889759/44.923649/44.937057 48.862495/48.895809/48.927902/48.941631
  52.865280/52.899166/52.930847/52.944511 56.849567/56.883392/56.914623/56.928127 60.855679/60.890785/60.922432/60.935616 65.042976/65.075584/65.107552/65.120323
  other:68.494911/70.282845 other:70.989632/72.416222 other:72.644196/75.022110
backward 1 host 399582800/461406062 raw 61.951809 CMD 59.77 ready -266.001404:
  3.105696/3.141536/3.170688/3.184448 4.154272/4.181376/4.203968/4.217440 7.044064/7.076960/7.110080/7.124384 8.007360/8.032736/8.054240/8.067296
  10.805760/10.838880/10.866400/10.881152 11.786432/11.812192/11.834688/11.847200 14.597504/14.630496/14.658464/14.672096 15.585824/15.611872/15.634496/15.647264
  18.404736/18.437344/18.465536/18.480448 19.364449/19.391392/19.413248/19.425856 22.124128/22.156193/22.183552/22.196608 23.064320/23.092096/23.114016/23.125759
  25.844095/25.877439/25.906113/25.920065 26.812384/26.841152/26.862944/26.875521 29.616287/29.654400/29.681185/29.694880 30.592833/30.620447/30.643456/30.657345
  33.356159/33.389439/33.417664/33.431774 34.323135/34.348801/34.369343/34.381599 37.088703/37.121761/37.149185/37.162655 38.068832/38.095680/38.116737/38.128929
  40.871937/40.904545/40.930241/40.943775 41.847679/41.875393/41.897888/41.910400 44.652481/44.684639/44.711006/44.724354 45.585537/45.611423/45.631935/45.644482
  48.362431/48.394562/48.421024/48.434208 49.331455/49.356895/49.377953/49.389729 52.091648/52.127422/52.156097/52.169888 53.057697/53.083809/53.108318/53.122814
  55.890079/55.923775/55.951969/55.966049 56.856194/56.882175/56.903969/56.916672 59.652576/59.685631/59.711552/59.725922 60.612766/60.639008/60.660706/60.672192
forward 2 host 468024492/545932187 raw 77.961792 CMD 71.97 ready -334.444092:
  2.722144/2.796800/2.845600/2.863584 7.744320/7.777856/7.811104/7.825088 11.907264/11.941408/11.975296/11.988896 16.004896/16.039553/16.071680/16.085728
  23.402945/23.436289/23.470655/23.486273 27.786528/27.820255/27.854431/27.868383 31.890400/31.926592/31.959520/31.972927 35.971905/36.007584/36.041248/36.056576
  40.062847/40.097408/40.132801/40.146431 44.132030/44.167297/44.199295/44.212929 48.339840/48.373920/48.410625/48.423840 52.350239/52.382977/52.414497/52.428001
  56.363106/56.398720/56.430466/56.445824 60.390690/60.423264/60.454880/60.468258 64.426270/64.458878/64.489822/64.504799 68.597443/68.629822/68.661346/68.674561
  other:72.076637/73.929665 other:74.618942/76.030685 other:76.265373/77.637604
backward 2 host 547883518/610514846 raw 62.779137 CMD 60.55 ready -414.302826:
  3.233024/3.269504/3.300672/3.314944 4.284832/4.314304/4.337248/4.350304 7.251296/7.286208/7.317120/7.332064 8.267936/8.295296/8.325120/8.338848
  11.129664/11.162336/11.190816/11.204608 12.093568/12.118976/12.144320/12.156704 14.926208/14.959232/14.987040/15.001312 15.908864/15.935520/15.960576/15.973824
  18.773184/18.808128/18.836704/18.850657 19.752640/19.780832/19.803680/19.816641 22.607649/22.641760/22.669279/22.684320 23.574368/23.602177/23.625536/23.638720
  26.433151/26.466240/26.492800/26.506241 27.380993/27.407425/27.430113/27.441919 30.201216/30.233824/30.262016/30.275904 31.151585/31.178305/31.200577/31.212671
  34.004738/34.037151/34.066654/34.080063 34.960354/34.987583/35.009762/35.021954 37.768929/37.802719/37.830177/37.843361 38.717953/38.742271/38.763744/38.775391
  41.454754/41.504543/41.531647/41.546177 42.463490/42.492126/42.514816/42.527294 45.304096/45.338463/45.366623/45.380672 46.283394/46.310432/46.330849/46.343426
  49.086143/49.119328/49.145023/49.158623 50.056671/50.083298/50.104511/50.117409 52.818878/52.851936/52.878654/52.892159 53.791870/53.817535/53.840862/53.853058
  56.603745/56.637440/56.664288/56.677536 57.598911/57.625439/57.647362/57.659679 60.410271/60.443199/60.469250/60.483776 61.365631/61.392769/61.415745/61.428703
forward 3 host 617642222/693513822 raw 75.927139 CMD 69.96 ready -484.062103:
  2.660832/2.722304/2.784128/2.810240 7.601440/7.635968/7.667840/7.682304 11.791104/11.826432/11.859520/11.873120 15.919552/15.955136/15.987744/16.002337
  19.975649/20.008480/20.041985/20.055616 24.187712/24.220768/24.256033/24.269377 28.224417/28.257919/28.290527/28.304865 32.267712/32.301502/32.333855/32.348480
  36.306049/36.340961/36.372799/36.386593 40.449089/40.485088/40.517406/40.531361 46.485374/46.521343/46.554047/46.568066 50.513889/50.546528/50.578175/50.593216
  54.518177/54.551071/54.582623/54.595905 58.475071/58.507359/58.538559/58.551647 62.484257/62.517090/62.550655/62.565121 66.650978/66.684097/66.715843/66.728706
  other:70.075905/72.021309 other:72.707329/74.083199 other:74.320190/75.608322
backward 3 host 695351244/757172038 raw 61.962624 CMD 59.74 ready -561.771057:
  3.106976/3.141920/3.170176/3.184224 4.114656/4.139840/4.160736/4.174016 6.938080/6.972384/6.999296/7.015296 7.936736/7.964704/7.987936/8.001888
  10.819584/10.852672/10.881696/10.895520 11.792800/11.818976/11.848608/11.862624 14.628192/14.661248/14.690272/14.704000 15.595072/15.621696/15.643296/15.656160
  18.381439/18.415264/18.443359/18.457567 19.346815/19.372864/19.395073/19.405952 22.158112/22.192575/22.221697/22.236095 23.136288/23.163937/23.185152/23.197760
  25.930689/25.963648/25.992800/26.021791 26.915487/26.943680/26.966112/26.979040 29.688288/29.725985/29.751968/29.766144 30.641024/30.668320/30.688671/30.700512
  33.386398/33.419842/33.446590/33.460609 34.339233/34.364513/34.385887/34.396065 37.138561/37.172382/37.202686/37.217026 38.115200/38.141762/38.163200/38.176384
  40.898273/40.931583/40.958176/40.972862 41.850433/41.876511/41.898209/41.910976 44.642593/44.680672/44.710400/44.725407 45.599777/45.629055/45.649151/45.661152
  48.362816/48.397919/48.425598/48.440224 49.322208/49.347328/49.368446/49.380703 52.121025/52.153889/52.180641/52.195553 53.086559/53.112991/53.133022/53.146015
  55.894753/55.929344/55.955616/55.970207 56.867775/56.897312/56.919266/56.933376 59.664062/59.696510/59.723839/59.739552 60.609535/60.636738/60.657921/60.669472
```

</details>

<details><summary>rank 3, slot 216ec4622132477ea72b39922d2cf35c, step 1</summary>

```text
rank 3, slot 216ec4622132477ea72b39922d2cf35c, step 1; preload host ns [26288075966387891,26288076101186714)
outside (ns from preload entry; stream ms):
  141501574/148284664/6.783904 249853497/249868636/0.012320 312758481/316429516/3.671808 392730932/392744382/0.010944
  453486199/456705058/3.221536 533252506/533266422/0.011680 594964371/598109939/3.147328 676740883/676753961/0.011168
  742835951/64379629476/63628.070312 64380795253/68604188571/4223.374023 68607886440/68614834336/6.945408 68618017888/68623533634/1.287584
  68679999184/68682688889/2.689792 68682905163/68685253330/2.352064 68685580086/68687500309/1.922912
forward 0 host 150793813/228342918 raw 77.599586 CMD 72.85 ready -16.020927:
  3.570816/3.628352/3.700736/3.745408 9.265376/9.300288/9.333088/9.347744 13.399232/13.433344/13.464544/13.478176 17.865696/17.900192/17.932192/17.945791
  22.100479/22.134399/22.169279/22.182367 26.586880/26.620319/26.653088/26.666496 30.616032/30.648256/30.681536/30.694080 34.610817/34.644737/34.675617/34.688961
  39.006081/39.041439/39.074913/39.088127 43.002174/43.036545/43.069088/43.082367 47.381214/47.414818/47.446880/47.460320 51.595490/51.628258/51.659294/51.672161
  55.587841/55.621216/55.652702/55.665791 59.994785/60.028385/60.060478/60.073856 64.015106/64.048546/64.080605/64.093948 68.395744/68.429054/68.460899/68.474045
  other:72.844925/74.278145 other:75.080994/76.127907 other:76.360832/77.265251
backward 0 host 249974493/311825954 raw 61.984993 CMD 59.84 ready -115.196861:
  4.072096/4.114752/4.147136/4.159744 5.194368/5.221856/5.242016/5.256032 8.426176/8.461088/8.490048/8.504096 9.407520/9.435520/9.463488/9.477824
  12.253024/12.286176/12.313440/12.327040 13.216416/13.242016/13.263712/13.276448 15.978080/16.011232/16.038015/16.050337 16.915009/16.942495/16.964479/16.977345
  19.622528/19.654753/19.692640/19.706528 20.564800/20.590080/20.610432/20.622400 23.298431/23.330751/23.358591/23.371424 24.250463/24.276320/24.297953/24.310528
  26.963425/26.996096/27.021791/27.036257 27.912607/27.937536/27.958529/27.971296 30.621824/30.654465/30.680288/30.694656 31.546848/31.573313/31.594816/31.606016
  34.248703/34.281185/34.307617/34.320065 35.174686/35.199039/35.218433/35.230175 37.896065/37.929024/37.955585/37.970047 38.830338/38.856319/38.875328/38.887680
  41.580894/41.614784/41.639488/41.653343 42.510048/42.536865/42.558174/42.570786 45.237122/45.270721/45.296478/45.309631 46.155296/46.184383/46.204929/46.217342
  48.896606/48.928703/48.954529/48.967422 49.818336/49.843105/49.862785/49.874336 52.493694/52.525631/52.552734/52.565823 53.425182/53.451809/53.471394/53.483871
  56.121311/56.156704/56.182274/56.196735 57.055809/57.081089/57.101215/57.113632 59.736607/59.768543/59.793663/59.807938 60.673374/60.698879/60.718594/60.729023
forward 1 host 318431106/391189703 raw 72.810371 CMD 67.78 ready -183.655930:
  2.215040/2.266112/2.326208/2.342848 7.302176/7.337024/7.369984/7.384032 11.400128/11.433632/11.465792/11.479104 15.423680/15.458944/15.491904/15.505536
  19.443008/19.477760/19.509472/19.523584 24.086081/24.121183/24.157120/24.170591 28.089121/28.121696/28.153215/28.167521 32.105633/32.138657/32.170273/32.184128
  36.134144/36.169151/36.201248/36.215488 40.121471/40.154785/40.186722/40.199966 44.289631/44.322720/44.355968/44.369888 48.285664/48.318336/48.352287/48.366177
  52.275681/52.309826/52.340801/52.353790 56.302559/56.339424/56.371265/56.384094 60.280991/60.314590/60.346241/60.360226 64.458557/64.491745/64.522911/64.536674
  other:67.882622/69.326340 other:69.998947/71.184608 other:71.437599/72.507805
backward 1 host 392878620/452628307 raw 59.859871 CMD 57.74 ready -258.104919:
  2.981504/3.019232/3.048032/3.062432 3.968512/3.993824/4.013344/4.026016 6.727872/6.759872/6.785408/6.798880 7.672864/7.698816/7.721056/7.733920
  10.374528/10.411360/10.435936/10.448672 11.324992/11.351104/11.371584/11.384768 14.053472/14.086240/14.112512/14.126080 14.997216/15.024288/15.045792/15.057824
  17.736256/17.768127/17.797600/17.811712 18.666559/18.693344/18.714912/18.726976 21.330591/21.362080/21.388224/21.402241 22.258720/22.283360/22.304096/22.314913
  24.922112/24.957344/24.982559/24.995392 25.861183/25.889536/25.909344/25.921280 28.514721/28.546848/28.572895/28.586847 29.468351/29.494816/29.515871/29.528225
  32.192638/32.224384/32.251488/32.264832 33.115520/33.140415/33.159649/33.171551 35.773727/35.805119/35.832382/35.845375 36.700287/36.724770/36.745407/36.756321
  39.409920/39.441666/39.466881/39.479679 40.351521/40.377472/40.397503/40.409695 43.048962/43.082111/43.107296/43.120289 43.983295/44.009312/44.031616/44.042625
  46.652832/46.689407/46.716480/46.729534 47.593121/47.618015/47.638271/47.650112 50.279167/50.315136/50.342304/50.356384 51.232735/51.258335/51.279263/51.290688
  53.946495/53.978401/54.006241/54.019360 54.891487/54.922272/54.945023/54.958080 57.649632/57.681057/57.707008/57.720833 58.581249/58.607742/58.627903/58.639969
forward 2 host 458762507/531607874 raw 72.903969 CMD 68.24 ready -323.981659:
  2.687552/2.737568/2.808832/2.824512 7.812640/7.845984/7.878816/7.892064 11.833216/11.867648/11.899424/11.912512 15.890976/15.925056/15.956288/15.969728
  19.850048/19.884480/19.917088/19.931135 24.058687/24.092384/24.126783/24.140480 28.055168/28.087936/28.119841/28.133345 32.083553/32.119072/32.152287/32.166271
  36.152321/36.186562/36.218529/36.231838 40.252575/40.285793/40.319103/40.332542 44.480831/44.514687/44.546143/44.559616 48.549759/48.585182/48.618496/48.632351
  52.591518/52.625439/52.656639/52.669952 56.621216/56.654690/56.686241/56.699425 60.659138/60.693279/60.724960/60.737919 64.878784/64.912285/64.944771/64.958206
  other:68.334946/69.640221 other:70.325340/71.393700 other:71.628189/72.585983
backward 2 host 533400973/594056660 raw 60.788128 CMD 58.64 ready -398.626709:
  3.130368/3.164768/3.193504/3.207712 4.159136/4.185984/4.208224/4.221888 7.015360/7.048064/7.074016/7.088000 7.979264/8.005984/8.030208/8.043456
  10.757664/10.791296/10.816736/10.830560 11.712480/11.740800/11.762816/11.775392 14.456512/14.489408/14.519552/14.533376 15.419392/15.445280/15.468288/15.480384
  18.180256/18.212929/18.238913/18.252352 19.138081/19.164097/19.185696/19.197376 21.857985/21.889984/21.915392/21.927967 22.792704/22.818239/22.838272/22.850752
  25.492161/25.525152/25.552608/25.565569 26.433439/26.459007/26.480768/26.491425 29.192480/29.225121/29.251871/29.265951 30.137184/30.163200/30.184223/30.194977
  32.856705/32.889088/32.916286/32.929474 33.797791/33.824127/33.844448/33.856991 36.531967/36.565311/36.592415/36.607487 37.482910/37.509502/37.530720/37.542591
  40.236320/40.283680/40.310303/40.323360 41.216385/41.243614/41.264606/41.276001 43.916512/43.948994/43.977951/43.990944 44.877087/44.904194/44.926624/44.937855
  47.557858/47.593472/47.619202/47.632992 48.504223/48.529663/48.549377/48.560833 51.184673/51.216991/51.241344/51.254913 52.145824/52.172417/52.195263/52.207970
  54.881184/54.913567/54.939072/54.952065 55.816158/55.843487/55.864735/55.875774 58.535648/58.568352/58.593311/58.607616 59.455330/59.481056/59.501312/59.513119
forward 3 host 600166069/675112751 raw 74.997757 CMD 70.13 ready -465.392456:
  2.856448/2.950816/3.024704/3.059552 7.763712/7.797504/7.829728/7.843808 11.849184/11.884288/11.916192/11.929248 15.892416/15.927488/15.960416/15.974560
  19.930817/19.964031/19.996223/20.010143 24.174335/24.210527/24.244896/24.258560 28.228767/28.264576/28.297279/28.311104 32.336704/32.370174/32.402622/32.416065
  36.378338/36.411518/36.445183/36.459679 40.433922/40.467777/40.501022/40.515968 46.497120/46.531361/46.567966/46.584030 50.587231/50.620770/50.653057/50.666431
  54.637890/54.671871/54.703968/54.717697 58.665535/58.699104/58.730785/58.743999 62.666622/62.700417/62.732414/62.745953 66.868675/66.903297/66.934814/66.948227
  other:70.310883/71.653725 other:72.326050/73.443710 other:73.696671/74.687843
backward 3 host 676887317/736952928 raw 60.135296 CMD 58.04 ready -542.114563:
  2.951968/2.984608/3.011936/3.025248 3.929792/3.954816/3.974816/3.986240 6.678912/6.711200/6.736800/6.750432 7.614944/7.641536/7.663392/7.676384
  10.412416/10.444608/10.472288/10.484384 11.353984/11.379808/11.401376/11.414400 14.046848/14.078016/14.105280/14.119104 14.969504/14.994272/15.015264/15.026944
  17.682625/17.714239/17.740513/17.754433 18.621504/18.647200/18.668640/18.679775 21.362753/21.399103/21.426529/21.440096 22.311905/22.338177/22.360128/22.372192
  25.035904/25.068384/25.094336/25.107296 25.970816/25.995392/26.015680/26.026815 28.618719/28.651936/28.679136/28.692320 29.580671/29.606497/29.626848/29.639168
  32.286880/32.319038/32.346336/32.358238 33.273632/33.300800/33.324448/33.336895 36.003296/36.036255/36.061890/36.075134 36.948223/36.974495/36.996414/37.008896
  39.654400/39.686527/39.712158/39.724991 40.573406/40.599682/40.621086/40.632832 43.266850/43.299042/43.327297/43.339775 44.188450/44.213505/44.232609/44.244225
  46.926559/46.958366/46.984161/46.996799 47.870815/47.896290/47.917023/47.929184 50.602943/50.635265/50.662880/50.675137 51.553345/51.578945/51.598305/51.610527
  54.277439/54.310368/54.335583/54.349056 55.207905/55.234463/55.255615/55.269249 57.928608/57.960480/57.985313/57.999039 58.872353/58.897663/58.918270/58.930080
```

</details>

<details><summary>rank 3, slot 15cd1521706b43cf8bf74b2f81b8d112, step 1</summary>

```text
rank 3, slot 15cd1521706b43cf8bf74b2f81b8d112, step 1; preload host ns [26290012258754159,26290012404299238)
outside (ns from preload entry; stream ms):
  152359456/156759003/4.402336 261010317/261025221/0.012448 324771310/328335626/3.565184 404840360/404853682/0.010880
  466290474/469731681/3.443232 547348738/547362268/0.011872 609565411/612746035/3.182016 694669940/694683627/0.012128
  762210571/66317383062/65546.453125 66318606105/70562245816/4243.615234 70566123578/70573908942/7.784672 70577161015/70582610036/1.223104
  70639110943/70641585606/2.475712 70641805478/70643680188/1.875104 70644003688/70645871834/1.869376
forward 0 host 159416724/239078322 raw 79.713020 CMD 74.59 ready -13.893280:
  3.815168/3.888096/3.960416/3.977856 9.838048/9.889056/9.924928/9.940000 14.064416/14.098624/14.133248/14.146208 18.683872/18.720352/18.754528/18.768736
  22.995264/23.030848/23.067488/23.082144 27.552799/27.586847/27.619007/27.633247 31.618752/31.654655/31.687489/31.701088 35.666401/35.701633/35.734016/35.747585
  40.193314/40.228958/40.263264/40.276447 44.211617/44.246338/44.279778/44.293152 48.685600/48.721474/48.754879/48.767647 52.943264/52.980450/53.013153/53.026623
  57.006016/57.041023/57.073601/57.087391 61.503296/61.536255/61.571873/61.585983 65.510818/65.544380/65.577278/65.591614 69.950432/69.985184/70.018814/70.031967
  other:74.539261/76.062462 other:76.919266/78.184288 other:78.416573/79.335297
backward 0 host 261142709/323760111 raw 62.754753 CMD 60.56 ready -115.612061:
  4.376352/4.419104/4.451520/4.466272 5.556288/5.584096/5.605376/5.618784 8.905568/8.941120/8.970368/8.984640 9.891872/9.923040/9.950144/9.964160
  12.758080/12.791328/12.817504/12.831712 13.734400/13.760672/13.782688/13.794752 16.522272/16.555201/16.582848/16.596001 17.467585/17.494207/17.516928/17.529856
  20.176928/20.209345/20.236288/20.249727 21.091520/21.117056/21.140961/21.152544 23.765568/23.798529/23.824863/23.838560 24.728001/24.754145/24.776640/24.788864
  27.449568/27.483135/27.509056/27.522655 28.405121/28.431904/28.454464/28.466721 31.134369/31.166977/31.192448/31.206432 32.089409/32.115746/32.152096/32.166016
  34.820129/34.852737/34.880512/34.894016 35.738976/35.763168/35.783455/35.794559 38.455936/38.489056/38.516254/38.530689 39.396416/39.422081/39.442272/39.454689
  42.129726/42.163391/42.188866/42.203136 43.060162/43.086720/43.107937/43.121056 45.798206/45.833088/45.859936/45.873375 46.738304/46.763744/46.785217/46.796062
  49.475487/49.508511/49.538689/49.553055 50.427200/50.454399/50.475521/50.487553 53.184895/53.219231/53.245823/53.259838 54.114944/54.139999/54.160320/54.172798
  56.824257/56.857441/56.885246/56.898464 57.759937/57.784607/57.805950/57.817024 60.497536/60.530304/60.557281/60.572254 61.451008/61.477951/61.498783/61.511070
forward 1 host 330351502/403196806 raw 72.896896 CMD 67.86 ready -184.826691:
  2.288416/2.352288/2.396736/2.413568 7.425408/7.460576/7.493376/7.507392 11.572864/11.606880/11.639712/11.654048 15.665504/15.700672/15.733344/15.747712
  19.698561/19.732576/19.764511/19.778240 24.372736/24.407776/24.444704/24.457537 28.390720/28.424671/28.457249/28.471457 32.391392/32.425087/32.457600/32.471394
  36.374912/36.409569/36.441120/36.453663 40.380768/40.415936/40.448097/40.461151 44.535297/44.569633/44.602913/44.616638 48.518047/48.552353/48.583424/48.597183
  52.483521/52.517246/52.549377/52.562561 56.421726/56.456417/56.487617/56.500607 60.374016/60.409729/60.442337/60.455647 64.560638/64.593918/64.625183/64.637794
  other:67.979134/69.320511 other:69.994049/71.291901 other:71.522781/72.585793
backward 1 host 404986927/465305293 raw 60.458401 CMD 58.34 ready -259.462524:
  2.967328/3.000672/3.027552/3.041984 3.978272/4.004544/4.025184/4.037664 6.788640/6.821056/6.847264/6.861504 7.725120/7.751744/7.775584/7.787584
  10.455776/10.489184/10.514816/10.528064 11.399968/11.426240/11.447680/11.459744 14.123616/14.156096/14.182560/14.195712 15.057600/15.083168/15.102720/15.114112
  17.778015/17.810528/17.837055/17.850241 18.718592/18.745728/18.767391/18.779232 21.428703/21.460480/21.486977/21.506720 22.383808/22.409311/22.429152/22.441343
  25.129663/25.161888/25.190048/25.202272 26.071457/26.097729/26.119295/26.131489 28.802912/28.834944/28.860577/28.873695 29.739391/29.765120/29.784191/29.796415
  32.471104/32.503872/32.531712/32.545055 33.409824/33.435295/33.455807/33.467682 36.132095/36.167648/36.194050/36.207489 37.088383/37.113632/37.135426/37.146111
  39.768894/39.801537/39.828671/39.842274 40.713791/40.738880/40.759682/40.771072 43.456799/43.490593/43.517216/43.530304 44.417408/44.443905/44.465954/44.477375
  47.146465/47.179871/47.206337/47.219616 48.090271/48.116287/48.137695/48.148895 50.817280/50.853790/50.880543/50.894367 51.760223/51.786465/51.807873/51.819424
  54.515518/54.549438/54.578850/54.591778 55.463745/55.490528/55.511806/55.523167 58.175938/58.208736/58.235039/58.251648 59.116447/59.141121/59.161598/59.171646
forward 2 host 471793506/545673245 raw 73.933983 CMD 68.39 ready -326.267609:
  2.720096/2.783328/2.838560/2.878656 7.747264/7.782560/7.816608/7.830272 12.027296/12.061632/12.093760/12.107008 16.176640/16.212671/16.245983/16.259359
  20.289185/20.324703/20.358463/20.375809 24.617887/24.653313/24.687872/24.700800 28.666431/28.699871/28.732288/28.745407 32.710880/32.750786/32.783360/32.797344
  36.742847/36.777569/36.810303/36.823872 40.779938/40.813698/40.845310/40.858433 44.967072/45.003647/45.036449/45.049759 49.003231/49.037086/49.069633/49.082722
  52.993439/53.027870/53.060001/53.073826 56.977600/57.011871/57.044319/57.057983 60.951744/60.985088/61.017727/61.030495 65.090813/65.123970/65.156258/65.169983
  other:68.531746/70.491074 other:71.187614/72.199364 other:72.425308/73.623421
backward 2 host 547507760/608550324 raw 61.181313 CMD 59.00 ready -401.983368:
  3.026176/3.062816/3.092128/3.106112 4.056864/4.084256/4.109728/4.122112 6.944224/6.977472/7.003520/7.018432 7.896832/7.922496/7.947040/7.958848
  10.662176/10.693568/10.720160/10.733312 11.602176/11.627040/11.649728/11.661856 14.370656/14.404384/14.435808/14.449440 15.335488/15.362624/15.386496/15.398400
  18.096289/18.129856/18.157888/18.171583 19.031361/19.058399/19.078913/19.091265 21.761696/21.806305/21.833504/21.846399 22.722944/22.747744/22.768320/22.779232
  25.464417/25.497824/25.525024/25.537952 26.428513/26.454975/26.476608/26.487553 29.161633/29.195295/29.221825/29.235872 30.108671/30.135744/30.158144/30.169888
  32.861313/32.893951/32.921410/32.935230 33.827328/33.853729/33.874817/33.887074 36.575455/36.609024/36.635391/36.648384 37.530750/37.558018/37.579842/37.592770
  40.315903/40.348736/40.374622/40.387936 41.269791/41.295841/41.318272/41.329952 43.998302/44.031521/44.058208/44.072159 44.931297/44.957119/44.978401/44.990337
  47.705826/47.742783/47.769730/47.783520 48.671841/48.697502/48.718304/48.730946 51.431297/51.465824/51.491680/51.504959 52.390785/52.416897/52.438526/52.451073
  55.159870/55.193729/55.220257/55.233986 56.095425/56.123840/56.145599/56.158337 58.869858/58.903072/58.936127/58.951008 59.819614/59.847233/59.870049/59.883392
forward 3 host 614881201/692896057 raw 78.077469 CMD 72.81 ready -469.350037:
  2.813536/2.880736/2.954368/2.972768 7.858688/7.893632/7.926944/7.940992 12.043328/12.078752/12.113760/12.128096 16.147167/16.182816/16.216064/16.230240
  20.284639/20.320032/20.357471/20.372225 24.554337/24.588833/24.626656/24.641121 28.652449/28.687168/28.721312/28.734943 33.661343/33.697472/33.734497/33.748352
  37.888832/37.927040/37.962719/37.977791 42.109375/42.143456/42.179295/42.193729 48.672703/48.707649/48.743874/48.757854 52.803806/52.837952/52.872799/52.886753
  56.900097/56.935360/56.970081/56.983776 61.017857/61.052959/61.086239/61.099712 65.120384/65.154846/65.188385/65.201248 69.408768/69.443108/69.477119/69.491165
  other:72.947006/74.634689 other:75.359299/76.501602 other:76.742081/77.755615
backward 3 host 694834220/756189295 raw 61.508034 CMD 59.33 ready -549.309387:
  3.236672/3.272064/3.303488/3.317536 4.274784/4.301472/4.324416/4.337760 7.169376/7.204096/7.233216/7.247904 8.144384/8.172288/8.198368/8.210976
  10.982560/11.015456/11.044512/11.058624 11.919968/11.944768/11.967776/11.979776 14.684256/14.717600/14.745440/14.758496 15.657248/15.686144/15.707936/15.720320
  18.417631/18.465664/18.493568/18.509056 19.398975/19.427233/19.448832/19.460224 22.150976/22.184353/22.211296/22.225216 23.138657/23.166241/23.190144/23.202496
  25.920864/25.953344/25.981855/25.995136 26.894144/26.919584/26.939873/26.951616 29.590752/29.622976/29.650433/29.663839 30.538656/30.564993/30.586336/30.599072
  33.286976/33.319553/33.345886/33.359104 34.238655/34.264481/34.287422/34.299103 37.003105/37.035774/37.061279/37.074303 37.931168/37.957825/37.979935/37.991039
  40.690113/40.723423/40.750721/40.763454 41.622143/41.648544/41.669472/41.680801 44.366112/44.398560/44.425343/44.437569 45.288288/45.313568/45.333088/45.344894
  48.043488/48.077122/48.105598/48.120705 49.035328/49.061985/49.082687/49.094913 51.795967/51.829922/51.856895/51.870625 52.754112/52.780415/52.801376/52.813248
  55.505630/55.538689/55.566914/55.580128 56.453026/56.478977/56.498848/56.512543 59.191681/59.224609/59.250015/59.264095 60.137535/60.164864/60.187519/60.199104
```

</details>

<details><summary>rank 3, slot 17332d2d44d345c482bef1406ffed375, step 1</summary>

```text
rank 3, slot 17332d2d44d345c482bef1406ffed375, step 1; preload host ns [26290611391983804,26290611529793171)
outside (ns from preload entry; stream ms):
  145193723/149630578/4.438912 255056286/255070920/0.012768 319181778/323126576/3.947360 401042749/401056832/0.011456
  462819859/466391854/3.574112 543887388/543900590/0.011200 605621715/608903394/3.285504 689716594/689729619/0.011296
  756399659/69773236672/69008.117188 69774442506/74087790581/4313.326172 74091591678/74100253610/8.664160 74103450325/74109292356/1.584384
  74165923662/74169170001/3.245440 74169389953/74171895221/2.509664 74172243119/74174746869/2.507616
forward 0 host 152310680/233013288 raw 80.762527 CMD 74.76 ready -14.517920:
  3.737184/3.870976/3.926400/3.950304 9.720896/9.756992/9.794304/9.808704 14.005632/14.039552/14.074240/14.087840 18.607872/18.642944/18.679041/18.692513
  22.879423/22.913120/22.949984/22.963713 27.453983/27.487392/27.522528/27.535551 31.576769/31.613407/31.647039/31.660225 35.655106/35.688927/35.724480/35.738335
  40.213951/40.247295/40.281406/40.294529 44.290432/44.324959/44.357983/44.371136 48.811073/48.844929/48.878529/48.892128 53.118526/53.154530/53.187969/53.200832
  57.170719/57.204033/57.238209/57.251167 61.715839/61.751072/61.784702/61.798431 65.789917/65.823906/65.857948/65.870590 70.270180/70.304771/70.337822/70.351456
  other:74.812988/76.687805 other:77.504959/79.101280 other:79.330818/80.412514
backward 0 host 255177602/318210439 raw 63.175423 CMD 61.00 ready -117.385086:
  4.445280/4.485984/4.517344/4.531680 5.627360/5.655840/5.679040/5.692160 8.932608/8.965600/8.995872/9.011424 9.922656/9.953920/9.978464/9.992928
  12.741632/12.773472/12.799424/12.812544 13.714720/13.739424/13.762080/13.772896 16.488577/16.521343/16.547903/16.561184 17.452160/17.477472/17.499424/17.510176
  20.168257/20.200607/20.226656/20.240704 21.149792/21.175648/21.197409/21.209473 23.894592/23.927200/23.953695/23.967169 24.825024/24.850977/24.886305/24.897888
  27.558880/27.591295/27.617632/27.631519 28.492256/28.517281/28.538528/28.549313 31.258688/31.292448/31.318720/31.332832 32.218945/32.244415/32.266209/32.277534
  34.980480/35.013920/35.043232/35.055874 35.924706/35.950272/35.971775/35.984352 38.684864/38.717342/38.742462/38.755424 39.637280/39.665535/39.686943/39.699074
  42.403008/42.435265/42.461346/42.474113 43.358624/43.383202/43.404831/43.415264 46.101215/46.135681/46.161858/46.175648 47.048897/47.074688/47.096607/47.108002
  49.800865/49.833504/49.859650/49.872799 50.756126/50.782558/50.803936/50.816418 53.528896/53.561279/53.587616/53.600769 54.488354/54.516354/54.539455/54.552063
  57.225086/57.258495/57.284927/57.298080 58.152672/58.178593/58.200161/58.210976 60.884129/60.918785/60.945438/60.960480 61.844097/61.869759/61.900032/61.911938
forward 1 host 325234693/399376885 raw 74.203522 CMD 68.47 ready -187.438232:
  2.321984/2.377376/2.496608/2.520000 7.324544/7.359264/7.393376/7.406464 11.424640/11.458624/11.491264/11.504288 15.492064/15.527712/15.561664/15.575744
  19.588768/19.623232/19.656992/19.671200 24.285185/24.320127/24.357088/24.370464 28.333441/28.367041/28.400032/28.414240 32.380833/32.414177/32.447296/32.461567
  36.454529/36.488159/36.521378/36.534687 40.485790/40.519169/40.552288/40.565502 44.701599/44.735359/44.770336/44.783394 48.767071/48.800671/48.833313/48.847137
  52.803745/52.837376/52.870720/52.883904 56.858303/56.892769/56.925442/56.938431 60.927807/60.960991/60.993759/61.007072 65.141281/65.175293/65.208290/65.221375
  other:68.644478/70.246147 other:70.944321/72.404381 other:72.633469/73.887711
backward 1 host 401206022/461867933 raw 60.801601 CMD 58.67 ready -263.416504:
  3.040544/3.076096/3.105216/3.119744 4.081888/4.109696/4.133728/4.146368 6.895904/6.928608/6.955776/6.970720 7.861184/7.888512/7.913760/7.926368
  10.663712/10.700448/10.727072/10.740512 11.643264/11.668864/11.689376/11.701568 14.343584/14.376864/14.404576/14.417728 15.317024/15.342016/15.363872/15.374144
  18.033888/18.066496/18.093824/18.108095 19.021248/19.047935/19.070272/19.082560 21.735296/21.767488/21.792480/21.806080 22.681120/22.706240/22.727009/22.737951
  25.426687/25.458529/25.485409/25.497215 26.356865/26.385952/26.407520/26.419647 29.052896/29.090624/29.115200/29.127584 29.994207/30.018463/30.038431/30.049728
  32.720383/32.753120/32.781471/32.794849 33.677856/33.704254/33.724705/33.737122 36.410496/36.443394/36.469250/36.482433 37.373985/37.400928/37.422562/37.434719
  40.156704/40.188961/40.215008/40.227711 41.094688/41.120319/41.140705/41.153473 43.804993/43.838112/43.865410/43.878880 44.764866/44.790112/44.811424/44.822624
  47.501793/47.534496/47.561249/47.574818 48.460033/48.485374/48.505791/48.518112 51.175617/51.207905/51.234402/51.247391 52.129665/52.155712/52.178783/52.190975
  54.864544/54.896416/54.921856/54.934113 55.788158/55.812927/55.831841/55.843967 58.479839/58.512993/58.539967/58.554432 59.467392/59.493378/59.514591/59.527649
forward 2 host 468527118/542258124 raw 73.791359 CMD 68.59 ready -330.733765:
  2.816416/2.882080/2.966944/2.991200 7.800768/7.834528/7.869536/7.882624 11.954784/11.989216/12.022016/12.035072 16.045792/16.080704/16.115936/16.129057
  20.132320/20.166048/20.199137/20.212799 24.425217/24.460512/24.496384/24.509249 28.518848/28.553152/28.586399/28.600000 32.577919/32.612831/32.645664/32.659008
  36.627106/36.660255/36.694912/36.708286 40.684097/40.718048/40.751678/40.764030 44.919743/44.952671/44.985569/44.998047 48.973343/49.006592/49.039806/49.052479
  53.016769/53.051327/53.083969/53.097343 57.070591/57.104511/57.138271/57.150944 61.089504/61.123329/61.155617/61.168385 65.269791/65.301826/65.334335/65.346718
  other:68.716225/70.183456 other:70.866432/72.042305 other:72.281059/73.457603
backward 2 host 544052565/604694591 raw 60.794624 CMD 58.64 ready -406.248566:
  2.932576/2.966304/2.995232/3.008704 3.931520/3.957184/3.979648/3.992640 6.767040/6.798976/6.826592/6.839776 7.742592/7.768192/7.790624/7.801376
  10.508896/10.540864/10.567200/10.579616 11.460800/11.488544/11.514496/11.527200 14.182720/14.219616/14.245568/14.258752 15.146816/15.171776/15.195552/15.207008
  17.915199/17.948032/17.976320/17.990721 18.872225/18.896704/18.917503/18.928352 21.608801/21.641056/21.666401/21.679873 22.574272/22.600512/22.623936/22.635103
  25.348991/25.385536/25.413984/25.427008 26.311775/26.338528/26.361343/26.373695 29.013920/29.046944/29.073313/29.086176 29.951872/29.978111/29.999329/30.010719
  32.703743/32.737022/32.763294/32.777599 33.654945/33.680256/33.701759/33.714306 36.383808/36.416512/36.443649/36.456608 37.324127/37.348576/37.368191/37.380577
  39.990112/40.035774/40.062752/40.075489 40.984447/41.009441/41.031807/41.043362 43.716576/43.749153/43.775841/43.788994 44.688190/44.714306/44.735870/44.747169
  47.408066/47.440704/47.466370/47.479874 48.388512/48.415295/48.437119/48.450497 51.139393/51.172001/51.197536/51.211040 52.092640/52.119041/52.143551/52.155743
  54.807777/54.840286/54.866432/54.880257 55.762112/55.787521/55.807938/55.820736 58.493057/58.526337/58.551361/58.571136 59.439423/59.465919/59.487392/59.499905
forward 3 host 610977299/688048318 raw 77.132607 CMD 71.00 ready -473.184509:
  2.757216/2.818848/2.860672/2.876672 7.716992/7.750592/7.783488/7.796320 11.829536/11.863360/11.896672/11.910528 15.889312/15.924864/15.958240/15.971776
  19.954432/19.988064/20.022049/20.035456 24.203808/24.237600/24.272863/24.286560 28.291264/28.326080/28.359808/28.373247 32.441345/32.476479/32.510239/32.524448
  36.520256/36.553570/36.586754/36.600384 40.606976/40.641151/40.676128/40.689281 46.765984/46.799999/46.833218/46.846306 50.820927/50.853951/50.886784/50.899616
  54.852032/54.885536/54.918465/54.931103 58.927616/58.961472/58.994495/59.007488 63.264706/63.300770/63.335838/63.349026 67.574432/67.607971/67.641441/67.654846
  other:71.071617/72.997475 other:73.705154/75.261536 other:75.490112/76.807106
backward 3 host 689872173/750475959 raw 60.745441 CMD 58.59 ready -552.086670:
  3.010528/3.045792/3.072896/3.086464 4.009664/4.035008/4.055232/4.066976 6.791776/6.825568/6.850944/6.865248 7.748768/7.775744/7.797920/7.810592
  10.496960/10.530496/10.558400/10.570368 11.445664/11.472704/11.495264/11.507392 14.166976/14.220320/14.247168/14.260768 15.140416/15.166784/15.187968/15.200128
  17.835424/17.866976/17.894272/17.908417 18.780224/18.804768/18.825855/18.836128 21.477823/21.510559/21.537792/21.551104 22.436512/22.461824/22.483232/22.493471
  25.146816/25.178944/25.206688/25.219711 26.102495/26.127905/26.149729/26.161793 28.831680/28.869152/28.894655/28.908768 29.794687/29.821184/29.843967/29.856256
  32.553440/32.585888/32.614239/32.627552 33.486752/33.510719/33.531902/33.542175 36.205727/36.238815/36.264320/36.276798 37.149090/37.177727/37.200352/37.213409
  39.901920/39.934944/39.965759/39.979137 40.868832/40.894943/40.916000/40.928448 43.654911/43.687714/43.713440/43.726368 44.610882/44.638401/44.660576/44.673599
  47.366272/47.402657/47.430145/47.443455 48.308704/48.332928/48.353664/48.365410 51.048832/51.082047/51.108097/51.122017 52.006401/52.032833/52.054497/52.066113
  54.751167/54.784512/54.815136/54.828415 55.705566/55.729855/55.749504/55.764225 58.443008/58.476257/58.503426/58.518623 59.402592/59.429279/59.449791/59.461216
```

</details>
