# Ticket 03: CP2 operand refusals on the timing path — 2026-11-26

**Implemented, pending lead review.** Wrong peers, swapped rounds and missing final gradients already failed on replay admission. One failure was real and silent: a replay could post the correct exchange, restore the correct bytes, discard every returned Work without waiting, and still report that it had consumed the operand. The replay now refuses that step and cannot publish a complete timing witness. On CPU, all eight new cases and all 470 cases in the selected existing suites passed. No timing or budget is claimed here.

Working root: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation` (`W` below). Clean at intake. Its actual HEAD was `d173bfa`, a child of the specified `6693d22`; the only intervening change was the lead's `progress.md`. The simulator checkout was at `6693d22`; the budgets checkout was at `94ad829`. No Git state was changed. Writes in the project were limited to the two authorized test directories and this one new report. Test outputs are in private scratch.

## Refusals and where they belong

| Case | What the CPU control changes | Boundary, result and rationale |
| --- | --- | --- |
| Wrong peer | Put rank 2's authentic 3→2 final receive at rank 0's 1→0 exchange. Separately, preserve the sealed rows and put the other pair's bytes at the correct filename. | **PASS.** `ContextOperands.begin` calls `check_step`: the endpoint differs from the registered pair before preload. With the correct row, `read_block`/`check_payload` reports `changed wire bytes` for the expected exchange. The recorded row and payload digest are both available before the step activates. |
| Swapped round | Exchange both endpoints of rounds 0 (`kv`) and 1 (`dkv`) in the same backward invocation. Separately, swap the two equal-size payloads while preserving the rows. | **PASS.** `check_step` rejects the first out-of-order endpoint with actual and expected round. With unchanged metadata, preload rejects the first wrong wire digest. A shape or endpoint-count check alone would pass. |
| Missing final gradient exchange | Remove both final backward `dkv` endpoints; separately, omit the odd sender's final `dkv` file with the sealed receive row intact. | **PASS.** `check_step` names the first outstanding expected endpoint (`missing endpoint`); `read_payload` names the receive and missing block when only the file is absent. A whole operand must exist regardless of which half of a strict local send is defined. The existing full-wire and defined-local-send equality rules are unchanged. |
| Unconsumed operand | On step 14, post the final `dkv` batch and restore its bytes as usual, but omit every consumer wait on its handles. | **PASS; new behavior.** This is only knowable *after* the consumer's opportunity to wait. Leave the receive outstanding until the first successful library Work wait has ordered the consumer stream after the restore. `ContextOperands.end` now raises `CP rank 0 exchange ('rank1/step14/backward_mb0_i0_r1_dkv_to0.bin', 'irecv'): unused record`. `ReplayOperands.end` publishes steps 0–13 only. The unchanged control publishes all 15. |

The tests compare the **entire exception string**, including the rank and the specific endpoint or wire name. The metadata controls fail if they reach preload; the payload controls verify no active replay and no completion. The completion controls run the installed `train_step` and P2P wrappers against CPU stand-ins for scheduling and transport. They actually qualify, load, hash and copy the payloads; the successful consumer observes the expected BF16 values and repeats its waits on both handles.

There are two different decisions: `admits` authorizes work inside an active, manifest-bound step; the matrix accepts **results** only after the run completes. The installed training wrapper propagates the end-of-step refusal and closes the active step. In `target_dense_fake_work.py` the exception produces `passed=False`; a failed or incomplete capture cannot satisfy `target_dense_timing_matrix.validate_capture`. A failed run might have partial samples, but supplies no admissible timing. No comparison against a native duration participates in these decisions.

## Changes and frozen evidence

- `tests/integration/megatron_fidelity/context_operand_runtime.py` — `exchange`, `ordered_copy` and `CopyCompletion.wait` (lines 34–81 and 216–250). Keep the existing send checks at post; retire a receive from the **existing** outstanding endpoint map only after its Work and, on CUDA, its stream dependency succeed. All handles share one completion. Subsequent waits still order their streams; draining surplus fake Works inside restoration cannot count as a consumer. A false consumer wait on a qualified exchange fails. The existing `end` check and completion witness schema suffice.
- `tests/unit_tests/profiler/test_context_operand_refusals.py` (new) — three controls on released inventory rows, three on files under intact inventory rows, and a positive/negative pair with a full 15-step CPU replay. The small four-rank certificate is constructed with the normal `qualify` and `admit` functions. No released file is altered, even temporarily.
- `tests/unit_tests/profiler/fixtures/cp2_step0_inventories.json.gz` (new; 32,143 bytes; SHA-256 `83441a6abaac9f98a2d721b108ff1dd488c396731019245dc68aa9cca6b49e0e`) — only the 384 step-zero `context_exchanges` rows for each of ranks 0 and 2 from `/data/ycfeng/tmp/cp2-pilot-20261125/pilot_audits/rank{0,2}.json`. Before any mutation, `wire.seal` must match the **formal** rank-step seals `6518a6c561f649d1184f0177b7f3ed7fc220d596b5e12c6fba9f1ccba80f7275` and `cb32df2c222a0e241129e58f4b88ee6f9deb0643f35d2bb68da403c9eacf40a8`, respectively. This identifies these rows only; the pilot receipts and full audits are not promoted.
- `tests/unit_tests/profiler/test_target_dense_timing_matrix.py` — `test_released_cp2_strict_content_only` (line 1344) now selects the case configuration at the same canonical checkout as the historical release. Previously it paired those receipts with the consolidation checkout's absolute configuration path. The validating code under test still comes from the selected working tree; all source, release, prerequisite and strict-content assertions remain in force.
- `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/test_report_2026-11-26_cp2_operand_refusals.md` (new) — this report. No other task record changed.

The formal CP2 qualification, native business and four strict reports name `trace-fidelity-cp2-simulator` under `/data/ycfeng/sc26-reproduce/.worktrees`. Qualification SHA-256: `64c0fda779718b27a4b7642661a3506734cc0cce41b47b8560131d91002b3469`; manifest seal: `4637b62c10bc31fc5069832a1df3abb45fb84f13bd71771d9239f6977fed7dae`; native business SHA-256: `2b4c2ad3aeabc0962b1a65eb3bc3895746d36a69e3ac56dff55d98bab2a61014`. The structural CP2 CPU receipt instead names `trace-fidelity-cp2-exchanges`; the initial CP1 CPU receipts name `trace-fidelity-context-parallel`, the `20261126cp1formal4` CPU receipts name `trace-fidelity-cp2-consolidation`, and dense/Qwen overlap operand CPU receipts name `trace-fidelity-target-reductions`. The archived CPU fixture also binds its original `fixture.json` by absolute path. Those bindings were left intact. No input needed a path bypass, write to a sibling checkout, cloud access or re-recording.

## Executed checks

The following are the exact suite invocations. `$S/cp-tests` is a scratch Bash wrapper; the expansion below identifies the full command and environment so the checks can also run without the wrapper. `R=$W` except for the `historical` label, where `R=$B` (read-only). Bare test filenames and node IDs are expanded to `$U/<argument>`; absolute paths and pytest options pass through unchanged.

```bash
W=/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation
B=/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-simulator
S=/data/ycfeng/tmp/codex-implement/71dbd21f-8935-42e2-8766-1720893e87ec/tmp
T=/data/ycfeng/tmp/megatron-target-685fb8b
P=/data/ycfeng/envs/megatron-core020-cu130/bin/python  # Python 3.12.13
H=$W/tests/integration/megatron_fidelity
# Inside the wrapper: label=$1; shift; choose R as above; U=$R/tests/unit_tests/profiler
export CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export SIMULATOR_HARDWARE_TYPE=H800_SXM OMP_NUM_THREADS=2 MASTER_ADDR=127.0.0.1
export TMPDIR=$S/$label XDG_CACHE_HOME=$S/cache MPLCONFIGDIR=$S/mpl
export TORCH_HOME=$S/torch TRITON_CACHE_DIR=$S/triton NUMBA_CACHE_DIR=$S/numba
export PYTHONPATH=$T:$R/tests/integration/megatron_fidelity:$U:$R/tests/unit_tests/performance:$R/megatron-sim-engine:$R
mkdir -p "$TMPDIR"; cd "$TMPDIR"; umask 022
# files is the argument array expanded as described above:
"$P" -B -m pytest -c /dev/null --rootdir="$R" --noconftest --import-mode=importlib --assert=plain -p no:cacheprovider -q "${files[@]}"

bash "$S/cp-tests" new-final test_context_operand_refusals.py
bash "$S/cp-tests" exchanges test_context_exchanges.py
bash "$S/cp-tests" replay test_replay_costs.py test_work_audit_optimizer.py test_work_audit_moe_snapshot.py test_work_audit_tensor_identity.py test_context_attention_landmarks.py
bash "$S/cp-tests" matrix test_target_dense_timing_matrix.py test_target_overlap_operands.py test_target_timing_cases.py
bash "$S/cp-tests" historical test_target_dense_timing_matrix.py::test_released_cp2_strict_content_only
```

| Check | Expected | Observed | Verdict |
| --- | --- | --- | --- |
| `new-final` | Seven faulty inputs refuse; correct run completes | 8 passed | PASS |
| `exchanges` | Existing context exchanges suite passes | 15 passed | PASS |
| `replay` | Replay costs, work audit (optimizer, MoE, identity), and CP landmark suites pass | 8 + 2 + 4 + 15 + 20 = 49 passed | PASS |
| `matrix` | Timing matrix (including released strict content), overlap operands and timing cases pass | 189 + 21 + 196 = 406 passed | PASS |
| `historical` | Untouched simulator reader accepts the same original four strict business reports | 1 passed; also passed in `matrix` with current reader. All four ranks: 15/15 exact, 18 fields per step, 60 pipeline receives per rank | PASS |

Total **478 distinct passing pytest cases** (470 existing + 8 added); no existing test removed, skipped or weakened. The standalone historical check is a repeat, not a 479th case.

**Before/after control.** A private copy of the new test imported the unmodified simulator implementation. Only the test's working root was changed for that import; the released config, manifest and source checks used their real paths. Commands (from `W`, `U=$W/tests/unit_tests/profiler`):

```bash
sed "s|^ROOT = Path(__file__).resolve().parents\[3\]|ROOT = Path('$B')|" "$U/test_context_operand_refusals.py" > "$S/baseline/test_before.py"
bash "$S/cp-tests" historical "$S/baseline/test_before.py" -k 'timed_completion_requires_consumer or test_sealed_inventory'
mkdir -p "$S/baseline/fixtures"
cp "$U/fixtures/cp2_step0_inventories.json.gz" "$S/baseline/fixtures/"
bash "$S/cp-tests" historical "$S/baseline/test_before.py" -k released_exchange
```

Expected and observed: the first selection had **1 failed, 4 passed, 3 deselected**. Only `[unconsumed]` failed: `DID NOT RAISE <class 'ValueError'>`. All three metadata refusals also existed: second selection **3 passed, 5 deselected**. This is an intentional failing negative control on the prior code, not a failure on the change under review.

**Independent CPU probes.** With the thread/isolation/cache variables above and `TMPDIR=$S/probe`:

```bash
cd "$S/probe"
export PYTHONPATH=$T:$H:$W/megatron-sim-engine:$W
"$P" -B -m torch.distributed.run --standalone --nproc-per-node=2 "$H/probe_target_work_audit.py" --target-source "$T" --output-directory "$S/probe/audit"
"$P" -B "$S/existing_cpu.py"
```

- **PASS:** expected both Gloo ranks to complete both work audit cases; observed `TARGET_WORK_AUDIT_CPU_PASS 0 2` and `TARGET_WORK_AUDIT_CPU_PASS 1 2`, exit 0.
- **PASS:** `existing_cpu.py` checked the four original audit SHA-256s in `/data/ycfeng/tmp/ds4_runs/cp2-operands-verify-1125/scratch/gates`, used `probe_context_operands.fixture` at that path, reran `wire.qualify` and `wire.admit` and compared the certificate to the archived one. Expected and observed `ARCHIVED_CPU_WIRE_PASS 60`. It then ran `probe_context_copy.cpu_order()` and four `probe_context_operands.worker` processes each in `strict` and `off`. Observed `CP_COPY_WAIT_ORDER_PASS` and `CP_OPERAND_RANK_PASS <0..3> <mode> 15` in both modes; exit 0. In strict mode this includes the existing defined-byte comparison with differing full local-send digests. Did not invoke the probe's native recorder.
- **PASS:** `git --no-optional-locks diff --check` and `git --no-optional-locks status --short --untracked-files=all` in `W`; only the five paths listed above are in the change. No production admission rule, manifest format, protocol, budget, release artifact or refusal severity was relaxed.

## Handoff and limits

Review receive retirement in `CopyCompletion.wait` together with the final-step omission test. Re-run `new-final` and `matrix` with the pinned target first on `PYTHONPATH`; the historical check must use the original simulator case path. No outstanding CPU blocker. Ticket updates, review, acceptance and any commit remain with the lead.

Consumption here means the library waits on the exchange and orders its consuming stream, the signal visible to the registered replay protocol. Neither the manifest nor the Work record can prove a later kernel actually loaded a particular address after a successful wait. Likewise, identical bytes at an otherwise correct endpoint cannot reveal their provenance. The CPU controls distinguish endpoint identity, file identity and consumer ordering; they do not assert a new GPU execution, new timing, or retrospective proof of consumer waits in old strict receipts. Full-size formal payloads were not fetched or replayed.
