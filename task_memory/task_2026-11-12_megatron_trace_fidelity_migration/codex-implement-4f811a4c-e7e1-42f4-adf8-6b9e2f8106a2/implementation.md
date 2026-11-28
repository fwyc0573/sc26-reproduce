**1. Assignment and outcome.** Implemented F001–F010 from review `c1030054` in `/data/ycfeng/sc26-reproduce/.worktrees/t05-p2p-32mib`, base `89c89eb`. The final focused run passed **104 tests, with zero failures and zero skips**, including all 25 unchanged readiness tests. The implementation is ready for Claude’s review. Criterion 9 remains `unknown`: no measured H800 bounds or independently released deterministic capture were supplied.

Edits were confined to `tests/integration/megatron_fidelity/` (`H/`) and `tests/unit_tests/profiler/` (`U/`). I read the review, all four reproducers, the relevant requirements, plan, Ticket 05, and prior Decision 1/F005. I found no applicable `AGENTS.md` or `CLAUDE.md`. No threshold was loosened, no default-kernel result was promoted, and no GPU job, commit, or task-record update was made.

**2. Changed files.** Nine of these files already existed as untracked Slice A work. `H/t05_spending_evidence.py` is new in this assignment. The pre-existing tracked edits to `H/context_readiness.py` and `H/simulate_trace_step.py`, and the pre-existing untracked task records, were left untouched.

| File | Change and reason |
|---|---|
| `H/cp_p2p_protocol.py` | Defines the target transport policy and `operation_order`, shared by capture and analysis so both use the same rank parity, orientation, and batch membership. |
| `H/cp_p2p_benchmark.py` | `capture` marks each profiled `ProcessGroup.send`/`recv` separately from `group_end`. After communicator initialization, `native_nccl_environment` reads the effective native process environment, including overrides that Python’s startup environment snapshot can miss. |
| `H/cp_p2p_profile.py` | `Profile.endpoint` verifies the flagged c10d prerequisite in each expected issue scope, checks NCCL’s internal plain-record/wait ordering separately, and retains the foreign-work refusal. `P+` takes the earlier sufficient upper witness: host return plus ready completion, or the calibrated starts of **all** kernels required by the batch. |
| `H/submit_cp_p2p_benchmark.py` | The plan registers NVLink P2P. Its recipe clears inherited `NCCL_*` variables, pins `NCCL_P2P_LEVEL=NVL` and logging, and preserves the worker’s choice of `TMPDIR`. |
| `H/run_cp_p2p_benchmark.py` | `staging_parent` and `acquire` put both torchruns, live Nsight reports, SQLite exports, JSON records, and logs in a unique local directory. The worker waits for writers, checks the exports, hashes the originals, verifies every cloud copy, then publishes `inventory.json`. |
| `H/analyze_cp_p2p_benchmark.py` | `routes`, `nvlink_pair`, and `analyze` check the effective policy, physical NVLink pair, and each channel’s communicator ranks and CUDA devices. After identity checks, the reader joins expected waves by ID. Missing records or SQLite slots retain a rank-specific reason without discarding another wave. |
| `H/t05_spending_evidence.py` **(new)** | Verifies independently approved capture and bounds receipt digests. The capture verifier joins the original registration, qualification, business and release records to recipe, source identity, and eight rank digest pairs. The bounds verifier reopens each approved typed producer, its exact values, units, case, domain, scope, and original source digests. Neither approval registry contains a production digest. |
| `H/evaluate_t05_transport_sensitivity.py` | Ad-hoc graph indexes are structural only. `ScreenInputs` verifies hardware bounds before evaluation. `ScreenBudget` gives local work the issued posts and transfers the delayed posts. `boundary` selects the semantic remote-data consumer and reports held local work separately. `spending_width` compares the inclusive 5% boundary using decimal arithmetic. |
| `U/test_cp_p2p_benchmark.py` | Adds regressions for all ten findings, including two-wave SQL captures, release relabeling, unsupported bounds, corrupted staging copies, and released-graph timing under both hold settings. Existing stratum-selection and simultaneity checks remain. |
| `H/CP_P2P_BENCHMARK.md` | Documents the route, staging, wave retention, post witnesses, consumer reporting, release requirements, and exact spending threshold. |

**3. Verification.** The final checks used the following environment. `S` is private scratch; `R` contains the unmodified review scripts.

```sh
W=/data/ycfeng/sc26-reproduce/.worktrees/t05-p2p-32mib
H=$W/tests/integration/megatron_fidelity
U=$W/tests/unit_tests/profiler
S=/data/ycfeng/tmp/codex-implement/4f811a4c-e7e1-42f4-adf8-6b9e2f8106a2/tmp
R=/data/ycfeng/tmp/codex-review/c1030054-637f-40e2-ac5c-3c66493e3fb7/tmp
P=/data/ycfeng/envs/megatron-core020-cu130/bin/python
SM=/data/ycfeng/tmp/stepmind-env/bin/python
export TMPDIR="$S" XDG_CACHE_HOME="$S/cache" CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 SIMULATOR_HARDWARE_TYPE=H800_SXM
export PYTHONPATH="/data/ycfeng/tmp/megatron-target-685fb8b:$H:$W/tests/unit_tests/performance:$U:$W/megatron-sim-engine:$W"
cd "$S"
"$P" -B -m pytest -c /dev/null --rootdir="$W" --noconftest --import-mode=importlib --assert=plain -p no:cacheprovider -q --tb=short --basetemp="$S/pytest-final" "$U/test_cp_p2p_benchmark.py" "$U/test_context_readiness.py"
"$P" -B "$H/submit_cp_p2p_benchmark.py" --plan-only > "$S/py312.json"
"$SM" -B "$H/submit_cp_p2p_benchmark.py" --plan-only > "$S/py310.json"
cmp "$S/py312.json" "$S/py310.json"
sha256sum "$S/py312.json"
```

- **PASS — focused tests:** 104 passed in 146.16 s. One existing invalid-escape warning in `sim_parallel_state.py`. [Final pytest log](/data/ycfeng/tmp/codex-implement/4f811a4c-e7e1-42f4-adf8-6b9e2f8106a2/tmp/final.log).
- **PASS — plan parity:** Python 3.12.13 and 3.10.6 emitted identical 172,741-byte plans, SHA-256 `4943c3938df26a8712fac35ad98978c013b380f9ff23c6f7aa5fb040c98d36b9`. The plan retains 675 waves. Executing its environment-control lines in Bash with nine conflicting overrides produced exactly the registered NCCL environment.
- **PASS — F001/F006:** `"$P" -B "$R/prereq.py"` admitted the added internal plain record/wait while retaining c10d evidence. `"$P" -B "$R/interval.py"` returned post `[357,472]` ns, release `[5040,5290]` ns, and service `[4568,4933]` ns despite the delayed host exit. The tests separately reject missing operation evidence, a foreign wait, unexplained work, and a genuinely late fourth pair in B and D.
- **PASS — F003/F010:** `"$P" -B "$R/axes.py"` did not reach evaluation with the empty evidence. Observing its output confirmed `width=null`, verdict `unknown`, and missing independent bounds approval. Both threshold examples printed `within`. The focused tests also verify `[200.2,210.21]` and a scheduler tick on either side.
- **PASS — F002/F004/F005/F008/F009:** `"$P" -B "$R/probes.py" "$S"` returned only `conditional_width=0.03` for the relabeled default bytes; hardware `width` was null. With lag 0→0.15 ms, unheld local `partial.0` stayed at 1.031 ms; explicitly held `partial.0` moved 1.131→1.281 ms. Block 1 was the reported forward data consumer in all four runs. The original script then **exited 1 at the expected `ValueError: conflicting NCCL transport settings`** because it assumes the SHM acquisition succeeds. I ran its otherwise unreachable missing-row mutation separately with valid target routes: wave 0 reported `r1: missing minimal rank record`, `complete=False`, and spending refused. The two-wave tests verify the unaffected wave is unchanged for both missing JSON and missing SQLite evidence. Separate tests reject a copied rank-0 route in rank 7 and verify both backward consumer rounds. [Combined probe output](/data/ycfeng/tmp/codex-implement/4f811a4c-e7e1-42f4-adf8-6b9e2f8106a2/tmp/probes.final.log).
- **PASS — F007:** The worker staging test exercised the actual command builder and copy path with simulated subprocesses. All eight reports and eight exports used the local stage; all 51 inventory digests matched their cloud copies. Injected copy corruption refused publication.
- **PASS — protected files:** From `$W`, `git diff --exit-code 89c89eb -- megatron-sim-engine/src/core/comm_sim/nccl_comm.py task_memory/task_2026-11-12_megatron_trace_fidelity_migration/long_fit_pilot2.json` exited 0. The same check for `tests/unit_tests/profiler/test_context_readiness.py` also exited 0.

**4. Remaining decisions for Claude.** No assigned CPU implementation or verification item remains. An independently released deterministic capture and independently reviewed producer bounds are still prerequisites for a hardware spending verdict. The synthetic receipt tests exercise verification logic; they supply no hardware evidence. A live H800 acquisition, actual worker Nsight export, and full-monorepo regression were **NOT_RUN**. No result here authorizes an allocation or operand-store spending.

**5. Review handoff.** Inspect the trust roots and receipt joins in `t05_spending_evidence.py`, then the scoped wait and multi-kernel witness logic in `Profile.endpoint`. Review the route parser against the pinned worker’s actual channel lines and the NVLink topology. Rerun the focused suite and plan comparison above. Before a full acquisition, a separately authorized small worker preflight would establish whether the real exporter supplies the required issue, internal-stream, Work, and channel evidence.
