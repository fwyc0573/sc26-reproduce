# Track B r20 independent review — final

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-03 | Recorded the initial bounded review, independent checks, missing train32 prerequisite, and pending executor handoff. |
| 2026-12-03 | Completed the same review after final handoff reconciliation; accepted substantive closure with explicit historical-harness exceptions, verified published train32 inputs, and issued separate closure and calibration-readiness decisions. |

## Findings and final decisions

**Open source/operational findings: `no_findings`.** The previous P1 train32 preparation finding is **resolved**, with evidence below. No final decision is withheld for a missing executor handoff or for checks that belong to the lead's live admission step.

| Requested decision | Final verdict | Meaning and limits |
| --- | --- | --- |
| **1. Bounded CPU/source closure and normal public development-branch commit/push** | **APPROVE** | The substantive evidence is sufficient to close this bounded r20 CPU/source review and append a formal closure commit to `t05-late-peer`, followed by a normal, non-force push to its public origin branch. Preserve published WIP `54dac473b6044bcffb7594b15d92d963e72b0aee` and its ancestry. This is **not** a declaration that the original saved verifier passed verbatim, nor closure of Ticket 05 or Criterion 7. |
| **2. CPU/code readiness for the single authorized calibration `20261202cal01`** | **APPROVE — CPU/CODE READY** | The exact prepared inputs and reviewed code are ready for the lead to submit **one serial, nonpreemptible 8-H800 codesign calibration**, through the existing `submit_late_peer.py --calibration-only` route. Remaining conditions are **only** the lead's live personal-authentication, quota/serial admission and isolation, output nonexistence, and scratch/cloud capacity checks. This is not a GPU clock result or a policy/spending approval. |

The executor's original `outcome=partial`, failed verifier exit, and pre-publication HOLD statements remain valid historical records. This final review supplies their requested disposition; the later registered-input validation supersedes their missing-cache hold. Do not rewrite those records as successful original executions.

Reviewer: one local **general-purpose** agent at configured effort **high**, not `xhigh`. This is final reconciliation of the **same bounded review**, not a second pass or a new delegation. No reviewer source edits, Git writes, platform/GPU calls, installations, deletions, or cache publication were performed. On resume, no Git commands, broad unit suites, or historical mutation sweeps were run. Reviewer writes were restricted to this artifact and `/data/ycfeng/tmp/review_track_b_r20_20261203`.

## Reviewed target and completed prerequisites

- Worktree (**WB**): `/data/ycfeng/sc26-reproduce/.worktrees/t05-late-peer`.
- Task directory (**T**): `WB/task_memory/task_2026-11-12_megatron_trace_fidelity_migration`.
- Reviewed HEAD: `54dac473b6044bcffb7594b15d92d963e72b0aee`, direct child of base `4d31ae697ef4138ebf3da22ed288c767c56b2f55`. Initial read-only Git checks established this ancestry and the matching local origin-tracking head. No fresh remote query is claimed.
- Exact scope: the **26** paths in `/data/ycfeng/tmp/verify_wb_r20/candidate.paths`. Final read-only content checks still match manifest SHA-256 `2bfe9ce40284875683ada61640cdf80c3e7ff51a2f915d538d60682d70030bfd`. The six-file r19→r20 diff remains `80c52b42513779da65722983d74dd4c904aa43fe1ef33975599643fe4e92ef62`.
- Mandatory executor result read: `/home/brainpp/.local/state/codex-implement/requests/6f3fd124-eb87-4913-8016-735642889f9e/result.json`, **status completed, outcome partial**.
- Mandatory handoff read: `T/codex-implement-6f3fd124-eb87-4913-8016-735642889f9e/implementation.md`.
- Durable evidence read completely: `T/test_report_2026-12-03_late_peer_r20_verification.md`, `T/calibration_cpu_preflight_20261202cal01.md`, and `T/test_report_2026-12-03_calibration_cpu_inputs.md`.
- Executor scratch (**E**): `/data/ycfeng/tmp/codex-implement/6f3fd124-eb87-4913-8016-735642889f9e/r20`.
- Independent CPU-input evidence (**S**): `/data/ycfeng/tmp/calibration_cpu_inputs_20261203`.
- Reviewer scratch (**D**): `/data/ycfeng/tmp/review_track_b_r20_20261203`.

The original verifier remains SHA-256 `5ee233ec7fb7e8b8b1fb329303830c6fe4ade082210bf586a7ae675fb26a48f5`. The initial scratch adaptation changed output placement, non-destructive setup, and published-WIP packaging assertions only. Protected candidate/fixture hashes and substantive checks were not weakened.

## Substantive verification versus literal historical failures

**The original saved verifier exited 1 and did not earn `TRACK_B_R20_VERIFY_ALL_PASS`.** Approval rests on the completed tests and specifically reconciled exceptions, not on relabelling that execution. Raw failed logs and original reproductions remain protected.

| Evidence | Observed result | Review disposition |
| --- | --- | --- |
| Namespace, scope, protected hashes, helper signatures | PASS on P/Q; 26 candidate paths, exact six-file r19 delta, three shell examples parse, spending approvals empty | Accepted. Initial and final checks agree. |
| Existing reviewer controls | 75/75 byte-identical P/Q decisions; F010–F019 PASS; F025–F031 **38/38 per interpreter**; F032 entry points PASS | Accepted substantive coverage. |
| Archive, calibration/fresh plans, pins and exclusions | P/Q byte parity, empty stderr; calibration **1,845/1,845** pins, fresh plan **1,842/1,842**, 51 reader modules each; **12/12** exclusions refused | Accepted. Exact calibration plan also independently regenerated and rehashed by this reviewer. |
| Executor full pytest continuations | **P: 1,006 passed / 12 suites; Q: 603 passed / 6 suites. Zero failed, skipped, deselected, xfailed or xpassed.** | Accepted current-run results. Final logs and exit-0 files inspected; counts are not inferred from collection or prior handoffs. |
| Authentic H800 SQLite | PASS on P/Q in executor continuation and earlier independent reviewer execution | Accepted for authentic trace compatibility; not a Track B calibration measurement. Details below. |
| Public replay refusal text (`provenance-replay`, `direct_rule`, `unbound_id`) | Per interpreter, **3/9 literal lines match; 9/9 preserve the exact refusal and reason** when only redundant `ValueError: ` is accounted for | Nonblocking historical string-assertion incompatibility. No accepted tampered input and no reason to change production exception handling merely to satisfy the old wording. Original assertion failures remain FAIL. |
| Historical `freeze_peer` positive control | Original one-pin fixture refuses before its intended positive branch; R12 historical decisions **11/12**, despite all expected return codes | The original fixture did **not** pass substantively. Separate, narrow full-pin scratch diagnostics restore the exact **320** positive held comparisons and the required corrupt-peer refusal on **both P/Q**, without changing controls or protected bytes. Accepted as sufficient current-source behavior evidence; not a replacement claim about the old fixture. |
| Other historical groups | R14 17/17 each; R13 11/11; current portable histories 41/41 each; R11/R10 initial expectations 17/18 and downstream decisions 9/10 each; exact-calibration, continuation, producer and F008 checks PASS | Failed fractions remain explicit. Their remaining discrepancies are the refusal-prefix and obsolete-manifest cases above, not unexplained source failures. Current portable parity is not claimed to prove every historical golden. |
| Original final status comparison | FAIL: saved status changed solely by this reviewer's authorized new review artifact | Independently compared the retained snapshots: no removed entries; the sole addition is this review file. Final candidate hashes pass **26/26**. This is a packaging race, not a candidate mutation. Do not delete the review or rerun production code to force the old comparison green. |

### Why the two historical exceptions do not block bounded closure

At `tests/integration/megatron_fidelity/report_late_peer.py:184-189`, the pinned child failure is returned as a formatted last stderr line inside a `ValueError`. The extra class prefix changes presentation, not the explicit refusal or its reason. Inspected `E/refusal-comparison.out` and the underlying P/Q logs preserve all nine required refusals per interpreter. No success outcome was substituted.

The protected historical `r12/policy/freeze_peer.py:16` supplies only the report module's source pin. Modern replay at `report_late_peer.py:217-225` requires the complete reader mapping. The private diagnostic changes only that fixture packaging to the already hash-verified full source map; Q also uses the established namespace-only `find_spec` check. Both `E/diagnostic-full-pins-{P,Q}.log` contain exactly:

```text
positive held comparisons 320 freeze/read controls True True drain hold True transferable False
ValueError: CP readiness budget: unresolved post or host hold
```

These diagnostics restore the original intended positive and negative branches. Weakening the 51-reader admission check or altering protected historical fixtures would be worse than retaining the explicit exception. Neither is required for this closure.

### Authentic trace observations

Source: `/data/ycfeng/tmp/t05-p2p-h800-1128a/capture`, opened `mode=ro&immutable=1`.

- Rank 0 SQLite integrity: `ok`; **3,152** synchronization rows accounted for.
- **270/270** scoped wait/use pairs agree on stream, device and context. Wait-to-first-use margins: **43,592–55,335,081 ns**.
- Wait ended before NCCL end in **269/270** pairs; the check does not treat NCCL completion as the wait/use ordering bound.
- Rank 0/7 inventories: EventQuery/type-2 **825/815**; StreamWaitEvent/type-3 **1,211 each**; StreamSynchronize/type-3 **1,116 each**. Unique owners and plausible queries pass on both interpreters.
- This is authentic Slice A H800 evidence supporting reader behavior, **not** evidence of measured Track B clock precision or completion of Criterion 7.

## Resolved operational finding: exact train32 inputs

**Former [P1] Prepare the exact eight-step training cache — RESOLVED.** Relevant schedule: `tests/integration/megatron_fidelity/late_peer_plan.py:146-147`. The original finding was real: eight training iterations × global batch four require **32** native training samples, and the native dataset includes that count in its cache identity. Existing train8/train60 files did not satisfy it.

The later preparation and independent direct-execution evidence closes that gap without changing the planned workload:

1. The executor built the native exact-input cache and read it back on CPU with the unchanged plan argv. The train identity is `cd7b1a02b1212f87fbddc0e807a8fc6a`; validation/test identities remain `eef068555ccb48973955c050b69c8a1d` / `0375cef14b448c10af84ed079d96e188`.
2. The independent CPU-input execution agent validated native requests **32/4/4**, all **40 required samples**, every row of all split index arrays, index ranges, complete seeded permutations, and read-only cache loads. Sample fingerprints agree across both fresh scratch processes and the registered-path native readback. No CUDA initialization or model training is claimed.
3. The lead published only the four new train32 files with `sudo cp --no-clobber`. The initial 0600 permission failure was diagnosed and corrected to **0644 on those four new files only**, after root hash verification. No existing file's content, ownership or permissions changed. This earlier failure is not hidden or counted as a passing attempt.
4. This reviewer's final minimal check independently confirmed **12/12 required registered files**, hashes and worker readability/traversal; the four new files' exact size/hash/mode; **16/16 old cache files' bytes, hashes, mtimes and modes unchanged**; and **1,845/1,845 source pins unchanged and readable**.

| Final input evidence | SHA-256 |
| --- | --- |
| `S/validation-receipt.json` — `PASS_REGISTERED_NATIVE_READBACK`, no missing registered files | `eaa39260d40536eb4bb9b1f5a8e430561771824032886c5519b2c11a7bd96767` |
| `S/validation-registered.json` — native registered-path PASS, arguments unchanged, counts 32/4/4 | `8224ac0d49bb24c6e132d163b1cb4927b61873e011a5dadfe54389ed3d44436e` |
| `/data/ycfeng/tmp/resume_t05_20261203/calibration_cache_publication.json` | `46449ee42443f10e4fbdd1e2d44fd5f401fe3d6d08d6f4ddb5e945f8d061d114` |
| `E/exact-inputs/all.sha256` — 12 required cache files | `6138d2b00cd871c52ad16bcdeb295f64448e890c0f2a14e67440e26d53429d51` |

Registered cache: `/data/ycfeng/tmp/megatron-core020-dense-te-cp2-s4096-pp4-det-cache`. The report's full content-validation scope is the **40 samples actually required by this schedule plus every index row**, not every available mock-epoch sample. The reviewer reused that full native validation and performed only the allowed cheap identity/readability checks; no cache generation or full validation was repeated.

## Independently executed reviewer checks

P: `/data/ycfeng/envs/megatron-core020-cu130/bin/python` (**3.12.13**). Q: `/data/ycfeng/tmp/stepmind-env/bin/python` (**3.10.6**), with `/data/ycfeng/tmp/megatron-fidelity-cpu-venv/lib/python3.10/site-packages` appended. Target-first `PYTHONPATH` prevents the local `megatron` namespace from replacing `/data/ycfeng/tmp/megatron-target-685fb8b`.

Checks ran from D's scratch CWD with empty `CUDA_VISIBLE_DEVICES`, `PYTHONDONTWRITEBYTECODE=1`, `PYTHONNOUSERSITE=1`, `PYTHONSAFEPATH=1`, `SIMULATOR_HARDWARE_TYPE=H800_SXM`, one thread per numerical library, and scratch-local temp/cache paths.

| Command/script | Actual result and retained log |
| --- | --- |
| `"$P" -B "$D/verify_exact_inputs.py"` (initial pass) | Candidate/ancestry/packaging/credential-pattern/source-pin checks PASS; correctly reported missing train32 prerequisite. `D/verify-exact-inputs.log` remains the historical failure evidence, not a current readiness result. |
| `timeout 60s systemd-run --user --scope -p MemoryMax=30G env PYTHONPATH="$P_PYPATH" "$P" -B "$D/authentic_h800_check.py" P /data/ycfeng/tmp/t05-p2p-h800-1128a/capture` | PASS with the H800 values above; `D/authentic-h800-P.log`. Same command with Q/Q import path also PASS; `D/authentic-h800-Q.log`. The script is the unchanged saved verifier's H800 check body. |
| Archived fixture: read-only gzip decompression, JSON parse and targeted secret-pattern scan | PASS; 956,830 decompressed bytes, fixture unchanged. |
| `bash "$D/run_unit_checks.sh"` (initial phase only) | **Incomplete by reviewer choice:** 101 P tests passed in 951.58 s before explicit SIGINT to stop duplicating executor-owned complete suites. Exit 2 is the intentional interrupt. Q portion was not started. This is not counted as a complete suite pass. `D/pytest-P.log` and `D/unit-checks.log` preserve it. |
| `timeout 60s systemd-run --user --scope -p MemoryMax=30G "$P" -B "$D/final_reconciliation.py"` | **PASS**, exit 0 at **2026-12-03 16:25:10 +08:00**. Completed handoff, actual suite-final evidence, preserved verifier failure, 26 candidate hashes, unchanged exact plan/1,845 pins, output absence, 12 registered cache files, 16 old files, native-readback receipt consistency and targeted report credential scan. No Git/platform/GPU calls. `D/final-reconciliation.log`, SHA-256 `ffbd6e7fba7b4777acb081c8af0fb4b9431c5ff15a00fc04f9655c8ca98235c1`. |
| Read-only comparison of `E/full/wb_status_{before,after}.txt` | PASS: sole addition is this authorized review artifact; no removed entries. No new Git query. |

Targeted secret-pattern scans found no private keys or literal access/secret/API keys in the candidate text, decompressed fixture, or proposed durable reports. This is bounded content inspection, not a claim of exhaustive secret detection. Credential values were neither printed nor included in this review.

## Exact calibration readiness and remaining lead-only checks

The final `prepare(..., '20261202cal01', calibration_only=True)` reproduces **339,036 stdout bytes**, SHA-256 **`a0140536c0b0c4c0d85cccace3c0b16dcee005bc6d7ad1bfaf0dddb3946f7842`**, run **`cc26b659885e5b75801a487f89239900`**. This is the plan CLI stdout hash, not the serialized capture-plan receipt digest.

- Purpose: `native-late-peer-calibration`; `registered_policy_eligible=false`. Calibration design validation passes; ordinary policy admission refuses it.
- Exact case: `dense_te_cp2_s4096_pp4_det`; 32-layer BF16 TP1/PP4/CP2, **five warmups + three diagnostic steps**, 48 slots / 96 expected endpoint observations if complete, 25 ms delay, 1.5 ms control tolerance, 30 s signal timeout. This diagnostic is intentionally eight steps, not a claim of fifteen-step formal qualification.
- Source/reader pins: 1,845 files / 51 reader modules. Frozen spec remains `e9cf9cbfc621a81a3ae04e8836c1b3961d056ca37540d41966abd567bee7764f`. Released structural recipe remains `123126f250989b1710b5874bef3d4468a21adc05c75fe6d5f52ee3d7cdd40228`.
- The exact guarded Bash environment and command are in `T/calibration_cpu_preflight_20261202cal01.md`, **Lead-only command**. Retain `--spec .../late_peer_s4096_pp4_det.json --marker 20261202cal01 --calibration-only`, the Q launcher, target-first Python path, no-proxy personal environment, and the exact cache-manifest check. Do not replace it with a normal decision capture, `--dry-run`, another marker, or another workload. `--dry-run` contacts the platform and is not CPU-only.
- Resources remain **one critical replica, 8 H800 on one node, 64 CPU, 256 GB, codesign, `preemptible=False`**. Preserve source/runtime/worktree/cache visibility and the existing mounted paths through capture, owner release and extraction.
- The three reserved local outputs were absent at the final check. Before submitting, the **lead** must confirm personal `i-fengyicheng` authentication, current shared quota/serial admission and node isolation, fresh local/cloud output paths, and adequate private scratch/cloud capacity for eight concurrent captures and sequential exports. Cloud output: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_te_cp2_s4096_pp4_det_late_peer_20261202cal01`. No live result is implied by this review.

These remaining live checks do not hold the CPU/code verdict open. If they pass, the lead may make the single authorized submission and keep the owner alive through release. Do not touch unrelated jobs or overwrite an existing marker to make admission pass.

## Closure packaging, limits and route

Append the closure commit on the existing public development branch; do not reset/amend away the published WIP, force-push, merge other active tracks, or change the main branch. Stage by an explicit allowlist. Besides the already published 26 candidate files, the reviewed durable closure records are these four files under T:

```text
calibration_cpu_preflight_20261202cal01.md
test_report_2026-12-03_late_peer_r20_verification.md
test_report_2026-12-03_calibration_cpu_inputs.md
review_track_b_r20_2026-12-03.md
```

**Exclude every `codex-*` and `*cold1*` packaging path**, private scratch, credential material and unrelated edits. Referencing protected handoff paths as evidence does not authorize staging their directories. This review does not itself commit or push anything.

`t05_spending_evidence.py` remains baseline-identical (`33591c7e2273d44134b5ec6a28197085b7ea7f87130a4f04dfd4ab449b1c3b55`), and both approval sets remain empty. The original **1,000 ns** bound stays unchanged: it does not block acquiring/retaining independent calibration observations, but remains binding for budget-dependent conclusions. **250,000 ns is provisional**, not measured or approved. No production clock-v2 registration follows from these CPU results.

Ticket 05 Criterion 7 remains open pending actual native calibration, reviewed measured bounds and independent formal/clean captures. Track A's reviewed negative result `face20a93e885308d38732a88ef4aa2c6bc3ebe9` leaves Criterion 6 open but does not block this independent calibration. F031 reconciliation remains a mandatory **post-calibration A+B+C consolidation** task, followed by both tracks' causal-order tests. Mainline remains `05 → {06,07} → 08 → 04`; no ticket or task status was edited by this reviewer.

Self-check: both assigned review decisions are now complete; no new scope or repeated broad testing was introduced during final reconciliation. The earlier duplicate unit sweep was stopped and remains explicitly incomplete. Next actions belong to the lead: append/push the bounded closure, perform live admission checks, then submit the one authorized calibration and inspect its business outputs and terminal/release evidence. No unresolved review blocker remains.
