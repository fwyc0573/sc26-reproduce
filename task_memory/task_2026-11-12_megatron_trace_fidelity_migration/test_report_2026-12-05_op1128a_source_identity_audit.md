# OP1128A Source Identity Audit — 2026-12-05

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-05 | Audited the retained CP1/CP2 `op1128a` pilot records against the current worktree source pins; retained the pilot refusal for formal replay. |

## Scope and acceptance

This audit checks whether the retained deterministic two-step `op1128a` operand pilots can be consumed by the current source-bound replay path. It reads only local task records and current local source files. It does not open cloud data, inspect acceptance timing, submit or control an RJob, construct a formal replay plan, or modify production code.

The audited cases are `dense_te_cp1_s4096_pp4_det` and `dense_te_cp2_s4096_pp4_det`. For each case, the audit inspected nine records: native plan, native submission, native business, native verified record, operand qualification plan, operand qualification submission, qualification report, generic readiness, and CPU qualification. The fixed target commit is `685fb8bd970185e9ac3283fe32a5d6667bf4b268`.

## Exact command and environment

- Worktree: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation`.
- Branch: `trace-fidelity-cp2-consolidation`.
- HEAD at audit: `9f96536bc5d414998857fb68ba92f8c9d6ae6042`.
- Interpreter: `python3` version `3.10.6`.
- Command form: `timeout 60s python3 -B - <<'PY'` with a standard-library JSON/source-hash audit over the 18 records named above.
- The audit checked record identity, target commit, pilot marker, terminal/release state, `formal_eligible`, `execution_completed`, `passed`, and every recorded `source_sha256` entry.
- It recomputed SHA-256 for every current local source path in the combined pin set.
- `git diff --check` was run after the task-record update; no source/test suite was run because this was a read-only provenance audit.

## Results

| Check | Expected | Observed | Result |
| --- | --- | --- | --- |
| Record inventory | 18 records, nine per case | 18 records loaded; missing records: 0 | PASS |
| Pilot metadata | Both cases bind target `685fb8bd970185e9ac3283fe32a5d6667bf4b268` and marker `op1128a` | Metadata errors: 0 | PASS |
| Native/qualification lifecycle | Succeeded, owner exit 0, freeze released | Both cases satisfy the lifecycle checks | PASS |
| Pilot scope | Two-step deterministic pilot remains `formal_eligible=false` | Both native business records report `execution_completed=true`, `qualified_native_operands=true`, `formal_eligible=false` | PASS |
| Current source presence | Every pinned path exists locally | 1892 unique paths checked; missing paths: 0 | PASS |
| Current source identity | Every current SHA-256 equals its pilot pin | 26 mismatches | FAIL / formal reuse refused |

The combined records contain 1892 unique source pins. All paths exist, but 26 hashes differ from the pilot pins. The mismatches are entirely repository files: {'repository megatron/profiler': 1, 'repository tests/integration/megatron_fidelity': 25}. No environment pin mismatch was found.

### Changed source pins

| Current source path | Pilot-recorded SHA-256 | Current SHA-256 |
| --- | --- | --- |
| `megatron/profiler/core020_capture.py` | `aeb42b00660481afc216989bbc9357ec178fcfc31103b2344475af1e0ed01931` | `86c3639811a8824c67b196f69ef9286349c39e8b72847eb1eae55ebf8e411cb9` |
| `tests/integration/megatron_fidelity/analyze_nsys_launches.py` | `607c4bf963a22c9f2f76f27be563a92517868d369c15996a21a914d841259b2c` | `f2f8ed9bf7c37e9ddc35b51fae2929529b8d969677b18e1f6bd993acccba1324` |
| `tests/integration/megatron_fidelity/capture_target_native.py` | `8161d1f7c0e45945d386cc387c8dfc49e14323b07c7e50e17494e3dd978bc055` | `84606f4882e50ce28eba5d85a41205966b52af4c72476a3ef8a6833d7b4bd8a1` |
| `tests/integration/megatron_fidelity/context_budget_analysis.py` | `e49c2f20c7db7fed78a6e94ce3f71a29d9c169789760d54bd583a0f14cc282ef` | `733e8b10a5e75172f69682447f8aa6883f076993b6f1b3f46edff7cee8adb979` |
| `tests/integration/megatron_fidelity/context_budget_diagnostic.py` | `917817bdbb1fedf0e6d48338b02f7cc6fade5a32838098bcd58fbb4790ccd149` | `1d3e1fdb980bb2302be2cf03fed7ea35be0cb42c153e0f0fe1663c04543032b8` |
| `tests/integration/megatron_fidelity/context_budget_protocol.py` | `2ae35a072e8c1f46908fcfed9dc8a958fbbca760924f80f19ee5f4e0b9b8adfc` | `91d4009d0ad929050f176d4e15b50e9a37bc0c1e1bde9185141b823353511403` |
| `tests/integration/megatron_fidelity/context_operand_runtime.py` | `2e18b5e6b7c0b19d4e4fdbc78a73b2d227d45bfc11943f514641148ff4099bba` | `1adfa024b0c8afc3d3ff0afa6f5f8911a274c18ff66e4119580cb22d4358d391` |
| `tests/integration/megatron_fidelity/context_operands.py` | `2f258f522525d3d7a60567fc4310090224c20817b427fe2a0b66a9cd2dfbf8b0` | `c277788f4e6caa72d0ce9a283016ae0e506c7fe606cb9e5d7e89a4067423d0e5` |
| `tests/integration/megatron_fidelity/late_peer_native.py` | `e6dcc8e35fea8a3dee5c5af7675debc0c323e58ea3d3b69a2e37cff664dd9617` | `be7c05949c09cb84c4e4c6dd33d5e8f0d05f47acf79695f02caa109a4831d91f` |
| `tests/integration/megatron_fidelity/late_peer_plan.py` | `3a622912bf0e806e4ca1c44d6ddabfe40d668765be1979b27ed994e8df19c672` | `d0f2702bf927c9912f8e7b3901cb39aefdb89ed4b3ab510c923560935ac8ec57` |
| `tests/integration/megatron_fidelity/operand_pilot_bounds.py` | `7d94dece2e96c3db4f6a2a771bbd8481bcd6ba3a185c73aadd18ff15374a95aa` | `761c666b1fa0f43b11196109c0a9a6bb8e6f8b7004c4c31ed18533b96b7dac23` |
| `tests/integration/megatron_fidelity/operand_pilot_evidence.py` | `d904f93265a77107a9a74fc6d76de61e81e9baf20ce971ecf5816c6b7494aa96` | `4d1b03c4d884346c3372d240c49361284c9d1b64ed198f90d5a5175d5ff2414e` |
| `tests/integration/megatron_fidelity/prepare_target_dense_overlap_timing_cpu.py` | `fc308f52347afd8d68fa12902d1d5a44dba5333a1bc97e7bcaaeefe653a47137` | `3bc78a465bb47dd28098baaacb8bd10534a7b4a2c228f17944b950c7e3351522` |
| `tests/integration/megatron_fidelity/report_fit_screen_inputs.py` | `af7c0e25c8430c966bec328fe9f10f569a64d4845c8ab94d1dfc83358918d61b` | `6b9e4bdec5e8327bc1f848c183214c2234a4b75bb5dd4ba25d8c3b4b2b9617d5` |
| `tests/integration/megatron_fidelity/run_operand_pilot_modes.py` | `1e3a3e60eeb5108411a2a6186076b3753ed4abff02ff11a8aa7dad5dcb2a37a5` | `02ec23d9ac7efef6510f66ec16b9046fa786d0c88c7715b13315c5995cb82fa7` |
| `tests/integration/megatron_fidelity/run_target_overlap_operands.py` | `344ce9effb642d39d31e0d57533a795cf4b737bf84799d6c7f9a9be46b46cabe` | `bc97d7e07938e3bff14bdd8da2b1557baa110f438314b16cdad7997eeb272aae` |
| `tests/integration/megatron_fidelity/submit_operand_pilot_modes.py` | `b0a1375963a2963ae0828fd9f8d12bfce1a8977824e45cfa823db11a1d05705b` | `b4878a242a3b249715e2809dbc9d172a8ee2e54a3b69452a1082d7d19dc61ef9` |
| `tests/integration/megatron_fidelity/submit_target_dense_overlap_qualification.py` | `bb96a57598d9b782b1208eef46bdac8e26e59b03f57adf2c80556cd113909458` | `fa96c358c72eba82246c5d676cabddbfb87e68e881ff31139d2d28be4cf507cb` |
| `tests/integration/megatron_fidelity/submit_target_dense_timing_matrix.py` | `83beb6322ee794388395e1c102c6e450306e650743e5b1cca1e1fa73d597eb8f` | `5beb2de68d859e890dd37625adc45e9ac238e6b555e2134dcc5d662f621e5c80` |
| `tests/integration/megatron_fidelity/submit_target_native_timing.py` | `0ba6cb0242f1e3ccfd7f61da0e332af8fbec01b87e3f9335582108bd26639158` | `aeda757551544176e698fc66bdb2b51bf6a77158a7e268ada4769b676fe1c677` |
| `tests/integration/megatron_fidelity/submit_target_overlap_operands.py` | `967cd65c0d131b2afe0b8227b2f00b4cbfab273f7bbcb20b2a796a0827928cef` | `871bbeaceb67c58128507726b3744aa316ff9d0e07d86bc390d8ffdecbf291b8` |
| `tests/integration/megatron_fidelity/target_dense_fake_work.py` | `3c47f471637213d4a1cc323c8bf1b8d2b91715d85ac4c1367130eac3facc8551` | `56bcda75b8776e974f12c5d64c1399f7a01e88916044926222992c605d9b34bb` |
| `tests/integration/megatron_fidelity/target_dense_timing_matrix.py` | `fe373b30103c14f5544b160d8a3de2520ec4058beea50fa791366a22b58aa679` | `281e0d742f38d8571e8e34061420372dfc1ecf993a6d7c4da15320c2f3a87546` |
| `tests/integration/megatron_fidelity/target_timing_admission.py` | `048a948b00073a592ea9fefbba417a107150eb6318dde94f053c96cb16bb8b8c` | `8288ab524fef4c949e59da8991628c8937d9e2dd36d4f92a70a35723bdc5fb0e` |
| `tests/integration/megatron_fidelity/target_timing_cases.py` | `16baa60a038ee27e31968577c5454c8408ad4c628d40c92b3265cbeac9a7a2db` | `b60ce54d91264e6b3dc3d04f6041f6ed479c5c352aca58bd557475cacc904ad7` |
| `tests/integration/megatron_fidelity/target_timing_release.py` | `0978dc3ca31f3bf75d425e0d54ece10312b5cfcdbaa395a8b85d57fe5af6105c` | `e79d8222156071e51e721c1da608b205d58931f1eb57ffad6cf3de4ea1cf3265` |

## Interpretation

The pilot artifacts are internally valid for their declared purpose: the native owners and qualification owners succeeded, their source maps are complete, and their business records explicitly keep `formal_eligible=false`. The current-source audit also correctly refuses them for formal replay because 26 source files changed after the pilot was recorded. The changed set includes capture, operand, qualification, timing-case, release, and analysis modules that participate in the consumer chain; using the pilot under the current checkout would break source-bound provenance.

This is a provenance refusal, not evidence that the pilot computation or wire measurement failed. It also does not justify copying old results into a new formal record, relaxing source checks, or changing tolerances. The current `screen-v5` CPU readiness records remain separate current-source preparation evidence; they do not upgrade a two-step `op1128a` pilot into a 15-step formal recording.

## Decision and next route

- Retain all `op1128a` plans, receipts, qualifications and wire-measurement records as historical pilot evidence.
- Do not use them for Ticket01/06/07/08 formal replay, native acceptance, or numerical accuracy claims under the current source tree.
- A formal path still needs a fresh source-bound native input/qualification identity at the required 15-step protocol, followed by current-source replay admission. That route needs its own concrete resource/time/storage decision and approval before GPU submission.
- Criterion6 remains FAILED/open because no measured worker-runtime or output-storage upper bound exists. Criterion9 remains TODO/open. No approval registry or GPU state changed in this audit.

## Verification limits

The audit did not access the cloud directories named by the pilot records, so their current remote presence and byte content were not revalidated. It did not inspect native timing values, run SQLite analysis, run the simulator, or compare compute/step accuracy. Those omissions preserve the acceptance-data boundary and are why this report claims provenance status only.
