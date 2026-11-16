# Target Dense Rank0 Strict Fake Validation

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-17 | Independently verified completed results and historical terminal evidence; corrected current status. |

PASS for target Dense rank0 arithmetic and recorded state. The complete 15-step native/fake comparison has six exact initial fields, 255 exact step-field comparisons (17 fields per step) and 60 pipeline receives. Initial model/optimizer/scheduler/RNG, gradients before/after DP, optimizer decisions/moments/weights and RNG after each step follow the existing strict identity contract. That unchanged contract ignores only raw_sha256 (negative-zero representation); recorded value identities, fields and tensor layouts compare exactly. No tolerance or result copying was introduced. This is one rank and one state window, not formal timing or full migration acceptance.

Worker used Python3.12.13/Torch2.11.0+cu130/TE2.20.2/NCCL2.28.9 on one H800, the pinned core_v0.20.0/685fb8bd970185e9ac3283fe32a5d6667bf4b268 and qualified original native inputs. The native NaN-check setting False was restored to the same value in fake execution. No runtime installation occurred.

Exact workload: `/data/ycfeng/envs/megatron-core020-cu130/bin/python -u tests/integration/megatron_fidelity/target_dense_fake_work.py --target-source /data/ycfeng/tmp/megatron-target-685fb8b --native-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_operands_1115fk --qualification-report /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_qualification_1115fo/qualification.json --output-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_strict_fake_1115hr/rank0 --rank 0`. The absolute script path and launcher environment are retained in target_dense_strict_fake_business_1115hr.json and its submission receipt.

Independent read-only cloud verification commands are in test_report_2026-11-17_dense_rank3_same_cmd.md; megatron-cloud-verification-1117a.py recomputes every field comparison from original native and candidate audits. Business SHA256 b6e1e5600d27dbd9b83b67f2771d5c3c88aa1abd78b2a0d8c393d2c9df3fbaae; native audit f50bd70f4f0b346ac04f5d9f399cb6667797ca78ab5ec056a633a7a127be23e4; candidate audit bfe8857fdd34e45cc2f08f94a926d847eeb4d99c01603d814e856534ae954036. Canonical reports/tensors remain under the personal cloud directory; no large tensors were copied locally.

Fresh personal API confirms exp-1115-072942-375493 Succeeded on November15,2026; saved terminal receipt confirms H8000346/container0/restart0/exact image/local NFS. All1663 frozen source hashes match; source freeze released. Old tool session is unavailable and owner process absent, so owner tool exit code remains UNKNOWN. Native work, worker returncode0 and terminal evidence independently pass. Completed evidence is in completed_cloud_verified_1117b.json and completed_readers_history_1117b.json on the diagnostic branch.

Target Dense ranks1–3 and formal compute/step/overlap remain unqualified. Proceed with the already qualified target Qwen native entry within the eight-H800 ceiling; do not repeat passed rank0 state or communication measurements.
