# Qwen TP2 Embedding Reduction Diagnostic

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-14 | Prepared and submitted the isolated production embedding probe using recorded native dimensions and existing strict reduction replay. |

The P4 frontier still requires TP2 work and formal timing. Existing native/fake audits prove matching initial parameters, batch fields and module layouts, while fake TP ranks1/3 have zero MoE inputs. Inspected VocabParallelEmbedding.forward masks nonlocal vocabulary rows, then calls reduce_from_tensor_model_parallel_region. The existing scaling reduce_wrapper returns its local tensor; it supplies no peer contribution. The next diagnostic tests this first communication boundary without editing frozen production source.

Prediction recorded before GPU execution: matching initialized shards must yield an all-zero raw rank1 embedding when all synthetic tokens belong to rank0. A second synthetic profile crosses the vocabulary partition and must reveal missing peer values on both raw ranks. The existing DenseReductionCapture and DenseReductionReplay must reconstruct every actual TP2 SUM output exactly from local plus peer operands, refusing nonexact local work and never copying a reduced result. This is an isolated forward/value capability; no full Qwen, native-dataset, backward/state or timing pass is inferred.

Script: `tests/integration/megatron_fidelity/probe_qwen_tp_embedding.py`. Configuration `qwen_tp_embedding_configuration_1113aq.json` derives TP2/vocab49408/hidden1024/sequence256/MBS1/layers12/heads16/BF16/seed1234/init_std0.02 from the retained actual tensor_parallel/rank1 audit. Profiles are named lower_vocab and both_vocab_shards and explicitly synthetic. Native uses two physical TP ranks; fake ranks0/1 run separately on one physical device. The script checks actual initialized weight identity, profile/input identity, complete strict replay and reduced output identity.

CPU preflight executed under Python3.10.6 and `/data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python`:

- Python3.9 AST parsing for the probe and launcher: PASS.
- Probe `--dry-run` with the actual configuration: PASS, exactly one two-rank native command and two singleton fake commands.
- `bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-qwen-tp-embedding-launch-1113aq.py --dry-run`: PASS using the actual SDK serializer and required nodeAffinity excluding Dense0346. Exact output `/data/ycfeng/tmp/megatron-qwen-tp-embedding-launch-dry-run-1113aq.json`.
- Every active Dense source/input hash matches before submission; all transitive production imports/reducer/runtime are reused from prior completed old-image verification. No environment installation or core source edit.

Actual launch: `bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-qwen-tp-embedding-launch-1113aq.py > /data/ycfeng/tmp/megatron-qwen-tp-embedding-launch-1113aq.log 2>&1`. Owner95121 must remain alive until terminal consumption. TwoH800/16CPU/64GB/codesign, company image and localNFS from the submission receipt; task total3H800 with Dense1 remains below8. Required node exclusion is serialized before submission and will be checked against the actual placement. Source/input hashes are frozen for this new reader, independently of Dense's276-file freeze.

Business destination `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/qwen_tp_embedding_1113aq`; local result `qwen_tp_embedding_1113aq.json`; submission/terminal/hash evidence `qwen_tp_embedding_submission_1113aq.json`. Actual device, runtime, input/weight/output results, owner/container terminal and source release are pending. This experiment produces no predicted/actual milliseconds, so absolute/relative timing errors are unavailable.


CPU regression verification, 2026-11-14: `TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python -m pytest tests/unit_tests/profiler/test_qwen_tp_embedding_replay.py -q`:4PASS1.90s, one existing Torch TypedStorage deprecation warning. The tests execute the actual VocabParallelEmbedding.forward source on explicit BF16 CPU shards, preserving its masking and reduction call. Lower-vocabulary, mixed-shard and upper-vocabulary fixtures reproduce the raw missing-peer outputs and verify strict local-plus-peer reconstruction. Changed local weights are refused before replay consumption. Native reduced outputs in these CPU tests are mathematical fixtures, not actual NCCL measurements; the queued GPU probe remains required to qualify real collective arithmetic and initialized parameters.

Unique GPU job exp-1114-000233-262573 is Starting, owner95121 alive,280source/input hashes unchanged. Required nodeAffinity excludesDense0346; actual placement/runtime/business are not yet available. Dense exp-1113-233310-179776 remains Running, owner65086 alive,276hashes unchanged. No duplicate job or environment installation was performed.
