# Actual native TP2 input qualification

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-14 | Prepared the existing actual-input qualifiers and started the unique CPU continuation waiting for nativeTP2. |

The existing native capture owner76600 remains unique and waits for Dense GPU release. New CPU continuation owner52203 allocates no resources while waiting. It will run only after the actual native job is Succeeded, its containers exited 0, unchanged source hashes are recorded, and complete native work is published. It does not submit another native or fake GPU job.

Command: `bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-qwen-tp2-qualify-launch-1114i.py`. Receipt: `qwen_tp2_qualification_submission_1114i.json`. Worker: `/data/ycfeng/tmp/megatron-qwen-tp2-qualify-worker-1114i.py`. CPU preflight: Python 3.10.6 import and Python 3.9 grammar PASS; actual SDK `--dry-run` serializes0 GPU / 8 CPU / 64 GB / codesign, pinned company image and current local `/data/ycfeng` source. Existing qualifier/runner CLI flags were checked; their prior local/company runtime validations are retained rather than repeated. Fifteen prepared source/input hashes, including the launcher, must remain unchanged through the wait. The actual native work report hash is added after publication.

The worker invokes existing scripts in order: `qualify_qwen_parallel_inputs.py`, `prepare_qwen_pipeline_replay.py`, `qualify_qwen_optimizer_inputs.py --threads 8`. It verifies the actual two native steps on all eight TP2/PP2/EP2 ranks, reconstructs communications from sends, stages only qualified pipeline tensors, and requires exact singleton/DP2 reductions plus one fixed MP4 scalar tree across both steps. It then invokes the existing `run_qwen_expert_receive_probe.py --ranks 0 --dry-run` using those actual ready paths, preserving scheduler and native-work identities. Any arithmetic or completeness failure remains a failure and prevents the prepared fake command from being declared ready.

Cloud destination: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/qwen_tp2_inputs_1114i`. Actual output paths will be `parallel_ready.json`, `pipeline_ready.json`, `optimizer_ready.json`, and `rank0_command.json`. Selected business result: `qwen_tp2_qualification_1114i.json`. There is no job name or native arithmetic result yet. This continuation consumes actual operands when available; previous synthetic CPU checks are not its evidence. Formal 5/10/3 timing, full fake GPU state and migration remain pending.
