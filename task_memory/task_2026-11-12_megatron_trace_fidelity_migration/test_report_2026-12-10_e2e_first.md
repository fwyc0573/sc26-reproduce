# Ticket 10: full-step replay against original eight-H800 measurements

| Date | Modification History |
| --- | --- |
| 2026-12-10 | Replayed the historical control; exercised the production admission and the target parser. |

The requested case is `expert_replicas_overlap`, TP1/PP2/EP2/DP4/CP1, 8 H800, BF16, sequence length 256, global batch 32. Compare the median of all ten predicted global step times with the median of the corresponding ten trace-off native rank maxima. Keep every measured ordinal (5–14). Formal limits: compute error ≤5%, step error ≤10%, all three repetitions; no clipping or scaling. The diagnostic and adjacent runs below do not qualify formal positions.

The current engine (`2c157ca`, Python 3.12.13, CPU execution with `H800_SXM`) replayed all 30 historical **non-overlap** steps. Each used eight original rank traces and both original stage schedules. The control passed: all 30 agreed with their original predictions at output precision (maximum difference 0.00 ms). Accuracy versus the historical native measurements failed in repetition 0:

| Repetition | Predicted median (ms) | Native median (ms) | Absolute error (ms) | Relative error | Samples over 10% | Median verdict |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | 779.950 | 665.728 | 114.222 | 17.16% | 10/10 | FAIL |
| 1 | 774.120 | 779.612 | 5.492 | 0.70% | 1/10 | PASS |
| 2 | 765.085 | 731.541 | 33.544 | 4.59% | 1/10 | PASS |

The first miss, repetition 0 ordinal 5, was 822.590 ms predicted against 700.166 ms actual. This discrepancy predates the current changes. Between repetitions 0 and 1, native median changed by 113.884 ms versus 5.830 ms predicted. These values alone do not assign the difference to host dispatch, communication or kernels. The two-repair stop for Ticket 09 still holds.

For **overlap**, the native six-window owner `1ea85bef-f681-41c4-a56b-c581c2b82b3d` passed independent input checks. All 1,944 source digests and 51 worker dependencies checked with no drift. The production `prepare_matrix` returned its actual refusal: no registered `rank0/strict` elapsed bound; the case has no bounds for any of the 32 units. Native/fake residual policies also remain undefined for formal compute attribution. The explicit same-native input passed independently; these are distinct checks. All ten measured ordinals from each of the two existing stage representatives passed the real parser. No missing peer was synthesized. Six further diagnostic plans validated against their same-rank strict originals; SDK serialized all six without submission. These facts establish neither a complete overlap step nor an error percentage.

Reproduction and compact evidence: [scripts, original identities, digests, per-step values and review](phase_m_expert_overlap_20261210_e2e_first_cpu.tar.gz). Interpreters: `/data/ycfeng/envs/megatron-core020-cu130/bin/python` for the engine; the existing `env.bash` selects the site StepMind Python for SDK checks. Worktree: `trace-fidelity-cp2-consolidation`. The evidence bundle preserves exact per-step subprocess argv and environment under `historical/runs/*/record.json`. Commands from this run:

```sh
S=/data/ycfeng/tmp/t10-e2e-pAUSqT
E=/data/ycfeng/tmp/qovref2-formal-cpu.dnhIGCCp
P=/data/ycfeng/tmp/d10qov3-rep0-six-cpu.8xcqXR
Q=/data/ycfeng/tmp/d10clk2-readiness/expert-overlap-qov3
PY=/data/ycfeng/envs/megatron-core020-cu130/bin/python
for batch in first rep0-rest rep1-2; do systemd-run --user --scope --quiet -p MemoryMax=30G /usr/bin/python3 -B "$S/history/capture_and_replay.py" "$batch"; done
"$PY" -B "$S/history/compare_history.py"
bash "$E/run.sh" prepare matrix operand bindings
bash "$E/detail.sh" closure policies workers
bash "$P/run.bash"
/data/ycfeng/tmp/stepmind-env/bin/python -B "$P/verify.py"
for r in 0 2 3 4 6 7; do bash "$Q/env.bash" "$S/sdk/rank$r/fresh-sdk.py"; done
PYTHONPATH="$PWD/tests/integration/megatron_fidelity" SIMULATOR_HARDWARE_TYPE=H800_SXM CUDA_VISIBLE_DEVICES='' "$PY" -B "$S/run_overlap.py" "$S/overlap" --read-ranks 1 5
```
