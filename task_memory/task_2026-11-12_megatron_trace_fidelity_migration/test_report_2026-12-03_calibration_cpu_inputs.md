# Calibration CPU input verification and publication handoff

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-03 | Independently verified the executor's exact train32 native cache and all required split samples; recorded preservation checks and lead-owned publication handoff. |

## Result and scope

**PASS_REGISTERED_NATIVE_READBACK.** This assignment created no dataset caches and did not repeat the executor's preparation. It reused the completed native build/readback artifacts after inspecting the executor result and final handoff. No source, fixture, registry, requirements, progress, ticket, existing report or executor-owned scratch file was edited. No Git, package installation, compilation, cloud access, platform/authentication or GPU allocation was performed.

This report addresses the CPU input prerequisite only. It makes no source closure, review approval, GPU permission, clock-v2 or Criterion 7 decision. The lead resumes the same reviewer with this evidence and the executor handoff.

Authoritative decisions were read in the sibling consolidation task's `requirements.md` (latest local-delegation supplement), `plan.md`, and Ticket 05. The operational finding is in `review_track_b_r20_2026-12-03.md`. The independent `verify_exact_inputs.py` was inspected but not executed because it also invokes Git and writes the other reviewer's scratch. Exact plan construction was independently repeated through `submit_late_peer.prepare` without platform calls.

## Exact plan and expected inputs

- Marker: `20261202cal01`; run: `cc26b659885e5b75801a487f89239900`.
- Pinned target: `/data/ycfeng/tmp/megatron-target-685fb8b`, expected target revision `685fb8bd970185e9ac3283fe32a5d6667bf4b268`; all 1,845 plan source pins matched before and after verification. No Git command was used to infer revision.
- Plan stdout: 339,036 bytes; SHA-256 `a0140536c0b0c4c0d85cccace3c0b16dcee005bc6d7ad1bfaf0dddb3946f7842` (matches the independent reviewer and executor).
- Workload unchanged: 8 training iterations, global batch 4, sequence length 4,096, TP1/PP4/CP2, BF16, native MockGPTDataset with NullTokenizer vocabulary 51,200, seed 1,234. Five warmups remain part of the eight iterations.
- The actual native `get_train_valid_test_num_samples()` returned **(32, 4, 4)** while the unchanged provider executed. The evaluation counts are nonzero: `--eval-iters 1 --eval-interval 100000` requires one four-sample validation/test target.

| Split | Expected requested samples | Actual requested/checked | Expected = actual cache identity | Available native samples |
| --- | ---: | ---: | --- | ---: |
| train | 32 | 32/32 | `cd7b1a02b1212f87fbddc0e807a8fc6a` | 16648 |
| valid | 4 | 4/4 | `eef068555ccb48973955c050b69c8a1d` | 16640 |
| test | 4 | 4/4 | `0375cef14b448c10af84ed079d96e188` | 16671 |

Available lengths exceed the requested minima because the native helper materializes one full mock-document epoch. This is expected; it does not change the identity's `num_samples=32` requirement.

## Native verification: expected versus observed

Two fresh CPU processes invoked the existing generic `capture_target_native.py --prepare-only --device-capability 9 0` path with the **unchanged full plan argument array**, using only its existing cache override to read the executor's prepared cache. No named 15-step case or `--late-peer-plan` was substituted. A read-only `sys.setprofile` observer retained the actual native provider return values; no provider, dataset, CUDA implementation or model state was replaced. The existing capture's CPU device metadata and singleton Gloo/logical-group mechanism were reused as explicitly clarified by the lead.

| Check | Passing condition | Actual result |
| --- | --- | --- |
| Native source and helper load | Pinned entry and existing compiled helper; no build/install | PASS; existing helpers_cpp imports, both native helper checks pass. |
| Exact argument preservation | Prepared `arguments` equals plan array | PASS in both processes; only CPU preparation cache destination differs. |
| Split requests and sample shapes | 32 train + 4 valid + 4 test; each token/label/mask/position vector length 4,096 | PASS, 40/40 samples per process, CPU tensors. |
| Token and label content | Independently reconstruct all requested samples from document positions and native mock token arithmetic | PASS, exact equality; tokens/labels are int64 and within vocabulary. |
| Position/loss/attention masks | Positions 0–4,095, all-one float32 loss mask, bool upper-triangular attention mask [1,4096,4096] | PASS for all 40 samples per process. |
| Full index contents | Document IDs exactly cover each split; every sample boundary advances 4,096 tokens; shuffle is a complete permutation | PASS for every row in all three arrays/splits, not merely the first 40 samples. |
| Deterministic indices | Reproduce seeded document/shuffle permutations in memory using the configured seed | PASS for all splits; no cache generation or preparation entry was called for this check. |
| Reproducible samples | Repeat each native sample and compare fingerprints across fresh processes | PASS, 40/40 complete sample fingerprints identical. |
| Native load path | All nine arrays loaded from the selected existing cache, read-only NumPy memmaps; no rebuild | PASS, exact filenames and `mode='r'`; native logs show three split loads. Python audit hook denies writes to executor/registered caches. |
| CUDA/distributed cleanup | No CUDA initialization and no remaining process group after CPU prepare-only returns | PASS. No model training. |
| Old cache/source preservation | Old bytes, SHA-256 and mtimes unchanged | PASS, all 16 existing registered cache files and 1,846 source/interpreter files. |

Index details:

| Split | document/sample/shuffle shapes | Document ID range | Sample document-index range | Sample offset range | Shuffle range | Observed token range |
| --- | --- | --- | --- | --- | --- | --- |
| train | `[33333]` / `[16649, 2]` / `[16648]` | [0, 33332] | [0, 33332] | [0, 4084] | [0, 16647] | [1, 51199] |
| valid | `[33334]` / `[16641, 2]` / `[16640]` | [33333, 66666] | [0, 33333] | [0, 4085] | [0, 16639] | [1, 51199] |
| test | `[33333]` / `[16672, 2]` / `[16671]` | [66667, 99999] | [0, 33330] | [0, 4057] | [0, 16670] | [1, 51199] |

## Exact commands and environment

Paths used below:

```bash
S=/data/ycfeng/tmp/calibration_cpu_inputs_20261203
E=/data/ycfeng/tmp/codex-implement/6f3fd124-eb87-4913-8016-735642889f9e/r20
CACHE=/data/ycfeng/tmp/megatron-core020-dense-te-cp2-s4096-pp4-det-cache
P=/data/ycfeng/envs/megatron-core020-cu130/bin/python
bash "$S/run_cpu.sh" validate_existing.py scratch1 "$E/exact-inputs/cache" > "$S/validate-scratch1-recipe.log" 2>&1
bash "$S/run_cpu.sh" validate_existing.py scratch2 "$E/exact-inputs/cache" > "$S/validate-scratch2.log" 2>&1
# Lead can run this read-only validation AFTER exclusive publication:
bash "$S/run_cpu.sh" validate_existing.py registered "$CACHE" > "$S/validate-registered.log" 2>&1
```

Both scratch commands exited 0. The wrapper executes `timeout 60s systemd-run --user --scope -p MemoryMax=30G "$P" -B ...` from `$S/cwd`. Python is **3.12.13**, Torch **2.11.0+cu130**, NumPy **2.2.6**. `P` resolves to `/data/ycfeng/envs/cpython-3.12.13-linux-x86_64-gnu/bin/python3.12`; `3.12.13` was version text, not an executable basename. No conda environment was activated or changed.

The complete actual wrapper is retained at `$S/run_cpu.sh`; expanded native capture commands are `$S/native-scratch{1,2}.cmd`. The wrapper explicitly sets target-first `PYTHONPATH`, empty `CUDA_VISIBLE_DEVICES`, `PYTHONDONTWRITEBYTECODE=1`, `PYTHONNOUSERSITE=1`, `PYTHONSAFEPATH=1`, rank/local-rank 0, world 8, one CPU thread per numerical library, `NVTE_ALLOW_NONDETERMINISTIC_ALGO=0`, `CUDA_DEVICE_MAX_CONNECTIONS=1`, `GLOO_SOCKET_IFNAME=lo`, offline HF/disabled W&B, and all temporary/cache locations below S. The existing released recipe's `LD_LIBRARY_PATH`, `NVRTC_PATH`, `CURAND_PATH`, `CUDNN_PATH` and `TRITON_LIBCUDA_PATH` are exported **before** Python startup. All values and the unchanged complete workload argv are in the retained wrapper/command files.

## Publication handoff: only four new registered files

Source directory (executor-owned, read-only to this assignment):

`/data/ycfeng/tmp/codex-implement/6f3fd124-eb87-4913-8016-735642889f9e/r20/exact-inputs/cache`

Destination directory:

`/data/ycfeng/tmp/megatron-core020-dense-te-cp2-s4096-pp4-det-cache`

| File basename (same at source and destination) | Bytes | SHA-256 |
| --- | ---: | --- |
| `cd7b1a02b1212f87fbddc0e807a8fc6a-MockGPTDataset-train-description.txt` | 633 | `11d47cef2209bd545a22a92bfd28178b5fbf7684d0d565a6ebf390261db5d910` |
| `cd7b1a02b1212f87fbddc0e807a8fc6a-MockGPTDataset-train-document_index.npy` | 133460 | `1ad9dfa7d36c9256d61a45529855b897b2e236a117520c835e1b39b5fb9096d3` |
| `cd7b1a02b1212f87fbddc0e807a8fc6a-MockGPTDataset-train-sample_index.npy` | 133320 | `c60cec792e0547954e1acfa88f0d631dc930728fdda601165ce48dc6b8e596f2` |
| `cd7b1a02b1212f87fbddc0e807a8fc6a-MockGPTDataset-train-shuffle_index.npy` | 66720 | `dda7414845ca8a240a76ce99fc735995a938e79c804bce4d96be987b5ab18837` |

Total: **334,133 bytes**. The four train files were generated by the executor, not this assignment. All eight valid/test files already match the registered files byte-for-byte. Do not copy or rename an unrelated 8- or 60-sample identity.

The registered directory is root:root 0755 and not writable by uid 10250. The lead owns authorized privileged publication, with exclusive creation and no replacement, chmod or chown of existing files. This assignment did not execute sudo or publish any cache file. If any destination exists, compare against the exact manifest rather than overwrite it. A partial publication is not ready until all four files and the complete registered-path native readback pass.

Publication manifests (relative names):

- `E/exact-inputs/train32.sha256`: 550 bytes, SHA-256 `f4419e5ea6fdbeb0d7d3a49667696bad681f972eb0f19c5e213eb5cf16dbae3e`.
- `E/exact-inputs/all.sha256`: 1,646 bytes, SHA-256 `6138d2b00cd871c52ad16bcdeb295f64448e890c0f2a14e67440e26d53429d51`.

Minimal read-only publication check:

```bash
(cd "$CACHE" && sha256sum --quiet -c "$E/exact-inputs/all.sha256")
# Then run the registered-path native validator above with a fresh output tag.
```

At report finalization, the lead-published registered path passed the same independent native validator; all 40 sample fingerprints match scratch, and no old cache file changed.

## Preserved identities and evidence

The 16 old registered cache files total **1,336,712 bytes**. `S/cache-before.json` records each old filename, bytes, SHA-256, mtime and mode; all hashes and mtimes were independently rechecked after both native validations. `S/sources-before.json` covers all 1,845 plan pins plus the resolved interpreter binary (1,846 files); all hashes, sizes and mtimes remain unchanged. This is a preservation check, not a source-closure verdict.

| Evidence | Bytes | SHA-256 |
| --- | ---: | --- |
| `S/exact-plan.json` | 339036 | `a0140536c0b0c4c0d85cccace3c0b16dcee005bc6d7ad1bfaf0dddb3946f7842` |
| `S/cache-before.json` | 4950 | `b7d86110b5bb9e76e7006bc0ed56aab47272ec29ee1f9d81877365267406c083` |
| `S/sources-before.json` | 489451 | `5294d20d80a7ee84063f4a9dae0ef436d76059bdff8731b82e2887b62e4ba5f5` |
| `S/validate_existing.py` | 11354 | `f380366aeb72853e8ba1e1d7f8ed2cf2fd381c4b96706a912e0c7450e7760c65` |
| `S/run_cpu.sh` | 2065 | `c2587c5f99e6294062195e31691acea740fd4bd7ae2c008e2b657269b3c0c3d7` |
| `S/validation-scratch1.json` | 12235 | `b69d8f0ed2b5822ff0b9f3c64fffb03db6bd745657bcca1ded2179b7467084ee` |
| `S/validation-scratch2.json` | 12235 | `1b5d4cfa4fddffc37a9c50e97d0d3730beb23f004d2cddccce1fbf1bc177a218` |
| `S/validation-receipt.json` | 3893 | `eaa39260d40536eb4bb9b1f5a8e430561771824032886c5519b2c11a7bd96767` |

Selected unchanged native source/binary hashes:

| Path relative to target | SHA-256 |
| --- | --- |
| `pretrain_gpt.py` | `ead299ef4e42cd444a931fe61d5778b274acae572d9fca3025de5549dd2c02f5` |
| `megatron/training/training.py` | `8b00df47652bb8989b8f176d71c4c51fb63773f788f216c9d1c7a17fc6744de9` |
| `megatron/core/datasets/megatron_dataset.py` | `a7312b523c27a2e260f1344f26ed7f068bdb82a5f18223908bfd478b7e3db2cb` |
| `megatron/core/datasets/gpt_dataset.py` | `8b6c260401880c7ac8b1294ba39dca24e96cd43b5dfd50465869be40a637bf58` |
| `megatron/core/datasets/helpers_cpp.cpython-312-x86_64-linux-gnu.so` | `1b96587de5df965624478bfe98c1d363694196c43a9b7f02f99b4b415a4c658c` |

## Retained failures, corrections and limits

- Initial direct native argument validation omitted the existing CPU device metadata option. It stopped at `arguments.py:1380 -> get_device_arch_version -> torch.cuda.get_device_properties`, reporting `RuntimeError: Found no NVIDIA driver`. The failed CPU bootstrap attempted a local driver query; it did not allocate GPUs. `S/preflight.log` and exit 1 are preserved. The lead explicitly clarified that the existing `--device-capability 9 0` path is authorized; no new CUDA replacement was introduced.
- The first preservation-script attempt incorrectly expected zero validation/test targets. Reading the frozen `--eval-iters 1` arguments corrected this to 4/4. The failed `S/postcheck.log` and passing `S/postcheck-final.log` are preserved. This assertion did not change any training argument or cache.
- The first independent reload harness set the released library-path variables inside Python, after the dynamic linker had initialized. Import failed with `OSError: libcudnn_graph.so.9: cannot open shared object file`. `S/validate-scratch1.log` preserves exit 1. Applying the existing executor/worker recipe at interpreter startup fixed the cause; both subsequent native validations passed. No packages, binaries or runtime sources were modified.
- `S/blocked-receipt.json` is an initial checkpoint, **superseded** by `S/validation-receipt.json` and this report after the lead's clarifications and reuse direction. No historical failed log was deleted or relabelled as a pass.
- Content validation covers all **40 samples required by the exact planned schedule** and every row of all index arrays. It does not iterate all 49,959 available epoch samples or claim GPU/model/numerical training validation. Reproducibility covers repeated native reads and seeded permutation reconstruction; it does not duplicate cache preparation.
- No broad r20 suites or historical review tests were rerun. Same-reviewer disposition and all GPU/platform admission checks remain with the lead.
