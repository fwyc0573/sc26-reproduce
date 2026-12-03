# Section 14. Track C r12 — verification of all-rank `allocation-v1` admission

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-03 | Added the r12 Section 14 verification supplement; the lead subsequently recorded the completed local general-purpose review without changing any measured result or test count. |

2026-12-03 continuation of [the operand-pilot report, Sections 1–13](test_report_2026-11-29_operand_pilot_bounds_cp1_cp2.md). This supplement concerns **Ticket 05 Criterion 5 only**. The previously published report is itself one of the 206 checked paths; it was not regenerated to run these checks.

**Result: PASS for Criterion 5's CPU admission checks, not for the spending gate.** Part 1 exited 0. Part 2's new/relocated suites passed; its unchanged legacy signature and final integrity check passed on a legacy-only continuation necessitated by pytest's CI output formatting. No new candidate regression was observed. The single local general-purpose review (configured high effort) returned `no_findings`; the lead accepted Criterion 5 in [the closure review](review_track_c_r12_2026-12-03.md).

## What was tested

The consumer was `target_dense_timing_matrix.unit_contract`, using the actual `allocation-v1` registry and the released `op1128a` / `cold2` files, not injected planner records. `target_timing_cases.resolve_allocation_bounds` authenticates the report bytes; `operand_pilot_evidence.measured_bound` binds each component to its rank, mode, plan, released owner and measurement; `verify_projection` compares the proposed bounds to the canonical analyzer projection. The pilot is not a formal replay receipt.

| Deterministic S4096 PP4 case | Released workers | Admitted units, all ranks | Largest admitted bound (minutes) | Projection SHA-256 (distinct from report SHA-256) |
| --- | ---: | --- | --- | --- |
| CP1 | 20 | 16: ranks 0–3, one strict + three whole repetitions per rank | 78.93862502301843 (rank 3, all three reps) | `ef287b405e3ce865df0cba0aad865a2480b17e22277bc4192c85497c192af4d2` |
| CP2 | 40 | 56: ranks 0–7, one strict + three repetitions in two parts per rank | 101.0329101965063 (rank 0, part 1 of all three reps) | `050c7fbfcc0fc74258288a9da966299e0aabdec721fda0d2ccd0e0399e9cd264` |

Both reports had `blockers={}` and `formal_eligible=false`. The cap is 105 minutes from allocation startup through publication, including cold children and profile flush; it is not measured formal step time. The unsplit CP2 strict units fit. The other 24 whole CP2 repetitions would exceed the cap (up to 198.785 minutes at a measured slowest reader of 144.500 MB/s); each was split into `off` + `on`, and `on_nvtx` + `on_nsys`. These splits are from the CP2 evidence, not from the eight-unit short CP1 policy. All four P/Q × visible/hidden `/opt` cold reads returned the pinned projections above, read the full 192-file manifest (the 180 worker triplet files exactly once per read), and refused all ten excluded case/API combinations.

## Tested identity and packaging

- Worktree: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation` (`WC`); baseline `61310c53f5b1df3f129e677a6731c0f945e724d9`; its published child `3cc09ab9e5588833c59b0a1984d20f4ffbfa13f4` (tree `13d70bba6985b3ee764c61da5497c345b11f475b`).
- Baseline-to-child path diff: exactly 209 paths (sorted list SHA-256 `f302fb3c479ef5dd2a948aad49fb0b0595532ff0838ac788c548271e15e9ef6f`): the candidate's 13 files under `tests/`, 192 sealed JSONs, the November 29 report, plus `progress.md` and tickets 05/06. `files206.txt` SHA-256 `648ab87285f74b8dfe6ae007de9e75065ddf87f3dffc39d0c5c2e43f54f1c18b`; sealed-manifest SHA-256 `5b1d0953cdd657b08209ddcea3b32c39bfa748b1890b6f98e623c8a0ba4956ab`. The 206 current files were regular `0644`, raw-compared to the WIP blobs and inventoried into `current206.sha256` (file SHA-256 `5d7c3ade25045441b1dd86ead5470cf37b30106044348ce52918a941dc5b4001`).
- r12 `tests13.sha256`: `42efe2612e1f2dcd730e6191ccabdc5bb959bad4929c8c43569e59f2c2f912ca`. Only the F1001 CLI and its test changed from r11's 13 hashes in Section 13: `operand_pilot_bounds.py` = `78c9d5b680237c5b098ffd40ed7c0efc8e62f87327effe850b2128c3880e4fea`, `test_operand_pilot_bounds.py` = `98be29364dc692a8a8d93f9bab5ce90c1eebce9815af7727f239f2f766fd3b78`. r12 `main()` writes the verified payload until all bytes have been accepted and flushes before success; the test uses a child-only `RLIMIT_FSIZE` on a real file. No implementation file was changed during this verification.
- `S=/data/ycfeng/tmp/codex-implement/8938460a-f105-4043-ade5-12be909385f6/r12`; original scripts and cancelled log in `/data/ycfeng/tmp/verify_wc_r12` were read-only. Part 1 still installed a **baseline `git archive` plus only 13 source/doc/test overlays and 192 sealed files**. It did not install the full WIP, old scratch, the four untracked test JSONs, `cold1`, lead's task records or reproduction directories as overlays. The F402 disposable repo used a private copy of the same original empty Git metadata instead of initializing a repository.
- Packaging diagnosis: the first private extraction inherited `umask 077`; F301 correctly refused the baseline `target_moe_work_audit.py` at `0600` (original packaged file `0664`). The incomplete matrix was stopped and its logs retained under `$S/../verification`. Final extraction used `umask 002` inside the private scratch, not a change to the world-readability check. A matrix startup was also retired before the first pair finished (`$S/../part2-cwd-preflight`): pytest prints **cwd-relative** legacy failure lines. Only the legacy command's cwd was moved from `$S/cwd` to `$S/..` (same depth as the historical cwd); its exact 25-line comparator was **not normalized or relaxed**. The test cells still explicitly use `022` and `077`.

## Part 1 results and file-access evidence

**PASS**, exit 0, `TRACK_C_R12_PART1_ALL_PASS`; `part1.log` SHA-256 `d424a4605ef2b25af74e752b6a4e1a3f93c7cbed6fc878646196dffbf496c5a1`.

| Check | Result |
| --- | --- |
| `/opt` with WC visible/hidden, P/Q | All four cold reads admitted both cases. With all 192 receipts removed, imports/short contracts/help stayed lazy and the two long contracts refused on P/Q. |
| F101–F104; F301–F304; F401–F404 | Passed on P/Q, including cold/warm tamper and symlink refusals, fresh planners + four negative controls per case, missing/shadow imports, empty/foreign registrations, wire proof and source drift. Import audit: 209 entries / 211 closure; offline loader audit: zero opens. |
| F701 and F801 focused pytest: WC **and compat visible** | P/Q each: 12 passed, 276 deselected (37.71 / 35.87 s), then 30 passed, 285 deselected (101.57 / 79.98 s). Producer preparation froze the live compat pin. Fresh **fixture** cold3 validated 20/40 owners and 16/32 units; that is not the genuine CP2 cold2 56-unit result. |
| F701 installed, F801 policy rotation and F901 real CLI | Cold/warm and policy-replacement readback reproduced the same pinned archives. Both `utf-8` and `utf-8-sig` pipes returned exact bytes without a BOM; tampered reconstruction failed with zero stdout. |
| F1001 real regular-file CLI | P/Q × WC/`/opt` × CP1/CP2. At 65,536 bytes, `-u`, `PYTHONUNBUFFERED=1` and buffered controls returned nonzero with **exactly the archive prefix**. At exact capacity both unbuffered modes returned 0, empty stderr and the complete pinned bytes in both encodings. Tamper returned nonzero before any bytes were written. 88 checked subprocesses: 48 limited, 32 exact and 8 tamper. |
| CLI layout and second checkout | 24/24 alternate layouts and 4/4 default layouts; 4/4 F601 case/interpreter pairs rejected live `--execute` in a foreign checkout without writes and allowed both read-only previews. |

Reconstructed archive identities (bytes / SHA-256): CP1 **1,226,367** / `5d220684733cdd965b533dc5ff32d4ce1c4f7254cb428e92293f415407cd7406`; CP2 **2,600,829** / `eed28a7de0df5d71b10770b52b8c0d3ee6db73948094e7594345a98dffd0d827`.

The P hidden `strace -f -e trace=file` had **61,397** lines including wrapper setup, **61,086** from interpreter exec onward; zero post-exec lines mentioned either producer checkout. The separate 18 open-family traces (`open,openat,openat2`, including subprocesses) were counted directly; numbers below are *trace lines*, not unique files. All 18 had **zero `libcuda.so` matches**, with both compat library and alias hidden. Nonzero WC hits are expected **only** in the WC-visible stages. This does not assert zero loader reads during producer preparation or focused pytest, where compat was visible.

| Scratch filename under `f701_{P,Q}/` | Checkout | P lines / WC hits | Q lines / WC hits |
| --- | --- | ---: | ---: |
| `installed.strace` | `/opt`, WC hidden | 20,453 / 0 | 20,412 / 0 |
| `tamper.strace` | `/opt`, WC hidden | 2,402 / 0 | 2,352 / 0 |
| `fresh_cold3.strace` | WC visible | 9,041 / 8,080 | 8,963 / 8,077 |
| `f801_wc.strace` | WC visible | 26,816 / 25,870 | 26,772 / 25,868 |
| `f801_opt.strace` | `/opt`, WC hidden | 18,169 / 0 | 18,121 / 0 |
| `f901_wc.strace` | WC visible | 8,547 / 7,017 | 8,263 / 7,003 |
| `f901_opt.strace` | `/opt`, WC hidden | 8,605 / 0 | 8,333 / 0 |
| `f1001_wc.strace` | WC visible | 31,051 / 25,721 | 29,960 / 25,659 |
| `f1001_opt.strace` | `/opt`, WC hidden | 31,253 / 0 | 30,206 / 0 |

`(cd "$S" && sha256sum -c --strict straces.sha256)` checks all 19 raw traces. Manifest SHA-256 `051f1eb4c39c260bc7c87edb191973c0c2232aeea4e4a5f170a2f1e12c3ece6d`. The F701/F801/F901 probe copies matched the previous section's hashes; the unmodified `f1001_probe.py` SHA-256 was `0766503714e3c3dd48e006a0d4c986df152a977b3de9559ee92c69a33ba6e09f`.

## Part 2 results

| Check | Observed result | Status |
| --- | --- | --- |
| `/opt` collection and node requirements | 126/288 collected, 162 deselected; explicit CP2 F1001 truncation/encoding, F901, loader, fresh and historical nodes present | PASS |
| Relocated `/opt`, P/Q × visible/hidden × `022`/`077` | All eight runs: **126 passed, 162 deselected** each. Seconds P/Q: visible `022` 278.17/226.59, hidden `022` 270.32/247.77, visible `077` 255.10/212.68, hidden `077` 255.32/209.27. | PASS |
| Full worktree P bounds + overlap, `022`/`077` | **315 passed** in each (601.54 / 585.10 s; 19 warnings each) | PASS |
| Worktree Q non-Megatron subset, `022`/`077` | **307 passed, 8 deselected** in each (539.32 / 533.49 s); same exclusion selector as original | PASS |
| P timing matrix, timing cases, PP4 qualification; long-context neighbors | **527 passed** (141.77 s, 118 warnings); **9 passed** (7.99 s, 19 warnings) | PASS |
| P legacy `test_fit_screen_inputs.py` + `test_fit_screen_route.py` | **8 failed, 91 passed, 17 errors**, pytest exit 1, 19 warnings. Exact sorted `FAILED/ERROR` signature equals the r4 baseline in all 25 entries, SHA-256 `3192bf067ccc7dae30cb6aae0630fc1cffd6b3a2e382e0975892c1ae39e3fe4e`. | Expected suite FAIL; non-regression check PASS |
| Post-run identity | 13/13 source/doc/test hashes OK; all 206 raw SHA-256 and modes unchanged. The protected `long_fit_pilot2.json` remained `unverified`, SHA-256 `840f5af5fc046ae5cbce260f8f2c916752050eb5f7e071981c06691a12b607f3`. Baseline `git diff --check` for `tests/` and empty-index checks passed. | PASS |

**Why there are two Part 2 logs:** The full script ran through the legacy pytest invocation (45.91 s) and exited **1** on the final `AssertionError: (25, 25)`. The old and new failure IDs and reasons agreed, but the inherited `CI=1` makes pytest 8.4.1 append a multiline reason after the node in the short summary (`_pytest/terminal.py:_get_line_with_reprcrash_message`). All 25 externally compared lines therefore differed despite equal test results. The first legacy log and basetemp are preserved under `$S/legacy_ci/`. With `CI` unset **only for the continuation**, the same two legacy files ran again (45.57 s, pytest exit 1). The original **literal line comparison**, all 13 post-run hashes and the `TRACK_C_R12_PART2_ALL_PASS` marker then passed; continuation exit **0**. No failure was filtered from either log; none of the preceding green suites needed re-execution. `part2.log` SHA-256 `baf2c521fa01870feef7a905d2409804c03d7a39d6beb06ba7bf4fa9cc2cd60b`; `part2_tail.log` `9c98c0c3c9c0147d8c3931cb802c24074c76221e9a5ee3e000617181543e7fe3`.

Across the **19** final pytest invocations (counting the legacy run with the matching signature once): **2,963 passed, 2,434 deselected, 8 failed and 17 errors**. The 25 non-passing entries were all the expected legacy baseline. The 19 invocations repeat tests across environments and are not a unique-test count; separate process-level probes are not included.

## Commands and environment

The copies below contain the exact Python, bwrap, `strace`, `pytest -k` and `--basetemp` invocations. Only scratch and packaging assumptions differ from the original scripts. Part 2 used the same completed, read-only `/opt` package while Part 1 continued with independent scratch copies. These are the commands for the recorded run, **not** a recipe to overwrite the logs: use a fresh `S` for any replay.

```bash
S=/data/ycfeng/tmp/codex-implement/8938460a-f105-4043-ade5-12be909385f6/r12
WC=/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation
P=/data/ycfeng/envs/megatron-core020-cu130/bin/python
Q=/data/ycfeng/tmp/stepmind-env/bin/python
bash "$S/run_verify_wc_r12_part1.sh" >"$S/part1.log" 2>&1
bash "$S/run_verify_wc_r12_part2.sh" >"$S/part2.log" 2>&1
env -u CI bash "$S/run_part2_legacy_tail.sh" >"$S/part2_tail.log" 2>&1
(cd "$WC" && "$P" -B "$S/postflight.py" "$WC")
(cd "$S" && sha256sum -c --strict straces.sha256)
(cd "$WC" && sha256sum -c --strict /data/ycfeng/tmp/codex-implement/29b3402b-8ac3-46d1-bd49-60d3247bf77b/protected.before)
```

P = Python 3.12.13; Q = 3.10.6 (with the original CPU-venv `site-packages` for tests that require it). Pinned target directory `/data/ycfeng/tmp/megatron-target-685fb8b` first on the runners' test import path, `CUDA_VISIBLE_DEVICES=''`, `SIMULATOR_HARDWARE_TYPE=H800_SXM`, bytecode and pytest cache disabled, temp/cache/trace outputs under `S`. The target is a source snapshot, not a Git checkout. Actual runner SHA-256: part 1 `5a9ff1c9b2faddf1bb46571536c486b7a5a0b772acbeccbb1eb3dc3c3cfdbb02`, part 2 `d50e7e023c6fb1c5a5cfd1d732771cf19c97ecfbdc5257688feefd2a994ced4c`; original hashes `f3467b7aab218974e1be5e3d2c81da8071a2044cbee505e16fcb176e703b54ce`, `5885d1e414d35b1493ca0d584a1e6f64b13cb1076508b37608e76a5637a5b7a7` respectively. `run_part2_legacy_tail.sh` (`10f34d3c28ab911749800feac065f1ac96719db51ac18a3e39efafff6b69e771`) is the part 2 environment prologue followed by its verbatim legacy-through-§7 tail. `postflight.log` (`8b6cd50b00ae7be7914e6c682d3d23e1f2ac770010c3a00077591eaf82cae93d`) independently tabulates the 19 traces, 19 pytest invocations, and final raw candidate identity.

## Limits and review handoff

No live H800 work, new cold worker, remote CPU qualification, formal 15-step replay, spending decision or publication was run. The package verifies offline admission; fresh operational CP2 preparation still requires the actual producing checkout and its structural artifacts/mirror. `t05_spending_evidence.py` is not present on this Track C checkpoint. No approval was added: the observed Track B definitions and the Track A approval module both have empty `CAPTURE_RELEASES` and `BOUNDS_APPROVALS`. Track A/B results and Ticket 05 as a whole are outside this conclusion.

For review, compare the baseline-to-WIP path set with `$S/{wip209.actual,wip209.expected}`, then check `$S/{tests13.sha256,current206.sha256}` from `WC`. Inspect the genuine projections in `part1.log`, the per-view F1001 results above, both Part 2 logs and the exact legacy signature. The sole repository addition for this verification is this dated supplement. The prior report, candidate sources, receipts, cold1 files and protected reproductions were not edited; Git index, closure commit and task records are not part of the executor's changes.
