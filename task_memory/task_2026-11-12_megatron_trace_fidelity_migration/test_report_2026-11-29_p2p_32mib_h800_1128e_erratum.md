| Date | Change |
| --- | --- |
| 2026-11-29 | Issued dated, hash-linked erratum for `h800_1128e` per `xhigh` spending-gate review `ae43a342` (`F001`, `F002`, `F003`), holding final Slice A merge while preserving all `h800_1128e` files byte-for-byte. |

# Erratum and Decision Record: Ticket 05 Slice A `h800_1128e`

## Status Declaration

**acquisition PASS, simultaneity 9/9, matched skew 14/15, minimal bounds unresolved, spending width unknown**

This record amends the conclusion of `test_report_2026-11-29_p2p_32mib_h800_1128e.md` in place via an external erratum per `codex-review` `ae43a342-118f-40ea-a37e-30efab2ceadf` (`F003`). The original report, registration plan, local/cloud archive, analysis output, and source commit remain **preserved byte-for-byte unchanged**. `h800_1128e` is **not promoted** to a spending-qualified transport price, and the final Slice A merge into `trace-fidelity-cp2-consolidation` is held pending remediation of `F001` and `F002` on a fresh recapture marker (`h800_1128f`).

## Preserved Artifact Identities (SHA-256)

| Artifact | Path (under `t05-p2p-32mib` / `/data/ycfeng/tmp`) | SHA-256 |
| --- | --- | --- |
| Source commit | Branch `t05-p2p-32mib` HEAD | `5e6a79d1ac41bb2ce8b19d939256c5ecb42f21de` |
| Registration plan | `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/t05_p2p_plan_h800_1128e.json` | `be7342214904eba7f386272dd037e14470c114f533fc9cdfd964e46f31d7922a` |
| Archive inventory | `/data/ycfeng/tmp/t05_p2p_h800_1128e/inventory.json` (`51/51` files) | `9e4ca48380b4b879f5f58b0d1305d599c0e9c2777f9b087afd585e056d88ed6a` |
| Formal analyzer output | `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/t05_p2p_analysis_h800_1128e.json` | `9fef50a97ad646ade954a510bb3ebc21d12cd6eb0e6c49769b7238183d57787` |
| Original acquisition report (preserved intact) | `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/test_report_2026-11-29_p2p_32mib_h800_1128e.md` | `7d042b00b63af4b7f58888447002f575fb66e8d83bec26b71409d8f00afd98d8` |
| Spending-gate design review | `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/codex-review-t05-slice-a-1128e-design/codex-review-ae43a342-118f-40ea-a37e-30efab2ceadf/review.md` | Verdict `changes_required` (`0 P0, 2 P1, 1 P2, 0 P3`) |

## Reasons `h800_1128e` Does Not Clear Spending

1. **Report overclaim corrected (`F003`)**: `analyze_cp_p2p_benchmark.py` verified completeness (`0/675` incomplete), isolated validity, and `9/9` simultaneous cells (`>= 8/10`), and exported matching policy metadata — it did **not** evaluate the `15` per-cell matched-skew floor outcomes. The original verdict line stating *all matched-skew criteria passed* exceeded what the analyzer checked.
2. **Unresolved minimal-mode clean bounds (`F001`, `P1`)**: Minimal mode sampled `work.is_completed()` once too early (`~40 us` local offset). Only `2/58` admitted B waves and `0/28` admitted D waves satisfy `min(query) > max(eligible)`, leaving `lower = 0.0` on `7/8` directed keys in each of A and B (`52/240` A, `78/232` B, `29/240` C, `77/224` D exported rows; `83/240` D checks in `evaluate_t05_transport_sensitivity.py`). Four admitted waves (B `129`/`146`, D `443`/`445`) also failed the independent `250,000 ns` `max(eligible) - min(before)` spread cap.
3. **Matched-skew floor and uncovered grouped tails (`F002`, `P1`)**: `14/15` matched-skew cells passed (`>= 8/10`), but `C rep=2 pair=[4,5]` reached only `7/10` (waves `639`, `640`, `641` had no compatible A reference in either direction), and `8` distinct grouped waves left `14` uncovered wave-pair entries (`C: 155, 186, 626, 639, 640, 641`; `D: 671, 672` where D `671`/`672` were rejected for late post overlapping earliest release).
4. **Spending-gate status**: Both `CAPTURE_RELEASES` and `BOUNDS_APPROVALS` in `t05_spending_evidence.py` are empty; authenticated acquisition-only runs of `evaluate_t05_transport_sensitivity.py` return `rc=2`, `width=null`, `width_verdict=unknown`.