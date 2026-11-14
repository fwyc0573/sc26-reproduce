# Migration skill scalar evidence update

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-14 | Added the measured scalar synchronization decision and corrected historical TP2 state limits. |

Updated the existing repository skill `skills/megatron-capture-migration/SKILL.md` and its `references/verified-findings.md`. The scalar case routes future collective-accounting changes to the complete same-capture clock evidence before subtracting a communication interval from a coarse parent. The verified observation is approximately22ms prequeued optimizer compute inside the approximately24ms host scalar wall sum. It supplies a specific decision for future migration/fidelity work; it does not prescribe a new production timer or remove ordinary launch gaps.

The reference also binds the subsequently completed all-eight-rank TP2 two-step deterministic state gate to `test_report_2026-11-14_qwen_tp2_odd_state.md`. Historical CPU-only findings retain their original capability limits. The skill remains a draft: fixed-target migration, default/formal/overlap acceptance and stage A are unfinished.

Validation command: `PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/miles-agent-opd-cpu/bin/python /data/ycfeng/stepcode-codex-home/.stepcode/codex/skills/.system/skill-creator/scripts/quick_validate.py skills/megatron-capture-migration` (Python3.12.13). Expected valid frontmatter/name/no scaffold; actual `Skill is valid!`: **PASS**. A local path-resolution check verifies all13relative reference targets: **PASS**. The new observation is bound to the 120rank-step/240scalar activity report and independent14hash terminal verification. No behavioral subagent evaluation was run for this narrow documented-case update.
