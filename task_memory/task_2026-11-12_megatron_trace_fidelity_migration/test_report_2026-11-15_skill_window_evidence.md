# Migration Skill: Independent Window Evidence

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-15 | Recorded narrow skill update based on completed480-payload/448-held-out validation. |

## Change and scope

`skills/megatron-capture-migration/SKILL.md` now routes reused reduction schedules to the independent-window evidence in `references/verified-findings.md`. The reference records the historical schedule's6,355,476-element failure and the new fixedcycle's480exact payloads, including448 held-out payloads. It preserves the distinction between arithmetic qualification, current GPU work/state, physical NCCL identification and formal timing. The skill remains a draft; this does not qualify target migration or completeP7.

## Verification

```bash
/data/ycfeng/envs/miles-agent-opd-cpu/bin/python /data/ycfeng/stepcode-codex-home/.stepcode/codex/skills/.system/skill-creator/scripts/quick_validate.py skills/megatron-capture-migration
python3 - <<'PY_CHECK'
from pathlib import Path
import re
root = Path('skills/megatron-capture-migration')
targets = []
for file in [root / 'SKILL.md', root / 'references/verified-findings.md']:
    for label, target in re.findall(r'\[([^\]]+)\]\(([^)]+)\)', file.read_text()):
        path = (file.parent / target).resolve()
        assert path.is_file(), (file, label, target)
        targets.append(path)
print('RELATIVE_REFERENCE_TARGETS_PASS', len(targets))
PY_CHECK
```

Local validator Python3.12.13: `Skill is valid!` PASS. Relative references:15/15existingtargets, PASS. No new scripts, production behavior, invocation policy or global installation changed. This validates packaging and evidence reachability; it is not a behavioral skill evaluation. No running receipt includes these skill files.
