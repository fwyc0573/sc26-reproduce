"""Qualify explicit CMD-only simulation input selection."""

import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tests/integration/megatron_fidelity"))


def test_requested_cmd_mode_prepares_every_rank_without_changing_durations(tmp_path):
    import json
    from prepare_old_dense_simulation import prepare

    controls = {"execution_completed": True, "strict_work_qualified": True,
                "warmup_steps": 1, "measured_steps": 1, "repetitions": 1, "commands": []}
    for rank in range(4):
        capture = tmp_path / f"rank{rank}_on.json"
        trace = f"rank:{rank}:forward_step(batch_id=4,duration={2.5 + rank},timestamp=1000.0,sub_operations=[])"
        capture.write_text(json.dumps({"samples": [{"ordinal": 0, "measured": False},
            {"ordinal": 1, "measured": True, "trace_records": [trace]}]}))
        controls["commands"].append({"rank": rank, "repetition": 0, "mode": "on",
            "tag": f"rank{rank}_on", "returncode": 0, "results": {"qualified_work": True},
            "command": ["python", "capture.py", "--output", str(capture)]})
    report = prepare(controls, tmp_path / "prepared", ("on",))
    assert len(report["samples"]) == 4
    for sample in report["samples"]:
        rank = sample["rank"]
        text = (Path(sample["event_directory"]) / f"rank{rank}.txt").read_text()
        assert "batch_id=0" in text and f"duration={2.5 + rank}" in text
    controls["commands"].pop()
    with pytest.raises(ValueError, match="every requested"):
        prepare(controls, tmp_path / "missing", ("on",))
