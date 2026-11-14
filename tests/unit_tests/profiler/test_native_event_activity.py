"""Check event synchronization boundaries without borrowing a later scalar's wait."""

from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tests/integration/megatron_fidelity"))
from compare_native_event_activity import scalar_event_observations
from test_native_cmd_activity import scalar_capture


def test_event_wait_reports_prequeued_compute_separately_from_scalar_event_time():
    step, commands, synchronizations = scalar_capture()
    result = scalar_event_observations(step, commands, synchronizations)
    assert [row["prequeued_compute_active_ms"] for row in result] == [40 / 1e6, 40 / 1e6]
    assert [row["event_sync_host_ms"] for row in result] == [38 / 1e6, 38 / 1e6]
    assert [row["reported_scalar_event_ms"] for row in result] == [10, 10]


@pytest.mark.parametrize("fault", ["first_sync_missing", "duplicate_sync", "different_thread"])
def test_event_scalar_refuses_missing_or_ambiguous_synchronization(fault):
    step, commands, synchronizations = scalar_capture()
    if fault == "first_sync_missing":
        synchronizations.pop(0)
    elif fault == "duplicate_sync":
        synchronizations.append((115, 148, 1))
    else:
        synchronizations[0] = (112, 150, 2)
    with pytest.raises(ValueError):
        scalar_event_observations(step, commands, synchronizations)
