"""Read the historical producer's source pins from this checkout's committed copies."""
from contextlib import contextmanager
import json
from pathlib import Path
from unittest.mock import patch

import context_operands as wire
import target_dense_timing_matrix as timing


@contextmanager
def archived_sources(case):
    # The strings in the sealed manifest are producer identities. Keep those strings
    # while hashing local bytes; a moved or missing file still fails its normal check.
    owner = json.loads(case.evidence()['native_submission'].read_bytes())
    task = Path(owner['receipt_path']).parent
    origin = task.parents[len(timing.TASK.relative_to(timing.ROOT).parts) - 1]
    paths, sha = wire.source_paths, timing.sha256

    def local_sha(path):
        path = Path(path)
        if path.is_relative_to(origin):
            path = timing.ROOT / path.relative_to(origin)
        elif origin.parent.name == '.worktrees' and path.is_relative_to(origin.parent):
            # Some releases also pin a recipe or a prior CPU capture from a third checkout.
            _, *relative = path.relative_to(origin.parent).parts
            path = timing.ROOT.joinpath(*relative)
        return sha(path)

    def source_paths(window, target, packages):
        result = paths(window, target, packages)
        if window.configuration == case.configuration:
            result[origin / case.configuration.relative_to(timing.ROOT)] = result.pop(case.configuration)
        return result

    with patch.object(timing, 'sha256', local_sha), patch.object(wire, 'source_paths', source_paths):
        yield task
