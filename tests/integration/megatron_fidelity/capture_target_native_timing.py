"""Wrap capture_target_native with an optional deterministic-backward context."""

import argparse
from contextlib import ExitStack
from functools import wraps
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

from audit_old_dense_work import deterministic_backward
from capture_target_native import add_timing_options


def resolve_timing_case(explicit, remaining):
    from target_timing_cases import CASES, get_case, training_arguments
    managed = os.environ.get('FIDELITY_NATIVE_TIMING_CASE')
    if explicit is not None and managed is not None and explicit != managed:
        raise ValueError('Native timing wrapper and worker name different cases')
    capture = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    add_timing_options(capture, required=False)
    _, argv = capture.parse_known_args(remaining)
    if explicit is not None or managed is not None:
        case = get_case(explicit if explicit is not None else managed)
        if not case.dense_te or argv != training_arguments(case, None):
            raise ValueError('Native timing arguments differ from registered attention case')
        return case
    model = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    model.add_argument('--transformer-impl')
    model.add_argument('--num-experts')
    options, _ = model.parse_known_args(argv)
    if options.transformer_impl in (None, 'transformer_engine') and options.num_experts is None:
        matches = [c for c in CASES.values() if c.dense_te and argv == training_arguments(c, None)]
        if len(matches) != 1:
            raise ValueError('Standalone dense TE timing requires one registered frozen argument list')
        return matches[0]
    return None


def run_capture(argv, *, fit_window=None):
    """Run capture_target_native.main under optional train_step determinism."""
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--case")
    parser.add_argument("--target-source", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--deterministic-backward", action="store_true")
    parser.add_argument("--record-overlap-events", action="store_true")
    options, remaining = parser.parse_known_args(argv)
    if "--audit-work" in remaining:
        parser.error("Native timing wrapper cannot enable work audit")
    timing_case = None if fit_window is not None else resolve_timing_case(options.case, remaining)
    target = options.target_source.resolve()
    if str(target) not in sys.path:
        sys.path.insert(0, str(target))

    import torch
    import megatron.core.pipeline_parallel.schedules as schedules
    import megatron.training.training as training
    import capture_target_native

    step_modes = []
    current_modes = []
    original_step = training.train_step
    original_backward = schedules.backward_step

    @wraps(original_backward)
    def backward_step(*args, **kwargs):
        current_modes.append(torch.are_deterministic_algorithms_enabled())
        return original_backward(*args, **kwargs)

    @wraps(original_step)
    def train_step(*args, **kwargs):
        current_modes.clear()
        with deterministic_backward(options.deterministic_backward):
            result = original_step(*args, **kwargs)
        step_modes.append(list(current_modes))
        return result

    sys.argv = [
        str(Path(capture_target_native.__file__)),
        "--target-source", str(options.target_source),
        "--output-directory", str(options.output_directory),
        *( ["--record-overlap-events"] if options.record_overlap_events else [] ),
        *remaining,
    ]
    with ExitStack() as patches:
        patches.enter_context(patch.object(training, "train_step", train_step))
        patches.enter_context(patch.object(schedules, "backward_step", backward_step))
        if fit_window is not None:
            code = capture_target_native.main(fit_window=fit_window)
        elif timing_case is not None:
            code = capture_target_native.main(timing_case=timing_case)
        else:
            code = capture_target_native.main()

    if code == 0 and "--prepare-only" not in remaining:
        if not step_modes or any(not modes or any(mode is not options.deterministic_backward for mode in modes)
                                 for modes in step_modes):
            raise ValueError("Observed backward determinism differs from native timing configuration")
        rank = int(os.environ["RANK"])
        rank_path = options.output_directory / f"rank{rank}.json"
        report = json.loads(rank_path.read_text())
        report.update(
            timing_deterministic_backward=options.deterministic_backward,
            deterministic_graph_scope="train_step" if options.deterministic_backward else None,
            backward_deterministic_steps=len(step_modes),
        )
        rank_path.write_text(json.dumps(report, indent=2) + "\n")
        os.chmod(rank_path, 0o644)
    return code


def main():
    os.umask(0o022)
    return run_capture(sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
