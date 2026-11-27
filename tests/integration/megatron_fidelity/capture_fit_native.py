"""Ordinary native off/Nsight child of a named fit pilot, never a formal timing CLI."""
import argparse
import sys

from capture_target_native_timing import run_capture
from target_timing_cases import fit_case


def main(argv):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--case', required=True)
    parser.add_argument('--pilot-steps', type=int, required=True)
    parser.add_argument('--memory-marker')
    options, remaining = parser.parse_known_args(argv)
    case, _ = fit_case(options.case)
    return run_capture(remaining, fit_window=case.operand_window(options.pilot_steps, memory_marker=options.memory_marker))


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
