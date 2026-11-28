"""Instrumentation used only in the separate two-step deterministic operand pilot.

File extents and elapsed time at the application reader/writer, not physical disk
counters. CP's parallel reads/checks/staging occupy one enclosing wall interval.
PP reads include identity verification (which faults the mmap pages into memory).
"""

from contextlib import ExitStack, contextmanager
from functools import wraps
import hashlib
import json
from pathlib import Path
from time import monotonic_ns
from unittest.mock import patch

from replay_costs import ReplayCosts


@contextmanager
def native_writes(directory, totals):
    import torch

    original = torch.save

    @wraps(original)
    def save(obj, file, *args, **kwargs):
        path = Path(getattr(file, 'name', ''))
        if not path.is_relative_to(directory) or path.suffix != '.pt':
            return original(obj, file, *args, **kwargs)
        start = monotonic_ns()
        result = original(obj, file, *args, **kwargs)
        file.flush()
        kind = path.relative_to(directory).parts[0]
        row = totals.setdefault(kind, dict(bytes=0, ns=0))
        row['ns'] += monotonic_ns() - start
        row['bytes'] += file.tell()
        return result

    with patch.object(torch, 'save', save):
        yield


class PilotCosts(ReplayCosts):
    """Two non-overlapping outer step brackets; nested read/restore costs are exclusive."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        from operand_pilot_protocol import header
        header(self.case)  # Instrument only the explicitly named measurement recording.
        self.metadata_files = {}
        self.json_verification = {}
        self.formal = (ReplayCosts(self.rank, self.mode, self.warmups, self.start, case=self.case)
                       if self.case.context_operands else None)

    def read(self, path):
        data = super().read(path)
        self.metadata_files[str(path)] = self.metadata_files.get(str(path), 0) + len(data)
        return data

    def bound_json(self, path):
        start = monotonic_ns()
        raw = self.read(path)
        value = json.loads(raw)
        digest = hashlib.sha256(raw).hexdigest()
        self.json_verification[str(path)] = dict(bytes=len(raw), sha256=digest, elapsed_ns=monotonic_ns()-start)
        return value, digest

    def reductions_finished(self, ordinal, records):
        super().reductions_finished(ordinal, records)
        if self.formal:
            self.formal.reductions_finished(ordinal, records)

    @contextmanager
    def installed(self, cp, audit):
        import dense_reduction_replay as red
        import target_dense_replay as pp
        import megatron.training.training as training

        self.steps = []
        self.setup_ns = None
        with ExitStack() as installed:
            # Separate accounting stacks: measure the actual formal instrumentation as
            # part of elapsed pilot work, without summing its nested wall counters.
            if self.formal:
                installed.enter_context(self.formal.installed(cp, audit))
            original_step = training.train_step
            self.wrap(
                installed,
                pp,
                'restore_initial_state',
                'initial',
                lambda a, _: {'bytes': Path(a[3]).stat().st_size},
            )
            for module, name, kind in ((red, 'load_operand', 'reduction'), (pp, 'load_pipeline', 'pipeline')):
                self.wrap(installed, module, name, kind, lambda a, _: {'bytes': Path(a[0]).stat().st_size})
            self.wrap(installed, pp, 'check_pipeline', 'pipeline')
            if cp is not None:
                self.wrap(
                    installed,
                    cp,
                    'preload',
                    'cp',
                    lambda a, _: {'bytes': sum(x['endpoint']['payload_bytes'] for x in a[0])},
                )

            @wraps(original_step)
            def step(*args, **kwargs):
                before = self.wall.copy()
                counts = {k: v['bytes'] for k, v in self.bytes.items()}
                start = monotonic_ns()
                if not self.steps:
                    self.setup_ns = start - self.start
                with self.phase('step_other'):
                    value = original_step(*args, **kwargs)
                end = monotonic_ns()
                keys = ('initial', 'reduction', 'pipeline', 'cp')
                self.steps.append(
                    dict(
                        ordinal=len(self.steps),
                        start_monotonic_ns=start, end_monotonic_ns=end,
                        compute_ns=end - start - sum(self.wall[k] - before[k] for k in keys),
                        read_ns={k: self.wall[k] - before[k] for k in keys},
                        read_bytes={k: self.bytes[k]['bytes'] - counts.get(k, 0) for k in keys},
                    )
                )
                return value

            installed.enter_context(patch.object(training, 'train_step', step))
            yield

    def inventory(self, reference):
        if self.formal:
            self.formal.inventory(reference)
        if len(self.steps) != len(reference['steps']) or [i for i, _ in self.finished_reductions] != [0, 1]:
            raise ValueError('Incomplete operand pilot cost inventory')

    def receipt(self, samples=()):
        # The measured capture clock is nested in our two outer step brackets.
        if len(self.steps) != 2:
            raise ValueError('Two complete step brackets required')
        formal = self.formal.receipt(samples) if self.formal else None
        cost = super().receipt()
        cost.update(
            pilot_steps=2,
            formal_eligible=False,
            step_costs=self.steps,
            setup_ns=self.setup_ns,
            metadata_files=self.metadata_files, json_verification=self.json_verification,
            metadata_ns=self.wall['source.verify'],
            formal_instrumentation=formal,
            interstep_transition_ns=self.steps[1]['start_monotonic_ns'] - self.steps[0]['end_monotonic_ns'],
            post_final_step_ns=cost['end_monotonic_ns'] - self.steps[-1]['end_monotonic_ns'],
            measured_steps=sum(s['measured'] for s in samples),
        )
        return cost
