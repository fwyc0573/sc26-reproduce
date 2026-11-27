"""Observe the outer train_step (including strict preload/checks). Observer errors are data."""
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
import subprocess
from threading import Event, Thread
from time import monotonic_ns
from unittest.mock import patch
from uuid import UUID

from probe_target_model_constructors import fit_argument_readback, resolved_control
from target_dense_timing_matrix import require, write_json
from target_timing_cases import FIT_STEPS, fit_case


def require_window(case):
    fit_case(case.name)
    require(case.pilot_steps == FIT_STEPS, 'Memory screen requires the registered two-iteration pilot')


def board_read(uuid):
    # Query the same physical UUID as the CUDA allocator; ordinals can be remapped in containers.
    output = subprocess.check_output(['nvidia-smi', '-i', uuid, '--query-gpu=uuid,memory.used,memory.total',
                                      '--format=csv,noheader,nounits'], text=True, timeout=5)
    observed, used, total = map(str.strip, output.strip().split(','))
    require(observed.lower() == uuid.lower(), 'Board UUID differs from the training device')
    return int(used) * 2**20, int(total) * 2**20


def guarded(data, observe):
    try:
        return observe()
    except Exception as error:
        data['errors'].append(f'{type(error).__name__}: {error}')


@contextmanager
def observe_step(case, rank, args, config, report, directory):
    import megatron.training.training as training
    import torch
    data = report['fit_memory'] = dict(case=case.name, pilot_steps=case.pilot_steps, rank=rank,
                                     completed_steps=0, errors=[])
    if case.memory_marker:
        from memory_pilot import header, attention_setting, check_attention
        data['attention_setting'] = attention_setting()
        check_attention(case, data['attention_setting'], modules=False)
        data.update(header(case))
        report.update(header(case))
    guarded(data, lambda: data.update(arguments=fit_argument_readback(case, args),
                                      configuration=resolved_control(args, config)))
    original = training.train_step

    def identify_device():
        device = torch.cuda.current_device()
        prop = torch.cuda.get_device_properties(device)
        uuid = 'GPU-' + str(UUID(str(prop.uuid).removeprefix('GPU-')))
        data.update(device_uuid=uuid, device_name=prop.name, cuda_device=device)
        return device, uuid

    def oom(error, boundary, ordinal):
        if 'cuda out of memory' in str(error).lower():
            identify_device()
            write_json(Path(directory) / f'fit-oom-rank{rank}.json',
                       dict(data, boundary=boundary, ordinal=ordinal, cuda_oom=str(error)), exclusive=True)

    entered = False

    @wraps(original)
    def step(*a, **kw):
        nonlocal entered
        entered = True
        ordinal = data['completed_steps']
        measure = ordinal == case.steps - 1
        stop = Event()
        def start():
            device, uuid = identify_device()
            if not measure:
                return
            torch.cuda.reset_peak_memory_stats(device)
            data.update(ordinal=ordinal, start_ns=monotonic_ns(), board_samples=0)
            def sample():
                while not stop.is_set():
                    before = monotonic_ns()
                    used, capacity = board_read(uuid)
                    after = monotonic_ns()
                    if stop.is_set():
                        return
                    require(0 <= used <= capacity and data.get('capacity_bytes', capacity) == capacity,
                            'Invalid or changing board memory capacity')
                    data.update(capacity_bytes=capacity, board_samples=data['board_samples'] + 1,
                                last_sample_ns=after, board_peak_bytes=max(used, data.get('board_peak_bytes', 0)))
                    data.setdefault('first_sample_ns', before)
            Thread(target=lambda: guarded(data, sample), daemon=True).start()

        guarded(data, start)
        try:
            result = original(*a, **kw)
        except torch.cuda.OutOfMemoryError as error:
            # The exception class is also used by other backends. A host OOM, signal, lost
            # worker, validator exception or unrelated traceback must never advance the ladder.
            guarded(data, lambda: oom(error, 'train_step', ordinal))
            raise
        finally:
            stop.set()
        if measure:
            def finish():
                data.update(end_ns=monotonic_ns(), allocated_peak_bytes=torch.cuda.max_memory_allocated(data['cuda_device']),
                            reserved_peak_bytes=torch.cuda.max_memory_reserved(data['cuda_device']))
            guarded(data, finish)
        data['completed_steps'] += 1
        return result

    with patch.object(training, 'train_step', step):
        try:
            yield
        except torch.cuda.OutOfMemoryError as error:
            if not entered:
                guarded(data, lambda: oom(error, 'setup', None))
            raise
