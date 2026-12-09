"""Replay measured marker positions on deterministic CPU clocks against both CMD implementations."""
import argparse
from collections import Counter
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import struct
from types import SimpleNamespace
from unittest.mock import patch


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def resolve(module, op, invalid_bucket=False):
    count = 0
    synchronized = False

    class Event:
        def __init__(self, ns):
            self.ns = ns

        def elapsed_time(self, other):
            nonlocal count
            assert synchronized
            count += 1
            return struct.unpack('f', struct.pack('f', (other.ns - self.ns) / 1e6))[0]

        def record(self):
            pass

    def synchronize():
        nonlocal synchronized
        assert not synchronized
        synchronized = True

    label = dict(field.split('=', 1) for field in op['command'].split('|')[1:])
    cfg = SimpleNamespace(do_trace=True, is_scaling_mode=True, trace_cmd_sync_mode='global')
    cmd = module.CMD(rank_id=1, mg_state=label['state'], name_cmd=label['op'], cmd_uid=label['cmd_uid'],
                     stage_id=0, args=cfg, use_cuda=True, simu_start=True, trace_start=2, current_iter=int(label['iter']),
                     stage_operations_trace_dict={}, micro_batch_ids_dict=None)
    cmd.batch_id = int(label['batch'])
    cmd.start_event = Event(0)
    # Synthetic event values, not GPU timings. Float32 pair differences model CUDA elapsed_time.
    ends = [0]
    for i in range(op['replay_intervals']):
        start = ends[-1] + 17003 + (2147 * i) % 31123
        stop = start + 100000000 + 113 * i
        cmd._replay_intervals.append((Event(start), Event(stop)))
        ends.append(stop)
    cmd.stop_event = Event(ends[-1] + 10007)
    for i, before in enumerate(op['marker_prefix_lengths']):
        cmd.sub_operations.append('collective,duration=0.0,timestamp=0.0,group=mp')
        cmd._subop_timestamps.append((i, Event(ends[before] + 13 + i), before))
    if invalid_bucket:
        cmd._bucket_launches.append(({'comm_uid': 'bad'}, Event(cmd.stop_event.ns + 1234567), len(ends) - 1))
    with patch.object(module.torch.cuda, 'synchronize', synchronize), patch.object(module.time, 'perf_counter', lambda: 1.0):
        try:
            cmd.__exit__(None, None, None)
        except ValueError as exc:
            assert invalid_bucket and 'Invalid DDP compute prefix' in str(exc)
            return str(exc), count
    assert not invalid_bucket
    text, = cmd.stage_operations_trace_dict[1]
    return text, count


def main(original, candidate, evidence):
    cases = json.loads(gzip.decompress(evidence.read_bytes()))['runtime']
    old_sha = hashlib.sha256(original.read_bytes()).hexdigest()
    old, new = load(original, 'cmd_frozen'), load(candidate, 'cmd_candidate')
    rows = []
    for case in cases:
        profile = case['modes']['on_nvtx']
        assert old_sha == profile['cmd_sha256']
        for step in profile['steps']:
            total = Counter()
            trace = hashlib.sha256()
            for op in step['completion']:
                before, old_reads = resolve(old, op)
                after, new_reads = resolve(new, op)
                assert before == after and old_reads * 2 == op['observed_query_burst']
                assert 2 * (old_reads - new_reads) == op['repeat_segment_queries']
                trace.update((before + '\n').encode())
                total.update(commands=1, markers=len(op['marker_prefix_lengths']), old_pair_reads=old_reads, new_pair_reads=new_reads)
            rows.append(dict(case=case['case'], ordinal=step['ordinal'], identical_trace_sha256=trace.hexdigest(), **total))
        final_cmd = profile['steps'][-1]['completion'][-1]
        assert resolve(old, final_cmd, True)[0] == resolve(new, final_cmd, True)[0]
    print(json.dumps(dict(baseline_sha256=old_sha, candidate_sha256=hashlib.sha256(candidate.read_bytes()).hexdigest(),
                          evidence_sha256=hashlib.sha256(evidence.read_bytes()).hexdigest(), same_invalid_bucket_errors=2,
                          scope='CPU event fixture; original profile marker counts, synthetic times; no device speed claim', steps=rows), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('original', 'candidate', 'evidence'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    main(args.original, args.candidate, args.evidence)
