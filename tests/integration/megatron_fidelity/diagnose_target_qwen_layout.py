"""Test source-derived channel-local ring layout and inspect original scalar sends."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from audit_old_dense_work import tensor_identity
from compare_dense_work_audits import identity
from dense_reduction_replay import peer_collective


def channel_ring_sum(inputs, channels, chunk_elements, cycle):
    """Test v2.28.9 runRing with an isolated SIMPLE allreduce task partition."""
    elements = inputs[0].numel()
    # enqueue.cc: 16KiB minimum traffic, two bytes of ring traffic per input byte.
    cell_elements = (16 << 10) // 2 // inputs[0].element_size()
    cells = (elements + cell_elements - 1) // cell_elements
    cells_per_channel = (cells + channels - 1) // channels
    count = cells_per_channel * cell_elements
    output = torch.empty_like(inputs[0])
    for channel in range(channels):
        grid_offset = channel * count
        channel_count = min(count, elements - grid_offset)
        for elem_offset in range(0, channel_count, len(cycle) * chunk_elements):
            remaining = channel_count - elem_offset
            actual_chunk = chunk_elements
            if remaining < len(cycle) * chunk_elements:
                actual_chunk = ((remaining + len(cycle) - 1) // len(cycle) + 3) // 4 * 4
            for chunk in range(len(cycle)):
                start = grid_offset + elem_offset + chunk * actual_chunk
                stop = min(start + actual_chunk, grid_offset + channel_count)
                if start >= stop:
                    continue
                order = [cycle[(chunk + offset) % len(cycle)] for offset in range(1, len(cycle) + 1)]
                value = inputs[order[0]][start:stop] + inputs[order[1]][start:stop]
                for rank in order[2:]:
                    value.add_(inputs[rank][start:stop])
                output[start:stop].copy_(value)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native-directory', type=Path, required=True)
    parser.add_argument('--ring-schedule', type=Path, required=True)
    parser.add_argument('--threads', type=int, required=True)
    parser.add_argument('--chunk-elements', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--local-report', type=Path, required=True)
    options = parser.parse_args()
    torch.set_num_threads(options.threads)
    native = options.native_directory.resolve()
    native.relative_to(Path('/mnt/codesign-exp/ycfeng'))
    business = json.loads((native / 'business.json').read_text())
    ring = json.loads(options.ring_schedule.read_text())
    report = {'scope': 'Fixed source-derived layout hypothesis and scalar inspection; no input readiness or timing acceptance.', 'cases': []}
    for case in business['commands']:
        manifests = {}
        for row in case['ranks']:
            path = Path(row['report'])
            assert hashlib.sha256(path.read_bytes()).hexdigest() == row['report_sha256']
            audit = json.loads(path.read_text())
            for step, entry in enumerate(audit['steps']):
                manifests[row['rank'], step] = json.loads(Path(entry['native_reduction_inputs']).read_text())['records']
        result = {'case': case['case'], 'scalar_groups': [], 'layout': []}
        for step in range(case['steps']):
            records = manifests[0, step]
            for ordinal, record in enumerate(records):
                if len(record['members']) == 8 and record['input_identity']['dtype'] == 'torch.float32':
                    peers = [peer_collective(records, ordinal, manifests[rank, step]) for rank in record['members']]
                    inputs = [torch.load(peer['path'], mmap=True, map_location='cpu', weights_only=True)['input'] for peer in peers]
                    assert all(tensor_identity(v) == peer['input_identity'] for v, peer in zip(inputs, peers))
                    result['scalar_groups'].append({'step': step, 'ordinal': ordinal, 'members': record['members'], 'op': record['op'], 'inputs': [v.tolist() for v in inputs], 'expected': record['output_identity']})
        if case['case'] == 'expert_replicas':
            for members in ([0, 1, 2, 3], [4, 5, 6, 7]):
                records = manifests[members[0], 0]
                ordinal = next(i for i, r in enumerate(records) if r['members'] == members and r['input_identity']['shape'][0] > 1000000)
                peers = [peer_collective(records, ordinal, manifests[rank, 0]) for rank in members]
                inputs = [torch.load(peer['path'], mmap=True, map_location='cpu', weights_only=True)['input'] for peer in peers]
                assert all(tensor_identity(v) == peer['input_identity'] for v, peer in zip(inputs, peers))
                schedule = ring['parameters']
                cycle = next(g['cycle'] for g in ring['groups'] if g['members'] == members)
                actual = identity(tensor_identity(channel_ring_sum(inputs, schedule['channels'], schedule['chunk_elements'], cycle)))
                expected = identity(peers[0]['output_identity'])
                result['layout'].append({'members': members, 'step': 0, 'parameters': schedule, 'cycle': cycle, 'matches': actual == expected, 'actual': actual, 'expected': expected})
        result['native_nccl_log_lines'] = []
        with (native / (case['case'] + '.log')).open() as log:
            for line in log:
                if 'NCCL' in line and any(word in line for word in ['Channel', 'channel', 'Tree', 'Ring', 'version', 'NVLS']):
                    result['native_nccl_log_lines'].append(line.rstrip())
        report['cases'].append(result)
        print('TARGET_LAYOUT', case['case'], [(r['members'], r['matches']) for r in result['layout']], 'scalar_calls', len(result['scalar_groups']), flush=True)
    for name, suffix in [('tp','aa'), ('expert','ab')]:
        path = native.parent / f'target_qwen_{name}_operands_1117{suffix}' / 'qualification.json'
        report.setdefault('original_failure_publications', []).append({'case': name, 'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    report['execution_completed'] = True
    for path in (options.output, options.local_report):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('x') as output:
            output.write(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
