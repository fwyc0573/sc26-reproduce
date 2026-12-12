"""Print the existing selective pilot's CMD cuts and same-stream copy bounds, in ms.

Run as a module with the pilot's bound readers first on PYTHONPATH. No capture,
new receipt, native acceptance input, or budget computation.
"""
import argparse
from collections import defaultdict
from dataclasses import replace
from hashlib import sha256 as digest
import json
from pathlib import Path

from attention_elapsed_plan import read_plan, require
from context_operands import admit, protocol, require_owner_release
from report_attention_landmarks import decoded, read_business, read_sidecar
from target_timing_cases import CP2_OPERANDS, get_case


def parent_intervals(parent, expected, duration):
    rows = decoded(parent)
    raw = rows[-1]['offset_ms']
    require(parent['exchanges'] == [[ep['invocation'], ep['round'], ep, 1] for ep in expected],
            'different qualified receives or native Work count')
    entries = [r for r in rows if r['boundary'] == 'io.entry']
    exits = [r for r in rows if r['boundary'] == 'io.exit']
    copies = defaultdict(dict)
    for r in rows:
        if r['boundary'] in ('preload.return', 'copy.ready'):
            markers = copies[r['invocation'], r['block']]
            require(r['boundary'] not in markers, 'duplicate copy boundary')
            markers[r['boundary']] = r
    cuts = []
    prev = 0.
    kept = 0.
    labels = []
    for enter, leave, pair in zip(entries, exits, parent['command_io'], strict=True):
        a, b = pair
        key = enter['invocation'], enter['block']
        require(key == (leave['invocation'], leave['block']) and enter['site'] and leave['site']
                and enter['stream'] == leave['stream']
                and pair == [enter['offset_ms'], leave['offset_ms']] and prev <= a < b <= raw,
                'range differs from ordered CMD event pair')
        kept += a - prev
        prev = b
        if key[0] is None:
            cuts.append(f'other:{a:.6f}/{b:.6f}')
            continue
        labels.append(key)
        marks = copies.pop(key)
        lo, hi = (marks[name] for name in ('preload.return', 'copy.ready'))
        require(enter['stream'] == lo['stream'] == hi['stream'] and a <= lo['offset_ms'] < hi['offset_ms'] <= b,
                f'{key}: copy on wrong stream or outside CMD exclusion')
        cuts.append('/'.join(f'{v:.6f}' for v in (a, lo['offset_ms'], hi['offset_ms'], b)))
    require(not copies and labels == [(ep['invocation'], ep['round']) for ep in expected],
            'missing, duplicate or foreign copy')
    require(abs(kept + raw - prev - duration) <= 0.00501, 'timed complement differs from published CMD duration')
    return raw, cuts


def _report_recording(case):
    from target_dense_timing_matrix import sha256

    spec = protocol(case)
    files = case.evidence()
    for key, measurement in (('native_business', 'timing-off native operand writer inventory'),
                             ('qualification', 'all-rank operand qualification'),
                             ('qualification_submission', 'released operand qualification owner')):
        require(files[key].is_file(), f'{case.name}: missing {measurement}: {files[key]}')
    native_bytes = files['native_business'].read_bytes()
    cert_bytes = files['qualification'].read_bytes()
    business, qualified = map(json.loads, (native_bytes, cert_bytes))
    owner = json.loads(files['qualification_submission'].read_bytes())
    require(business.get('case') == case.name, f'{case.name}: foreign native writer receipt')
    from probe_target_model_constructors import check_qualified_attention
    from target_dense_timing_matrix import check_frozen_native_inputs, ordinary_capture
    for k in ('native_submission', 'native_verified'):
        require(files[k].is_file(), f'{case.name}: missing formal {k}: {files[k]}')
    native_owner, verified = (json.loads(files[k].read_bytes()) for k in ('native_submission', 'native_verified'))
    for receipt in (business, qualified, owner, native_owner, verified):
        ordinary_capture(receipt)
    require(native_owner.get('case') == case.name, 'Foreign native recording owner')
    check_frozen_native_inputs(case, files, native_owner, verified, owner)
    if 'attention_settings' not in qualified:
        require(case.name == 'dense_te_cp2' and digest(native_bytes).hexdigest() ==
                '2b4c2ad3aeabc0962b1a65eb3bc3895746d36a69e3ac56dff55d98bab2a61014' and
                digest(cert_bytes).hexdigest() == '64c0fda779718b27a4b7642661a3506734cc0cce41b47b8560131d91002b3469',
                'Missing case attention readbacks outside the archived short recording')
    check_qualified_attention(case, business, qualified, native_owner=native_owner, native_verified=verified)
    recorded, = [c for c in business['commands'] if c['case'] == case.name]
    command = recorded['command']
    require((recorded['world_size'], recorded['steps'], recorded['microbatches']) ==
            (case.world, case.steps, case.microbatches) and recorded['returncode'] == 0 and
            command[command.index('--timing-mode')+1] == 'off' and '--audit-work' in command,
            'operand recorder did not run in the separate timing-off audit')
    # A historical certificate names the checkout that actually produced it.
    # Verify that precise path and its bytes as well as the selected local configuration.
    pinned = [(Path(p), d) for p, d in business['context_source_sha256'].items()
              if Path(p).parts[-2:] == case.configuration.parts[-2:]]
    require(len(pinned) == 1 and pinned[0][1] == sha256(case.configuration),
            f'{case.name}: recorded configuration does not match the registered case')
    require_owner_release(case, owner, 'all', native_business_sha=digest(native_bytes).hexdigest())
    admit(replace(case, configuration=pinned[0][0]), business, qualified, digest(native_bytes).hexdigest(), 'all')
    for rank in range(case.world):
        for step in business['ranks'][rank]['steps']:
            i = step['ordinal']
            sends = [ep for phase in spec.rounds for mb in range(case.microbatches)
                     for ep in spec.expected(rank, i, phase, mb) if ep['comm_func'] == 'isend']
            writer = step['context_writer']
            require(writer['batch_handle_counts'] == {'1': len(sends)} and
                    sum(ep['payload_bytes'] for ep in sends) == writer['bytes'] == step['operand_file_bytes']['cp']
                    and 0 < writer['write_seconds'] <= writer['step_seconds'], 'wrong native writer inventory')
            print(rank, i, f"{writer['step_seconds']:.6f}", f"{writer['write_seconds']:.6f}", writer['bytes'])


def report_recording(case_name=None):
    case = get_case(CP2_OPERANDS.name if case_name is None else case_name)
    require(case.pilot_steps is None, "recording report requires a formal operand window")
    _report_recording(case)


def report(directory):
    plan, digest = read_plan(directory / 'plan.json')
    spec = protocol(get_case(plan['case']).operand_window(plan['pilot_steps']))
    for slot in plan['launches']:
        if slot['purpose'] != 'selective':
            continue
        rank = slot['rank']
        path = directory / 'receipts' / f'rank{rank}' / slot['slot']
        _, _, cells, business = read_business(path / 'business.json', plan, digest, slot)
        side = read_sidecar(path / 'attention-landmarks.json', business)
        require([s['step'] for s in side['steps']] == plan['measured'], 'incomplete measured window')
        for s in side['steps']:
            begin, end = s['preload_ns']
            require(begin <= s['preload_source'][2] <= end, 'preload ready outside step-entry bracket')
            print(f"rank {rank}, slot {slot['slot']}, step {s['step']}; preload host ns [{begin},{end})")
            parents = [(p['rows'][0][5], p['rows'][-1][5]) for p in s['parents']]
            for _, _, a, b, ms in s['outside_io']:
                require(end <= a <= b and all(b <= x or a >= y for x, y in parents) and ms >= 0,
                        'outside-parent I/O overlaps an attention parent on the host')
            print('outside (ns from preload entry; stream ms):', ' '.join(
                f'{a-begin}/{b-begin}/{ms:.6f}' for _, _, a, b, ms in s['outside_io']))
            for p in s['parents']:
                phase, mb = p['phase'], p['microbatch']
                require(end <= p['rows'][0][5] and p['preload_ms'] <= 0, 'preload crosses CMD entry')
                duration = cells.pop((s['step'], phase, mb))
                expected = [ep for ep in spec.expected(rank, s['step'], phase, mb) if ep['comm_func'] == 'irecv']
                raw, cuts = parent_intervals(p, expected, duration)
                print(f"{phase} {mb} host {p['rows'][0][5]-begin}/{p['rows'][-1][5]-begin} "
                      f"raw {raw:.6f} CMD {duration:.2f} ready {p['preload_ms']:.6f}: {' '.join(cuts)}")
        require(not cells, 'missing parent')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--recording', action='store_true', help='read the formal released native writer receipt')
    mode.add_argument('--pilot', type=Path, help='read every selective launch in this v2 pilot')
    parser.add_argument('--case', help='formal CP operand recording (default: dense_te_cp2)')
    args = parser.parse_args()
    if args.case is not None and not args.recording:
        parser.error('--case requires --recording')
    if args.recording:
        report_recording(args.case)
    else:
        report(args.pilot)
