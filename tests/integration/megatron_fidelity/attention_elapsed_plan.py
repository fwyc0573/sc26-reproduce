"""Predeclare matched launches, their order, and the veto before starting a replay."""

import argparse
from functools import cache
from hashlib import sha256
import json
from pathlib import Path
from uuid import uuid4

from context_operands import protocol, seal
from target_timing_cases import TASK, get_case, training_arguments

PROTOCOL = 'cp-attention-elapsed-v2'
RULES = Path(__file__).with_name('attention_elapsed_rules.json')
PURPOSES = ('marker-free', 'installed', 'host', 'selective', 'placement')


def require(ok, why):
    if not ok:
        raise ValueError('Attention replay: ' + why)


@cache
def rules():
    return json.loads(RULES.read_bytes())


def observer_rules(case):
    gate = rules()
    require(case.context_operands, f'{case.name}: attention observer requires a registered CP operand protocol')
    require(case.name == gate['case'], f'{case.name}: missing case-bound attention observer evidence: resolved TE '
            'backend, layout, connection setting and rank-specific diagnostic launch ledgers')
    return gate


def sparse_boundary(position, phase, inv, block, name):
    """One dispatch pair (or a single copy release) per invocation, including memory use.

    Rotate backward posts and ready releases across invocations. No other CUDA markers
    run in that repeat, apart from the ordinary CMD and qualified operand events.
    """
    if name in ('parent.entry', 'parent.exit'):
        return True
    if inv is None:
        return False
    if position == 'first-use':
        if phase == 'forward':
            return block == 1 and name in ('partial.only.issue', 'partial.only.return')
        return block == inv % 2 and name in ('correction.first.issue', 'correction.first.return')
    if position == 'readiness':
        # The last backward round has one drain, unlike round zero.
        return block == (phase == 'backward') and name == 'drain.entry'
    if position in ('post', 'dependency'):
        turn = inv % 2 if phase == 'backward' else 0  # the two rounds of the registered pair
        return block == turn and (
            name in ('post.issue', 'post.return') if position == 'post' else name == 'copy.ready'
        )
    if position == 'join':
        return name in ('join.issue', 'join.return')
    role, turn = position.split('.')
    if block != int(turn):
        return False
    # The fused dispatch also encloses the first actual KV use; the first dKV
    # dispatch is retained in the simultaneous run. Corrections independently time completion.
    return name in (
        ('partial.only.issue', 'partial.only.return', 'partial.first.issue', 'partial.first.return')
        if role == 'partial'
        else ('correction.last.issue', 'correction.last.return')
    )


def schedule(ranks, gate):
    for rank in ranks:
        # Bookend the rank with noise controls. Place the independent repeats between
        # equal numbers of selective launches, so a common drift has both signs.
        controls = []
        attribution = []
        selective = []
        placement = []
        pair = 0
        for _ in range(gate['control_pairs']):
            controls.append([(rank, pair, 'marker-free', None)] * 2)
            pair += 1
        for variant, count in gate['pairs_each_order'].items():
            for _ in range(count):
                for order in ((variant, 'marker-free'), ('marker-free', variant)):
                    (selective if variant == 'selective' else attribution).append(
                        [(rank, pair, v, None) for v in order]
                    )
                    pair += 1
        for position in gate['placements']:
            placement.append([(rank, pair, 'placement', position)])
            pair += 1
        cut = len(selective) // 2
        for ordered in controls[:1] + attribution + selective[:cut] + placement + selective[cut:] + controls[1:]:
            yield from ordered


def create_plan(window, ledger_receipt=None):
    from context_budget_protocol import measured_window

    gate = rules()
    pilot = window == 'pilot'
    case = get_case(gate['case']).operand_window(gate['pilot_steps'] if pilot else None)
    ranks = gate['pilot_ranks'] if pilot else list(range(case.world))
    cert = case.evidence()['qualification'].read_bytes()
    manifest = json.loads(cert)['context_manifest']
    if pilot:
        ledgers = {
            str(r): [str(TASK / gate['pilot_ledgers'][str(r)][0]), gate['pilot_ledgers'][str(r)][1]] for r in ranks
        }
    else:
        require(ledger_receipt is not None, 'full window needs the qualified full-rank diagnostic ledger receipt')
        budget = json.loads(ledger_receipt.read_bytes())
        ledgers = {}
        require(
            budget['case'] == case.name
            and budget['manifest'] == seal(manifest)
            and budget['qualification_sha256'] == sha256(cert).hexdigest()
            and not budget['synthetic_fixture'],
            'foreign diagnostic operands',
        )
        require(
            sorted(item['rank'] for item in budget['inputs']) == ranks, 'incomplete or duplicate diagnostic rank'
        )
        for item in budget['inputs']:
            ledgers[str(item['rank'])] = [item['ledger'], item['ledger_sha256']]
    plan = dict(
        protocol=PROTOCOL,
        case=case.name,
        pilot_steps=case.pilot_steps,
        ranks=ranks,
        measured=list(measured_window(case)),
        phases=list(protocol(case).rounds),
        microbatches=case.microbatches,
        manifest=seal(manifest),
        qualification_sha256=sha256(cert).hexdigest(),
        arguments=training_arguments(case, None),
        ledgers=ledgers,
        gate=gate,
        launches=[
            dict(rank=r, pair=p, purpose=v, position=s, slot=uuid4().hex) for r, p, v, s in schedule(ranks, gate)
        ],
    )
    for r in ranks:
        path, digest = ledgers[str(r)]
        require(sha256(Path(path).read_bytes()).hexdigest() == digest, f'rank {r} diagnostic ledger changed')
    return plan


def read_plan(path):
    from context_budget_protocol import measured_window
    import re

    raw = path.read_bytes()
    plan = json.loads(raw)
    gate = plan['gate']
    base = get_case(plan['case'])
    registration = observer_rules(base)
    case = base.operand_window(plan['pilot_steps'])
    require(
        plan['protocol'] == PROTOCOL
        and case.context_operands == registration['strategy'],
        'unregistered case or plan version',
    )
    require(plan['pilot_steps'] in (None, registration['pilot_steps']), 'unregistered window')
    ranks = registration['pilot_ranks'] if case.pilot_steps else list(range(case.world))
    require(
        plan['ranks'] == ranks
        and plan['phases'] == list(protocol(case).rounds)
        and plan['measured'] == list(measured_window(case))
        and plan['microbatches'] == case.microbatches,
        'plan coverage differs from registered case',
    )
    require(set(plan['ledgers']) == {str(r) for r in ranks}, 'wrong diagnostic ledger ranks')
    require(gate == registration, 'plan gate differs from registered rules')
    require(plan['arguments'] == training_arguments(case, None), 'plan configuration differs')
    want = list(schedule(ranks, gate))
    launches = plan['launches']
    require(
        [(r['rank'], r['pair'], r['purpose'], r['position']) for r in launches] == want,
        'missing or non-counterbalanced launch order',
    )
    slots = [r['slot'] for r in launches]
    require(
        len(set(slots)) == len(slots) and all(re.fullmatch('[0-9a-f]{32}', s) for s in slots),
        'duplicate or invalid launch identity',
    )
    return plan, sha256(raw).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('path', type=Path)
    p.add_argument('--window', choices=['pilot', 'full'], required=True)
    p.add_argument('--ledger-receipt', type=Path)
    a = p.parse_args()
    plan = create_plan(a.window, a.ledger_receipt)
    with a.path.open('x') as f:
        json.dump(plan, f, indent=2)
        f.write('\n')
    print(read_plan(a.path)[1], len(plan['launches']), 'launches')


if __name__ == '__main__':
    main()
