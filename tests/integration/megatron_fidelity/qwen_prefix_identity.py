"""Prepare compact identities of the historical Qwen initialization and five-step prefix."""

import argparse
import hashlib
import json
from pathlib import Path


def digest(value):
    # The native audit serialized integer optimizer indices as JSON object keys.
    canonical = json.dumps(json.loads(json.dumps(value)), sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(canonical.encode()).hexdigest()


def prepare(root, business_sha, iteration):
    raw = (root / 'business.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != business_sha:
        raise ValueError('Original native business digest differs')
    business = json.loads(raw)
    if not (business['case'] == 'expert_replicas_overlap' and business['execution_completed']
            and business['deterministic_backward'] and business['qualified_native_operands']):
        raise ValueError('Expected a qualified native deterministic Qwen operand capture')
    ranks = {}
    for row in business['ranks']:
        rank = row['rank']
        raw = (root / 'samples' / 'audit' / f'rank{rank}.json').read_bytes()
        if hashlib.sha256(raw).hexdigest() != row['report_sha256']:
            raise ValueError(f'Native audit digest differs on rank {rank}')
        audit = json.loads(raw)
        steps = audit['steps']
        if not (audit['physical_rank'] == audit['logical_rank'] == rank and audit['execution_completed']
                and [s['iteration'] for s in steps] == list(range(15))
                and all(s['optimizer_count'] == 1 and s['optimizer']['update_successful'] for s in steps[:iteration])
                and audit['initial_rng_state'] == steps[0]['rng_before_step']):
            raise ValueError(f'Original rank {rank} is missing an initial state or prefix step')
        initial = dict(weights=audit['parameter_shapes'], optimizer=audit['optimizer_initial_state'],
                       scheduler=audit['scheduler_initial_state'], rng=audit['initial_rng_state'])
        prev, curr = steps[iteration-1:iteration+1]
        prefix = dict(weights=prev['model_weights_after_optimizer'], optimizer=prev['optimizer_state'],
                      rng=curr['rng_before_step'], scheduler=curr['scheduler_before_step'])
        ranks[str(rank)] = dict(report_sha256=row['report_sha256'], parameters=len(initial['weights']),
                                initial={k: digest(v) for k, v in initial.items()},
                                prefix={k: digest(v) for k, v in prefix.items()})
    if sorted(map(int, ranks)) != list(range(8)):
        raise ValueError('Expected eight historical ranks')
    return dict(case=business['case'], target_commit=business['target_commit'], business_sha256=business_sha,
                iteration=iteration, ranks=ranks)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('business_sha256')
    parser.add_argument('iteration', type=int)
    args = parser.parse_args()
    print(json.dumps(prepare(args.root, args.business_sha256, args.iteration), indent=2))
