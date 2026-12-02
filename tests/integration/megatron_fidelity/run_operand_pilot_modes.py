"""One cold singleton on released deterministic pilot operands. Output is operational evidence only."""

from time import monotonic_ns

ENTRY = monotonic_ns()

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import shutil

import target_dense_timing_matrix as timing
from operand_pilot_bounds import inputs, released_cost
from operand_pilot_evidence import CUDA_COMPAT_LIBRARY, verify_cuda_compat_loader
from operand_pilot_protocol import artifact_paths, command, header, pilot_case
from replay_costs import CHILD, worker_receipt
from target_dense_timing_matrix import PILOT_MODES, require, sha256, write_json


def validate_child(case, rank, slot, directory, native, qualified, hashes, *, live=None):
    from probe_target_model_constructors import check_recorded_attention

    evidence = artifact_paths(rank, slot, directory, live=live)
    path = evidence['business']
    child = json.loads(path.read_bytes())
    from target_timing_cases import check_operand_identity
    check_operand_identity(case, child)
    check_recorded_attention(case, child)
    require(
        child.get('operand_pilot') is True
        and child.get('formal_eligible') is False
        and child['pilot_steps'] == 2
        and child['passed'] is True
        and child['execution_completed'] is True
        and child['case'] == case.name
        and child['rank'] == rank
        and child['qualification_sha256'] == hashes['qualification']
        and child['replay_cost_receipt'] == CHILD
        and child['pipeline_receives'] == 2 * case.pipeline_receives_per_step(rank)
        and child['attention_setting'] == qualified['attention_settings'][rank],
        'Incomplete deterministic pilot replay',
    )
    if slot == 'strict':
        from run_fit_screen_child import check_strict_replay

        digests = {}

        def read(p):
            data = p.read_bytes()
            digests[str(p)] = hashlib.sha256(data).hexdigest()
            return json.loads(data)

        check_strict_replay(case, rank, child, read(evidence['audit']), read, digests)
    else:
        actual = PILOT_MODES[slot]
        expected = timing.expected_counts(rank, actual, case, native)
        require(
            child['timing_mode'] == actual
            and child['warmup_steps'] == 1
            and child['recorded_steps'] == 2
            and [(s['ordinal'], s['measured']) for s in child['samples']] == [(0, False), (1, True)]
            and 'comparison' not in child and 'recorded_state_steps' not in child,
            'Wrong pilot timing mode or samples',
        )
        samples = child['samples']
        trace = evidence['trace'].read_bytes()
        lines = [line for line in trace.decode().splitlines() if line.strip()]
        timing.validate_sample_records(case, rank, actual, expected, samples, lines, 1)
        if case.context_operands:
            from context_operands import rank_witness
            binding = rank_witness(case, rank, qualified, hashes['qualification'], native['ranks'][rank])
            timing.validate_context_completion(child, binding)
            require(child.get('trace_sha256') == hashlib.sha256(trace).hexdigest(), 'Foreign context pilot trace')
        require(
            [s['ordinal'] for s in child['reductions']] == [0, 1]
            and all(
                len(s['collectives']) == ref['reductions']
                and all(r['output_exact'] is True and r['local_input_exact'] is True for r in s['collectives'])
                for s, ref in zip(child['reductions'], native['ranks'][rank]['steps'])
            ),
            'Incomplete exact replay reductions',
        )
        if 'profile' in evidence:
            require(evidence['profile'].stat().st_size > 0, 'Missing finalized Nsight profile')
    return child, evidence


def connections():
    value = os.environ.get('CUDA_DEVICE_MAX_CONNECTIONS')
    require(value == '1', 'Pilot requires CUDA_DEVICE_MAX_CONNECTIONS=1')
    return value


def live_directory(directory):
    root = Path(os.environ['TMPDIR']).resolve()
    require(root.is_dir() and not root.is_relative_to('/mnt/codesign-exp'), 'Worker needs a local TMPDIR')
    live = root / directory.name
    live.mkdir(exist_ok=False)
    return live


def publish_files(local, destinations, digests):
    for name, src in local.items():
        dst = destinations[name]
        if src != dst:
            with src.open('rb') as source, dst.open('xb') as output:
                shutil.copyfileobj(source, output)
            require(dst.stat().st_size == src.stat().st_size and sha256(dst) == digests[name],
                    'Published artifact differs from local ' + name)
    return {k: dict(path=str(p), sha256=digests[k]) for k, p in destinations.items()}


def released_strict_owner(case, plan, hashes, *, qualified=None):
    owner_path = Path(plan['strict_owner'])
    raw = owner_path.read_bytes()
    owner = json.loads(raw)
    require(owner.get('receipt_path') == str(owner_path) and owner.get('rank') == plan['rank'] and
            owner.get('slot') == 'strict' and owner.get('marker') == plan['marker'] and
            owner.get('source_sha256') == plan['source_sha256'], 'Foreign strict pilot dependency')
    validated = released_cost(case, owner, hashes, qualified=qualified)
    return owner, hashlib.sha256(raw).hexdigest(), validated


def strict_dependency(case, plan, native, qualified, hashes):
    # Recheck on the worker and run the strict rank/CP checks on the producer's artifacts.
    start = monotonic_ns()
    owner, digest, validated = released_strict_owner(case, plan, hashes, qualified=qualified)
    cloud = Path(owner['cloud_directory'])
    _, artifacts = validate_child(case, plan['rank'], 'strict', cloud, native, qualified, hashes)
    return dict(owner=plan['strict_owner'], owner_sha256=digest,
                measurement_sha256=owner['measurement_sha256'], initial_sha256=validated['initial_sha256'],
                file_bytes={k: artifacts[k].stat().st_size for k in ('business', 'audit', 'log')},
                elapsed_ns=monotonic_ns() - start)


def run(plan_path):
    plan = json.loads(plan_path.read_bytes())
    case = pilot_case(plan['case'], plan['recording_marker'])
    rank, slot = plan['rank'], plan['slot']
    owner = json.loads(Path(plan['receipt_path']).read_bytes())
    directory = Path(plan['cloud_directory'])
    sources = plan.get('source_sha256')
    require(sources and owner.get('source_sha256') == sources, 'Missing pilot source manifest')
    files = case.evidence()
    input_pins = {str(files[k]): d for k, d in plan['inputs_sha256'].items()}
    start = monotonic_ns()
    require(all(sources.get(p) == d for p, d in input_pins.items()) and all(timing.verify_hashes(input_pins).values()),
            'Changed input metadata')
    input_hash_ns = monotonic_ns() - start
    require(
        directory.parent == timing.CLOUD
        and all(plan.get(k) == v for k, v in header(case).items())
        and sha256(plan_path) == owner['matrix_sha256']
        and all(timing.verify_hashes({p: d for p, d in sources.items() if p not in input_pins}).values()),
        'Changed pilot source, owner or window',
    )
    require(str(CUDA_COMPAT_LIBRARY) in sources, 'Missing worker CUDA compatibility pin')
    verify_cuda_compat_loader()
    setting = connections()
    live = live_directory(directory)
    argv = command(case, rank, slot, directory, live=live)
    node = os.environ['KUBEBRAIN_NODE_NAME']
    require(
        command(case, rank, slot, directory) == plan['child']
        and node not in owner['excluded_nodes']
        and os.environ.get('NVTE_ALLOW_NONDETERMINISTIC_ALGO') == '0',
        'Changed pilot command, placement or attention',
    )
    from run_target_dense_timing_matrix import placement
    from target_timing_cases import ALLOCATION_POLICY

    require(plan['policy'] == ALLOCATION_POLICY, 'Foreign cold worker placement policy')
    device = placement(plan)
    metadata_start = monotonic_ns()
    native, qualified, hashes, _ = inputs(case)
    require(
        hashes == plan['inputs_sha256']
        and sha256(case.native_directory() / 'business.json') == hashes['native_business'],
        'Pilot cloud recording differs from the released native business',
    )
    input_verification_ns = input_hash_ns + monotonic_ns() - metadata_start
    dependency = strict_dependency(case, plan, native, qualified, hashes) if slot != 'strict' else None
    initial = qualified['initial_states'][rank]
    require(
        initial['rank'] == rank
        and initial['model_optimizer_rng_scheduler_exact'] is True
        and initial['path'] == native['ranks'][rank]['initial_state']['path']
        and Path(initial['path']).stat().st_size == initial['bytes'],
        'Invalid qualified initial checkpoint',
    )
    initial_digest = sha256(initial['path'])  # same cold input verification as the formal worker
    directory.mkdir(parents=True, exist_ok=False)
    with (live / 'child.log').open('x') as log:
        launched = monotonic_ns()
        subprocess.run(argv, cwd=timing.TARGET, stdout=log, stderr=subprocess.STDOUT, check=True)
    joined = monotonic_ns()
    child, artifacts = validate_child(case, rank, slot, directory, native, qualified, hashes, live=live)
    digests = {k: sha256(p) for k, p in artifacts.items()}
    validated = monotonic_ns()
    inventory = publish_files(artifacts, artifact_paths(rank, slot, directory), digests)
    record = dict(
        **header(case),
        rank=rank,
        slot=slot,
        placement=device,
        CUDA_DEVICE_MAX_CONNECTIONS=setting,
        strict_dependency=dependency,
        input_verification_ns=input_verification_ns,
        node=node,
        job=os.environ['KUBEBRAIN_RJOB_NAME'],
        replica=os.environ['KUBEBRAIN_REPLICA_NAME'],
        plan_sha256=owner['matrix_sha256'],
        inputs_sha256=hashes,
        initial_sha256=initial_digest,
        qualification_sha256=child['qualification_sha256'],
        attention_setting=child['attention_setting'],
        execution_completed=True,
        artifacts=inventory,
    )
    publication = directory / 'business.json'
    write_json(publication, record, exclusive=True)
    published = monotonic_ns()
    child_path = directory / 'samples' / CHILD
    cost = worker_receipt(
        child_path,
        rank=rank,
        mode=PILOT_MODES.get(slot, slot),
        opened=ENTRY,
        launched=launched,
        joined=joined,
        validated=validated,
        published=published,
        artifacts=artifacts,
        published_bytes=publication.stat().st_size,
        case=case,
    )
    cost.update(pilot_steps=2, formal_eligible=False)
    write_json(directory / 'worker-replay-cost.json', cost, exclusive=True)
    record.update(worker_cost=cost, child_cost_json=child_path.read_text())
    write_json(Path(plan['local_report']), record, exclusive=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    run(parser.parse_args().plan)
