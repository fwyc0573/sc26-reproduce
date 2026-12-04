"""Register a four-regime acquisition. Only --execute loads the StepMind client."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shlex
import socket

from context_operands import protocol
from cp_p2p_protocol import (
    CASE,
    DRIFT_PPM,
    ELEMENTS,
    MIN_SIMULTANEOUS_PER_CELL,
    OFFSETS,
    PAIRS,
    REGIMES,
    SPREAD_NS,
    capture_policy,
    matched_skew_policy,
    TARGET_TRANSPORT,
    require,
    schedule,
)
import target_dense_timing_matrix as timing
from target_timing_cases import IMAGE, get_case

HERE = Path(__file__).resolve().parent


def plan(marker):
    require(re.fullmatch('[A-Za-z0-9_-]{1,64}', marker), 'invalid marker')
    case = get_case(CASE)
    require(
        case.world == 8
        and (case.tp, case.pp, case.ep, case.cp) == (1, 4, 1, 2)
        and case.attention_deterministic,
        'case registration changed',
    )
    wire = protocol(case)
    require(
        wire.elements == ELEMENTS
        and wire.dtype == 'bfloat16'
        and all(wire.members(r) == list(PAIRS[r // 2]) for r in range(case.world)),
        'registered CP payload or groups changed',
    )
    old = timing.TASK / 'target_dense_te_cp2_s4096_pp4_exchanges_20261126cp2s4096pp4inputs_plan.json'
    recipe = json.loads(old.read_bytes())  # reuse only runtime paths, image and cloud mount
    require(recipe['image'] == IMAGE, 'foreign worker image')
    cloud = timing.CLOUD / ('t05_p2p_' + marker)
    path = timing.TASK / f't05_p2p_plan_{marker}.json'
    exports = [
        x
        for x in recipe['recipe'].splitlines()
        if x.startswith(
            (
                'export LD_LIBRARY_PATH=',
                'export PATH=',
                'export NVRTC_PATH=',
                'export CURAND_PATH=',
                'export CUDNN_PATH=',
                'export TRITON_LIBCUDA_PATH=',
            )
        )
    ]
    require(len(exports) == 6, 'incomplete pinned worker environment')
    libs = Path(timing.PYTHON).parents[1] / 'lib/python3.12/site-packages'
    sources = [
        HERE / name
        for name in (
            'cp_p2p_protocol.py',
            'cp_p2p_benchmark.py',
            'run_cp_p2p_benchmark.py',
            'submit_cp_p2p_benchmark.py',
            'analyze_cp_p2p_benchmark.py',
            'cp_p2p_profile.py',
            'evaluate_t05_transport_sensitivity.py',
            'late_peer_profile.py',
            'late_peer_native.py',
            'late_peer_plan.py',
            'analyze_nsys_launches.py',
            'context_readiness.py',
            'target_timing_admission.py',
            'submit_target_dense_timing_matrix.py',
        )
    ]
    sources = timing.task_module_sources(sources)
    sources.discard((HERE / 't05_spending_approvals.py').resolve())
    sources.discard((HERE / 'target_timing_resource_approvals.py').resolve())
    require(
        (HERE / 't05_spending_evidence.py').resolve() in sources
        and (HERE / 'evaluate_t05_transport_sensitivity.py').resolve() in sources
        and (HERE / 't05_spending_approvals.py').resolve() not in sources,
        'unexpected approval or verifier source binding',
    )
    upstream = [
        libs / 'torch/distributed/distributed_c10d.py',
        libs / 'transformer_engine/pytorch/attention/dot_product_attention/context_parallel.py',
    ]
    require(
        all(timing.sha256(p) == recipe['source_sha256'][str(p)] for p in upstream),
        'installed batch or TE exchange differs from the released workload',
    )
    nccl = libs / 'nvidia/nccl/lib/libnccl.so.2'
    sources.update(
        [
            *upstream,
            timing.ROOT / 'tests/unit_tests/profiler/test_cp_p2p_benchmark.py',
            nccl,
            libs / 'torch/version.py',
            case.configuration,
            old,
            timing.ROOT / 'tests/performance/analyze_nsys_cmd_kernel_breakdown.py',
        ]
    )
    require(not path.exists() and not (timing.TASK / f't05_p2p_submission_{marker}.json').exists(),
            'Transport marker already has a plan or submission receipt')
    return dict(
        format='t05-p2p-v1',
        case=CASE,
        marker=marker,
        elements=ELEMENTS,
        dtype='bfloat16',
        groups=list(map(list, PAIRS)),
        offsets=list(OFFSETS),
        strata=list(REGIMES),
        max_post_spread_ns=SPREAD_NS,
        **matched_skew_policy(),
        capture_policy=capture_policy(),
        min_simultaneous_per_cell=MIN_SIMULTANEOUS_PER_CELL,
        clock_drift_ppm=DRIFT_PPM,
        waves=list(schedule()),
        modes=['minimal', 'profile'],
        cloud_directory=str(cloud),
        image=IMAGE,
        cpu=64,
        gpu=8,
        memory_gb=256,
        mounts=recipe['mounts'],
        quota='codesign',
        tag='H800',
        nccl_library=str(nccl),
        transport_policy=TARGET_TRANSPORT,
        resource_stage='transport_acquisition',
        resource_allocation_id='whole',
        source_sha256={str(p): timing.sha256(p) for p in sorted(sources)},
        plan_path=str(path),
        receipt_path=str(timing.TASK / f't05_p2p_submission_{marker}.json'),
        recipe='\n'.join(
            [
                'set -euo pipefail',
                'umask 022',
                *exports,
                f'export PYTHONPATH={timing.TARGET}',
                'export PYTHONDONTWRITEBYTECODE=1',
                'export CUDA_DEVICE_MAX_CONNECTIONS=1 NVTE_ALLOW_NONDETERMINISTIC_ALGO=0 TORCH_NCCL_HIGH_PRIORITY=0 '
                'TORCH_NCCL_USE_COMM_NONBLOCKING=0',
                'for key in ${!NCCL_@}; do unset "$key"; done',
                'unset TORCH_NCCL_BLOCKING_WAIT',
                'export ' + shlex.join([f'{k}={v}' for k, v in TARGET_TRANSPORT['environment'].items()]),
                'export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8',
            ]
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--marker', default='t05_32mib')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--plan-only', action='store_true')
    mode.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    p = plan(args.marker)
    if args.plan_only:
        print(json.dumps(p, sort_keys=True, indent=2))
        return 0
    from target_timing_admission import (
        admission_lock, reserve_staged_budget, require_staged_budget, verify_staged_config,
        verify_staged_serialized_resources, wait_with_staged_budget,
    )
    require(all(timing.verify_hashes(p['source_sha256']).values()), 'Transport acquisition sources changed')
    timing.verify_readable(p['source_sha256'])
    authorization = require_staged_budget(p, p['resource_stage'], p['resource_allocation_id'], 0, timing.TASK)
    timing.write_json(p['plan_path'], p, exclusive=True)
    require(os.getenv('STEPMIND_BACKEND') == 'rjob', 'execute needs personal StepMind RJobBackend')
    from brainpp.rjob.struct import Task
    from steptron.exp.base_exp import ResourceConfig
    from steptron.utils.stepmind import RJob, get_rjob_client, spawn_tasks
    from steptron.utils.stepmind_control import RJobWorkers
    from submit_target_dense_timing_matrix import (
        account_gpus, excluded_node_templates, exclusions_serialized,
        inspect_job, require_admission, serialize_job,
    )
    from target_timing_admission import repository

    cfg = ResourceConfig(
        cpu=p['cpu'], gpu=p['gpu'], mem_gb=p['memory_gb'], replica=1, image=p['image'],
        positive_tags=[p['tag']], extra_requirements=[], custom_resources=[], mounts=p['mounts'],
        envs={}, command='{COMMAND}', pull_code=False, preemptible=False,
        task_specs={'default': {'is_critical': True}},
    )
    verify_staged_config(cfg, authorization)
    entry = shlex.join([timing.PYTHON, '-Bu', str(HERE / 'run_cp_p2p_benchmark.py'),
                        p['plan_path'], timing.sha256(p['plan_path'])])
    client = get_rjob_client()
    lock, directories = repository()
    with admission_lock(lock):
        audit = account_gpus(client, timing.TASK, requested=p['gpu'], reader=inspect_job)
        require_admission(audit)
        with excluded_node_templates(Task, audit['excluded_nodes']):
            serialized = serialize_job(RJob, cfg, ['/bin/bash', '-c', p['recipe'] + '\nexec ' + entry])
        payload = serialized['spec']['taskSpecs']['default']
        require(exclusions_serialized(payload['template']['spec'].get('affinity', {}), audit['excluded_nodes']),
                'Transport acquisition node exclusions were not serialized')
        verify_staged_serialized_resources(payload, authorization)
        staged_reservation = reserve_staged_budget(p, p['resource_stage'], p['resource_allocation_id'], 0,
                                                    directories, timing.TASK, client=client, reader=inspect_job)
        receipt = {**p, 'created_at': datetime.now(timezone.utc).isoformat(),
            'command': ['/bin/bash', '-c', p['recipe'] + '\nexec ' + entry], 'gpu_admission': audit,
            'staged_budget_reservation': staged_reservation, 'gpu': 0, 'reservation': True,
            'freeze_released': False, 'expected_nfs': f"{socket.gethostbyname(socket.gethostname())}:/data/ycfeng:/data/ycfeng"}
        timing.write_json(p['receipt_path'], receipt, exclusive=True)
    previous_wait = RJobWorkers.wait

    def wait(workers):
        return wait_with_staged_budget(workers, previous_wait, p['receipt_path'], receipt,
                                       staged_reservation, client, inspect_job)

    RJobWorkers.wait = wait
    previous_cwd, previous_exp = Path.cwd(), os.environ.get('EXP_ID')
    owner_exit_code = 0
    try:
        os.chdir('/data/ycfeng')
        os.environ['EXP_ID'] = 't05-p2p'
        with excluded_node_templates(Task, audit['excluded_nodes']):
            result = spawn_tasks(cfg, command=shlex.join(receipt['command']), charged_group='codesign',
                                 use_image=True, code_mount_point='/data/ycfeng')
        if type(result) is int:
            owner_exit_code = result
    except BaseException:
        owner_exit_code = 1
        raise
    finally:
        RJobWorkers.wait = previous_wait
        os.chdir(previous_cwd)
        if previous_exp is None:
            os.environ.pop('EXP_ID', None)
        else:
            os.environ['EXP_ID'] = previous_exp
        receipt['owner_exit_code'] = owner_exit_code
        receipt['source_hashes_unchanged'] = all(timing.verify_hashes(p['source_sha256']).values())
        timing.write_json(p['receipt_path'], receipt)
    require(owner_exit_code == 0 and receipt.get('terminal', {}).get('phase') == 'Succeeded',
            'Transport owner/release failed; inspect submission receipt')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
