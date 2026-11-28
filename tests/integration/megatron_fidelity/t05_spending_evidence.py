"""Independent release roots for the Ticket 05 H800 spending screen.

Only a reviewed code change may register a digest. Neither the acquisition nor
its caller can nominate a release by hashing their own index. No hardware
capture or bounds approval for this deterministic screen is currently released.
"""

import json

from cp_p2p_protocol import CASE, require
from target_dense_timing_matrix import sha256
from target_timing_cases import training_arguments

CAPTURE_RELEASES = frozenset()
BOUNDS_APPROVALS = frozenset()
AXES = dict(issue_ms='ms', device_ms='ms', post_lag_ms='ms', traffic_residual_ms='ms', lane_regimes='policy')


def bound_path(directory, ref, label):
    require(isinstance(ref, dict) and isinstance(ref.get('path'), str) and ref['path'], f'missing {label}')
    path = directory / ref['path']
    require(
        path.is_file() and path.stat().st_size and sha256(path) == ref.get('sha256'),
        f'invalid {label} digest or empty file',
    )
    return path


def document(directory, ref, label):
    path = bound_path(directory, ref, label)
    value = json.loads(path.read_bytes())
    require(isinstance(value, dict), f'invalid {label} document')
    return value


def approved(directory, ref, pins, schema):
    require(isinstance(ref, dict) and ref.get('sha256') in pins, 'no independently approved ' + schema)
    path = bound_path(directory, ref, schema)
    value = json.loads(path.read_bytes())
    require(
        isinstance(value, dict)
        and (value.get('format'), value.get('case'), value.get('domain')) == (schema, CASE, 'H800_SXM'),
        'foreign ' + schema,
    )
    return path.parent, value


def deterministic_capture(directory, ref, case, rows, sidecars):
    root, release = approved(directory, ref, CAPTURE_RELEASES, 't05-deterministic-capture-v1')
    plan = document(root, release.get('plan'), 'original capture registration')
    qualification = document(root, release.get('qualification'), 'original capture qualification')
    business = document(root, release.get('business'), 'original capture business receipt')
    verdict = document(root, release.get('verified'), 'original capture verification')
    job = verdict.get('release_evidence', {})
    require(
        job.get('live_phase') == 'Succeeded'
        and job.get('owner_exit_code') == 0
        and job.get('source_mount_verified') is True
        and job.get('image_verified') is True,
        'capture release lacks a verified worker and source mount',
    )
    require(
        verdict.get('passed') is True
        and verdict['business_sha256'] == release['business']['sha256']
        and business.get('execution_completed') is True
        and business.get('source_hashes_unchanged') is True
        and plan['case'] == business['case'] == CASE
        and plan['target_commit'] == business['target_commit']
        and plan['configuration_sha256'] == business['configuration_sha256'] == sha256(case.configuration)
        and plan['qualification_sha256']
        == business['configuration_report_sha256']
        == release['qualification']['sha256'],
        'unverified deterministic capture/qualification or source identity',
    )
    require(
        qualification.get('passed') is True
        and qualification.get('execution_completed') is True
        and qualification.get('case') == CASE
        and qualification.get('target_commit') == plan['target_commit']
        and qualification.get('world_size') == case.world
        and qualification.get('arguments') == training_arguments(case, None)
        and qualification.get('source_sha256')
        and qualification['source_sha256'].items() <= plan['source_sha256'].items(),
        'unmatched original deterministic capture qualification',
    )
    registered, executed = plan['commands'], business['commands']
    require(registered and len(registered) == len(executed), 'unmatched deterministic command count')
    for cmd, result in zip(registered, executed):
        require(
            cmd['case'] == CASE and cmd['training_arguments'] == training_arguments(case, None)
            and cmd.keys() <= result.keys()
            and json.dumps({k: result[k] for k in cmd}, sort_keys=True) == json.dumps(cmd, sort_keys=True),
            'unmatched deterministic training recipe',
        )
        require(type(result.get('returncode')) is int and result['returncode'] == 0,
                'deterministic capture command did not succeed')
        require(json.dumps(result.get('ranks'), sort_keys=True) == json.dumps(business['ranks'], sort_keys=True),
                'command rank bytes differ from capture receipt')

    def rank_bytes(records):
        require(isinstance(records, list) and all(type(r['rank']) is int for r in records)
                and [r['rank'] for r in records] == list(range(case.world)), 'incomplete capture rank bytes')
        return [(r['rank'], r['trace_sha256'], r['report_sha256']) for r in records]

    expected = rank_bytes(business['ranks'])
    require(rank_bytes(rows) == expected and set(sidecars) == set(range(case.world))
            and ('ranks' not in release or rank_bytes(release['ranks']) == expected),
            'rank bytes differ from original deterministic capture')
    for rank, report in sidecars.items():
        record = json.loads(report.read_bytes())
        require(
            record['rank'] == rank
            and record['case'] == CASE
            and record['source_sha256']
            and all(plan['source_sha256'].get(k) == digest for k, digest in record['source_sha256'].items()),
            'rank producer differs from registered capture code',
        )
    return ref['sha256']


def approved_axes(directory, index):
    """A reviewer attests coverage and scope; reopen the exact producer receipts they reviewed."""
    root, manifest = approved(
        directory, index.get('bounds_approval'), BOUNDS_APPROVALS, 't05-approved-bounds-v1'
    )
    require(
        isinstance(manifest.get('axes'), dict) and manifest['axes'].keys() == AXES.keys(),
        'incomplete bounds approval',
    )
    return root, manifest['axes']


def axis_values(root, approval, axis, declaration, axis_path):
    # A manifest binds the declared values AND a producer for precisely this axis.
    require(approval['axis_sha256'] == sha256(axis_path), axis + ' differs from reviewed bounds')
    ref = approval['producer']
    path = bound_path(root, ref, axis + ' approved producer')
    evidence = declaration.get('evidence')
    require(
        isinstance(evidence, list)
        and len(evidence) == 1
        and isinstance(evidence[0], dict)
        and evidence[0].get('sha256') == ref['sha256'],
        axis + ' evidence differs from approved producer',
    )
    bound_path(axis_path.parent, evidence[0], axis + ' evidence')
    receipt = json.loads(path.read_bytes())
    require(
        isinstance(receipt, dict)
        and receipt.get('format') == 't05-axis-producer-v1'
        and receipt.get('case') == CASE
        and receipt.get('domain') == 'H800_SXM'
        and receipt.get('axis') == axis
        and receipt.get('units') == AXES[axis]
        and receipt.get('scope') == approval['scope']
        and isinstance(approval['scope'], str)
        and approval['scope']
        and isinstance(receipt.get('producer'), str)
        and receipt['producer']
        and json.dumps(receipt.get('values'), sort_keys=True)
        == json.dumps(declaration['values'], sort_keys=True),
        axis + ' producer does not establish the reviewed values/units/scope',
    )
    sources = receipt.get('sources')
    require(isinstance(sources, list) and sources, axis + ' lacks original producer evidence')
    for source in sources:
        bound_path(path.parent, source, axis + ' original producer evidence')
    return receipt['values']
