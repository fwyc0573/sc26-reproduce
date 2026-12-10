"""Check the original two-layer FC2 export and selectively remove evidence from memory copies."""
import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3

import read_qwen_bucket_profile as reader


def check(plan, verified, profile, native):
    def read(path):
        return json.loads(Path(path).read_bytes())

    inputs = plan['inputs']
    assert hashlib.sha256(profile.read_bytes()).hexdigest() == verified['sqlite_sha256']
    assert hashlib.sha256(native.read_bytes()).hexdigest() == verified['rank0_original_sha256']
    args = (read(native), [read(f) for f in inputs['bucket-evidence']], [read(f) for f in inputs['fc2-operands']],
            read(inputs['prefix']), Path(inputs['manifest']).read_bytes())
    with closing(sqlite3.connect(profile.resolve().as_uri() + '?mode=ro&immutable=1', uri=True)) as original:
        observation = reader.inspect_window(original, *args)
        first, second = observation['layers'].values()
        pair, = observation['bucket_handoffs']
        assert observation['status'] == 'observed' and pair['layers'] == list(verified['per_layer'])
        for layer in (first, second):
            assert len(layer['group_streams']) == 4 and layer['grouped_kernel_count'] == 13
            assert layer['edges']['control->wgrad']['kind'] == 'unknown'
            clear, = layer['memory_calls_without_device_activity']
            assert 'MemsetAsync' in clear['api']
        record = first['group_streams']['173']['entry']['record_corr']
        tests = [
            ('missing_join', 'delete from CUPTI_ACTIVITY_KIND_SYNCHRONIZATION where correlationId=?',
             (first['group_streams']['173']['join']['wait_corr'],), ('unknown', 'observed')),
            ('reused_entry', 'update CUPTI_ACTIVITY_KIND_SYNCHRONIZATION set eventSyncId=eventSyncId+1 where correlationId=?',
             (second['group_streams']['173']['entry']['wait_corr'],), ('observed', 'unknown')),
            ('missing_shared_wait', 'delete from CUPTI_ACTIVITY_KIND_SYNCHRONIZATION where correlationId=?',
             (pair['wait_corr'],), ('unknown', 'unknown')),
            ('missing_child', 'update NVTX_EVENTS set text=null where rowid=(select rowid from NVTX_EVENTS where text=? '
             'and start>(select start from NVTX_EVENTS where text like ?) order by start limit 1)',
             ('nvte_cublas_gemm_v2', 'qwen:wgrad:%layers.5.%'), ('unknown', 'observed')),
            ('partial_entry', 'update NVTX_EVENTS set start=(select start+1 from CUPTI_ACTIVITY_KIND_RUNTIME where correlationId=?) '
             'where text=? and (select start from CUPTI_ACTIVITY_KIND_RUNTIME where correlationId=?) between start and end',
             (record, 'nvte_multi_tensor_gemm', record), ('unknown', 'observed')),
            ('additional_device_clear', 'insert into CUPTI_ACTIVITY_KIND_MEMSET(globalPid,correlationId,start,end,contextId,deviceId,'
             'streamId,value,bytes,graphNodeId,greenContextId,memKind) select globalPid,?,start,end,contextId,deviceId,streamId,'
             'value,bytes,graphNodeId,greenContextId,memKind from CUPTI_ACTIVITY_KIND_MEMSET limit 1',
             (second['memory_calls_without_device_activity'][0]['corr'],), ('observed', 'unknown')),
        ]
        negatives = {}
        for label, sql, params, expected in tests:
            with closing(sqlite3.connect(':memory:')) as copy:
                original.backup(copy)
                assert copy.execute(sql, params).rowcount == 1
                result = reader.inspect_window(copy, *args)
                assert tuple(row['status'] for row in result['layers'].values()) == expected, label
                assert len(result['bucket_handoffs']) == int('observed' in expected)
                negatives[label] = {name: {k: row[k] for k in ('status', 'reason') if k in row}
                                    for name, row in result['layers'].items()}
    return dict(sqlite_sha256=verified['sqlite_sha256'], uid=verified['uid'], original=observation,
                original_reader_status=verified['device_observation']['status'], negative_controls=negatives,
                reader_sha256=hashlib.sha256(Path(reader.__file__).read_bytes()).hexdigest())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('plan', 'verified', 'profile', 'native', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    opt = parser.parse_args()
    result = check(json.loads(opt.plan.read_bytes()), json.loads(opt.verified.read_bytes()), opt.profile, opt.native)
    with opt.output.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
