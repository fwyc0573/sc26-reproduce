"""Extract categorical native ordering, or independently replay the rule on a saved witness."""
import argparse
import ast
from dataclasses import fields, is_dataclass
from functools import lru_cache
from hashlib import sha256
from inspect import isclass, isfunction
import json
from pathlib import Path
import re
import subprocess
import sys
from types import CodeType, ModuleType

from late_peer_plan import (CALIBRATION_PURPOSE, INTERVAL_READER, INTERVAL_RULE, READER_HELPERS, acquisition_ids, check_exclusions, check_raw_profiles, check_stream_priorities,
                            digest, reader_module_paths, require, seal, verify_design, verify_rank_settings, verify_witness_binding)
from late_peer_profile import profile as _profile, device_error
from late_peer_rule import RULE, legacy_v1, verdicts, interval_verdicts as _interval_verdicts, _bound_interval_verdicts

# Replaceable extraction callbacks; replay always uses the pinned rule in its own process.
profile, interval_verdicts = _profile, _interval_verdicts

# Record what was on disk when this reader acquired its module bindings. A module
# might already have been stale at that point, so also compare its live definitions.
_LOCAL_DIR = Path(__file__).resolve().parent


def _load_digests():
    snapshot = {}
    for name, mod in tuple(sys.modules.items()):
        origin = getattr(mod, '__file__', None)
        if not isinstance(origin, str) or Path(origin).suffix != '.py':
            continue
        path = Path(origin).resolve()
        if name in READER_HELPERS or (path.parent == _LOCAL_DIR and
                (name == path.stem or name == '__main__' and path == _LOCAL_DIR/'report_late_peer.py')):
            snapshot[name] = str(path), digest(path)
    return snapshot


_LOAD_DIGESTS = _load_digests()

READER = 'native-work-nsys-v2'
# The first capture froze these two offline modules along with the worker.
# Accept that reader revision as a pair, never a mixed or unknown source manifest.
V1_READER = {
    'report_late_peer.py': 'cf04750e8c969fc501eeb7c98cef040a7f49d6a60a2dca6dd04710c1706d678c',
    'late_peer_profile.py': '4eb71cf725f0d0df9c19262cda349e63326485ba77a3977e4d04b92e3db875db',
}


def load(path):
    return json.loads(Path(path).read_bytes())


def _hash_state(value):
    return sha256(repr(value).encode()).hexdigest()


@lru_cache(maxsize=8192)
def _code_signature(code):
    # Ignore compilation path and interpreter specialization. Order set constants
    # explicitly: the reference interpreter has an independent hash seed.
    constants = tuple(_state(c) for c in code.co_consts)
    return _hash_state((code.co_name, code.co_argcount, code.co_posonlyargcount, code.co_kwonlyargcount,
            code.co_nlocals, code.co_stacksize, code.co_flags, code.co_code, constants, code.co_names,
            code.co_varnames, code.co_freevars, code.co_cellvars, getattr(code, 'co_exceptiontable', b''),
            code.co_firstlineno))


def _state(v):
    if isinstance(v, CodeType):
        return 'code', _code_signature(v)
    if isinstance(v, (staticmethod, classmethod)):
        return type(v).__name__, _state(v.__func__)
    if isinstance(v, property):
        return 'property', tuple(_state(f) for f in (v.fget, v.fset, v.fdel))
    if isfunction(v):
        return ('function', _code_signature(v.__code__), _state(v.__defaults__), _state(v.__kwdefaults__),
                tuple(_state(cell.cell_contents) for cell in v.__closure__ or ()))
    if hasattr(v, 'cache_parameters') and hasattr(v, '__wrapped__'):
        return 'cached', _state(v.cache_parameters()), _state(v.__wrapped__)
    if isinstance(v, (tuple, list, set, frozenset)):
        items = [_state(x) for x in v]
        return type(v).__name__, tuple(sorted(items, key=repr) if isinstance(v, (set, frozenset)) else items)
    if isinstance(v, dict):
        return 'dict', tuple(sorted(((_state(k), _state(x)) for k,x in v.items()), key=repr))
    if isinstance(v, Path):
        return 'path', str(v)
    if isinstance(v, re.Pattern):
        return 'pattern', v.pattern, v.flags
    if not isclass(v) and is_dataclass(v):
        return type(v).__qualname__, tuple((f.name, _state(getattr(v, f.name))) for f in fields(v))
    if hasattr(v, '__qualname__'):
        owner = getattr(v, '__module__', None)
        return ('report_late_peer' if owner == '__main__' and __name__ == owner else owner), v.__qualname__
    if isinstance(v, (str, bytes, int, float, complex, type(None))) or v is Ellipsis:
        return type(v).__name__, v
    if isinstance(v, ModuleType):
        return 'module', v.__name__
    # Builtin sentinels (e.g. dataclasses.MISSING) have process-local addresses.
    return type(v).__module__, type(v).__qualname__


@lru_cache(maxsize=64)
def _declarations(raw):
    tree = ast.parse(raw)
    entries = []
    for n in tree.body:
        if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            entries.append(('definition', n.name, None, None))
        elif isinstance(n, ast.ImportFrom) and n.module != '__future__':
            entries.extend(('import', a.asname or a.name, n.module, a.name) for a in n.names)
        elif isinstance(n, ast.Import):
            entries.extend(('import', a.asname or a.name.split('.')[0], a.name if a.asname else a.name.split('.')[0], None)
                           for a in n.names)
        elif isinstance(n, (ast.Assign, ast.AnnAssign)):
            for t in (n.targets if isinstance(n, ast.Assign) else [n.target]):
                # These two observations intentionally differ across processes.
                if isinstance(t, ast.Name) and t.id.isupper() and t.id not in ('_LOAD_DIGESTS', '_ENTRY_NS'):
                    entries.append(('constant', t.id, None, None))
    return entries


def _class_state(cls):
    members = {k: _state(v) for k,v in vars(cls).items() if isfunction(v) or isinstance(v, (property, classmethod, staticmethod))}
    if is_dataclass(cls):
        members['fields'] = [(f.name, str(f.type), _state(f.default), _state(f.default_factory), f.init,
                              f.repr, f.hash, f.compare, f.kw_only, _state(getattr(cls, f.name, None))) for f in fields(cls)]
    return members


def _bindings(mod, raw):
    result = {}
    for kind, name, owner, attr in _declarations(raw):
        reason = 'changed reader source: unsupported source manifest: ' + mod.__name__ + ': ' + name
        require(name in vars(mod), reason)
        v = vars(mod)[name]
        if kind == 'import':
            origin = sys.modules.get(owner)
            require(origin is not None and (getattr(origin, attr, None) if attr else origin) is v,
                    reason + ': stale binding ' + owner)
            # The module's own definitions are checked independently. Include
            # imported constants here as they can be initialized expressions.
            if callable(v) or isinstance(v, ModuleType):
                continue
        result[name] = _hash_state(_class_state(v) if kind == 'definition' and isclass(v) else _state(v))
    return result


# Bootstrap before importing any reader. A loader-level snapshot also covers
# fidelity_nsys_breakdown, which the analyzer imports by filename, and bypasses
# existing .pyc files (-B alone only disables *writing* bytecode).
_PINNED_CHILD = '''
import hashlib, importlib, importlib.machinery, json, sys
from pathlib import Path
manifest, search, operation, payload = json.load(sys.stdin)
sources = {}
for name, filename, checksum in manifest:
    raw = Path(filename).read_bytes()
    if hashlib.sha256(raw).hexdigest() != checksum:
        raise ValueError('changed reader source: unsupported source manifest: ' + name)
    sources[name] = (filename, raw)
loader = importlib.machinery.SourceFileLoader
ordinary = loader.get_code
def pinned(self, name):
    if name in sources:
        filename, raw = sources[name]
        if str(Path(self.path).resolve()) != filename:
            raise ValueError('changed reader source: unsupported source manifest: ' + name)
        return compile(raw, filename, 'exec', dont_inherit=True)
    return ordinary(self, name)
loader.get_code = pinned
sys.path[:] = search
import report_late_peer as r
if operation == 'bindings':
    result = {n: r._bindings(importlib.import_module(n), sources[n][1]) for n in payload}
else:
    result = r._replay_decisions(**payload)
json.dump(result, sys.stdout, allow_nan=False)
'''


def _child(manifest, search, operation, payload):
    proc = subprocess.run([sys.executable, '-B', '-c', _PINNED_CHILD],
                          input=json.dumps((manifest, search, operation, payload)), text=True, capture_output=True)
    if proc.returncode:
        raise ValueError(proc.stderr.strip().splitlines()[-1] if proc.stderr else 'reader subprocess failed')
    return json.loads(proc.stdout)


@lru_cache(maxsize=8)
def _clean_bindings(manifest, search, names):
    # Cache only reference expectations for these exact bytes. Re-read disk
    # and compare all live objects (including closure cells) on every entry.
    return _child(manifest, search, 'bindings', names)


def _loaded_readers(name):
    if name in sys.modules:
        yield sys.modules[name]
    if name == 'report_late_peer' and __name__ == '__main__':
        yield sys.modules[__name__]


def _verified_readers(source, reader_modules=None, *, relocated=False):
    from importlib.util import find_spec
    reason = 'changed reader source: unsupported source manifest'
    entry = _LOCAL_DIR/'report_late_peer.py'
    if reader_modules is not None:
        require(isinstance(reader_modules, dict) and all(isinstance(p, str) for p in reader_modules.values()), reason)
    modules = reader_module_paths(entry, set(source or ()) | set((reader_modules or {}).values()))
    require(reader_modules is None or modules == reader_modules, reason)
    require(all(name in sys.modules for name in ('fidelity_nsys_breakdown', 'src.core.context_attention')), reason)
    if relocated and source is not None:
        # Older captures can retain a different checkout root. Match the full
        # registered repository-relative path once, never just a basename.
        root = _LOCAL_DIR.parents[2]
        values = {}
        for filename in modules.values():
            suffix = '/' + str(Path(filename).relative_to(root))
            matches = [v for k,v in source.items() if k.endswith(suffix)]
            require(len(matches) == 1, reason + ': ' + filename)
            values[filename], = matches
        source = values
    manifest, bindings = [], {}
    for name, filename in modules.items():
        path = Path(filename)
        require(path.is_file(), reason + ': ' + name)
        raw = path.read_bytes()
        checksum = sha256(raw).hexdigest()
        require(source is None or source.get(filename) == checksum, reason + ': ' + name)
        manifest.append((name, filename, checksum))
        loaded = list(_loaded_readers(name))
        if not loaded:
            spec = find_spec(name)
            require(spec and spec.origin and Path(spec.origin).resolve() == path, reason + ': ' + name)
        for mod in loaded:
            origin = getattr(mod, '__file__', None)
            require(origin and Path(origin).resolve() == path and
                    _LOAD_DIGESTS.get(mod.__name__, (filename, checksum)) == (filename, checksum), reason + ': ' + name)
            live = _bindings(mod, raw)
            require(bindings.setdefault(name, live) == live, reason + ': ' + name)
    root = _LOCAL_DIR.parents[2]
    search = tuple(dict.fromkeys([str(_LOCAL_DIR), str(root/'megatron-sim-engine'), *sys.path]))
    manifest = tuple(manifest)
    clean = _clean_bindings(manifest, search, tuple(bindings))
    for name, live in bindings.items():
        for key, value in live.items():
            require(clean[name].get(key) == value, reason + ': ' + name + ': ' + key)
    return manifest, search


def reader_sources(source, *, modern=False, reader_modules=None):
    if modern:
        require(isinstance(source, dict), 'changed reader source: unsupported source manifest')
        manifest, _ = _verified_readers(source, reader_modules)
        return {(path.name if path.parent == _LOCAL_DIR else str(path.relative_to(_LOCAL_DIR.parents[2]))): checksum
                for _, filename, checksum in manifest for path in [Path(filename)]}

    names = (*V1_READER, 'late_peer_rule.py', 'late_peer_plan.py', 'context_budget_analysis.py', 'analyze_nsys_launches.py')
    paths = [Path(__file__).with_name(name) for name in names]
    frozen = {p.name:source.get(str(p)) for p in paths}
    current = {p.name:digest(p) for p in paths}
    require(frozen in (current, current | V1_READER), 'changed reader source: unsupported source manifest')
    return current


def inspect_profiles(plan_path, directory=None, exclusions=None):
    plan = load(plan_path)
    calibration = plan.get('purpose') == CALIBRATION_PURPOSE
    case = verify_design(plan, allow_calibration=calibration)
    receipt_path = Path(plan['receipt_path'])
    receipt = load(receipt_path)
    inventory_path = Path(plan['local_report'])
    inventory = load(inventory_path)
    require(receipt.get('freeze_released') and receipt.get('owner_exit_code')==0 and receipt.get('source_hashes_unchanged')
        and receipt.get('source_release_evidence',{}).get('live_phase')=='Succeeded' and receipt['run']==plan['run']
        and receipt['purpose']==plan['purpose'] and receipt['marker']==plan['marker'] and inventory['run']==plan['run']
        and inventory['plan_sha256']==digest(plan_path)==receipt['matrix_sha256']
        and digest(inventory_path)==receipt['profiles_sha256'], 'unbound diagnostic plan, receipt or inventory')
    denied = check_exclusions(plan, (plan['run'], plan['marker'], receipt['name'], digest(plan_path),
                                     digest(inventory_path), digest(receipt_path)), extra_exclusions=exclusions)
    directory = Path(directory or plan['cloud_directory'])
    require(set(inventory['ranks'])=={str(r) for r in range(case.world)}, 'missing rank')
    source = plan['source_sha256']
    modern = plan.get('rule') == INTERVAL_RULE
    if modern:
        pins = validate_receipt(case, plan, receipt)
        require(digest(directory/'native.log') == inventory.get('native_log_sha256'), 'changed native log')
    result = dict(reader=INTERVAL_READER if modern else READER,reader_source_sha256=pins if modern else reader_sources(source,modern=False),rule=INTERVAL_RULE if modern else RULE,plan=plan,
                  plan_sha256=digest(plan_path),profiles_sha256=digest(inventory_path),
                  receipt_sha256=digest(receipt_path), job=receipt['name'],node=inventory['node'],topology=inventory['topology'],
                  nsys=inventory['nsys'],profile_command=inventory['command'],cards=inventory['cards'],ranks={},excluded=sorted(denied))
    seen = set(); regimes = set(); uuids = set()
    for rank in range(case.world):
        stem = f'rank{rank}'
        rep,sql,report = directory/(stem+'.nsys-rep'),directory/(stem+'.sqlite'),directory/'samples'/(stem+'.json')
        hashes = inventory['ranks'][str(rank)]
        check_raw_profiles(hashes, denied, seen)
        require(all(p.is_file() and p.name in hashes and digest(p)==hashes[p.name] for p in (rep,sql,report)),
                'missing rank or changed raw profile/sidecar: '+stem)
        r = load(report); n = r['late_peer']; settings = n.get('settings')
        uuid, regime = verify_rank_settings(case, plan, rank, settings, inventory['cards'], modern=modern)
        uuids.add(uuid)
        regimes.add(regime)
        if modern:
            trace = report.with_suffix('.txt')
            require(trace.is_file() and digest(trace)==r.get('trace_sha256'), 'changed child text trace')
            require(r.get('attention_setting') == settings['attention_setting'], 'changed rank model readback')
        logs = [name for name in hashes if re.fullmatch(r'nccl\.[^/]+\.'+str(settings['pid'])+r'\.log',name)]
        require(len(logs)==1 and digest(directory/logs[0])==hashes[logs[0]], 'changed NCCL transport log')
        require(r['execution_completed'] and r['timing_mode']=='nvtx' and r['case']==case.name and r['rank']==rank and
                r['arguments']==plan['arguments'] and n['run']==plan['run'] and 'audit' not in r, 'wrong run or case')
        require(r.get('source_sha256') and all(source.get(k)==v for k,v in r['source_sha256'].items()), 'changed native source')
        result['ranks'][str(rank)] = dict(settings=settings,raw_sha256=hashes,invocations=profile(sql,plan,rank,n))
    require(len(uuids)==case.world and len(regimes)==1,'duplicate device or inconsistent worker settings')
    check_stream_priorities(result['ranks'])
    result['witness_sha256'] = seal(result)
    result['verdicts'] = interval_verdicts(result, allow_calibration=calibration) if modern else verdicts(result)
    if modern:
        require(reader_sources(source, modern=True, reader_modules=plan['reader_modules']) == pins,
                'changed reader source during extraction')
    return result


def validate_receipt(case, plan, receipt):
    from submit_late_peer import structural_recipe
    ref = plan['structural_receipt']
    path, _ = structural_recipe(case, [Path(ref['path']).parent])
    require(str(path) == ref['path'] and plan['source_sha256'].get(str(path)) == ref['sha256'] == digest(path)
            and all(receipt.get(k) == plan[k] for k in ('case','rule','configuration_sha256','structural_receipt',
                'attention_environment','recipe','source_sha256')), 'receipt belongs to another case or recipe')
    modules = plan.get('reader_modules')
    require(isinstance(modules, dict) and modules == receipt.get('reader_modules'), 'changed reader module manifest')
    return reader_sources(plan['source_sha256'], modern=True, reader_modules=modules)


def replay(witness, *, exclusions=None, allow_calibration=False):
    plan = witness['plan']
    if 'rule' in plan or not legacy_v1(plan):
        # Registered captures carry the complete module manifest. Design-only
        # witnesses predate it; bind their execution to today's entire reader.
        modules = plan.get('reader_modules')
        source = plan.get('source_sha256')
        require(isinstance(source, dict) or modules is None and 'source_sha256' not in plan,
                'changed reader source: unsupported source manifest')
        manifest, search = _verified_readers(source, modules, relocated=modules is None)
        return _child(manifest, search, 'replay', dict(witness=witness, exclusions=exclusions,
                                                     allow_calibration=allow_calibration))
    return _replay_decisions(witness, exclusions=exclusions, allow_calibration=allow_calibration)


def _replay_decisions(witness, *, exclusions=None, allow_calibration=False):
    if not legacy_v1(witness['plan']):
        case = verify_design(witness['plan'], allow_calibration=allow_calibration)
        verify_witness_binding(case, witness['plan'], witness, exclusions=exclusions)
        for d in witness['ranks'].values():
            for row in d['invocations']:
                if 'device_calibration' in row:
                    device = row['device_calibration']
                    require(isinstance(device, dict) and isinstance(device.get('markers'), dict),
                            'invalid same-device calibration')
                    try:
                        error = device_error(row, device['markers'], pid=d['settings']['pid'])
                    except (KeyError, IndexError, TypeError, AttributeError) as exc:
                        raise ValueError('invalid same-device calibration') from exc
                    require(row.get('device_ownership_proven') is True and device.get('same_device_error_ns') == error,
                            'changed same-device calibration')
        decisions = _bound_interval_verdicts(witness)
    else:
        decisions = verdicts(witness)
        if exclusions is not None:
            denied = check_exclusions(witness['plan'], acquisition_ids(witness), extra_exclusions=exclusions)
            seen = set()
            for data in witness['ranks'].values():
                check_raw_profiles(data['raw_sha256'], denied, seen)
    require(decisions==witness['verdicts'],'stored verdict differs from witness')
    return decisions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--plan',type=Path)
    mode.add_argument('--recompute',type=Path)
    parser.add_argument('--profiles',type=Path,help='local copy of the native output directory')
    parser.add_argument('--exclude',type=Path,help='external inventory of forbidden run IDs and profile hashes')
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    exclusions = load(args.exclude) if args.exclude else None
    if args.exclude:
        require(isinstance(exclusions, dict), 'invalid exclusions')
    if args.plan:
        require(args.output is not None, 'missing witness output')
        witness = inspect_profiles(args.plan,args.profiles,exclusions)
        with args.output.open('x') as stream:
            json.dump(witness,stream,indent=2,allow_nan=False)
    else:
        witness = load(args.recompute)
    print(json.dumps(replay(witness, exclusions=exclusions, allow_calibration=witness['plan'].get('purpose') == CALIBRATION_PURPOSE),indent=2))


if __name__ == '__main__':
    main()
