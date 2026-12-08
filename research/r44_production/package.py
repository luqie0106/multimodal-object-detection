"""Build a compact replay package for frozen R44 experimental recipes."""
import ast
import json
from pathlib import Path

from research.r44_production.common import ROOT, OPS, RECIPE, read, sha


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2).encode()


def _read_source(path):
    return (ROOT / path).read_bytes()


def _head_asset(head_record, method, files, legacy_head):
    if method == 'TransferExpanded':
        if int(legacy_head.get('n_features', 32)) != 32:
            raise ValueError('TransferExpanded must use the frozen 32-feature RealCredit head')
        return dict(scope='assets-root', path=legacy_head['path'], sha256=legacy_head['sha256'],
                    n_features=32, model='existing full RealCredit')
    if method != 'ExpandedContext':
        raise ValueError(f'Unsupported R44 production method: {method}')
    source = Path(head_record['path'])
    if not source.is_absolute():
        source = ROOT / source
    metadata_path = Path(head_record.get('metadata_path', source.with_suffix('.json')))
    if not metadata_path.is_absolute():
        metadata_path = ROOT / metadata_path
    metadata = json.loads(metadata_path.read_text(encoding='utf-8')) if metadata_path.is_file() else {}
    n_features = head_record.get('n_features', metadata.get('n_features'))
    if int(n_features or -1) != 35:
        raise ValueError('ExpandedContext deployment head must have 35 input features')
    digest = sha(source)
    if digest != head_record['sha256']:
        raise ValueError('ExpandedContext head SHA256 differs from adaptation receipt')
    data = source.read_bytes()
    relative = 'models/context-full.joblib'
    files[relative] = data
    if metadata:
        if metadata.get('sha256') and metadata['sha256'] != digest:
            raise ValueError('ExpandedContext metadata points to a different model SHA256')
        files['models/context-full.json'] = encode(metadata)
    return dict(scope='package', path=relative, sha256=digest, n_features=35,
                model='composition-matched all-600 deployment fit',
                context=head_record.get('context', metadata.get('context')),
                train_rows=head_record.get('train_rows', metadata.get('train_rows')),
                input_sha256=head_record.get('input_sha256', metadata.get('input_sha256')))


def _append_fusion_runtime(files):
    """Append only the four functions used by the R44 offline predictor."""
    path = ROOT / 'research/r44_production/fusion.py'
    source = path.read_text(encoding='utf-8')
    tree = ast.parse(source)
    wanted = ('make_pool', 'pool_features', 'rerank_pool', 'predict_r44')
    snippets = []
    for name in wanted:
        node = next((item for item in tree.body
                     if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
                     and item.name == name), None)
        if node is None:
            raise ValueError(f'Missing R44 runtime function: {name}')
        snippets.append(ast.get_source_segment(source, node))
    files['runtime.py'] = files['runtime.py'].rstrip() + ('\n\n' + '\n\n'.join(snippets) + '\n').encode()

    replay = files['replay.py'].decode('utf-8')
    old_import = 'from runtime import Box,nms,local_nms,predict_c4'
    new_import = 'from runtime import Box,nms,local_nms,predict_r44'
    if replay.count(old_import) != 1:
        raise ValueError('Unexpected legacy replay import contract')
    replay = replay.replace(old_import, new_import)

    old_head = "head=joblib.load(checked(root,spec['head']));assert head.n_features_in_==32"
    new_head = '''head_spec=spec['head']
 if head_spec['scope']=='package':
  head_path=(here/head_spec['path']).resolve();assert here.resolve() in head_path.parents
  assert sha(head_path)==head_spec['sha256'],str(head_path)
 else:
  head_path=checked(root,head_spec)
 head=joblib.load(head_path);assert head.n_features_in_==head_spec['n_features']'''
    if replay.count(old_head) != 1:
        raise ValueError('Unexpected legacy replay head-loading contract')
    replay = replay.replace(old_head, new_head)

    old_call = "rows=predict_c4(per,spec['weights'],{k:v[s] for k,v in new.items()},spec['case'],head)"
    new_call = "rows=predict_r44(per,spec['weights'],{k:v[s] for k,v in new.items()},spec['case'],head)"
    if replay.count(old_call) != 1:
        raise ValueError('Unexpected legacy replay prediction call')
    files['replay.py'] = replay.replace(old_call, new_call).encode('utf-8')


def build(version, case, reports, seal, head_record):
    """Return the paired project's files without embedding parent caches.

    ``seal['old_r43_seal']`` is passed untouched to the frozen C4 package
    builder, which supplies its bounded DEIM engine and identity-bound replay.
    The only optional learned asset is the new 35-feature deployment head.
    """
    from research.r43_production.package import build as build_c4

    files = build_c4(version, case, reports, seal['old_r43_seal'])
    files['legacy_c4_production_recipes.json'] = files['recipes.json']
    files['recipes.json'] = RECIPE.read_bytes()
    _append_fusion_runtime(files)

    spec = json.loads(files['replay.json'])
    method = case['method']
    head_spec = _head_asset(head_record, method, files, spec['head'])
    head_spec['context'] = head_spec.get('context') or case['base_version']
    spec['legacy_c4_freeze_sha256'] = spec.get('freeze_sha256')
    spec['freeze_sha256'] = seal['recipe_sha256']
    spec['version'] = version
    spec['recipe_sha256'] = seal['recipe_sha256']
    spec['method'] = method
    spec['head'] = head_spec
    spec['case'] = case
    files['replay.json'] = encode(spec)

    source_file = ROOT / 'research/r44_production/fusion.py'
    function_sources = json.loads(files['function_sources.json'])
    function_sources['research/r44_production/fusion.py'] = dict(
        sha256=sha(source_file),
        functions=['make_pool', 'pool_features', 'rerank_pool', 'predict_r44'])
    files['function_sources.json'] = encode(function_sources)
    files['recipes.json'] = RECIPE.read_bytes()
    files['adapt.py'] = _read_source('research/r44_production/adapt.py')
    files['adaptation_protocol.json'] = _read_source('research/r44/protocol.json')
    files['adaptation_head.json'] = encode(head_spec)

    files['README.md'] = (
        f'# {version}: R44 expanded-candidate experimental production\n\n'
        f"Frozen recipe: `{version}` from `recipes.json`. This version applies the "
        f"{method} mechanism to {case['base_version']} and adds native C4/Best alternatives "
        'to the frozen WBF pre200 pool. The R44 pool keeps WBF, C3, Best, and C4 source identity; '
        'C4 and Best alternatives use their actual recipe source budgets. Final participates in WBF '
        'where present, and is not relabeled as Best.\n\n'
        'The transfer method uses the existing full 32-feature RealCredit deployment head. '
        'The context method uses a composition-matched 35-feature head fitted on the permitted '
        'H600 training folds and then all 600 H600 examples for deployment. V30/V32 adaptation '
        'proxies omit Full because its H600 detections overlap training; production retains each '
        'frozen Full-containing recipe. This proxy-to-production shift and historical H600 selection '
        'remain limitations. The original V28 context reuses its completed R44 OOF training data.\n\n'
        'Exact offline replay: `python replay.py --assets-root C:/Users/96451/projects/mmd --output NEW/results.zip`. '
        'Restore the external SHA-bound native candidate banks, official test identity, 4000 W-view files, '
        'and the external full RealCredit head listed in `replay.json`; the 35-feature context head is '
        'included in this package and checked by SHA256. The 1000 TXT payloads were compared byte-for-byte '
        'with the produced results. ZIP timestamps may differ.\n\n'
        'The R44 mechanism adds no detector and performs no detector forward during replay. C4 Test1000 '
        'candidates are reused from the signed V28-V33 cache. Candidate caches, datasets, and pre-existing '
        'weights stay external. No Test tuning, online-feedback search, or automatic submission is performed. '
        'Submit this results archive with its paired project package manually.\n\n'
        '`adapt.py` and `adaptation_protocol.json` are included for training provenance. They require the '
        'repository Windows fusion environment, H600 fold assets, and source caches; the packaged standalone '
        'inference entry point is `replay.py`. They are not needed to reproduce this fixed package.\n'
    ).encode('utf-8')

    # Caches, checkpoints and the 32-feature external head stay outside Git and
    # this archive. The explicitly authorized new 35-feature deployment head is
    # the sole joblib payload admitted into an ExpandedContext package.
    forbidden = ('.zip', '.gz', '.pth', '.pt')
    for name in files:
        if name.endswith(forbidden):
            raise ValueError(f'Unexpected bundled cache or checkpoint: {name}')
        if name.endswith('.joblib') and not (
                method == 'ExpandedContext' and name == 'models/context-full.joblib'):
            raise ValueError(f'Unexpected bundled model file: {name}')
    return files
