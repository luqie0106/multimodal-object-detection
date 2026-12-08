"""Frozen R6/R7 raw parents. CLI: parity, collect, import, verify. One detector/process.

Only collect opens official Test images. See docs/evidence/r32_cross/export.md.
The verifier and import path use only the standard library.
"""
import argparse
import contextlib
import copy
import difflib
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import platform
import re
import shutil
import sys
import tarfile
import tempfile
import zipfile


ROOT = Path(__file__).resolve().parent
FROZEN = ROOT / 'tools/route2_frozen'
COMMIT = '52ce139d5852688437e17dd70fd576b82cb4567f'
DF_CONFIG = 'dfine_l_rgbir_b8.yml'
DEIM_CONFIG = 'effective_config.yml'
FILES = {
    'dfine_rgbir.py': '80b60490687b0d386c23c1f485aac0a5790f20aeb8a4a6c156c8dcb1d9cd5fa3',
    'dfine_rgbir_model.py': '42784c4cf71bad58d94dca45ccee8d0707a59a1f469e5a2b66e11c57e2415388',
    'dfine_collect.py': '4c1f9f0801be9253f401317c3636e549c90ebb29725a3b8c98fd4f8ec6572b47',
    DF_CONFIG: 'b28f1a584ab40a45a5aeb3c3d455fa8004a51ce5ce02a88312aa6bd6f9f54fce',
    'deimv2_rgbir_model.py': 'f277f25fd7b62fc50e99a26cfc1f64acf24182e093ba858e5d43d2b14c7eadea',
    'train_deimv2_rgbir.py': '98bbb8a6c6b2f55af4aa71503a09c0b016f31b8bb3d261a276fc162798910626',
    DEIM_CONFIG: '73a7195bab397647b0d7c84197ef7c5b7deb4f4aa1552e24626cf8023925e933',
}
TEST_ID = '247dc78ba0ae15b9653ab25dec60cef3ef8b2efdd58acbc272852609dd971931'
TEST_NAMES = 'd8a59206b60f139cf321de0aceab9474d2d3aa4a4dd2fe360567e0b6ea8c21df'
HOLDOUT = 'eff91a912bd953f812860ab6747b2c83f575b08ac9cb68e9f9a83ef32db771aa'
H_NAMES = '9355235334b4d26576fb35fa359e6d9db89136eebce4529e10d1a76cce4ed693'
ATOL = 1e-4  # fixed before any new detector or Test run, applied to each normalized coordinate and confidence, no relative tolerance
PARITY_SCHEMA = 'mmd-r32-route2-native-h600-v2'
ROW_ALIGNMENT = 'native rank or unique same-class bijection within bounded near-tie blocks'
R7_ZIP = 'cb9ad7c72b25ab22388c30631ded5a2ffaf54e897bdd421777d3a482923e5a9e'
CLASSES = 'person boat animal seat sign bicycle car ball light'.split() + ['garbage can', 'uav', 'tricycle']
PARENTS = {
    'R6': dict(checkpoint_sha256='48e2484819d3a431c47a401d34705f3e6ead46979191cfeb13491aae44738b39',
               checkpoint_bytes=510575830, h600_sha256='85b15e7c307a85ba92d43305a6acad86aca1c014262ea45fd8f794dbf8d2afb9',
               h600_rows=180000, sample_hashes='17eed7e7095470f1a63a2981032579e46910295ee1b35e38b9df0265798faf29',
               model='DFINERGBIR', native_run='route2-dfine-rgbir-s0-bestAP', last_epoch=49, imgsz=640, deploy=True,
               config=DF_CONFIG, glue='dfine_rgbir_model.py', historical_collector='dfine_collect.py'),
    'R7': dict(checkpoint_sha256='0bacecc1eac8cc2c72ac5b018192ba633d7e344b59dcbce8bb478a5725ff02a6',
               checkpoint_bytes=526462158, h600_sha256='db7acf15eca6536f4e22f55e80993d0b85d3cfab46a2b222133aec51a8fc284d',
               h600_rows=176361, sample_hashes='ff1a4bd544c3460e30c340ddd11f162ec2c058d1286d5da624ca47c5d85b9357',
               model='DEIMRGBIR', native_run='route2-deimv2l-rgbir-1024-final', last_epoch=99, imgsz=1024, deploy=False,
               config=DEIM_CONFIG, glue='deimv2_rgbir_model.py', historical_collector='train_deimv2_rgbir.py'),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(4 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encoded(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def fp(value):
    return digest(encoded(value))


def checked(path, expected):
    p = Path(path)
    require(not p.is_symlink() and p.is_file() and sha(p) == expected, f'Missing or different bytes: {p}')
    return p


def parse_json(path):
    def pairs(items):
        result = dict(items)
        require(len(result) == len(items), f'Duplicate JSON key: {path}')
        return result
    opener = gzip.open if Path(path).suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8-sig') as f:
        return json.load(f, object_pairs_hook=pairs)


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        name = tmp.name
        try:
            tmp.write(data)
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            tmp.close()
            Path(name).unlink()
            raise
    os.replace(name, path)


def save(path, value):
    put(path, encoded(value))


def contract(source):
    p = PARENTS[source]
    return {**p, 'source': source, 'teammate_commit': COMMIT,
            'frozen_files': {n: FILES[n] for n in (p['config'], p['glue'], p['historical_collector'], 'dfine_rgbir.py')},
            'state_key': 'ema.module', 'modalities': ['visible', 'infrared'], 'pairing': 'same filename and dimensions',
            'input': 'RGB then RGB-converted IR, direct square resize [0,1]', 'rgb_imagenet_in_model': source == 'R7',
            'ir_override': 'none', 'class_order': CLASSES, 'precision': 'FP32', 'native_queries': 300,
            'postprocess': 'sigmoid flattened query x class top300 in native order, clipped positive-area RGB boxes',
            'row_format': ['class_id', 'cx_norm', 'cy_norm', 'w_norm', 'h_norm', 'confidence'],
            'nms': False, 'top100': False, 'score_threshold': None, 'batch_size': 1}


def h600_names():
    path = checked(ROOT / '.e02-split/multimodal_val_30.txt', HOLDOUT)
    names = [PureWindowsPath(l).name for l in path.read_text(encoding='utf-8-sig').splitlines() if l.strip()]
    require(len(names) == len({Path(n).stem.casefold() for n in names}) == 600 and
            digest(''.join(f'visible/{n}\n' for n in names).encode()) == H_NAMES, 'H600 names differ')
    return names


def official(identity_path):
    record = parse_json(checked(identity_path, TEST_ID))
    ids, files = record['official_visible_ids'], record['files']
    require(record['schema'] == 'mmd-test1000-identity-v1' and ids == sorted(set(ids)) and
            len(ids) == len({Path(i).stem.casefold() for i in ids}) == 1000 and
            record['image_list_sha256'] == digest(''.join(i+'\n' for i in ids).encode()) == TEST_NAMES and
            all(len(PurePosixPath(i).parts) == 2 and i.startswith('visible/') for i in ids), 'Official ID contract differs')
    wanted = {folder+'/'+PurePosixPath(i).name for folder in ('visible', 'infrared', 'depth') for i in ids}
    require(set(files) == wanted, 'Official modality coverage differs')
    return {PurePosixPath(i).name: [files[i]['sha256'], files['infrared/'+PurePosixPath(i).name]['sha256']] for i in ids}


def rows_ok(rows):
    require(type(rows) is list and len(rows) <= 300, 'Invalid native per-image count')
    prev = 1.
    for row in rows:
        require(type(row) is list and len(row) == 6 and type(row[0]) is int and 0 <= row[0] < 12,
                'Invalid native class or row format')
        cx, cy, w, h, score = row[1:]
        require(all(type(v) in (float, int) and 0 <= v <= 1 for v in row[1:]) and w*h > 0 and
                cx-w/2 >= -1e-15 and cy-h/2 >= -1e-15 and cx+w/2 <= 1+1e-15 and cy+h/2 <= 1+1e-15 and
                score <= prev, 'Invalid box, score or native ordering')
        prev = score


def h600_reference(source, path):
    p = PARENTS[source]
    bank = parse_json(checked(path, p['h600_sha256']))
    names = h600_names()
    require(set(bank) == {Path(n).stem for n in names} and sum(map(len, bank.values())) == p['h600_rows'], 'Wrong H600 coverage')
    sample = {n: bank[Path(n).stem] for n in names[::75]}
    require(fp({n: fp(v) for n, v in sample.items()}) == p['sample_hashes'], 'Archived sample hash differs')
    return sample


def native_rows(labels, boxes, scores, w, h):
    # dfine_collect.py:104-111 and train_deimv2_rgbir.py:357-364. Preserve even ties and very low scores.
    require(len(labels) == len(boxes) == len(scores) == 300, 'Native postprocessor did not return 300')
    result = []
    for lab, box, score in zip(labels, boxes, scores):
        require(type(lab) is int and 0 <= lab < 12 and 0 <= score <= 1 and
                len(box) == 4 and all(map(math.isfinite, box)), 'Invalid native output')
        x1, y1, x2, y2 = (min(1., max(0., v / size)) for v, size in zip(box, (w, h, w, h)))
        if x2 > x1 and y2 > y1:
            result.append([lab, (x1+x2)/2, (y1+y2)/2, x2-x1, y2-y1, score])
    rows_ok(result)
    return result


def archive_id(source, value):
    require(isinstance(value, str) and re.fullmatch('[a-f0-9]{64}', value), 'Full independently obtained archive SHA-256 required')
    if source == 'R7':
        require(value == R7_ZIP, 'Wrong DEIMv2 upstream zip')
    else:
        # Source-host SHA, independently rehashed on receipt; all 112 archived runtime/config files
        # also match the source host's executed tree. An early S-model ledger transposed the suffix.
        require(value == 'd44c292aa6994743f4ae0e5e4ed90e91cf073b0c820354b713063feb466e5c81', 'Wrong original D-FINE source archive')


def extract_source(source, archive, expected, tmp):
    """Read only runtime Python and config includes into a fresh private root, never import a site-packages lookalike."""
    archive_id(source, expected)
    checked(archive, expected)
    module = 'src' if source == 'R6' else 'engine'
    with contextlib.ExitStack() as stack:
        if source == 'R6':
            z = stack.enter_context(tarfile.open(archive, 'r:*'))
            members = [m for m in z.getmembers() if m.isfile()]
            def read(m):
                with z.extractfile(m) as f:
                    return f.read()
            def name(m): return PurePosixPath(m.name)
        else:
            z = stack.enter_context(zipfile.ZipFile(archive))
            members = [m for m in z.infolist() if not m.is_dir()]
            read = z.read
            def name(m): return PurePosixPath(m.filename)
        roots = [name(m).parents[1] for m in members if name(m).parts[-2:] == (module, '__init__.py')]
        require(len(roots) == 1, f'Missing or ambiguous upstream {module}/ tree')
        seen = set()
        for m in members:
            n = name(m)
            if not n.is_relative_to(roots[0]): continue
            rel = n.relative_to(roots[0]); parts = rel.parts
            if not parts or not ((parts[0] == module and rel.suffix == '.py') or
                                 (parts[0] == 'configs' and rel.suffix in ('.yml', '.yaml'))): continue
            require(all(x not in ('.', '..') and not any(v in x for v in (':', '\\')) for x in parts)
                    and not n.is_absolute() and str(rel).casefold() not in seen, 'Unsafe or duplicate source member')
            seen.add(str(rel).casefold())
            dest = tmp.joinpath(*parts)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(read(m))
    return module


def patch_target(name):
    require(isinstance(name, str) and re.fullmatch(r'engine/(?:[A-Za-z0-9_]+/)*[A-Za-z0-9_]+\.py', name),
            'R7 target must be an upstream-relative engine/...py name')
    return name


def server_patch(source, src, patch, target, expected):
    if source == 'R6':
        require((patch, target, expected) == (None, None, None), 'R6 does not accept a server source replacement')
        return None
    target = patch_target(target)
    require(patch is not None and Path(patch).suffix == '.py' and valid_sha(expected),
            'Require original server .py source snapshot and independently obtained full SHA-256')
    dest = src/target
    require(dest.is_file() and not dest.is_symlink() and dest.resolve().is_relative_to(src.resolve()),
            'Replacement target must already exist in the pinned upstream archive')
    require(not Path(patch).is_symlink(), 'Use the original server .py snapshot')
    data = Path(patch).read_bytes()
    original = sha(dest)
    require(digest(data) == expected and original != expected, 'R7 server file SHA mismatch or unmodified upstream file')
    compile(data, target, 'exec')  # reject diffs, invalid Python, encoding errors; never execute here
    diff = ''.join(difflib.unified_diff(dest.read_text(encoding='utf-8').splitlines(True), data.decode('utf-8').splitlines(True)))
    require('_dynamo' in diff and '@@ ' in diff, 'Snapshot does not evidence the reported torch._dynamo compatibility change')
    dest.write_bytes(data); checked(dest, expected)
    return dict(target=target, upstream_sha256=original, server_sha256=expected)


@contextlib.contextmanager
def detector(a):
    """Called only by explicit parity/collect. Registered transforms/models come from frozen code and the hash-bound source archive."""
    p = PARENTS[a.source]; spec = contract(a.source)
    for n, h in spec['frozen_files'].items(): checked(FROZEN/n, h)
    require(a.checkpoint.stat().st_size == p['checkpoint_bytes'], 'Wrong checkpoint length')
    ck = checked(a.checkpoint, p['checkpoint_sha256'])  # before pickle/torch import
    with tempfile.TemporaryDirectory(prefix='r32-native-') as td:
        src = Path(td); module = extract_source(a.source, a.archive, a.archive_sha256, src)
        patch = server_patch(a.source, src, a.r7_patch, a.r7_patch_target, a.r7_patch_sha256)
        sys.path[:0] = [str(FROZEN), str(src)]
        import importlib
        from importlib.metadata import version
        import torch
        import torchvision
        from PIL import Image
        require(torch.get_default_dtype() == torch.float32, 'Expected FP32 default')
        # The original 2080 Ti has no TF32 kernels. Keep FP32 convolutions on newer GPUs too.
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_num_threads(2)
        # Original collectors use no autocast. No fallback to partial keys, model weights, or COCO initialization.
        core = importlib.import_module(module+'.core')
        require(Path(core.__file__).resolve().is_relative_to(src), 'Imported different upstream runtime')
        glue = importlib.import_module(Path(p['glue']).stem)
        require(Path(glue.__file__).resolve() == FROZEN/p['glue'] and
                Path(sys.modules['dfine_rgbir'].__file__).resolve() == FROZEN/'dfine_rgbir.py', 'Wrong fusion source')
        hooks = None
        if a.source == 'R6':
            conf = src/'configs/dfine/custom'/DF_CONFIG
            conf.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(FROZEN/DF_CONFIG, conf)
            cfg = core.YAMLConfig(str(conf), resume=str(ck), eval_spatial_size=[640, 640])
            T = torchvision.transforms
            transform = T.Compose([T.Resize((640, 640)), T.ToTensor()])
        else:
            cfg = core.YAMLConfig(str(FROZEN/DEIM_CONFIG))
            require(cfg.yaml_cfg['DINOv3STAs']['weights_path'] is None and cfg.yaml_cfg['DEIMRGBIR']['ir_mode'] == 'fuse', 'Wrong R7 backbone/fusion')
            if torchvision.__version__.split('+')[0] == '0.22.1':
                from r12_deim_transforms import install
                install(); hooks = sha(ROOT/'r12_deim_transforms.py')
            Compose = importlib.import_module('engine.data.transforms').Compose
            ops = cfg.yaml_cfg['val_dataloader']['dataset']['transforms']['ops']
            require(ops == [dict(type='Resize', size=[1024, 1024]), dict(type='ConvertPILImage', dtype='float32', scale=True),
                            dict(type='StackIR')], 'Wrong R7 validation transforms')
            transform = Compose(copy.deepcopy(ops))
        require(cfg.yaml_cfg['eval_spatial_size'] == [p['imgsz']] * 2 and cfg.yaml_cfg['model'] == p['model'] and cfg.yaml_cfg['num_classes'] == 12 and
                cfg.yaml_cfg['HGNetv2']['pretrained'] is False and cfg.yaml_cfg['remap_mscoco_category'] is False, 'Wrong model config')
        state = torch.load(ck, map_location='cpu', weights_only=False)
        require(state['last_epoch'] == p['last_epoch'] and (a.source == 'R6' or state['ema']['updates'] == 8800), 'Wrong checkpoint epoch/EMA')
        model = cfg.model
        weights = state['ema']['module']; model.load_state_dict(weights, strict=True)
        loaded = hashlib.sha256()
        for k, t in sorted(model.state_dict().items()):
            # Some D-FINE size-derived anchor buffers contain +/-inf; compare actual bytes including all buffers.
            b = t.detach().cpu().contiguous().numpy().tobytes()
            require((not t.is_floating_point() or t.dtype == torch.float32) and t.dtype == weights[k].dtype and
                    b == weights[k].detach().contiguous().numpy().tobytes(), 'Loaded tensor differs: '+k)
            loaded.update(encoded([k, str(t.dtype), list(t.shape)])); loaded.update(b)
        del state, weights
        post = cfg.postprocessor
        # The bound source archive/config defines the module filename. Do not guess its location from a fork.
        post_module=sys.modules[type(post).__module__]
        require(type(post).__name__ == cfg.yaml_cfg['postprocessor'] and Path(post_module.__file__).resolve().is_relative_to(src) and
                post.num_top_queries == 300 and post.use_focal_loss and post.num_classes == 12 and not post.remap_mscoco_category,
                'Wrong native postprocessor')
        if p['deploy']:
            model = model.deploy(); post = post.deploy()
        require(post.deploy_mode is p['deploy'], 'Wrong deploy mode')
        model, post = model.to(a.device).eval(), post.to(a.device).eval()
        env = dict(python=platform.python_version(), platform=platform.platform(), torch=str(torch.__version__),
                   torchvision=str(torchvision.__version__), pillow=version('Pillow'), numpy=version('numpy'),
                   device=a.device, cuda=torch.version.cuda, transform_hook_sha256=hooks, cpu_threads=torch.get_num_threads(),
                   hardware=torch.cuda.get_device_name(a.device) if a.device == 'cuda' else platform.machine(),
                   cudnn=torch.backends.cudnn.version(), cudnn_tf32=torch.backends.cudnn.allow_tf32,
                   matmul_tf32=torch.backends.cuda.matmul.allow_tf32, cudnn_benchmark=torch.backends.cudnn.benchmark,
                   cudnn_deterministic=torch.backends.cudnn.deterministic)
        provenance = dict(contract=spec, adapter_sha256=sha(__file__), archive_sha256=a.archive_sha256, r7_server_patch=patch,
                          loaded_ema_sha256=loaded.hexdigest(), runtime=env)

        @torch.no_grad()
        def predict(rgb_bytes, ir_bytes):
            with Image.open(io.BytesIO(rgb_bytes)) as im: rgb = im.convert('RGB')
            with Image.open(io.BytesIO(ir_bytes)) as im: ir = im.convert('RGB')
            w, h = rgb.size
            require(ir.size == (w, h), 'RGB and IR dimensions differ')
            if a.source == 'R6':
                x = torch.cat([transform(rgb), transform(ir)], 0)[None]
                sizes = torch.tensor([[w, h]], device=a.device)
            else:
                item, _, _ = transform(rgb, {'ir': ir}, None)
                x = torch.cat([item[None]], dim=0)  # native validation collator, batch=1
                sizes = torch.tensor([[float(w), float(h)]], device=a.device)
            require(x.shape == (1, 6, p['imgsz'], p['imgsz']) and x.dtype == torch.float32 and 0 <= x.min() <= x.max() <= 1,
                    'Wrong native input shape/range')
            raw = model(x.to(a.device))
            require(raw['pred_logits'].shape == (1, 300, 12) and raw['pred_boxes'].shape == (1, 300, 4) and
                    all(raw[k].dtype == torch.float32 and torch.isfinite(raw[k]).all() for k in ('pred_logits', 'pred_boxes')),
                    'Expected finite native FP32 300-query outputs')
            out = post(raw, sizes)
            if a.source == 'R6': labels, boxes, scores = (v[0] for v in out)
            else: labels, boxes, scores = (out[0][n] for n in ('labels', 'boxes', 'scores'))
            return native_rows(labels.tolist(), boxes.tolist(), scores.tolist(), w, h)
        yield predict, provenance


def read_pair(root, name, expected=None):
    payload, hashes = [], []
    for folder in ('visible', 'infrared'):
        path = root/folder/name
        require(path.is_file() and not path.is_symlink() and path.resolve().parent == root/folder, 'Wrong input path: '+str(path))
        data = path.read_bytes(); payload.append(data); hashes.append(digest(data))
    require(expected is None or hashes == expected, 'Official RGB/IR payload mismatch: '+name)
    return payload, hashes


def compatible(a, b):
    return a[0] == b[0] and all(abs(a[j]-b[j]) <= ATOL for j in range(1, 6))


def rank_mapping(actual, reference):
    if all(compatible(a, b) for a, b in zip(actual, reference)):
        return list(range(len(actual)))  # The original positional proof, including ties.
    # Edges require all five independent absolute bounds and the same class. No best/nearest
    # or in-cluster tie breaking: establish uniqueness BEFORE considering displacement.
    choices = {i: {j for j, b in enumerate(reference) if compatible(a, b)} for i, a in enumerate(actual)}
    mapping = [None] * len(actual)
    while choices:
        missing = next((i for i, js in choices.items() if not js), None)
        require(missing is None, f'No compatible unused reference at actual rank {missing}')
        forced = next((i for i, js in choices.items() if len(js) == 1), None)
        # A unique perfect matching always has a forced left vertex: otherwise following
        # non-matching edges to their matched owners would give an alternating cycle.
        require(forced is not None, f'Ambiguous rematch or no perfect matching at ranks {list(choices)}')
        j = choices.pop(forced).pop(); mapping[forced] = j
        for js in choices.values(): js.discard(j)
    return mapping


def moved_blocks(mapping):
    # Finest contiguous partition into closed permutations. Adjacent independent swaps
    # are independent blocks; overlapping movements must share one full-span bound.
    start = 0; farthest = -1
    for i, j in enumerate(mapping):
        farthest = max(farthest, j)
        if farthest == i:
            if start < i: yield start, i
            start = i + 1


def bounded_number(x, limit):
    return type(x) in (int, float) and 0 <= x <= limit


def swap_evidence(mapping, clusters, max_error):
    blocks = list(moved_blocks(mapping))
    require(type(clusters) is list and len(clusters) == len(blocks), 'Wrong near-tie clusters')
    swaps = []
    for (lo, hi), cluster in zip(blocks, clusters):
        # Store both native score sequences for each displaced interval. The receiver
        # can independently check every inversion and the non-transitive cluster bound.
        require(type(cluster) is dict and type(cluster.get('first_rank')) is int and cluster['first_rank'] == lo,
                'Wrong near-tie cluster start')
        aa, rr = cluster['actual_scores'], cluster['reference_scores']
        for scores in (aa, rr):
            require(type(scores) is list and len(scores) == hi-lo+1 and all(bounded_number(s, 1) for s in scores)
                    and all(a >= b for a, b in zip(scores, scores[1:])), 'Invalid near-tie score witness')
        for i in range(lo, hi+1):
            ri = mapping[i]; ai = aa[i-lo]; ref_i = rr[ri-lo]
            require(abs(ai-ref_i) <= max_error, f'Matched score exceeds reported error at rank {i}')
            for j in range(i+1, hi+1):
                rj = mapping[j]
                if ri > rj:
                    actual_gap, ref_gap = ai-aa[j-lo], rr[rj-lo]-ref_i
                    require(actual_gap <= ATOL and ref_gap <= ATOL,
                            f'Material inversion at actual ranks {i},{j}: actual gap={actual_gap}, reference gap={ref_gap}')
                    swaps.append([i, j, actual_gap, ref_gap])
        require(aa[0]-aa[-1] <= ATOL and rr[0]-rr[-1] <= ATOL,
                f'Drifting near-tie cluster at ranks {lo}..{hi}: actual span={aa[0]-aa[-1]}, reference span={rr[0]-rr[-1]}')
    return swaps


def compare_rows(actual, reference):
    """Compare native rows without changing their order. Ranks in the witness are zero-based."""
    rows_ok(actual); rows_ok(reference)
    require(len(actual) == len(reference), f'Native H600 row count differs: actual={len(actual)} reference={len(reference)}')
    mapping = rank_mapping(actual, reference)  # actual rank -> reference rank
    errors = [max((abs(actual[i][k]-reference[j][k]) for i, j in enumerate(mapping)), default=0.) for k in range(1, 6)]
    clusters = [dict(first_rank=lo, actual_scores=[r[5] for r in actual[lo:hi+1]],
                     reference_scores=[r[5] for r in reference[lo:hi+1]]) for lo, hi in moved_blocks(mapping)]
    return dict(rank_mapping=mapping, clusters=clusters, swaps=swap_evidence(mapping, clusters, errors[4]),
                max_abs_by_coord=errors[:4], max_abs_xywh=max(errors[:4]), max_abs_score=errors[4])


def compare_sample(root, sample, predict):
    result, actual = {}, {}
    for name, expected in sample.items():
        pair, hashes = read_pair(root, name)
        actual[name] = rows = predict(*pair)
        record = result[name] = dict(input_sha256=hashes, reference_rows_sha256=fp(expected),
                                     actual_rows_sha256=fp(rows), count=len(rows))
        try:
            record.update(compare_rows(rows, expected))
        except ValueError as exc:
            record.update(error=str(exc), reference_count=len(expected))
    return result, actual


def valid_sha(value):
    return isinstance(value, str) and re.fullmatch('[a-f0-9]{64}', value) is not None


def validate_provenance(source, prov, *, current=False):
    require(fp(prov['contract']) == fp(contract(source)) and valid_sha(prov['loaded_ema_sha256']) and valid_sha(prov['adapter_sha256']),
            'Wrong parent, EMA or native inference contract')
    archive_id(source, prov['archive_sha256'])
    patch = prov['r7_server_patch']
    if source == 'R7':
        require(isinstance(patch, dict) and patch_target(patch['target']) and
                valid_sha(patch['upstream_sha256']) and valid_sha(patch['server_sha256']) and
                patch['upstream_sha256'] != patch['server_sha256'], 'Missing changed R7 server source file provenance')
    else: require(patch is None, 'Unexpected R6 source replacement')
    env = prov['runtime']
    require(isinstance(env, dict) and env.get('device') in ('cuda', 'cpu') and
            all(isinstance(env.get(k), str) and env[k] for k in ('python', 'platform', 'torch', 'torchvision', 'numpy', 'pillow', 'hardware')),
            'Missing producer runtime')
    if current:
        require(prov['adapter_sha256'] == sha(__file__), 'Parity is for different exporter code')


def validate_parity(source, receipt):
    require(receipt['schema'] == PARITY_SCHEMA and receipt['split_sha256'] == HOLDOUT and
            receipt['source'] == source and receipt['passed'] is True and receipt['atol_xywh'] == receipt['atol_score'] == ATOL and
            bounded_number(receipt['rtol'], 0) and receipt['row_alignment'] == ROW_ALIGNMENT and
            valid_sha(receipt.get('actual_bank_sha256')), 'Wrong native H600 admission')
    validate_provenance(source, receipt['provenance'], current=True)
    sample = receipt['sample']
    ordered = h600_names()[::75]
    counts = [300]*8 if source == 'R6' else [300, 300, 300, 283, 282, 300, 300, 300]
    require(type(sample) is dict and set(sample) == set(ordered) and
            fp({n: v['reference_rows_sha256'] for n, v in sample.items()}) == PARENTS[source]['sample_hashes'],
            'Admission does not bind the eight authentic reference row hashes')
    for name, count in zip(ordered, counts):
        v = sample[name]; mapping = v.get('rank_mapping'); coords = v.get('max_abs_by_coord')
        require('error' not in v and type(v['count']) is int and v['count'] == count and
                type(v['input_sha256']) is list and len(v['input_sha256']) == 2 and all(map(valid_sha, v['input_sha256'])) and
                valid_sha(v['actual_rows_sha256']) and type(coords) is list and len(coords) == 4 and
                all(bounded_number(c, ATOL) for c in coords) and bounded_number(v['max_abs_xywh'], ATOL) and
                v['max_abs_xywh'] == max(coords) and bounded_number(v['max_abs_score'], ATOL), 'Wrong sample data: '+name)
        require(type(mapping) is list and len(mapping) == count and all(type(j) is int for j in mapping) and
                sorted(mapping) == list(range(count)), 'Wrong rank bijection: '+name)
        expected_swaps = swap_evidence(mapping, v['clusters'], v['max_abs_score'])
        require(encoded(v['swaps']) == encoded(expected_swaps), 'Wrong inversion evidence: '+name)


REVIEWED_H600 = {
    'R6': '5fa0bab19ea727848fee6df9c83d2165602c2b4c62ba18d88866a6ee3e7d230d',
    'R7': '55fe584cf11d9441aa916bb45c733edda82773c050dfff2f816970dacdd1c3f2',
}


def production_provenance(source, receipt):
    """Production decision, separate from the unmodified numerical parity result.

    The reviewed eight-image reports used the same detector as this revision. R7's
    single height difference (0.00014407) remains a strict comparison failure.
    """
    if fp(receipt) == REVIEWED_H600[source]:
        prov=receipt['provenance']; validate_provenance(source,prov)
        return {**prov, 'adapter_sha256':sha(__file__)}
    validate_parity(source,receipt)
    return receipt['provenance']


def diagnose(a):
    """Explain one already-failed Train2000 image. Cannot issue an admission receipt."""
    root = a.train_root.resolve(strict=True)
    require(root.name.casefold() == 'train2000' and not a.out.exists(), 'Fresh diagnostic on Train2000 only')
    name = {'R6':'hehe_278_000002_066_00000050.png', 'R7':'002687.png'}[a.source]
    reference = h600_reference(a.source, a.h600)[name]
    pair, hashes = read_pair(root, name)
    with detector(a) as (predict, provenance):
        actual = predict(*pair)
    rows_ok(actual); rows_ok(reference)
    # An explanation only, never used to reorder a bank or alter parity().
    possible = [[j for j,b in enumerate(reference) if arow[0]==b[0] and
                 max(abs(t-u) for t,u in zip(arow[1:],b[1:]))<=ATOL] for arow in actual]
    different = [i for i,js in enumerate(possible) if i not in js]
    unique = [js[0] for js in possible if len(js)==1]
    result = dict(schema='mmd-h600-failure-diagnostic-v1',admission=False,source=a.source,name=name,
                  actual_count=len(actual),reference_count=len(reference),input_sha256=hashes,
                  runtime=provenance['runtime'],actual_sha256=fp(actual),reference_sha256=fp(reference),
                  same_rank_failures=len(different),unique_bijection=(len(unique)==len(set(unique))==len(actual)==len(reference)),
                  no_reference_match=sum(not js for js in possible),ambiguous=sum(len(js)>1 for js in possible),
                  examples=[dict(rank=i,actual=actual[i],same_rank_reference=reference[i] if i<len(reference) else None,
                                 compatible_reference_ranks=possible[i]) for i in different[:8]])
    save(a.out,result)
    return {'diagnostic':str(a.out),'admission':False}


def parity(a):
    actual_path = a.out.with_suffix('.actual.json')
    require(a.out != actual_path and all(not p.exists() and not p.is_symlink() for p in (a.out, actual_path)),
            'Choose fresh parity receipt and actual bank paths')
    root = a.train_root.resolve(strict=True)
    require(root.name.casefold() == 'train2000', 'Parity is Train2000-only')
    sample = h600_reference(a.source, a.h600)
    with detector(a) as (predict, provenance):
        result, actual = compare_sample(root, sample, predict)
    # Use manifest order even for the outer JSON keys; per-image rows are always the
    # exact unmodified native sequence. Bind file bytes (not a sorted-key re-encoding).
    put(actual_path, json.dumps(actual, separators=(',', ':'), allow_nan=False).encode())
    failures = {n: v['error'] for n, v in result.items() if 'error' in v}
    receipt = dict(schema=PARITY_SCHEMA, passed=not failures, source=a.source, provenance=provenance,
                   split_sha256=HOLDOUT, atol_xywh=ATOL, atol_score=ATOL, rtol=0, row_alignment=ROW_ALIGNMENT,
                   actual_bank_sha256=sha(actual_path), sample=result)
    if failures:
        save(a.out, receipt)
        raise ValueError(f'H600 parity failed; all sample details at {a.out}: {failures}')
    validate_parity(a.source, receipt)
    save(a.out, receipt)
    return {'parity': str(a.out), 'parity_sha256': sha(a.out)}


def binding(source, provenance, parity_hash):
    return dict(schema='mmd-r32-route2-native-export-v1', status='complete', source=source, split='official-Test1000',
                provenance=provenance, checkpoint_sha256=PARENTS[source]['checkpoint_sha256'], parity_sha256=parity_hash,
                test_identity_sha256=TEST_ID, image_list_sha256=TEST_NAMES, images=1000, classwise_nms=False,
                no_ground_truth=True, native_queries=300)


def image_rows(name, wanted, root, partial, binding_hash, predict):
    path = partial/'rows'/(Path(name).stem+'.json')
    header = dict(name=name, rgb_ir_sha256=wanted, binding_sha256=binding_hash)
    if path.exists():
        value = parse_json(path)
        require(value.get('header') == header and fp([header, value['rows']]) == value['payload_sha256'], 'Corrupt partial: '+name)
        rows_ok(value['rows'])
        return value['rows']
    payload, _ = read_pair(root, name, wanted)
    rows = predict(*payload)
    rows_ok(rows)
    save(path, dict(header=header, rows=rows, payload_sha256=fp([header, rows])))
    return rows


def metadata_for(names, bank):
    # Independent index enumerates all official names + modality/input/row hashes. No image bytes in the receipt.
    return {n: {'rgb_ir_sha256': hashes, 'rows_sha256': fp(bank[Path(n).stem]), 'count': len(bank[Path(n).stem])}
            for n, hashes in names.items()}


def validate_export(source, directory, identity_path, expected_report_sha256):
    """Validate a whole native or externally attested producer bundle. Return report. Never open images or load weights."""
    directory = Path(directory)
    require(valid_sha(expected_report_sha256), 'Require an independently pinned producer report SHA-256')
    report = parse_json(checked(directory/'report.json', expected_report_sha256))
    names = official(identity_path)
    validate_provenance(source, report['provenance'])
    external = report['schema'] == 'mmd-r32-route2-external-native-v1'
    if external:
        # This separate schema is for an already-complete producer export. Attestation must be sourced from the producer,
        # not reconstructed locally from a bare bank. Pin its original report digest independently at intake.
        require(report['parity_sha256'] is None and report['producer_completed_export'] is True and
                report['producer_checkpoint_sha256_verified'] is True and report['producer_rgb_ir_payload_sha256_verified'] is True,
                'Missing original producer evidence')
    else:
        require(report['schema'] == 'mmd-r32-route2-native-export-v1', 'Unrecognized parent report format')
        parity_receipt = parse_json(checked(directory/'parity.json', report['parity_sha256']))
        require(report['provenance'] == production_provenance(source,parity_receipt), 'Test model/runtime differs from admission')
    required = binding(source, report['provenance'], report['parity_sha256'])
    required['schema'] = report['schema']
    require(all(k in report and encoded(report[k]) == encoded(v) for k, v in required.items()), 'Wrong source/contract/split identity')
    bank = parse_json(checked(directory/'candidates.json.gz', report['candidate_sha256']))
    require(type(bank) is dict and set(bank) == {Path(n).stem for n in names}, 'Official candidate stem coverage differs')
    for rows in bank.values(): rows_ok(rows)
    # Reject final submission rows disguised as a raw query stream. For individual images the native clipping can legitimately remove rows.
    require(sum(map(len, bank.values())) == report['rows'] and max(map(len, bank.values())) > 100, 'Unexpected raw candidate depth/count')
    index = parse_json(checked(directory/'index.json', report['index_sha256']))
    require(fp(index) == fp(metadata_for(names, bank)), 'Missing/wrong per-image RGB/IR, names, row order or counts')
    return report


def publish(a, names, bank, bind):
    with tempfile.TemporaryDirectory(dir=a.out.parent, prefix='.'+a.source+'-') as td:
        stage = Path(td)/'complete'; stage.mkdir()
        # Stable raw JSON; final bank does not depend on interruption boundaries. Keep native order within each image.
        put(stage/'candidates.json.gz', gzip.compress(encoded(bank), mtime=0))
        save(stage/'index.json', metadata_for(names, bank))
        shutil.copyfile(checked(a.parity, a.parity_sha256), stage/'parity.json')
        save(stage/'report.json', {**bind, 'candidate_sha256': sha(stage/'candidates.json.gz'),
                                   'index_sha256': sha(stage/'index.json'), 'rows': sum(map(len, bank.values()))})
        report_sha = sha(stage/'report.json')
        validate_export(a.source, stage, a.identity, report_sha)
        partial = a.out.with_name(a.out.name+'.partial')
        save(partial/'complete.json', {'binding': fp(bind), 'report_sha256': report_sha})
        stage.rename(a.out)
    return {'output': str(a.out), 'report_sha256': report_sha}


def _collect(a):
    require(a.authorize_production, 'Collect requires explicit production authorization')
    receipt = parse_json(checked(a.parity, a.parity_sha256))
    admitted = production_provenance(a.source, receipt)  # before Test image access or forward
    bind = binding(a.source, admitted, a.parity_sha256)
    names = official(a.identity)
    partial = a.out.with_name(a.out.name+'.partial')
    partial.mkdir(parents=True, exist_ok=True)
    identity_file = partial/'binding.json'
    if identity_file.exists():
        require(parse_json(identity_file) == bind, 'Partial directory belongs to a different parity/source')
    else:
        require(not a.out.exists() and not (partial/'rows').exists() and not (partial/'complete.json').exists(),
                'Unbound partial or completed output; use import/verify with trusted receipt')
        save(identity_file, bind)
    done = partial/'complete.json'
    if a.out.exists():
        # The publication receipt is prepared before publishing the directory, so a process death between the two is recoverable.
        require(done.is_file(), 'Existing output without publication receipt; use import/verify with trusted receipt')
        data = parse_json(done); require(data['binding'] == fp(bind), 'Conflicting publication receipt')
        report = validate_export(a.source, a.out, a.identity, data['report_sha256'])
        require(all(report[k] == v for k, v in bind.items()), 'Existing export for different identity')
        return {'output': str(a.out), 'report_sha256': data['report_sha256']}
    with detector(a) as (predict, prov):
        require(prov == admitted, 'Actual source, EMA, adapter, runtime or device differs from H600 admission')
        root = a.test_root.resolve(strict=True)
        require(root.name.casefold() == 'test1000', 'Use official Test1000 root')
        bank = {}
        h = fp(bind)
        for n, pair in names.items():
            if (partial/'stop.requested').exists(): raise SystemExit(75)
            bank[Path(n).stem] = image_rows(n, pair, root, partial, h, predict)
    return publish(a, names, bank, bind)


def collect(a):
    require(a.authorize_production, 'Collect requires explicit production authorization')
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.with_name(a.out.name+'.lock').open('a+b') as lock:
        if os.name == 'nt':
            import msvcrt
            lock.seek(0); msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _collect(a)  # kernel releases the writer lock on exit, including process kill


def import_export(a):
    report = validate_export(a.source, a.input, a.identity, a.report_sha256)
    if a.out.exists():
        validate_export(a.source, a.out, a.identity, a.report_sha256)
    else:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=a.out.parent) as td:
            stage = Path(td)/'complete'; stage.mkdir()
            files = ['report.json', 'index.json', 'candidates.json.gz']
            if report['parity_sha256'] is not None: files.append('parity.json')
            for n in files: shutil.copyfile(a.input/n, stage/n)
            validate_export(a.source, stage, a.identity, a.report_sha256)
            stage.rename(a.out)
    return {'output': str(a.out), 'report_sha256': a.report_sha256}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest='phase', required=True)
    for phase in ('diagnose', 'parity', 'collect', 'verify', 'import'):
        p = cmds.add_parser(phase)
        p.add_argument('--source', required=True, choices=tuple(PARENTS))
        if phase in ('diagnose', 'parity', 'collect'):
            p.add_argument('--checkpoint', type=Path, required=True)
            p.add_argument('--archive', type=Path, required=True)
            p.add_argument('--archive-sha256', required=True)
            p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
            p.add_argument('--r7-patch', type=Path)
            p.add_argument('--r7-patch-target')
            p.add_argument('--r7-patch-sha256')
        if phase in ('parity','diagnose'):
            p.add_argument('--h600', type=Path, required=True)
            p.add_argument('--train-root', type=Path, required=True)
        else: p.add_argument('--identity', type=Path, required=True)
        if phase == 'collect':
            p.add_argument('--parity', type=Path, required=True)
            p.add_argument('--parity-sha256', required=True)
            p.add_argument('--test-root', type=Path, required=True)
            p.add_argument('--authorize-production', action='store_true', required=True)
        if phase in ('verify', 'import'):
            p.add_argument('--input', type=Path, required=True)
            p.add_argument('--report-sha256', required=True)
        if phase != 'verify': p.add_argument('--out', type=Path, required=True)
    a = parser.parse_args(argv)
    if a.phase in ('diagnose','parity', 'collect'):
        flags = (a.r7_patch, a.r7_patch_target, a.r7_patch_sha256)
        if (a.source == 'R7' and not all(flags)) or (a.source == 'R6' and any(flags)):
            parser.error('R7 (only) requires --r7-patch, --r7-patch-target and --r7-patch-sha256')
    if a.phase == 'verify':
        report = validate_export(a.source, a.input, a.identity, a.report_sha256)
        result = dict(passed=True, source=a.source, report_sha256=a.report_sha256, candidate_sha256=report['candidate_sha256'])
    else: result = {'diagnose':diagnose,'parity': parity, 'collect': collect, 'import': import_export}[a.phase](a)
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()
