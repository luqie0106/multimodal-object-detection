"""Opt-in real pinned model/criterion/EMA test in dependency-limited CPU environments.

This selectively loads actual upstream modules, bypassing ONLY package __init__
aggregators importing missing COCO/tensorboard/calflops. No model, criterion,
optimizer, transform or distributed function is stubbed. This is NOT a full
engine/COCO-loader test or GPU admission. Normal runtime never uses this loader.
"""
import argparse
from copy import deepcopy
import importlib
import json
from pathlib import Path
import sys
import types
from time import perf_counter
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from r39_assets import CONFIG, ROOT, digest, source


def selective_modules(src):
    # Namespace packages use exact upstream module files; only aggregate imports skipped.
    for suffix in ('', '.core', '.backbone', '.deim', '.misc', '.data', '.optim', '.data.transforms'):
        name = 'engine' + suffix
        module = types.ModuleType(name)
        module.__path__ = [str(src / name.replace('.', '/'))]
        sys.modules[name] = module
    workspace = importlib.import_module('engine.core.workspace')
    core = sys.modules['engine.core']
    core.register, core.create, core.GLOBAL_CONFIG = workspace.register, workspace.create, workspace.GLOBAL_CONFIG
    loader = importlib.import_module('engine.data.dataloader')
    sys.modules['engine.data'].DataLoader = loader.DataLoader
    for name in ('engine.misc.dist_utils', 'engine.backbone.hgnetv2', 'engine.deim.deim',
                 'engine.deim.hybrid_encoder', 'engine.deim.dfine_decoder', 'engine.deim.matcher',
                 'engine.deim.deim_criterion', 'engine.deim.postprocessor', 'engine.optim.ema'):
        importlib.import_module(name)
    return workspace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--src', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--train-zip', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    a = parser.parse_args()
    source(a.archive, a.src)
    import torch
    import torchvision
    torch.set_num_threads(2)
    torch.manual_seed(0)
    a.output.mkdir(parents=True, exist_ok=False)
    workspace = selective_modules(a.src)
    from engine.core.yaml_utils import merge_config
    from engine.optim.ema import ModelEMA
    from engine.optim.lr_scheduler import FlatCosineLRScheduler
    from engine.misc.dist_utils import is_compile
    from r39_c4 import effective_config, native_rows, transfer, save_checkpoint, write_json
    from r39_runtime import assert_fp32, cpu_state, capture_rng, restore, schedule_class
    from types import SimpleNamespace
    args = SimpleNamespace(src=a.src, run=a.output, device='cpu', images=a.output, train_ann=a.output/'train.json', val_ann=a.output/'val.json')
    p = json.loads((ROOT/'mmd_r39_c4.json').read_bytes())
    d = effective_config(args, p)
    write_json(a.output/'effective_config.yml', d)
    def model():
        return workspace.create('DEIM', merge_config(d, workspace.GLOBAL_CONFIG))

    net = model()
    migrated = transfer(net, a.weights)
    assert not is_compile(net)
    criterion = workspace.create('DEIMCriterion', merge_config(d, workspace.GLOBAL_CONFIG))
    postprocessor = workspace.create('PostProcessor', merge_config(d, workspace.GLOBAL_CONFIG))
    from engine.data.transforms._transforms import Resize, ConvertPILImage
    from PIL import Image
    import io
    stem = Path((ROOT/'.e02-split/multimodal_val_30.txt').read_text().splitlines()[0].replace('\\','/')).stem
    with ZipFile(a.train_zip) as z:
        name = next(n for n in z.namelist() if n.startswith('visible/') and Path(n).stem == stem)
        payload = z.read(name)
    image = Image.open(io.BytesIO(payload)).convert('RGB')
    size = list(image.size)
    # Actual official legacy torchvision hooks, on an actual authorized H600 RGB image.
    tensor = ConvertPILImage(dtype='float32', scale=True)(Resize([1024, 1024])(image))[None]
    assert tensor.shape == (1, 3, 1024, 1024) and tensor.min() >= 0 and tensor.max() <= 1
    net.eval()
    t0 = perf_counter()
    with torch.inference_mode():
        raw = net(tensor)
        post = postprocessor(raw, torch.tensor([size]))[0]
    assert raw['pred_logits'].shape == (1, 300, 12)
    rows = native_rows({k: v.tolist() for k, v in post.items()}, *size)
    inference = {'stem': stem, 'input_shape': list(tensor.shape), 'orig_size_wh': size,
                 'seconds': perf_counter()-t0, 'rows': len(rows)}
    # Tiny actual model/criterion optimization uses explicit synthetic normalized targets.
    images = torch.nn.functional.interpolate(tensor, size=(128,128), mode='bilinear', align_corners=False)
    targets = [{'boxes': torch.tensor([[.5,.5,.4,.4]]), 'labels': torch.tensor([0]),
                'image_id': torch.tensor([1]), 'orig_size': torch.tensor(size), 'area': torch.tensor([.16])}]
    del tensor, raw, post

    def objects(net):
        # Same official parameter-group algorithm, imported as AST function only because
        # YAMLConfig's top-level imports require tensorboard. Original method executes intact.
        import ast
        import re
        tree = ast.parse((a.src/'engine/core/yaml_config.py').read_text())
        cls = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == 'YAMLConfig')
        fn = next(x for x in cls.body if isinstance(x, ast.FunctionDef) and x.name == 'get_optim_params')
        fn.decorator_list = []
        ns = {'copy': importlib.import_module('copy'), 're': re, 'nn': torch.nn}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), '<official-get_optim_params>', 'exec'), ns)
        spec = deepcopy(d['optimizer'])
        groups = ns['get_optim_params'](spec, net)
        spec.pop('params'); spec.pop('type')
        opt = torch.optim.AdamW(groups, **spec)
        torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[1000])
        schedule = schedule_class(FlatCosineLRScheduler)(opt, lr_gamma=d['lr_gamma'], iter_per_epoch=1400,
            total_epochs=100, warmup_iter=4200, flat_epochs=50, no_aug_epochs=12)
        return {'model': net, 'ema': ModelEMA(net, decay=d['ema']['decay'], warmups=d['ema']['warmups']),
                'optimizer': opt, 'lr_scheduler': schedule, 'scaler': torch.cuda.amp.GradScaler(enabled=False)}

    obj = objects(net)
    def update(step):
        obj['model'].train()
        obj['optimizer'].zero_grad(set_to_none=True)
        obj['lr_scheduler'].step(step, obj['optimizer'])
        loss = sum(criterion(obj['model'](images, targets), targets, epoch=0).values())
        assert torch.isfinite(loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(obj['model'].parameters(), .1)
        obj['optimizer'].step()
        obj['ema'].update(obj['model'])
        return float(loss.detach())
    losses = [update(0)]
    state = {k: cpu_state(v.state_dict()) for k, v in obj.items()}
    state['rng'] = capture_rng()
    for key in ('model','ema','optimizer'):
        assert_fp32(state[key], key)
    ckpt = a.output/'cpu-state.pth'
    save_checkpoint(ckpt, state)
    del state, obj, net
    import gc
    gc.collect()
    obj = objects(model())
    saved = torch.load(ckpt, map_location='cpu', weights_only=False)
    restore(obj, saved)
    for key in ('model','ema'):
        actual = obj[key].state_dict()
        actual = actual['module'] if key == 'ema' else actual
        expected = saved[key]['module'] if key == 'ema' else saved[key]
        assert all(torch.equal(v, expected[k]) for k,v in actual.items())
    for actual, expected in zip(obj['optimizer'].state_dict()['state'].values(), saved['optimizer']['state'].values()):
        assert all(torch.equal(actual[k], expected[k]) for k in ('step','exp_avg','exp_avg_sq'))
    del saved
    losses.append(update(1))
    assert obj['ema'].updates == 2 and max(float(x['step']) for x in obj['optimizer'].state.values()) == 2
    assert not torch.cuda.is_initialized()
    record = {'passed': True, 'scope': 'selective actual upstream modules; package init/COCO loader not tested',
        'torch': torch.__version__, 'torchvision': torchvision.__version__, 'transfer': migrated, 'inference': inference,
        'losses': losses, 'lifecycle_shape': list(images.shape), 'fresh_restore_model_ema_optimizer_exact': True,
        'optimizer_steps': 2, 'ema_updates': 2, 'checkpoint_sha256': digest(ckpt), 'cuda_initialized': False,
        'full_loader': 'pending missing dependencies; no shim substituted', 'cuda_amp': 'pending GPU',
        'source_sha256': {n:digest(ROOT/n) for n in ('r39_c4.py','r39_runtime.py','r39_assets.py','tests/r39_model_cpu.py')}}
    write_json(a.output/'result.json', record)
    print(json.dumps(record))


if __name__ == '__main__':
    main()
