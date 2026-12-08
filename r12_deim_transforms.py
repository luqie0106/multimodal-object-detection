"""Auditable in-memory hook aliases for pinned DEIM on torchvision 0.22.1.

No official source or shared torch/torchvision file is edited. Install again in
spawned DataLoader workers before the first real sample is read.
"""
import importlib


def _pad_make_params(self, flat_inputs):
    # Original PadToSize formula, with torchvision 0.22's public spatial-size name.
    from torchvision.transforms.v2 import functional as F
    height, width = F.get_size(flat_inputs[0])
    h, w = self.size[1] - height, self.size[0] - width
    self.padding = [0, 0, w, h]
    return {'padding': self.padding}


def _pad_transform(self, inpt, params):
    from torchvision.transforms.v2 import functional as F
    # 0.22 _setup_fill_arg uses an explicit "others" key, not a defaultdict.
    fill = self._fill[type(inpt)] if type(inpt) in self._fill else self._fill['others']
    return F.pad(inpt, padding=params['padding'], fill=fill, padding_mode=self.padding_mode)


def adapt(module):
    changed = []
    for name in ('ConvertPILImage', 'ConvertBoxes', 'PadToSize'):
        cls = getattr(module, name)
        old = cls.__dict__.get('_transform')
        if old is None: raise ValueError('Pinned DEIM legacy hook absent: ' + name)
        target = _pad_transform if name == 'PadToSize' else old
        present = cls.__dict__.get('transform')
        if present is not None and present is not target:
            raise ValueError('Unexpected DEIM transform override: ' + name)
        cls.transform = target
        changed.append(name+'.transform <- '+('original pad formula with 0.22 fill lookup' if name == 'PadToSize' else '_transform'))
    pad = module.PadToSize
    if '_get_params' not in pad.__dict__:
        raise ValueError('Pinned PadToSize parameter hook absent')
    present = pad.__dict__.get('make_params')
    if present is not None and present is not _pad_make_params:
        raise ValueError('Unexpected PadToSize parameter override')
    pad.make_params = _pad_make_params
    changed.append('PadToSize.make_params <- original formula using F.get_size')
    return changed


def install():
    import torchvision
    if torchvision.__version__.split('+')[0] != '0.22.1':
        raise ValueError('DEIM transform adapter requires the registered torchvision 0.22.1')
    module = importlib.import_module('engine.data.transforms._transforms')
    if not callable(getattr(torchvision.transforms.v2.Transform, 'transform', None)):
        raise ValueError('Expected torchvision public Transform.transform API')
    return adapt(module)


def initialize_worker(worker_id):
    # Torch has already seeded Python/NumPy/torch for this worker. Keep those seeds.
    install()


def configure_workers(cfg):
    for name in ('train_dataloader', 'val_dataloader'):
        loader = getattr(cfg, name)
        if loader.worker_init_fn not in (None, initialize_worker):
            raise ValueError('Unexpected existing DEIM worker initializer: '+name)
        loader.worker_init_fn = initialize_worker
