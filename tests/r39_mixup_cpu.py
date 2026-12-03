"""Bounded real upstream collator check; no model or dataset loading."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from r39_model_cpu import selective_modules


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--src', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    import torch
    torch.set_num_threads(1)
    selective_modules(a.src)
    from engine.data.dataloader import BatchImageCollateFunction
    from engine.optim.ema import ModelEMA
    from r39_c4 import effective_config, write_json
    from r39_assets import ROOT, digest
    args = SimpleNamespace(src=a.src,run=a.output.parent,device='cpu',images=a.output.parent,
                           train_ann=a.output.parent/'train.json',val_ann=a.output.parent/'val.json')
    result = {'passed':True,'torch':torch.__version__,'cases':[],'cuda_initialized':False}
    for batch in (1,2):
        recipe = json.loads((ROOT/'mmd_r39_c4.json').read_bytes())
        recipe.update(batch_size=batch,accumulate=16//batch)
        cfg = effective_config(args,recipe)
        assert cfg['ema']['decay'] == .9999 and cfg['ema']['warmups'] == 1000
        spec = deepcopy(cfg['train_dataloader']['collate_fn']); spec.pop('type')
        assert spec['mixup_prob'] == (0 if batch == 1 else .5)
        assert any(op['type']=='Mosaic' for op in cfg['train_dataloader']['dataset']['transforms']['ops'])
        collate = BatchImageCollateFunction(**spec); collate.set_epoch(4)
        items = [(torch.full((3,2,2),float(i)),{'boxes':torch.tensor([[.5,.5,.2,.2]]),
                  'labels':torch.tensor([i]),'area':torch.tensor([.04]),'image_id':torch.tensor([i])}) for i in range(batch)]
        with patch('random.random',return_value=0.),patch('random.uniform',return_value=.5):
            images,targets = collate(items)
        if batch == 1:
            assert len(targets[0]['labels']) == 1 and 'mixup' not in targets[0]
            assert torch.equal(images[0],items[0][0])
        else:
            assert targets[0]['labels'].tolist()==[0,1] and targets[1]['labels'].tolist()==[1,0]
            assert torch.equal(images,torch.full((2,3,2,2),.5))
        result['cases'].append({'physical_batch':batch,'effective_batch':16,'mixup_prob':spec['mixup_prob'],
                               'labels':[t['labels'].tolist() for t in targets],'mosaic_retained':True})
    result['source_sha256']={n:digest(ROOT/n) for n in ('r39_c4.py','mmd_r39_c4.json','tests/r39_mixup_cpu.py')}
    # Exact official warmup: the first EMA update mostly replaces the random head,
    # unlike constant .9999 which would retain~41.5% after8800 updates.
    model = torch.nn.Linear(1,1,bias=False)
    model.weight.data.zero_()
    ema = ModelEMA(model, decay=.9999, warmups=1000)
    model.weight.data.fill_(1)
    ema.update(model)
    import math
    expected = 1-.9999*(1-math.exp(-1/1000))
    assert abs(float(ema.module.weight)-expected) < 1e-7
    result['official_ema']={'decay':.9999,'warmups':1000,'first_update_weight_from_zero':float(ema.module.weight),
                            'expected':expected,'updates':ema.updates}
    assert not torch.cuda.is_initialized()
    write_json(a.output,result)


if __name__ == '__main__':
    main()
