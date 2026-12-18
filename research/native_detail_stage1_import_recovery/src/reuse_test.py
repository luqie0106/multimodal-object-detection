import os,time
assert os.environ['CUDA_VISIBLE_DEVICES']==''
import torch, driver as d, nd_stage1_trainer as t, detail as a
from types import SimpleNamespace as n
from torchvision.transforms.v2 import RandomHorizontalFlip
import json
torch.set_num_threads(1)
d.verify(True)
meta=d.check_seal()
assert t.W==meta['checkpoint']==t.sha(t.CK)
assert all(t.sha(k)==v for k,v in t.SOURCES.items())
test=json.loads(json.dumps(d.record('phase',2,5,stage='teachers',exit=0,seconds=1,cpu=4)))
assert test['cpu']==4 and test['service_cpu']==5 and test['service_wall']==2
data=t.read(t.A); w=t.read(t.JOB/'windows.json')
ann={k['id']:[] for k in data['images']}
for z in data['annotations']:ann[z['image_id']].append(z)
assert len(w)==len(ann)==meta['images']==700
for i,arm in enumerate('HL'):
    loader=n(dataset=n(_transforms=n(transforms=[RandomHorizontalFlip()])))
    obj=a.Distill(n(encoder=torch.nn.Identity()),loader,arm)
    assert len(obj.bank)==meta['supported']==383
    total=orients=0
    for im in data['images']:
        k=im['id']; win,b=a.window(im['width'],im['height'],ann[k])
        assert w[str(k)]==dict(window=win,ids=[z[5] for z in b])
        assert bool(b)==(k in obj.bank)
        if not b:continue
        total+=len(b)
        assert set(obj.bank[k])=={False,True}
        for flip in [False,True]:
            st,_,xy=a.grids(b,win,flip)
            c=torch.tensor([z[4] for z in b])
            gs,gx,gc,v=obj.bank[k][flip]
            assert torch.equal(gs,st) and torch.equal(gx,xy) and torch.equal(gc,c)
            assert v.shape==(2,len(b),9,256) and torch.isfinite(v).all() and v.norm(dim=-1).min()>0
            orients+=int(not torch.equal(v[0],v[1]))
            obj.prepare([dict(image_id=torch.tensor(k),nd_flip=torch.tensor(flip),boxes=xy,labels=c)])
            assert len(obj.work)==1 and torch.equal(obj.work[0][2],v[i])
    assert total==meta['objects']==1695 and orients==meta['orientations_differ']==766
    print('PASS',arm,total,orients)
assert not torch.cuda.is_initialized()
print('REGRESSION_OK',meta['targets'])
