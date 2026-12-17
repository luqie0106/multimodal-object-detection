"""CPU score helper for frozen Stage B prediction bundles; never fits a model.

Export calls the verified run_branches() and uses rows() on its results. The same 371-image legal NRF evaluation domain must
be used for all arms. This is not a full-H600 or mature-production estimate.
"""
import argparse
import json
import os
from pathlib import Path
import sys

from stage_b import ROOT, NRF, QF, QF_SHA, CLASSES, DevRows, VisualAdapter, run_branches
import torch


def rows(qf, post, frame, standalone_native, prior, prediction):
    """Use the inherited competition conversion and NMS70→Top100 for all arms."""
    p = prior['scores']
    k = prior['classes']
    logits = torch.full((1,len(k),CLASSES), -16., dtype=torch.float32, device=p.device)
    logits[0,torch.arange(len(k),device=p.device),k] = torch.logit(p.clamp(1e-6,1-1e-6))
    return {
        'NATIVE': qf.post_rows(standalone_native,post,frame,torch),
        'GUIDANCE': qf.post_rows(dict(pred_boxes=prior['boxes'][None],pred_logits=logits),post,frame,torch),
        'GEOMETRY': qf.post_rows(dict(pred_boxes=prediction['pred_boxes'],pred_logits=logits),post,frame,torch),
        'JOINT': qf.post_rows(prediction,post,frame,torch),
    }


def score(bundle_path, out_path):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('scoring must keep CUDA invisible')
    sys.path[:0] = [str(QF),str(ROOT)]
    import qf
    from e05_competition_eval import Box, score_competition
    if qf.sha(Path(qf.__file__)) != QF_SHA:
        raise ValueError('unexpected original postprocessing version')
    expected = set(torch.load(NRF/'features-EH.pt',map_location='cpu',mmap=True,weights_only=True))
    v,frames = qf.annotation()
    predictions=qf.read(bundle_path)
    if len(expected)!=371 or predictions.keys()!=expected or not expected <= frames.keys():
        raise ValueError('not the common frozen NRF H600 scene-locked subset')
    arms=('NATIVE','GUIDANCE','GEOMETRY','JOINT')
    if any(per.keys()!=set(arms) or any(len(per[a])>100 for a in arms) for per in predictions.values()):
        raise ValueError('incomplete shared arms or Top100 mismatch')
    ids={frames[k]['id']:k for k in expected}
    gt={k:[] for k in expected}
    for a in v['annotations']:
        k=ids.get(a['image_id'])
        if k is None:continue
        f=frames[k]
        x,y,w,h=map(float,a['bbox'])
        gt[k].append(Box(int(a['category_id']),((x+w/2)/f['width'],(y+h/2)/f['height'],
                   w/f['width'],h/f['height'])))
    results={}
    for name in arms:
        p={k:[Box(int(r[0]),tuple(r[1:5]),float(r[-1])) for r in per[name]]
           for k,per in predictions.items()}
        results[name]=score_competition(gt,p)
    base=results['GUIDANCE']['mAP50-95']
    with out_path.open('x') as f:
        json.dump(dict(images=371,scope='NRF scene-locked H600 subset; evaluation only',
                        arms=results,delta_pp={k:100*(v['mAP50-95']-base) for k,v in results.items()}),
                  f,allow_nan=False,indent=2)


class HeldRows:
    proposals = DevRows.proposals

    def __init__(self, frames):
        self.sources = [torch.load(NRF/f'features-{k}H.pt',map_location='cpu',
                                   mmap=True,weights_only=True) for k in 'ERD']
        stems = set(self.sources[0])
        if len(stems)!=371 or not stems <= frames.keys() or any(s.keys()!=stems for s in self.sources):
            raise ValueError('incompatible frozen H600 subset')
        self.frames={k:frames[k] for k in sorted(stems)}


def export(adapter_path,out,device):
    import time
    import fcntl
    t=time.monotonic()
    if device=='cuda':
        fd=int(os.environ['MMD_GPU_LOCK_FD'])
        lock=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
        if not os.path.samestat(os.fstat(fd),lock.stat()):
            raise ValueError('incorrect shared GPU lock descriptor')
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    elif os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise ValueError('CUDA must be invisible in CPU mode')
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    sys.path.insert(0,str(QF))
    sys.path.append(str(ROOT/'runs/ops/r45-production-20261207/prodenv/lib/python3.10/site-packages'))
    import qf
    if qf.sha(Path(qf.__file__))!=QF_SHA:
        raise ValueError('unexpected original QF source')
    _,frames=qf.annotation()
    hold=HeldRows(frames)
    model,post,tf=qf.load(device)
    ck=torch.load(adapter_path,map_location='cpu',weights_only=True)
    if ck['parent']!=qf.PINS[qf.CK]:
        raise ValueError('adapter trained against another image-memory parent')
    head=VisualAdapter(model.decoder.hidden_dim).to(device)
    head.load_state_dict(ck['adapter'],strict=True)
    head.eval()
    bundle={}
    for i,(stem,frame) in enumerate(hold.frames.items(),1):
        p,raw=hold.proposals(stem,device)
        if not len(p['ids']):
            raise ValueError('empty held-out guidance')
        image=qf.tensor(frame,tf,device)
        with torch.no_grad(), torch.autocast(device_type=device,dtype=torch.bfloat16,enabled=device=='cuda'):
            native,_,pred=run_branches(qf,model,head,image,p,raw,enabled=True)
        bundle[stem]=rows(qf,post,frame,native,p,pred)
        if device=='cuda' and torch.cuda.max_memory_reserved()>4<<30:
            raise MemoryError('Stage B validation exceeded 4 GiB reserved')
        if i%50==0:
            print(f'export {i}/{len(hold.frames)}',flush=True)
    qf.write(out,bundle)
    print(json.dumps(dict(mode='export',images=len(bundle),train_updates=ck['steps'],
          seconds=time.monotonic()-t,gpu_reserved=torch.cuda.max_memory_reserved() if device=='cuda' else 0)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('export','score'))
    p.add_argument('source',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    a=p.parse_args()
    if a.mode=='export':
        export(a.source,a.out,a.device)
    else:
        score(a.source,a.out)

