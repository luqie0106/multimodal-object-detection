"""Fixed B2 export into the existing 371-image B scorer; not an experiment launcher."""
import argparse
import os
from pathlib import Path
import time

import torch
import stage_b2 as b2


def prediction_rows(qf, post, frame, boxes, branch_logits, *, usefulness=None):
    # A scalar add-only objective cannot alter class. Each extra query emits its
    # same native predicted class in all three comparison arms.
    v, label=branch_logits.float().max(-1)
    score=v.sigmoid()
    if usefulness is not None:
        score=score*usefulness.float().sigmoid()
    only=branch_logits.new_full(branch_logits.shape,-16.,dtype=torch.float32)
    only.scatter_(2,label[...,None],torch.logit(score.clamp(1e-6,1-1e-6))[...,None])
    return qf.post_rows(dict(pred_boxes=boxes,pred_logits=only),post,frame,torch)


def union(rows,extra):
    from ecdet_adapter import nms_top100
    # Own original list remains unchanged. The actual final top100 can change.
    return rows if not extra else nms_top100(rows+extra,torch)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('export','score'))
    parser.add_argument('source',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    opts=parser.parse_args()
    import qf
    from validate_b import HeldRows, score
    if opts.mode=='score':
        return score(opts.source,opts.out)
    if qf.sha(Path(qf.__file__))!=b2.QF_SHA:
        raise ValueError('source pin')
    if opts.device=='cuda':
        import fcntl
        fd=int(os.environ['MMD_GPU_LOCK_FD'])
        lock=b2.ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
        if not os.path.samestat(os.fstat(fd),lock.stat()):
            raise ValueError('wrong CUDA lock')
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    elif os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise ValueError('CUDA invisible in CPU mode')
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    t=time.monotonic()
    _,frames=qf.annotation()
    held=HeldRows(frames)
    model,post,tf=qf.load(opts.device)
    head=b2.ReserveHead(model.decoder.hidden_dim,model.decoder.reg_max+1).to(opts.device).eval()
    ck=torch.load(opts.source,map_location='cpu',weights_only=True)
    if ck['parent']!=qf.PINS[qf.CK] or ck['steps']!=486:
        raise ValueError('not the fixed 486-step official Dev adapter')
    head.load_state_dict(ck['head'],strict=True)
    out={}
    with torch.no_grad():
        for i,(k,f) in enumerate(held.frames.items(),1):
            guide,_=held.proposals(k,opts.device)
            im=qf.tensor(f,tf,opts.device)
            with torch.autocast(device_type=opts.device,dtype=torch.bfloat16,enabled=opts.device=='cuda'):
                native,aux=b2.frozen_branches(model,im,guide)
            pred=head(model.decoder,aux)
            n=qf.post_rows(native,post,f,torch)
            if i==1:
                with torch.autocast(device_type=opts.device,dtype=torch.bfloat16,enabled=opts.device=='cuda'):
                    direct,_=b2.frozen_branches(model,im)
                if not all(torch.equal(native[k],direct[k]) for k in ('pred_boxes','pred_logits')):
                    raise ValueError('native bypass drift on counted formal first image')
            ref=prediction_rows(qf,post,f,aux['boxes'],aux['logits'])
            geo=prediction_rows(qf,post,f,pred['pred_boxes'],aux['logits'])
            joint=prediction_rows(qf,post,f,pred['pred_boxes'],aux['logits'],usefulness=pred['use_logits'])
            out[k]=dict(NATIVE=n,GUIDANCE=union(n,ref),GEOMETRY=union(n,geo),JOINT=union(n,joint))
            if opts.device=='cuda' and torch.cuda.max_memory_reserved()>4<<30:
                raise MemoryError('4 GiB reserved hard envelope')
            if i%50==0:print('export',i,len(held.frames),time.monotonic()-t,flush=True)
    if opts.out.exists():raise FileExistsError(opts.out)
    qf.write(opts.out,out)


if __name__=='__main__':main()

