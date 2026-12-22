"""Independent process reading saved CPU states and blind predictions, without GT."""
import json
import sys
import os
from pathlib import Path
from common import torch, np, OUT, sha, tokens, files, write, E, time, resources
from box_score import read


def inspect(path, n, per, inputs):
    z = torch.load(path, weights_only=True, map_location='cpu')
    assert z['epoch']==n and z['steps']==n*per and z['inputs']==inputs
    assert len(z['history'])==n and z['ema'] is None and z['torch_rng'].dtype==torch.uint8
    weights = z['model']
    state = z['optimizer']['state']
    assert len(state)==len(weights)
    assert all(torch.isfinite(v).all() for v in weights.values())
    assert all(int(v['step'])==n*per and all(torch.isfinite(q).all() for q in v.values())
               for v in state.values())
    return dict(sha=sha(path),updates=n*per,slots=len(state),parameters=sum(v.numel() for v in weights.values()),
                mean=z['history'][-1]['mean'],bytes=path.stat().st_size)


@torch.no_grad()
def main(kind):
    tic = time.monotonic()
    root = OUT/kind
    receipt,banks = read(root)
    if kind=='vote':
        import vote as impl
        epochs,per = 12,70
    else:
        import region as impl
        epochs,per = 5,140
    fit = json.loads((root/f'fit-{epochs}.json').read_bytes())
    first = json.loads((root/'fit-1.json').read_bytes())
    assert len({first['pid'],fit['pid'],os.getpid()})==3
    rows = [inspect(root/f'epoch-{e}.pt',e,per,impl.INPUTS) for e in range(1,epochs+1)]
    assert rows[0]['sha']==first['final_sha']
    assert rows[-1]['sha']==receipt['checkpoint']==fit['final_sha']
    assert len(banks)==(2 if kind=='vote' else 5)
    for bank in banks.values():
        assert set(bank)=={p.stem for p in files[1400:]}
        assert all(len(seq)<=300 and all(c==int(c) and 0<=c<12 and s>=.001
                   and E.valid_box(E.Box(int(c),(x,y,w,h),s)) for c,x,y,w,h,s in seq)
                   for seq in bank.values())
    net,opt = impl.setup()
    z = impl.restore(root/f'epoch-{epochs}.pt',net,opt,impl.INPUTS)
    net.eval()
    if kind=='regions':
        donor,ix = impl.detector(),impl.pairing()
    checks = []
    for lo in (1400,1980):
        x = tokens(lo)
        if kind=='vote':
            regenerated = {k:m.detect(x,k=='V') for k,m in net.items()}
            for k,v in regenerated.items():
                assert v==[banks[k][a.stem] for a in files[lo:lo+20]]
            checks.append(20)
        else:
            raw = torch.load(root/'pre'/f'{lo}.pt',weights_only=True)
            for j in (0,19):
                i = lo+j
                stem = files[i].stem
                calc,data = impl.predict(donor,net,i,impl.read(i,ix),x[j])
                assert stem==raw[j]['key'] and all(banks[k][stem]==v for k,v in calc.items())
                assert all(torch.equal(v,data[group][k]) for group in ['reg','logits']
                           for k,v in raw[j][group].items())
            checks.append(2)
    summary = dict(kind=kind,epochs=rows,completed_updates=z['steps'],inputs=impl.INPUTS,
                   export=receipt,readback_images_per_arm=sum(checks),all_candidate_rows_checked=True,
                   first_pid=first['pid'],resumed_pid=fit['pid'],reader_pid=os.getpid(),
                   first_resources=first['resources'],remaining_resources=fit['resources'],
                   resources=resources(tic))
    if kind=='regions':
        summary['train_proposals_by_class_including_bg']=z['history'][-1]['labels']
    write(root/'readback.json',summary)
    print('READBACK_PASS',kind,summary['completed_updates'],sum(checks),resources(tic))


if __name__=='__main__':
    main(sys.argv[1])
