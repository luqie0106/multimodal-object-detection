"""Read-only CPU verification of the completed ECDet run; never imports trainer."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse, hashlib, json
from pathlib import Path

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def main(a):
    import torch
    torch.set_num_threads(1)
    r=a.run; receipt=json.loads((r/'run_receipt.json').read_text())
    logs=[json.loads(s) for s in (r/'epoch_log.jsonl').read_text().splitlines()]
    assert [x['epoch'] for x in logs]==list(range(50))
    assert all(not x['best_reload'] for x in logs)
    assert sum(x['guard_epoch_counts']['optimizer_calls'] for x in logs)==35000
    assert logs[-1]['ema_updates_total']==35000
    job=r.with_name(r.name+'-job'); assert (job/'exit_code_fresh.txt').read_text().strip()=='0'
    files=[r/n for n in ['final.pth','last.pth','checkpoint0049.pth','epoch_log.jsonl','run_receipt.json']]
    files+=list((r/'final_export').glob('*.json'))
    files += [job/n for n in ['stdout_fresh.log','stderr_fresh.log','exit_code_fresh.txt','run_fresh.sh']]
    inventory=[dict(path=str(p.resolve()),bytes=p.stat().st_size,sha256=sha(p)) for p in files]
    checkpoints={}; states=[]
    for n in ['final.pth','last.pth']:
        c=torch.load(r/n,map_location='cpu',weights_only=False)
        scalar={k:v for k,v in c.items() if isinstance(v,(str,int,float,bool,type(None)))}
        assert c['last_epoch']==49 and c['ema']['updates']==35000
        assert c['ecdet_training']==receipt['identity']
        ema=c['ema']; print(n,list(c), 'EMA',list(ema)[:8],scalar,flush=True)
        state=ema.get('module',ema.get('model',ema))
        tensors={k:v for k,v in state.items() if torch.is_tensor(v)}
        assert tensors
        h=hashlib.sha256()
        for k,v in sorted(tensors.items()):
            h.update(k.encode());h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode());h.update(v.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
        checkpoints[n]={'scalar_state':scalar,'ema_scalar_state':{k:v for k,v in ema.items() if isinstance(v,(str,int,float,bool))},'ema_tensor_count':len(tensors),'ema_tensor_sha256':h.hexdigest()}
        del c,ema,state,tensors
    assert checkpoints['final.pth']['ema_tensor_sha256']==checkpoints['last.pth']['ema_tensor_sha256']
    score=json.loads((r/'final_export/final_ema_h600_score.json').read_text())
    assert score['images']==600 and score['ground_truth_boxes']==4028 and score['ema_used'] and not score['test1000_read']
    candidates={}
    for kind,cap in [('raw_top300',300),('nms70_top100',100)]:
        p=r/f'final_export/final_ema_h600_{kind}.json';d=json.loads(p.read_text())
        assert len(d['images'])==len(set(d['images'].values()))==600
        assert sha(p)==score['raw_sha256' if kind.startswith('raw') else 'nms_sha256']
        assert set(d['rows'])=={Path(v).stem for v in d['images'].values()}
        counts={s:len(rows) for s,rows in d['rows'].items()}
        assert max(counts.values())<=cap
        candidates[kind]={'images':d['images'],'rows':sum(counts.values()),'min_rows':min(counts.values()),'max_rows':max(counts.values())}
    assert candidates['raw_top300']['images']==candidates['nms70_top100']['images']
    result={'status':'verified','run':str(r.resolve()),'exit_code':0,'epoch_count':50,'optimizer_calls':35000,'ema_calls':35000,
        'zero_lr_optimizer_calls':sum(x['guard_epoch_counts']['zero_lr_optimizer_calls'] for x in logs),
        'best_reload_count':0,'checkpoints':checkpoints,'identity':receipt['identity'],'score':score,
        'candidate_identity':candidates,'archive_inventory':inventory,'cuda_initialized':torch.cuda.is_initialized()}
    assert not result['cuda_initialized']
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,indent=1)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
