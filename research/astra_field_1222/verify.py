"""Offline check of compact records only. No labels or image-level artifacts."""
import json,hashlib,math
from pathlib import Path
base=Path(__file__).resolve().parent
root=base/'evidence/out'
def read(p):return json.loads((root/p).read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check():
    rec=read('execution.json')
    assert len(rec['checkpoints'])==40
    for name,h in rec['source'].items():
        p=base/name
        if not p.exists():p=base/'failures'/name
        assert sha(p)==h,name
    for tag,epochs in [('B',5),('H',5),('parts',10),('conditional',10),('conditionalH',10)]:
        fit=read(f'{tag}/fit-{epochs}.json')
        seal=read(f'{tag}/sealed.json')
        assert fit.get('sha',fit.get('final_sha'))==seal['checkpoint']==rec['checkpoints'][f'out/{tag}/epoch-{epochs}.pt']
        assert not seal['labels_read']
    for tag in ['partsH','conditionalH']:
        d=read(tag+'/pool/summary.json')
        a=read(tag+'/pool/diagnostic.json')
        single=read(tag+'/single/diagnostic.json')
        assert d['seal']==sha(root/tag/'pool/before-labels.json')
        for k in d['native']:
            assert single['scores'][k]['pct']==d['scores']['single-'+k]['pct']
        for p in ['P2E2','P13E2']:
            for k,v in d['contrasts'][p].items():
                q,b=k.split('-')
                x=d['scores'][p+'-'+q]
                y=d['scores'][p+'-'+b]
                assert math.isclose(x['pct'][0]-y['pct'][0],v['delta_pp'][0],abs_tol=1e-9)
                assert all(h-g==gain-loss for h,g,gain,loss in zip(x['hit'],y['hit'],v['gained'],v['lost']))
                assert a['pools'][p][k]['gained']==v['gained']
    for tag in ['B','H']:
        z=read('origin.json')[tag]['N']['overall']
        assert not any(z['ambiguous'])
        assert all(a<=b<=c for a,b,c in zip(z['no_old_decode'],z['needed_at_winning_roi'],z['gain']))
    print('verified source snapshots, 40 checkpoint identities, native and pooled aggregate consistency')
if __name__=='__main__':check()
