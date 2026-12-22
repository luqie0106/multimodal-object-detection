"""Use frozen A replay unchanged. Independent CPU process, no model imports."""
import fcntl
import hashlib
import json
import os
import resource
import sys
import time
import subprocess
from pathlib import Path

ROOT = Path.home()/'projects/mmd'
D = Path(__file__).resolve().parents[1]
RUN = ROOT/'runs/research'
REF = RUN/'astra-mask-vanilla-extend-prep-20261221a/E5'
PAIR = RUN/'dot62-v8-initpair-20261221a'
LOCK = ROOT/'runs/ops/cpu-sidecar-guard-20261217a/replay-heavy.lock'
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and Path.cwd()==ROOT
assert subprocess.check_output(['findmnt','-T',str(D),'-no','SOURCE'],text=True).strip()=='/dev/nvme0n1p3[/MMD-Astra-Q-20261221]'
assert hashlib.sha256((PAIR/'score_pair.py').read_bytes()).hexdigest()=='6121ec3bc64e1363914b0412393fb01bf7b01dd65328b6055f374f3cd6313d9f'
sys.path[:0] = [str(PAIR),str(ROOT)]
import score_pair as S
START = time.monotonic()


def beat():
    return dict(cpu_s=round(time.process_time(),2), wall_s=round(time.monotonic()-START,2),
                rss_kib=resource.getrusage(0).ru_maxrss)


def read(folder):
    receipt = S.rd(folder/'sealed.json')
    assert receipt['labels_read'] is False and receipt['images']==600
    banks = {}
    for k,r in receipt['arms'].items():
        bank = S.gz(S.pin(folder/(k+'.json.gz'),r['sha256']))
        assert len(bank)==600 and sum(map(len,bank.values()))==r['rows']
        banks[k] = bank
    return receipt,banks


def reference():
    return S.rd(S.pin(REF/'score/complete.json','8cd481f4a07675bf99f5c0db1fdd7b9a0b395f703399373530aaef91c9b612cd'))


def baseline(np,stems,key):
    file = key+'.npz'
    r = dict(np.load(S.pin(REF/'score'/file,reference()['arrays'][file])))
    assert r['stems'].tolist()==list(stems)
    return r


def ground(np,E):
    EA = S.mod(S.pin(RUN/'e4-independent-set-20261219a-r2/source/e4_assets.py',
        '4cef65d4c5d34270ddc2af7c3b1251e5fff5ec7bd0b4f004d265f78fb9f035ff'),'frozen_ea')
    BA = S.mod(S.pin(RUN/'astra-fusion-round3-b1-20261219a-source/b1.py',
        'd637feab87546d53d85e8675ef9c1684f1afbe21e1695292d8cc03eada335c4f'),'frozen_ba')
    spec,stems = EA.canonical()
    group,novel = EA.subgroup_inputs(spec,stems)
    truth = BA.truth_from_spec(EA,spec,stems,E)
    w,n = BA.get_weights(E,np,group,stems,novel,truth)
    return BA,stems,truth,w,n,novel


def reports(np,E,folder,keys,paths):
    BA,stems,gt,w,n,novel = ground(np,E)
    out = {}
    for k in keys:
        dest = folder/(k+'.npz')
        if not dest.exists():
            r = BA.assess(E,np,gt,S.gz(paths(k)),stems,w,n,beat,official=True)
            np.savez_compressed(dest,stems=stems,**r)
        r = dict(np.load(dest))
        assert r['original_e05_verified'] and r['stems'].tolist()==list(stems)
        out[k] = r
        print('E05',k,r['ap'][0,0],r['ap'][606,0],beat(),flush=True)
    return out,stems


def stats(x):
    return dict(pct=x['ap'][0,:11].tolist(),novel_pct=x['ap'][606,:11].tolist(),
                shared_pct=x['ap'][607,0],by_class_pct=x['per_class'].mean(1).tolist(),
                hit=(x['winners']>=0).sum(0).tolist())


def contrast(np,a,y):
    z = S.paired(np,a,y)
    z['net'] = (np.array(z['gained'])-np.array(z['lost'])).tolist()
    z['novel_pp'] = (y['ap'][606,:11]-a['ap'][606,:11]).tolist()
    z['shared_pp'] = y['ap'][607,0]-a['ap'][607,0]
    z['per_class_pp'] = (y['per_class']-a['per_class']).mean(1).tolist()
    z['without_best_class_contribution_pp'] = z['delta_pp'][0]-max(z['per_class_pp'])/12
    return z


def native_vote(folder,banks):
    import numpy as np
    import e05_competition_eval as E
    dest = folder/'single'
    dest.mkdir(exist_ok=True)
    hashes = {}
    for k,bank in banks.items():
        rows = {s:[[v.category,*v.xywh,v.confidence] for v in E.top_predictions(
                    [E.Box(int(c),tuple(b[:4]),b[4]) for c,*b in q])] for s,q in bank.items()}
        p = dest/(k+'.json.gz')
        hashes[k] = S.emit(p,rows) if not p.exists() else S.sha(p)
    out,stems = reports(np,E,dest,list(banks),lambda k:S.pin(dest/(k+'.json.gz'),hashes[k]))
    score = dict(single={k:stats(a) for k,a in out.items()},paired=contrast(np,out['O'],out['V']),resources=beat())
    S.emit(dest/'summary.json',score)


def pool(folder,receipt,banks,resume=False):
    o = folder/'pool'
    if not resume:
        o.mkdir(exist_ok=True)
        assert not any(o.iterdir())
        # Same dependency view as #340/#341. The shared directory also contains
        # __pycache__. Build only the exact admitted symlinks on the NVMe.
        import tempfile
        view = Path(tempfile.mkdtemp(dir=D/'tmp',prefix='score-view-'))
        for name in ('run_a.py','permit.json','compat.json'):
            (view/name).write_bytes((S.AS/name).read_bytes())
        (view/'compat').mkdir()
        for name,info in S.rd(view/'compat.json')['objects'].items():
            src = S.AS/'compat'/name
            assert src.is_symlink() and src.resolve()==Path(info['origin'])
            (view/'compat'/name).symlink_to(src.resolve())
        S.AS = view
        os.environ['NUMBA_CACHE_DIR']=str(o/'numba')
        # No numpy import before the archived numerical overlay is selected.
        result = S.replay(banks,beat,o,receipt)
        np,E = result[:2]
        del result
    else:
        import numpy as np
        import e05_competition_eval as E
    seal = S.rd(o/'before-labels.json')
    assert seal['export']==receipt and seal['A']==S.P and seal['append_weight']==2
    paths = lambda k:S.pin(o/(k+'-noGT.json.gz'),seal['assets'][k])
    keys = list(seal['assets'])
    if folder.name=='vote':
        keys = [k for k in keys if not k.startswith('single-')]
    out,stems = reports(np,E,o,keys,paths)
    summary = {'native':receipt['arms'],'seal':S.sha(o/'before-labels.json'),
               'scores':{k:stats(v) for k,v in out.items()},'contrasts':{}}
    for p in ('single',*S.P):
        if p=='single' and folder.name=='vote':
            continue
        arms = {k:out[p+'-'+k] for k in banks}
        if p!='single':
            arms['A']=baseline(np,stems,p+'-A')
            summary['scores'][p+'-A']=stats(arms['A'])
        if folder.name=='regions':
            arms['legacy']=baseline(np,stems,p+'-vanilla')
            pairs = [('GT','GS'),('CT','CS'),('GT','F'),('CT','F'),('F','legacy')]
        else:
            pairs = [('V','O')]
        if p!='single':
            pairs += [(k,'A') for k in banks]
        summary['contrasts'][p] = {y+'-'+x:contrast(np,arms[x],arms[y]) for y,x in pairs}
    summary['resources']=beat()
    S.emit(o/'summary.json',summary)
    print('complete',beat())


if __name__=='__main__':
    folder = D/'out'/sys.argv[1]
    receipt,banks = read(folder)
    if sys.argv[2]=='single':
        assert folder.name=='vote'
        native_vote(folder,banks)
    else:
        with LOCK.open('rb') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            pool(folder,receipt,banks,sys.argv[2]=='resume')
