"""Execute only the preregistered IRX Real no-SAM pressure phase."""
import os
from pathlib import Path
from dataclasses import replace
from types import SimpleNamespace
import joblib
import r15_score as P
import frozen_pressure_inputs as M

def run():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert M.sha(Path(M.__file__))=='cdf08a9e93ab3342ea5f04f0f772de3e4e6997db5331e9ec3ed9351f7f531a2c'
    # Checked byte-for-byte against the published Train1400 IRX P13E2 receipt:
    # docs/evidence/r12-irx-20261213/summary.json. Old snapshot transcribed a627 vs a927.
    M.PIN['IRX_REF']='21a645b25f94d324d23c1e4cb213c709d511d945eae00b23e01967a927876db2'
    for k,p in [('H1',M.H1DIR/'heads.joblib'),('D',M.XH),('R',M.RF),('X-edge',M.EDGE),('IRX',M.IRX),('IRX_REF',M.IRX_REF)]:
        assert M.sha(p)==M.PIN[k],k
    parent=M.read(M.OUT/'primary.json')
    assert len(parent['primary'])==3 and parent['source']=='93a6d0a10e8d75b0a2d0460f742038887a81d02e'
    out=M.OUT/'pressure-only'
    assert not (out/'pressure.json').exists()
    M.E0.out=out
    assert M.sha(Path(M.E0.__file__))=='ed250d31566f987b7547abc25341c4004bf129c453a1a9ed5a53ae2cfa37f5ae'
    M.E0.setup()
    stems=M.E0.stems
    _,scenes,draws,masks=M.T.partition(stems,M.E0.gt,'H')
    d=SimpleNamespace(stems=stems,gt=M.E0.gt,groups=scenes,draws=draws,masks=masks)
    st=M.E0.C.STATE
    names=[n for n,_,_ in st['streams']]
    layout=(len(names)+2,names.index(M.HOM[0]),names.index(M.HOM[1]))
    assert tuple(st['streams'][j][2] for j in layout[1:])==M.W3[1:]
    assert st['method']=='TransferExpanded' and all(q.n_features_in_==32 for q in st['heads'])
    r=M.T.candidates(M.RF,stems)
    x=M.T.candidates(M.XH,stems)
    f=M.T.candidates(M.IRX,stems)
    ref=M.T.E.unpack(P.read(M.IRX_REF))
    h=joblib.load(M.H1DIR/'heads.joblib')['R22-R']
    assert h.n_features_in_==49
    rank_max=M.read(M.H1DIR/'heads.json')['rank_max']
    s,w,audit=M.prepare(st,d,(f,r,x),ref,layout,h,rank_max)
    arms={k:{im:[replace(b,confidence=float(u)) for b,u in zip(ref[im],s[im][j])] for im in stems}
          for j,k in enumerate(M.ARMS)}
    z=M.summarize(d,arms,60.46407914011248)
    M.compact(out/'pressure.json',dict(source=os.environ['H3_SOURCE'],primary_sha=M.sha(M.OUT/'primary.json'),
        frozen_shadow_replay_sha=M.sha(Path(M.__file__)),assets=M.PIN,stage='IRX-Real no-SAM only',
        prior_gate_unchanged=parent['gate'],metrics=M.H1.NAMES,classes=list(M.H1.CLASSES),coverage=audit,
        results=z,no_sam_or_hs=True,no_recompute_primary=True))
    M.log('Pressure-only completed')

if __name__=='__main__':run()
