"""Compare D and W native geometry against all 27 old streams, no replay/scoring."""
import json,gzip,hashlib,os,time,collections
from pathlib import Path
import numpy as np
assert os.getenv('CUDA_VISIBLE_DEVICES')==''
root=Path('/home/luqie/projects/mmd'); nx=Path.home()/'.local/share/mmd-q-ssd-20261221'
D=nx/'D-spatial-20261221';W=nx/'W-spatial-20261221';P=root/'runs/research/dot62-h2x-depth-ordinal-p1-20261221a'
o=nx/'d-retro-20261222';ts=time.monotonic()
def j(p):return json.loads(p.read_bytes())
def g(p):
    with gzip.open(p,'rt') as f:return json.load(f)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
lay=root/'runs/research/dot62-blank-search-20261221/mature-ledger.json'
assert sha(lay)=='e2a874cf29fcca6dacbf60ea5ababa9890f15ead22a408250c5a077abee897a6'
ds=j(D/'score/complete.json'); ws=j(W/'score/complete.json')
assert sha(D/'score/complete.json')=='04fe590b49f5cc97a616c862c8af5eb36025d8e3c4ade759b07f47fd2b3f5a68'
assert ds['outcome']=='D_SPATIAL_CPU_DUAL_COMPLETE' and ws['outcome']=='W_CPU_DUAL_COMPLETE'
po=('P2E2','P13E2');gn={}
st=None
for k in po:
    gn[k]={}
    for a,b,c in [('D-T',D,'T'),('D-S',D,'S'),('O',D,'O'),('W-T',W,'W-T'),('W-S',W,'W-S'),('E10',D,'E10')]:
        f=b/'score'/f'{k}-{c}.npz'
        assert sha(f)==(ds if b==D else ws)['pinned_asset_arrays'][f.name]
        with np.load(f,allow_pickle=False) as q:
            ids=q['stems'].tolist()
            if st is None:st=ids
            assert ids==st;gn[k][a]=q['winners']>=0
rows=j(lay);gt=collections.defaultdict(dict)
for x in rows:gt[x['s']][x['i']]=x
rows=[gt[s][i] for s in st for i in range(len(gt[s]))]
assert len(rows)==4028
names=['person','boat','animal','seat','sign','bicycle','car','ball','light','garbage can','uav','tricycle']
truth={s:[gt[s][i] for i in range(len(gt[s]))] for s in st}
align=root/'runs/val/mmd-r9b/joint-v1/truth.json.gz';assert sha(align)=='3594c504c0e639baf0ffa68aa3a1f0462392aa50733d4341759e8c129a2cc42d'
orig=g(align)['truth'];dims=j(root/'runs/val/mmd-r9b/joint-v1/dimensions.json')
assert all(np.allclose([[names.index(x['c']),*x['bbox']] for x in truth[s]],np.asarray(orig[s]).reshape(-1,6)[:,:5],rtol=0,atol=1e-10) for s in st if len(truth[s]))
assert all(np.array_equal(np.asarray([x[p]['wins'] for x in rows],bool),gn[p]['E10']) for p in po)
ca=np.array([names.index(r['c']) for r in rows]);sm=np.array([r['bbox'][2]*r['bbox'][3]*dims[r['s']][0]*dims[r['s']][1]*(1024/max(dims[r['s']]))**2<32**2 for r in rows]);sc=np.array([r['sc'] for r in rows])
dirs={'D-T':D/'formal/D-T','D-S':D/'formal/D-S','W-T':W/'W-T','W-S':W/'W-S','O':P/'O'}
ss={}
def xy(z):return np.c_[z[:,:2]-z[:,2:4]/2,z[:,:2]+z[:,2:4]/2]
for a,b in dirs.items():
    f=b/'h600/native.json.gz'
    if a=='O':assert sha(f)=='54476bc29c3b0c0f9c0b94115a03212eb41e95d092b3bee97b801ed881db1081'
    else:
        h=j(b/('h600/native.receipt.json' if a.startswith('W-') else 'complete.json'))
        assert sha(f)==h['raw_sha256'] and h['labels_read'] is False
    bank=g(f); assert set(bank)==set(st)
    v=[]
    for s in st:
        z=truth[s]
        if not z:continue
        d=np.asarray(bank[s]['id']+bank[s]['hflip']).reshape(-1,6);d=d[(d[:,5]>=.001)&(d[:,3]>0)&(d[:,4]>0)]
        if not len(d):v.extend([0.]*len(z));continue
        u=xy(np.asarray([r['bbox'] for r in z]));q=xy(d[:,1:5]);c=np.array([names.index(x['c']) for x in z])
        i=np.maximum(0,np.minimum(u[:,None,2:],q[:,2:])-np.maximum(u[:,None,:2],q[:,:2])).prod(2)
        w=(u[:,2:]-u[:,:2]).prod(1)[:,None]+(q[:,2:]-q[:,:2]).prod(1)-i
        v.extend((np.divide(i,w,out=np.zeros_like(i),where=w>0)*(c[:,None]==d[:,0])).max(1))
    ss[a]=np.asarray(v)
def desc(bits):
    return {'targets':int(bits.sum()),'scenes':len(set(sc[bits])),'small':int((bits&sm).sum()),
          'by_class':dict(zip(names,np.bincount(ca[bits],minlength=12).tolist()))}
res={}
for th,ix in ((.85,7),(.90,8)):
    a0={p:np.asarray([x[p]['any'] for x in rows])>=th for p in po}
    s0={p:np.asarray([x[p]['same'] for x in rows])>=th for p in po}
    w0={p:np.asarray([x[p]['wins'] for x in rows],bool)[:,ix] for p in po}
    strict={p:np.asarray([x[p]['wins'] for x in rows],bool)[:,5] for p in po}
    hard=strict[po[0]]&strict[po[1]]&~(w0[po[0]]|w0[po[1]])
    neither_any=~(a0[po[0]]|a0[po[1]])
    neither_same=~(s0[po[0]]|s0[po[1]])
    res[str(th)]=dict(both_absent_any=desc(neither_any),both_absent_same=desc(neither_same),old_joint_strict=desc(hard),
                       arms={})
    to=res[str(th)]['arms']
    for a,cn in [('D-T','D-S'),('D-S','D-T'),('W-T','W-S'),('W-S','W-T'),('O',None)]:
        yes=ss[a]>=th;fresh=neither_same&yes;geom=neither_any&yes
        both_absent_original_and_T_only=fresh if cn is None else fresh&(ss[cn]<th)&(ss['O']<th)
        to[a]={'old_all27_absent_sameclass_now_native':desc(fresh),'old_all27_absent_any_geometry_now_sameclass_native':desc(geom),
               'old_all27_absent_plus_none_in_paired_control_or_O':desc(both_absent_original_and_T_only),
               'of_old_strict_no_member_and_now_native':desc(hard&fresh),
               'actual_R5_sealed_score':{p:{'fresh_native_also_newTP':desc(fresh&gn[p][a][:,ix]&~w0[p]),
                                          'fully_new_native_geometry_also_newTP':desc(geom&gn[p][a][:,ix]&~w0[p]),
                                          'raw_absent_all_controls_also_newTP':desc(both_absent_original_and_T_only&gn[p][a][:,ix]&~w0[p]),
                                         } for p in po}}
out=dict(outcome='MATCHED_DW_RAW_VS_ALL27_FIXED_A',scope='Frozen mature A 27 stream pre-fusion cache, not #250 online',
         thresholds=res,score_sha={'D':sha(D/'score/complete.json'),'W':sha(W/'score/complete.json'),'old27_ledger':sha(lay)},
         no_gpu=True,no_fusion_replay=True,no_new_inference=True,seconds=time.monotonic()-ts)
p=o/'all27-novel-geometry.json'
with p.open('x') as f:json.dump(out,f,indent=2,allow_nan=False)
print(p,sha(p),flush=True)
