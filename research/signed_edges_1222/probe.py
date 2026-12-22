"""Train-domain, fixed geometry readout on A-fit/B OOF boxes; never opens H600."""
import os, sys, json, hashlib, time, resource, argparse, tempfile
from pathlib import Path
from collections import Counter
import numpy as np
import torch
import torch.nn.functional as nnf
ROOT=Path.home()/'projects/mmd'
R=ROOT/'runs/research'
assert Path.cwd()==ROOT and os.environ.get('CUDA_VISIBLE_DEVICES')==''
sys.path.insert(0,str(R/'astra-h2x-e10-e25-prepared-20261219a/source'))
import continuation as C
sys.path.insert(0,str(R/'astra-r7-guided-c2-paired-20261220a-temp-off-r2/source'))
import census
torch.set_num_threads(1)
def h(v):
    return hashlib.sha256(str(v).encode()).hexdigest()
def sha(p):
    x=hashlib.sha256()
    with open(p,'rb') as f:
        for c in iter(lambda:f.read(1048576),b''): x.update(c)
    return x.hexdigest()
def put(p,b):
    tmp=p.with_name('.'+p.name+'.tmp')
    with open(tmp,'wb') as f:
        f.write(b);f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)
def js(p,o): put(p,(json.dumps(o,allow_nan=False,sort_keys=True,indent=2)+'\n').encode())
def archive(dest,**kw):
    import io
    f=io.BytesIO();np.savez_compressed(f,**kw);put(dest,f.getvalue())
def xywh(box): return np.c_[box[:,:2]-box[:,2:]/2,box[:,:2]+box[:,2:]/2]
def select(rows,bank):
    gt=np.array(rows,dtype=float)
    if not len(gt) or not len(bank): return []
    valid=(bank[:,5]>=.1)&(bank[:,3:5]>0).all(1)
    if not valid.any(): return []
    p=bank[valid]
    i=census.iou(xywh(gt[:,1:]),xywh(p[:,1:5]))*(gt[:,0,None]==p[None,:,0])
    ok=(i>=.50)&(i.argmax(0)[None,:]==np.arange(len(gt))[:,None])
    chosen=np.where(ok,p[None,:,5],-1.).argmax(1)
    return [(j,gt[j],p[chosen[j]]) for j in np.flatnonzero(ok.any(1))]
@torch.no_grad()
def measure(f,q):
    # Project each sample onto the unit mean vector of the predicted interior only.
    c,s=(q*1024).split(2,-1); normal=f.new_tensor([[-1,0],[0,-1],[1,0],[0,1]])
    t=1-normal.abs(); a=f.new_tensor([-.36,-.18,0,.18,.36]); off=torch.arange(-8,9,2,dtype=f.dtype)
    line=c[:,None,None,:]+normal[None,:,None,:]*s[:,None,None,:]/2+t[None,:,None,:]*s[:,None,None,:]*a[None,None,:,None]
    g=line[:,:,:,None,:]+normal[None,:,None,None,:]*off[None,None,None,:,None]
    # 1024 input, stride4 conv stem centre of cell 0 is pixel .5. align_corners=False.
    def sample(grid):
        gr=((grid-.5)/4+.5)*(2./f.shape[-1])-1
        res=nnf.grid_sample(f,gr.reshape(1,len(q),-1,2),align_corners=False,padding_mode='border')
        return res[0].transpose(0,1)
    coords=f.new_tensor([-.25,0,.25])
    inside=torch.cartesian_prod(coords,coords)
    direction=nnf.normalize(sample(c[:,None,:]+s[:,None,:]*inside).mean(2),dim=1,eps=1e-8)
    prof=(sample(g)*direction[:,:,None]).sum(1).reshape(len(q),4,5,9).diff(dim=-1)
    pad=((g[...,:]<.5)|(g[...,:]>(255*4+.5))).any(dim=-1).flatten(1).any(1)
    return prof.numpy(),pad.numpy()
def extract(out):
    fit=C.fit_source(); assert fit.sha(C.R.PARENT)==C.X_SHA
    state=fit.load_state(torch,C.R.PARENT); prefix='backbone.backbone.stem.convs.'
    base=fit.cfg_variant('X','cpu').model.backbone.backbone.stem.convs[:2]
    base.load_state_dict({k:state[prefix+k] for k in base.state_dict()},strict=True)
    del state; base.eval().requires_grad_(False)
    groups=census.load('S')['scene_groups']
    A={Path(r['file_name']).stem for r in census.load('A')['images']}
    B={Path(r['file_name']).stem for r in census.load('B')['images']}
    assert len(A)==len(B)==700 and not A&B and not {groups[k] for k in A}&{groups[k] for k in B}
    scenes=sorted({str(groups[k]) for k in B},key=lambda s:h('46:scene:'+s))[:64]
    banks=[census.load(k) for k in 'FRD'];banks[0]=banks[0]['rows']
    assert all(set(b)==B for b in banks)
    pre=out/'shards';pre.mkdir(exist_ok=True)
    manifest={}; nd=0
    for im,rows in fit.data():
        name=Path(im['file_name']).stem
        if name not in B or str(groups[name]) not in scenes:continue
        idx=int(im['id']); sc=scenes.index(str(groups[name])); key=pre/(str(idx)+'.npz')
        if not key.is_file():
            selected=select(rows,np.concatenate([np.asarray(b[name]) for b in banks]))
            if selected:
                idxs,gt,bs=zip(*selected);gt=np.stack(gt);bs=np.stack(bs)
                im_tensor,_=fit.batch(torch,[(im,rows)],'cpu')
                with torch.no_grad():
                    f=base(im_tensor);assert list(f.shape)==[1,192,256,256]
                    z,pad=measure(f,torch.tensor(bs[:,1:5],dtype=f.dtype))
                signs=np.array([[(-1 if int(h(f'46:{name}:{gtj}:{edge}')[:8],16)%2 else 1) for edge in range(4)] for gtj in idxs])
                archive(key,z=z,pad=pad,gt=gt,p=bs,ids=np.array(idxs),sc=np.full(len(gt),sc),im=np.full(len(gt),idx),signs=signs)
            else: archive(key,empty=np.array([1]))
        with np.load(key,allow_pickle=False) as chk:
            if 'empty' not in chk: assert np.isfinite(chk['z']).all() and chk['z'].shape[1:]==(4,5,8)
        manifest[key.name]=sha(key);nd+=1
        if nd%25==0: print('sealed images',nd,flush=True)
    js(out/'manifest.json',dict(shards=manifest,scene_hash=[h(s) for s in scenes],parents={k:v[1] for k,v in census.P.items()},stem_weight=C.X_SHA,split='64 distinct B700 scene hashes; index modulo 5 determines cross-fit, A/B scene disjoint',code=sha(__file__)))
def diag_iou(a,b):
    aa=xywh(a);bb=xywh(b);u=np.maximum(np.minimum(aa[:,2:],bb[:,2:])-np.maximum(aa[:,:2],bb[:,:2]),0).prod(1)
    return u/np.maximum(a[:,2:].prod(1)+b[:,2:].prod(1)-u,1e-12)
def valid_delta(box,d):
    # Target encoded as dcx/w,dcy/h,dw/w,dh/h. No GT used in reconstruction.
    wh=np.tile(box[:,2:4],(1,2)); return np.c_[box[:,:2]+(d*wh)[:,:2],np.maximum(1e-8,box[:,2:]+(d*wh)[:,2:])]
def evaluate(out):
    ma=json.loads((out/'manifest.json').read_text()); parts=[]
    for fname,digest in ma['shards'].items():
        p=out/'shards'/fname;assert sha(p)==digest
        with np.load(p,allow_pickle=False) as z:
            if 'empty' not in z: parts.append({k:z[k] for k in z.files})
    a={k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
    orig=a['p'][:,1:5]; truth=a['gt'][:,1:5];cls=a['gt'][:,0];z=a['z']; sc=a['sc'];ds=np.tile(orig[:,2:4],(1,2))
    y=(truth-orig)/ds;px=ds*1024
    assert len(set(zip(a['im'],a['ids'])))==len(sc)
    # Primary: all four sides (160) + box (4); no class, score, GT or context identifiers in X.
    # Matched 40/component secondary: joint left/right or top/bottom with adjacent-normal averaging
    # (20 features per edge); single uses 40 full-resolution features from exactly one edge.
    def feature(arm,axis):
        if arm=='G':return orig
        if arm in ('T','M','S'):
            v=z if arm=='T' else abs(z) if arm=='M' else z*a['signs'][:,:,None,None]
            return np.c_[orig,v.reshape(len(z),-1)]
        if arm=='P':
            ids=[0,2] if axis in (0,2) else [1,3]
            v=z[:,ids].reshape(len(z),2,5,4,2).mean(-1)
        else: v=z[:,[2,0,3,1][axis]] # right->cx,left->cy,bottom->width,top->height per contract
        return np.c_[orig,v.reshape(len(z),-1)]
    dsmeta=dict(images=len(ma['shards']),objects=len(sc),contributing_scenes=len(set(sc)),border=int(a['pad'].sum()),classes={str(int(c)):int(sum(cls==c)) for c in set(cls)},folds=[])
    pred={};states={};arms=('G','T','M','S','P','K'); statep=out/'ridge-state.npz'
    for arm in arms:
        values=np.empty_like(y)
        for axis in range(4):
            feat=feature(arm,axis).astype('float64')
            for fold in range(5):
                test=sc%5==fold;tr=~test
                assert not set(sc[test])&set(sc[tr])
                mu=feat[tr].mean(0);std=np.maximum(feat[tr].std(0),1e-6)
                x=np.c_[np.ones(len(feat)),(feat-mu)/std]
                pen=np.eye(x.shape[1])*10;pen[0,0]=0
                w=np.linalg.solve(x[tr].T@x[tr]+pen,x[tr].T@y[tr,axis])
                values[test,axis]=x[test]@w
                k=f'{arm}_{axis}_{fold}';states[k+'_mu']=mu;states[k+'_std']=std;states[k+'_w']=w
        pred[arm]=values
    if not statep.is_file():archive(statep,**states)
    with np.load(statep,allow_pickle=False) as st:
        for arm in arms:
            for axis in range(4):
                f=feature(arm,axis).astype('float64')
                for fold in range(5):
                    k=f'{arm}_{axis}_{fold}';m=sc%5==fold
                    xx=np.c_[np.ones(m.sum()),(f[m]-st[k+'_mu'])/st[k+'_std']]
                    assert np.allclose(xx@st[k+'_w'],pred[arm][m,axis],rtol=0,atol=1e-12)
    def detail(mask):
        def ba(q,y,m):
            vals=[float(np.mean((q[b]>=0)==(y[b]>0))) for s in (False,True) if (b:=m&((y>0)==s)).any()]
            return float(np.mean(vals)) if len(vals)==2 else None
        ret={'n':int(mask.sum()),'g':int(len(set(sc[mask]))),'axes':['cx','cy','width','height'],'arms':{}}
        bi=diag_iou(orig,truth)
        for arm in ['native',*arms]:
            dh=np.zeros_like(y) if arm=='native' else pred[arm];ni=diag_iou(valid_delta(orig,dh),truth);ts=[.5,.75,.85,.90,.95]
            ret['arms'][arm]=dict(mae_pixels=(np.abs((dh-y)*px)[mask]).mean(0).tolist(),
              n_direction=((abs(y*px)>=.5)&mask[:,None]).sum(0).tolist(),
              balanced_sign=[ba(dh[:,j],y[:,j],mask&(abs(y[:,j]*px[:,j])>=.5)) for j in range(4)] if arm!='native' else None,
              iou_mean=float(ni[mask].mean()),crossings_vs_initial={str(t):[int(sum(mask&(ni>=t)&(bi<t))),int(sum(mask&(ni<t)&(bi>=t)))] for t in ts})
        return ret
    counts=Counter(sc); biggest=counts.most_common(1)[0][0];dsmeta['largest_by_n']=[int(biggest),int(counts[biggest])]
    for k in range(5): dsmeta['folds'].append(dict(scenes=len(set(sc[sc%5==k])),objects=int(sum(sc%5==k))))
    signedrel=np.abs((pred['M']-y)*px)-np.abs((pred['T']-y)*px)
    contributions={s:signedrel[sc==s].sum(0) for s in set(sc)}
    maxscene=[int(max(contributions,key=lambda s:contributions[s][j])) for j in range(4)]
    source=dict(scope='B700 OOF FRD boxes only, no H600/test; geometry on matched objects, not AP or new detections',data=dsmeta,all=detail(np.ones(len(y),bool)),no_padding=detail(~a['pad']),drop_largest_scene_by_count=detail(sc!=biggest),max_positive_scene_exclusion={str(j):{'scene_index':s,'T_minus_M_MAE_px':float((abs((pred['T']-y)*px)-abs((pred['M']-y)*px))[sc!=s,j].mean())} for j,s in enumerate(maxscene)},by_class={str(int(c)):detail(cls==c) for c in set(cls)},state_sha=sha(statep),ma_sha=sha(out/'manifest.json'),cuda_initialized=torch.cuda.is_initialized())
    archive(out/'oof-readouts.npz',**pred,gt=a['gt'],p=a['p'],image=a['im'],local_gt=a['ids'],sc=sc,padding=a['pad'])
    js(out/'result.json',source);print('scored',len(y),'targets in',len(set(sc)),'scenes',flush=True)
if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('phase',choices=['extract','evaluate']);cli.add_argument('out',type=Path);a=cli.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    s=time.monotonic();p=time.process_time();{'extract':extract,'evaluate':evaluate}[a.phase](a.out)
    print(json.dumps(dict(phase=a.phase,wall_s=time.monotonic()-s,cpu_s=time.process_time()-p,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,cuda_init=torch.cuda.is_initialized())),flush=True)
