"""Full/crop shared linear visual readout; O, V, R and T paired from zero residual.
Strictly Train1400. No E05/production claims. Same row order, batch count, parameter count."""
from extract import *
import torch.nn.functional as NF
from collections import Counter
def iou(a,b):
    intr=(np.minimum(a[:,2:],b[:,2:])-np.maximum(a[:,:2],b[:,:2])).clip(0).prod(1)
    return intr/np.maximum(1e-12,np.maximum(0,a[:,2:]-a[:,:2]).prod(1)+np.maximum(0,b[:,2:]-b[:,:2]).prod(1)-intr)
def state(path,theta,opt,step,rng,mu,scale,lr):
    tmp=path.with_suffix('.tmp')
    with open(tmp,'wb') as f:
        torch.save(dict(theta=theta.state_dict(),optim=opt.state_dict(),step=step,rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),scale=scale,mu=mu,lr=lr),f);f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)
def read():
    manifest=json.loads((OUT/'features.json').read_text());parts=[]
    for fn,ch in manifest['sha'].items():
        p=SH/fn;assert sha(p)==ch
        with np.load(p) as f:parts.append({k:f[k] for k in f.files})
    a={k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
    return a
def prep(a):
    p=a['p'];w=np.maximum(p[:,2:]-p[:,:2],1e-6)
    # All inputs available in crop-only forward: no full labels, crop identity, parent proposal outside crop.
    x=np.c_[p,w,np.log(w),a['features']].astype('float32')
    return x
def score(y,t,cut,m,view,win,prior):
    """Mean edge error in original 1024 input px, side signed orientation. Full GT evaluation only."""
    if not m.any():return {'n':0}
    ext=np.tile(win[:,2:]-win[:,:2],(1,2));d=(y-t)*ext*1024
    d=d*np.array([1,1,-1,-1]) # positive inward
    bad=(y[:,2:]<=y[:,:2]).any(1)
    ii=iou(y,t);wwt=ext[...,:2]*1024
    out=dict(n=int(m.sum()),iou=float(ii[m].mean()),invalid=int(sum(bad&m)),widths_px=float(np.median((y[:,2]-y[:,0])[m]*wwt[m,0])),iou_cross={})
    init=iou(prior,t)
    for bar in [.5,.75,.85,.90,.95]:out['iou_cross'][str(bar)]=[int(sum(m&(ii>=bar)&(init<bar))),int(sum(m&(ii<bar)&(init>=bar)))]
    for name,mask in [('cut',cut&m[:,None]),('uncut',~cut&m[:,None])]:
        if mask.any():
            e=d[mask];out[name]=dict(n=int(mask.sum()),inward_px=float(e.mean()),mae_px=float(abs(e).mean()),outward_excess_px=float(np.maximum(-e,0).mean()),p95_abs_px=float(np.quantile(abs(e),.95)))
    return out
def compute():
    t=time.monotonic();t0=time.process_time();a=read();sc=a['scene'];view=a['view'];p=a['p'];tr=a['gt'];v=a['vis'];cut=a['cut'];key=a['key'];im=a['image'];x=prep(a)
    w=np.tile(a['window'][:,2:]-a['window'][:,:2],(1,2));orig=p*w+np.tile(a['window'][:,:2],(1,2))
    size=np.sqrt(np.prod(v[:,2:]-v[:,:2],axis=1))*1024
    bins=np.searchsorted([32.,96.],size)
    full=view==0; crop=~full
    assert not cut[full].any() and (cut[crop].sum(1)>=2).any()
    assert np.all(tr[full]>=-1e-6) and np.all(tr[full]<=1+1e-6)
    # Ordinary full-image path, same shared head; only auxiliary supervisory target differs.
    arms=['O','V','R','T'];rows={k:np.zeros_like(tr) for k in arms};audit=[];st=OUT/'checkpoints';st.mkdir(exist_ok=True)
    for fold in range(5):
        train=sc%5!=fold;test=~train
        assert not set(sc[train])&set(sc[test]);local=np.flatnonzero(train&crop);whole=np.flatnonzero(train&full)
        per=np.zeros_like(cut);real=np.zeros_like(cut);rng=np.random.default_rng(46+fold)
        for side in range(4):
            for cid in range(12):
                for b in range(3):
                    j=np.flatnonzero(train&crop&(a['cls']==cid)&(bins==b))
                    if j.size<2 or len(set(cut[j,side]))<2:continue
                    real[j,side]=cut[j,side];per[j,side]=rng.permutation(cut[j,side])
        assert np.array_equal(per.sum(0),real.sum(0))
        def prob(ids):
            # Square-root inverse-frequency weights within class × visible size; identical draws all arms.
            freq=Counter(zip(a['cls'][ids],bins[ids]))
            w=np.array([freq[i]**-.5 for i in zip(a['cls'][ids],bins[ids])]);return w/w.sum()
        pr0=prob(whole);pr1=prob(local)
        mu=x[train].mean(0); scale=np.maximum(x[train].std(0),1e-4)
        z=torch.tensor((x-mu)/scale);pp=torch.tensor(p,dtype=torch.float32);tt=torch.tensor(tr,dtype=torch.float32);vv=torch.tensor(v,dtype=torch.float32)
        # Readout residual in physical normalized local-window units. No crop clipping or true-size input.
        # Window corner outside <0/>1 is permitted; decode as arithmetic, invalid boxes reported unchanged.
        for arm in arms:
            f=st/f'fold{fold}-{arm}'; f.mkdir(exist_ok=True)
            rng=np.random.default_rng(4600+fold);torch.manual_seed(46)
            net=torch.nn.Linear(x.shape[1],4);net.weight.data.zero_();net.bias.data.zero_()
            lr=.001;opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.01)
            used=real if arm=='T' else per if arm=='R' else np.zeros_like(cut)
            used=torch.from_numpy(used);shape=(0,);g32=None
            def step(k):
                fi=rng.choice(whole,64,replace=True,p=pr0);ci=rng.choice(local,64,replace=True,p=pr1)
                # Normalized Smooth L1 keeps the same physical edge units across arms.
                yf=pp[fi]+net(z[fi]);yc=pp[ci]+net(z[ci])
                e=yc-vv[ci];inward=e*torch.tensor([1,1,-1,-1.])
                e=torch.where(used[ci],NF.relu(inward),e)
                l0=NF.smooth_l1_loss(yf,tt[fi],beta=1/32)
                l1=NF.smooth_l1_loss(e,torch.zeros_like(e),beta=1/32)
                loss=l0+(0 if arm=='O' else .1)*l1
                opt.zero_grad(set_to_none=True);loss.backward()
                norm=float(torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True));opt.step()
                return norm,fi,ci
            ck=f/'step32.pt';final=f/'final.pt'
            if final.is_file():
                cp=torch.load(final,map_location='cpu',weights_only=False);assert cp['step']==700
                net.load_state_dict(cp['theta']);opt.load_state_dict(cp['optim']); resumed_final=True
            else:
                start=0
                if ck.is_file():
                    cp=torch.load(ck,map_location='cpu',weights_only=False);assert cp['step']==32
                    opt.load_state_dict(cp['optim']);net.load_state_dict(cp['theta']);rng.bit_generator.state=cp['rng'];torch.set_rng_state(cp['torch_rng']);start=32
                for k in range(start,700):
                    norm,fi,ci=step(k)
                    if k==31:
                        assert norm>0 and float(net.weight.detach().abs().max())>0
                        state(ck,net,opt,32,rng,torch.from_numpy(mu),torch.from_numpy(scale),lr)
                        # Verify next update matches after independently recreating both stateful objects.
                        cp=torch.load(ck,map_location='cpu',weights_only=False)
                        n1,fa,ca=step(32);probe={k:v.detach().clone() for k,v in net.state_dict().items()}
                        net=torch.nn.Linear(x.shape[1],4);net.load_state_dict(cp['theta']);opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.01);opt.load_state_dict(cp['optim']);rng.bit_generator.state=cp['rng'];torch.set_rng_state(cp['torch_rng']);n2,fb,cb=step(32)
                        assert np.array_equal(fa,fb) and np.array_equal(ca,cb) and n1==n2 and all(torch.equal(probe[k],v) for k,v in net.state_dict().items())
                        # Restore exact pre-step-33 and let next loop do it once for the formal 700 updates.
                        cp=torch.load(ck,map_location='cpu',weights_only=False);net.load_state_dict(cp['theta']);opt.load_state_dict(cp['optim']);rng.bit_generator.state=cp['rng'];torch.set_rng_state(cp['torch_rng'])
                state(final,net,opt,700,rng,torch.from_numpy(mu),torch.from_numpy(scale),lr);resumed_final=False
            rebuilt=torch.nn.Linear(x.shape[1],4);cp=torch.load(final,map_location='cpu',weights_only=False);rebuilt.load_state_dict(cp['theta'])
            with torch.no_grad():
                pred=pp[test]+rebuilt(z[test]);assert torch.isfinite(pred).all()
                rows[arm][test]=pred.numpy()
            audit.append(dict(fold=fold,arm=arm,params=sum(q.numel() for q in net.parameters()),train_scenes=len(set(sc[train])),heldout_scenes=len(set(sc[test])),whole=int(len(whole)),local=int(len(local)),true_cut_edges=int(cut[local].sum()),exchangeable_edges=int(real.sum()),changed_masks=int(np.count_nonzero(real!=per)),final_sha=sha(final),step32_sha=sha(ck),resumed_previous_final=resumed_final))
    rows['NATIVE']=p; res={}
    for n,yy in rows.items():
        res[n]={}
        for key,m in {'full':full,'crop_all':crop,'crop_cut':crop&cut.any(1),'crop_not_cut':crop&~cut.any(1),'two_plus_cut':crop&(cut.sum(1)>=2)}.items():
            res[n][key]=score(yy,tr,cut,m,view,a['window'],p)
        # Same GT in two different windows, one clipped and one not or both clipped.
        boxes=(yy*w+np.tile(a['window'][:,:2],(1,2)))*1024
        spread=[]; pairs=0
        for obj in set(zip(im[crop].tolist(),a['key'][crop].tolist())):
            m=np.flatnonzero(crop&(im==obj[0])&(a['key']==obj[1]))
            dif=[np.abs(boxes[j]-boxes[k]).mean() for u,j in enumerate(m) for k in m[:u] if cut[j].any() or cut[k].any()]
            if dif:spread.append(np.mean(dif));pairs+=len(dif)
        res[n]['cross_window']={'objects':len(spread),'pairs':pairs,'mean_abs_px_per_object':float(np.mean(spread))}
    xx=OUT/'oof.npz';put(xx,**rows,image=im,scene=sc,owner=a['key'],view=view,truth=tr,cut=cut,window=a['window'],prior=p,cls=a['cls'])
    jj=dict(samples=dict(images=len(set(im)),scenes=len(set(sc)),unique_gt=int(full.sum()),local_rows=int(crop.sum()),local_cut_rows=int((crop&cut.any(1)).sum()),local_cut_edges=int(cut[crop].sum()),cut_positions=cut[crop].sum(0).tolist(),classes_on_cut=dict(Counter(map(str,a['cls'][crop&cut.any(1)])))),r=res,audit=audit,wall_s=time.monotonic()-t,cpu_s=time.process_time()-t0,max_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,oof_sha=sha(xx),feature_manifest_sha=sha(OUT/'features.json'))
    js(OUT/'summary.json',jj);print('done',jj['samples'],flush=True)
if __name__=='__main__':
    torch.set_num_threads(1);compute()
