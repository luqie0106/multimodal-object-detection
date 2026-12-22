"""Fresh process, sealed weights/readouts; feature-space equivariance and cold prediction checks."""
import sys
from probe import *
out=Path(sys.argv[1]); t=time.monotonic()
a=np.load(out/'oof-readouts.npz',allow_pickle=False);st=np.load(out/'ridge-state.npz',allow_pickle=False)
manifest=json.loads((out/'manifest.json').read_text());frozen={};keys=[]
for n,d in manifest['shards'].items():
    p=out/'shards'/n
    assert sha(p)==d
    with np.load(p,allow_pickle=False) as z:
        if 'empty' in z: continue
        for j,(iid,gid) in enumerate(zip(z['im'],z['ids'])): frozen[int(iid),int(gid)]=(z['z'][j],z['signs'][j])
xx=np.stack([frozen[int(i),int(j)][0] for i,j in zip(a['image'],a['local_gt'])])
sg=np.stack([frozen[int(i),int(j)][1] for i,j in zip(a['image'],a['local_gt'])]);sc=a['sc'];box=a['p'][:,1:5]
mx=0
for arm in ['G','T','S','M','P','K']:
    for axis in range(4):
        if arm=='G':x=box
        else:
            if arm in ('T','M','S'):v=xx if arm=='T' else (np.abs(xx) if arm=='M' else xx*sg[:,:,None,None])
            elif arm=='K':v=xx[:,[2,0,3,1][axis]]
            else:v=xx[:,[0,2] if axis in (0,2) else [1,3]].reshape(len(xx),2,5,4,2).mean(-1)
            x=np.c_[box,v.reshape(len(xx),-1)]
        for k in range(5):
            b=sc%5==k;key=f'{arm}_{axis}_{k}';z=(x[b]-st[key+'_mu'])/st[key+'_std']
            d=np.c_[np.ones(b.sum()),z]@st[key+'_w']
            mx=max(mx,float(np.max(np.abs(d-a[arm][b,axis]))))
assert mx<1e-12
# Real field input at the same 1024 shape; reflection is in the sampled feature lattice,
# not an assumption that flipping input RGB and rerunning the backbone is identical.
fit=C.fit_source();state=fit.load_state(torch,C.R.PARENT);prefix='backbone.backbone.stem.convs.'
stem=fit.cfg_variant('X','cpu').model.backbone.backbone.stem.convs[:2]
stem.load_state_dict({k:state[prefix+k] for k in stem.state_dict()},strict=True);del state
stem.eval().requires_grad_(False);image_id=int(a['image'][~a['padding']][0]);im,rows=next((i,r) for i,r in fit.data() if i['id']==image_id)
imx,_=fit.batch(torch,[(im,rows)],'cpu'); f=stem(imx);q=torch.tensor(box[(a['image']==image_id)&(~a['padding'])],dtype=f.dtype)
orig,_=measure(f,q);flipq=q.clone(); flipq[:,0]=(1021./1024)-q[:,0]
xf,_=measure(f.flip(-1),flipq);want=orig[:,[2,1,0,3]].copy()
want[:,[1,3]]=want[:,[1,3],::-1,:]
fliperr=float(abs(want-xf).max()); assert fliperr<.0002,(fliperr,)
# Absolute coordinates: synthetic translations/width changes only test the bijection.
dt=np.array([[2.,-3.,4.,5.],[-1.,3.,-1.,-4.]])
def from_edges(d):return np.stack(((d[:,0]+d[:,2])/2,(d[:,1]+d[:,3])/2,d[:,2]-d[:,0],d[:,3]-d[:,1]),axis=1)
def to_edges(d):return np.c_[d[:,:2]-d[:,2:]/2,d[:,:2]+d[:,2:]/2]
assert np.array_equal(to_edges(from_edges(dt)),dt)
flip_dt=dt[:,[2,1,0,3]]*[-1,1,-1,1]; assert np.array_equal(from_edges(flip_dt),from_edges(dt)*[-1,1,1,1])
res=dict(cold_read_model_array_count=len(st.files),model_state_sha256=sha(out/'ridge-state.npz'),raw_readout_sha256=sha(out/'oof-readouts.npz'),unique_targets=len(frozen),fold_predictions_checked=int(len(box)*6*4),prediction_max_abs_diff=mx,real_valid_rois=int(len(q)),feature_lattice_flip_max_abs=fliperr,edge_transform_check=True,cuda_initialized=torch.cuda.is_initialized(),elapsed_wall_s=time.monotonic()-t)
js(out/'verify.json',res);print(json.dumps(res,allow_nan=False))
