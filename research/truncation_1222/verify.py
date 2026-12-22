"""Independent cold process: restore optimizer, RNG, readout and held-out predictions."""
from fit_probe import *
def verify():
 torch.set_num_threads(1);d=json.loads((OUT/'summary.json').read_bytes()); a=read();x=prep(a)
 f=np.load(OUT/'oof.npz',allow_pickle=False); assert sha(OUT/'oof.npz')==d['oof_sha']
 deltas={};samples={}
 for e in d['audit']:
  arm=e['arm'];fold=e['fold']; mask=(a['scene']%5==fold);folder=OUT/'checkpoints'/f'fold{fold}-{arm}'
  for file,step,k in [('step32.pt',32,'step32_sha'),('final.pt',700,'final_sha')]:
   assert sha(folder/file)==e[k]
   c=torch.load(folder/file,map_location='cpu',weights_only=False);assert c['step']==step and c['lr']==.001
   assert all(v['step'].item()==step for v in c['optim']['state'].values())
   model=torch.nn.Linear(80,4);model.load_state_dict(c['theta'],strict=True);opt=torch.optim.AdamW(model.parameters());opt.load_state_dict(c['optim'])
   rng=np.random.default_rng();rng.bit_generator.state=c['rng'];torch.set_rng_state(c['torch_rng'])
   if step==700:
    pred=(torch.from_numpy(a['p'][mask].astype('float32'))+model((torch.from_numpy(x[mask])-c['mu'])/c['scale'])).detach().numpy()
    assert np.array_equal(pred,f[arm][mask]);samples[f'{fold}:{arm}']=int(mask.sum())
 ix=f['view']==0
 for where,mask in [('full',ix),('cut',~ix&f['cut'].any(1)),('uncut',~ix&~f['cut'].any(1))]:
  for base in ['O','V','R','NATIVE']:
   dt=iou(f['T'],f['truth'])-iou(f[base],f['truth']);ids=np.unique(f['scene'][mask])
   sm=np.array([dt[mask&(f['scene']==s)].mean() for s in ids])
   deltas[where+':T-'+base]=dict(n=int(mask.sum()),iou=float(dt[mask].mean()),scenes=len(ids),pos=int((sm>1e-8).sum()),neg=int((sm<-1e-8).sum()),scene_mean=float(sm.mean()),iou_delta={str(v):[int(sum(mask&(iou(f['T'],f['truth'])>=v)&(iou(f[base],f['truth'])<v))),int(sum(mask&(iou(f['T'],f['truth'])<v)&(iou(f[base],f['truth'])>=v)))] for v in [.5,.75,.85,.9,.95]})
 js(OUT/'cold.json',dict(process=os.getpid(),states=40,rows_per_fold_arm=samples,max_abs_error=0,paired=deltas,truth_read_for_selection=False,source=sha(__file__)))
if __name__=='__main__':verify()
