"""One CF-MRC Stage-1 arm. Train continuously to Final, then export. No holdout selection."""
import gzip
from cf import *
from formal_loop import atomic_torch_save
from ecdet_adapter import native_to_rows
ARM=sys.argv[1]
PART='A350dp' if ARM=='realA' else 'H0'
SEED=20261217 if ARM=='real2' else 20261216
G0=read(D/'g0-472447.json')
assert ARM in ('real','rgb','real2','realA')
N=168
def disk():
    return sum(p.stat().st_size for p in D.iterdir() if p.is_file())

class Record:
    def __init__(self,net,criterion):
        self.net=net;self.start=time.monotonic()
        if ARM in ('real','realA'):
            self.crit=copy.deepcopy(criterion).train()
            net.observe=self.reference
    def begin(self,e):
        self.epoch=e;self.ref=[]
    @torch.no_grad()
    def reference(self,f,targets):
        # Same RGB features, same augmented targets and DN random numbers. No RNG
        # progression, no refitter, no gradient or base-state mutation.
        p=self.net.base
        with torch.random.fork_rng(devices=[0]):
            proj=[layer(F.interpolate(f,scale_factor=2**(1-i),mode='bilinear',align_corners=False)) for i,layer in enumerate(p.backbone.projector)]
            out=p.decoder(p.encoder(proj),targets)
            i=len(self.ref)
            with torch.autocast('cuda',enabled=False):
                self.ref.append(sum(self.crit(out,targets,epoch=self.epoch,step=i,global_step=self.epoch*N+i,epoch_step=N).values()).detach())
    def end(self,loss,ema,opt):
        e=self.epoch+1
        assert ema.updates==e*N
        base=None
        if ARM in ('real','realA'):
            assert len(self.ref)==N
            base=float(torch.stack(self.ref).double().mean())
            assert math.isfinite(base)
        report=dict(epoch=e,loss=loss,paired_FA=base,ref_minus_branch=None if base is None else base-loss,updates=ema.updates,
            lr_end=lr(ema.updates,30*N),elapsed=time.monotonic()-self.start,cgroup_cpu_s=cpu(),
            reserve_peak=torch.cuda.max_memory_reserved(),disk=disk())
        if e==1 or e%5==0:
            obj=dict(branch=self.net.branch.state_dict(),ema=ema.state_dict(),source=os.environ['SRC'],
                 FA=FASHA,epoch=e,arm=ARM,seed=SEED,annotation_sha=read(D/'freeze-dp.json')[PART]['ann_sha'])
            if e!=30:
                obj.update(optimizer=opt.state_dict(),rng=(random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state()))
            assert disk()+70*2**20 < 2**29
            atomic_torch_save(obj,D/f'{ARM}.pth',torch)
        with (D/f'{ARM}.jsonl').open('a') as h:h.write(json.dumps(report,allow_nan=False)+'\n')
        print('progress',report,flush=True)

@torch.no_grad()
def export(net,c,fr):
    part='B' if ARM in ('real','realA') else 'H1'
    loader=cfg(part,False)
    imgs=read((C if part=='B' else D)/(part+'.json'))['images']
    dims={x['id']:(Path(x['file_name']).stem,x['width'],x['height']) for x in imgs}
    post=c.postprocessor.eval().cuda();streams=[{},{}];rho={};net.eval()
    for x,y in loader:
        s,w,h=dims[int(y[0]['image_id'].item())]
        assert s not in rho
        image=x.cuda();sz=torch.tensor([[w,h]],device='cuda',dtype=torch.float32)
        for k in (0,1):
            net.zero=bool(k)
            with torch.autocast('cuda',dtype=torch.bfloat16):out=net(image)
            result=post({name:out[name].float() for name in ['pred_logits','pred_boxes']},sz)[0]
            streams[k][s]=[v for v in native_to_rows(result,w,h) if v[5]>=.001]
            if k==0:rho[s]=float(net.rho)
        check_time()
    assert len(dims)==len(rho)==(700 if part=='B' else fr['H1']['images'])
    records={}
    for label,bank in zip(['native','black'],streams):
        dst=D/f'{ARM}-{label}.json.gz'
        assert disk()+50*2**20<2**29
        with gzip.open(dst.with_suffix('.tmp'),'wt',compresslevel=1) as f:
            json.dump(bank,f,allow_nan=False,separators=(',',':'))
        dst.with_suffix('.tmp').replace(dst)
        records[label]=dict(path=str(dst),sha=sha(dst),images=len(bank),rows=sum(map(len,bank.values())))
    write(f'{ARM}-rho.json',rho)
    return records

if __name__=='__main__':
    t=time.monotonic()
    assert G0['parent_unchanged'] and G0['updates']==20 and G0['g0_gpu_cost_pass']
    assert read(D/'admission.json')['approved']
    p,c,fr=start();seed(SEED)
    net=Wrapped(p,ARM=='rgb')
    train=cfg(PART,True);criterion=c.criterion.cuda();n=fr[PART]['steps']
    assert len(train)==N and n==N*30 and train.drop_last
    receipt=dict(source=os.environ['SRC'],FA=FASHA,arm=ARM,split=PART,seed=SEED,init_hash=state(net.branch.named_parameters()))
    if ARM=='rgb':
        assert receipt['init_hash']==read(D/'real-done.json')['init_hash']
    ck=D/f'{ARM}.pth'
    if not ck.exists():
        rec=Record(net,criterion);seed(SEED)
        ema=run_native(net,criterion,train,n,record=rec)
        assert ema.updates==n
        assert state(p.named_parameters())==G0['param_sha'] and state(p.named_buffers())==G0['buffer_sha']
    # A downstream-only recovery reuses the exact final checkpoint, never Best.
    saved=torch.load(ck,map_location='cpu',weights_only=False)
    assert saved['arm']==ARM and saved['FA']==FASHA and saved['epoch']==30 and saved['ema']['updates']==n
    net.branch.load_state_dict(saved['ema']['module'],strict=True)
    receipt.update(checkpoint=str(ck),sha=sha(ck),updates=n,epoch=30,train_elapsed=time.monotonic()-t)
    receipt['exports']=export(net,c,fr)
    receipt.update(train_export_wall=time.monotonic()-t,peak_reserved=torch.cuda.max_memory_reserved(),cumulative_service_cpu=cpu(),disk=disk())
    write(f'{ARM}-done.json',receipt)
    print('train+export',receipt,flush=True)
