"""R20 A700 only. Native R28 and RF Linux training; validation is endpoint-only."""
from assets import *
import time, math, inspect, textwrap
import torch
from r11_deim_runtime import tracked_schedule, epoch_function, capture_rng, restore_rng
from e05_competition_eval import CLASSES
from r4b_collect_candidates import save_candidates

torch.set_num_threads(2)
D=DIR/'D'
R=DIR/'R'
CLOCK=time.monotonic

def snapshot(model):
    return torch.cat([p.detach().reshape(-1)[:32].float().cpu() for n,p in model.named_parameters()
                      if p.numel()>0 and ('decoder' in n or 'class_embed' in n)])

class Admission:
    def __init__(self,out,model,epochs,n,cap):
        self.out=out; self.epochs=epochs; self.n=n; self.cap=min(cap,int(os.environ['LGF_TRAIN_CAP']))
        self.start=snapshot(model);self.tim={0:CLOCK()}

    def record(self,i,model,ema,steps,updates,loss):
        if i not in (20,32,160): return
        torch.cuda.synchronize()
        self.tim[i]=CLOCK()
        if i!=160:return
        t=self.tim; duration=t[160]-t[0]; steady=(t[160]-t[32])/128
        cost=duration+steady*(self.epochs*self.n-160)*1.04+3*self.epochs
        live=float((snapshot(model)-self.start).abs().max())
        averaged=float((snapshot(ema)-self.start).abs().max())
        check=dict(microbatches=i,boundaries=20,actual_steps=steps,ema_updates=updates,loss=loss,
                   param_delta_max_sample=live,ema_delta_max_sample=averaged,
                   seconds_first20_micro=t[20]-t[0],seconds_160=duration,steady_seconds_per_micro=steady,
                   expected_train_s=cost,cap_s=self.cap,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
        check['passed']=bool(steps==updates and steps>0 and math.isfinite(loss) and live>0 and averaged>0 and cost<=self.cap)
        write(self.out/'admission.json',check);print('ADMISSION',check,flush=True)
        if not check['passed']: raise RuntimeError('Training admission failed; see admission.json')

def fp32(v):
    if torch.is_tensor(v):return v.float() if v.is_floating_point() else v
    if isinstance(v,dict):return {k:fp32(z) for k,z in v.items()}
    if isinstance(v,(tuple,list)):return type(v)(fp32(z) for z in v)
    return v

def deim_config():
    import r28_deimv2 as d
    p=read(ROOT/'mmd_r28_deimv2_x.json')
    p.update(training_images=700,validation_images=700,data_root=str(DIR/'deimdata'),
             id='D_A',selection='continuous e100 EMA',precision='BF16 forward, FP32 loss')
    d.base.runtime(p)
    d.base.prepared=lambda path:dict(dataset=str(RGB.parent))
    D.mkdir(exist_ok=True)
    assert sha(ROOT/p['initialization']['path'])==p['initialization']['sha256']
    cfg=d.configuration(p,D,True)
    return d,p,cfg

def deim():
    d,p,cfg=deim_config()
    from engine.solver._solver import BaseSolver
    from engine.solver import det_engine
    from engine.optim.lr_scheduler import FlatCosineLRScheduler
    from engine.misc import dist_utils
    from r12_deim_transforms import configure_workers
    dist_utils.setup_seed(0)
    last=D/'last.pth'; cfg.resume=None
    cfg.tuning=str(ROOT/p['initialization']['path']) if not last.exists() else None
    class Solver(BaseSolver):
        def load_tuning_state(self,path):
            self.transfer=d.transfer(self.model,path)
    sol=Solver(cfg);sol.train();configure_workers(cfg)
    sol.scaler=torch.amp.GradScaler('cuda',enabled=False)
    loader=sol.train_dataloader
    assert len(loader)==350 and set(loader.dataset.ids)=={im['id'] for im in read(A)['images']}
    sol.lr_scheduler=tracked_schedule(FlatCosineLRScheduler)(sol.optimizer,lr_gamma=cfg.lr_gamma,iter_per_epoch=350,
        total_epochs=100,warmup_iter=1050,flat_epochs=50,no_aug_epochs=8)
    if last.exists():
        state=torch.load(last,map_location='cpu',weights_only=False)
        assert state['recipe']==p
        sol.load_state_dict(state);restore_rng(state['rng'])
        assert sol.lr_scheduler.last_iter==350*(sol.last_epoch+1)-1
        assert sol.ema.updates==44*(sol.last_epoch+1)
        assert [g['lr'] for g in sol.optimizer.param_groups]==[g['lr'] for g in state['optimizer']['param_groups']]
        del state
    else:
        write(D/'init.json',dict(recipe=p,transfer=sol.transfer,raw_ema_sample_equal=torch.equal(snapshot(sol.model),snapshot(sol.ema.module)),
                                initial_lrs=sol.lr_scheduler.base_lrs))
        assert read(D/'init.json')['raw_ema_sample_equal']
    # Retain the pinned upstream accumulation/optimizer/EMA/scheduler path. No edits to the shared engine.
    _,src=epoch_function(det_engine)
    src=src.replace('cache_enabled=True','cache_enabled=True, dtype=torch.bfloat16')
    src=src.replace('loss_dict = criterion(outputs, targets, **metas)','loss_dict = criterion(fp32(outputs), targets, **metas)')
    src=src.replace('scaler.scale(loss).backward()', 'if not torch.isfinite(loss): raise FloatingPointError("loss")\n            scaler.scale(loss).backward()')
    src=src.replace('clip_grad_norm_(model.parameters(), max_norm)','clip_grad_norm_(model.parameters(), max_norm,error_if_nonfinite=True)')
    src=src.replace('metric_logger.update(loss=loss_value, **loss_dict_reduced)',
                    'metric_logger.update(loss=loss_value, **loss_dict_reduced)\n        monitor(i+1,loss_value.item())')
    assert all(t in src for t in ('dtype=torch.bfloat16','criterion(fp32','error_if_nonfinite','monitor(i+1'))
    (D/'epoch_effective.py').write_text(src)
    # Native loss sanitizes any unexpected NaN; fail before it could conceal a bad update.
    crit=sol.criterion
    fn=type(crit).forward
    checked=textwrap.dedent(inspect.getsource(fn))
    old='losses = {k:torch.nan_to_num(v, nan=0.0) for k, v in losses.items()}'
    assert old in checked
    checked=checked.replace(old,'if not torch.isfinite(torch.stack([v.sum() for v in losses.values()])).all(): raise FloatingPointError("nonfinite criterion")')
    scope=dict(fn.__globals__);exec(compile(checked,'<R20 strict loss>','exec'),scope)
    type(crit).forward=scope['forward']
    assert cfg.clip_max_norm>0
    steps=sol.ema.updates
    def step(*args):
        nonlocal steps
        steps+=1
    sol.optimizer.register_step_post_hook(step)
    def monitor(i,loss):
        if epoch==0: probe.record(i,sol.model,sol.ema.module,steps,sol.ema.updates,float(loss))
    scope=dict(det_engine.__dict__,monitor=monitor,fp32=fp32)
    exec(compile(src,'<R28 BF16>','exec'),scope)
    for epoch in range(sol.last_epoch+1,100):
        t=CLOCK();loader.set_epoch(epoch)
        if not epoch:probe=Admission(D,sol.model,100,350,16200)
        metrics=scope['train_one_epoch'](True,sol.lr_scheduler,sol.model,crit,loader,sol.optimizer,sol.device,epoch,
                     max_norm=cfg.clip_max_norm,print_freq=100,ema=sol.ema,scaler=sol.scaler,accumulate=8)
        sol.last_epoch=epoch
        assert sol.ema.updates==steps==44*(epoch+1)
        s=sol.state_dict(); s.update(recipe=p,rng=capture_rng())
        assert max(int(v['step']) for v in s['optimizer']['state'].values())==steps
        tmp=last.with_suffix('.tmp');torch.save(s,tmp);tmp.replace(last);del s
        status=dict(epoch=epoch+1,steps=steps,ema=sol.ema.updates,micro=sol.lr_scheduler.last_iter+1,
            loss=metrics['loss'],lrs=[g['lr'] for g in sol.optimizer.param_groups],
            seconds=CLOCK()-t,peak_mib=torch.cuda.max_memory_reserved()/2**20)
        with (D/'curve.jsonl').open('a') as f:print(json.dumps(status,allow_nan=False),file=f)
        print('TRAIN',status,flush=True)
    write(D/'complete.json',dict(epochs=100,optimizer=steps,ema=sol.ema.updates,checkpoint=str(last),sha=sha(last)))

def export_deim():
    from r7_rtdetr import candidate_box
    from r26_native import NativeCapture, distribution_stats
    d,p,cfg=deim_config()
    from engine.core import YAMLConfig
    from r12_deim_transforms import initialize_worker
    check=read(D/'complete.json'); assert sha(D/'last.pth')==check['sha']
    ck=torch.load(D/'last.pth',map_location='cpu',weights_only=False)
    assert ck['ema']['updates']==4400 and ck['last_epoch']==99
    model=cfg.model; model.load_state_dict(ck['ema']['module'],strict=True);del ck
    model.cuda().eval()
    for name in 'BAH':
        if (D/f'{name}.json').exists():continue
        t=CLOCK()
        val=YAMLConfig(str(D/'effective_config.yml'))
        val.yaml_cfg['val_dataloader']['dataset']['ann_file']=str(SPLITS[name])
        loader=val.val_dataloader;loader.worker_init_fn=initialize_worker
        bank={}; aux={};images={r['id']:r for r in read(SPLITS[name])['images']}
        with torch.inference_mode(),NativeCapture(model) as capture:
            for samples,targets in loader:
                im=images[int(targets[0]['image_id'])];stem=Path(im['file_name']).stem
                W,H=im['width'],im['height']
                size=targets[0]['orig_size'][None].cuda();assert size.tolist()==[[W,H]]
                raw=model(samples.cuda());post=cfg.postprocessor(raw,size)[0]
                rows=[];keep=[]
                for j,(xy,lab,conf) in enumerate(zip(post['boxes'].tolist(),post['labels'].tolist(),post['scores'].tolist())):
                    row=candidate_box(lab,(xy[0]/W,xy[1]/H,xy[2]/W,xy[3]/H),conf)
                    if row is not None:rows.append(row);keep.append(j)
                bank[stem]=rows
                if name!='A':
                    v=capture.value
                    corners=v['corners'][0].reshape(-1,4,model.decoder.reg_max+1)
                    st=distribution_stats(corners,v['refs'][0],v['support'],model.decoder.reg_scale.item())
                    scores,flat=raw['pred_logits'].sigmoid().flatten().topk(300)
                    assert torch.equal(scores,post['scores']) and torch.equal(flat%12,post['labels'])
                    aux[stem]=torch.cat([st['std'],st['entropy']],1)[flat[keep]//12].cpu()
        if aux:torch.save(aux,D/f'{name}-edge.pt')
        publish(D,name,bank,t)

def publish(path,name,bank,t):
    assert set(bank)==image_set(SPLITS[name])
    dest=path/f'{name}.json.gz'; save_candidates(dest,bank)
    info=dict(images=len(bank),rows=sum(map(len,bank.values())),sha=sha(dest),seconds=CLOCK()-t,
              peak_mib=torch.cuda.max_memory_reserved()/2**20)
    write(path/f'{name}.json',info);print('EXPORT',name,info,flush=True)


def rf():
    from pytorch_lightning import seed_everything
    from rfdetr.config import RFDETRMediumConfig,TrainConfig
    from rfdetr.training import RFDETRModelModule,RFDETRDataModule,build_trainer
    from rfdetr.training.callbacks.best_model import BestModelCallback
    from importlib.metadata import version
    from runtime import Evidence, install, counters
    assert version('rfdetr')=='1.12.1'
    seed_everything(0,workers=True)
    p=read(ROOT/'mmd_r12_rfdetr.json'); opts=p['train']; opts['checkpoint_interval']=25
    pre=p['weights']['RFDETRMedium'];wt=ROOT/'weights/pretrained/rfdetr'/pre['filename']
    assert sha(wt,'md5')==pre['md5'] and opts['lr_encoder']==.00015 and opts['epochs']==100
    R.mkdir(exist_ok=True)
    recipe=dict(name='R_A',weight_md5=pre['md5'],schedule=opts,train_sha=sha(A),stop=50)
    mc=RFDETRMediumConfig(num_classes=12,resolution=1024,gradient_checkpointing=True,
                          pretrain_weights=str(wt),device='cuda')
    tc=TrainConfig(**opts,dataset_dir=str(DIR/'rfdata/B'),output_dir=str(R),batch_size=2,
                   grad_accum_steps=8,class_names=list(CLASSES))
    trace=[]
    native=torch.nn.Module.load_state_dict
    def record(self,state,*args,**kwargs):
        result=native(self,state,*args,**kwargs)
        if 'class_embed.bias' in state:
            trace.append(dict(tensors=len(state),source_head=len(state['class_embed.bias']),
                              missing=result.missing_keys,unexpected=result.unexpected_keys))
        return result
    torch.nn.Module.load_state_dict=record
    try: module=RFDETRModelModule(mc,tc)
    finally: torch.nn.Module.load_state_dict=native
    data=RFDETRDataModule(mc,tc)
    write(R/'effective_config.json',dict(model=mc.model_dump(mode='json'),train=tc.model_dump(mode='json'),
                      recipe=recipe,init=trace,head=len(module.model.class_embed.bias)))
    assert trace and len(module.model.class_embed.bias)==13
    for t in trace:
        if set(t['missing'])-{'_kp_active_mask'} or t['unexpected']:raise RuntimeError(t)  # deterministic schema; rfdetr weights.py:195
    if len(sys.argv)>1 and sys.argv[1]=='R-cpu':
        print(trace);return
    class FoldRF(Evidence):
        def on_train_start(self,tr,m):
            super().on_train_start(tr,m)
            assert tr.max_epochs==100 and tr.estimated_stepping_batches==4400 and tr.num_training_batches==352
            assert set(data._dataset_train.ids)=={im['id'] for im in read(A)['images']}
            assert tr.precision_plugin.scaler is not None and tr.accumulate_grad_batches==8
            write(R/'schedule.json',dict(max_epochs=100,total_boundaries=4400,stop=50,stop_boundary=2200,micro_epoch=352))
            if not self.restored:self.probe=Admission(R,m,50,352,10800)
        def on_train_batch_start(self,tr,m,batch,idx):
            super().on_train_batch_start(tr,m,batch,idx)
            if tr.current_epoch==0 and idx in (20,32,160):
                c=counters(tr,self.ema)
                self.probe.record(idx,m,self.ema._average_model.module,c['successful_optimizer_updates'],
                                  c['ema_updates'],self.epoch_loss/self.batches)
        def on_before_backward(self,tr,m,loss):
            if not torch.isfinite(loss).all():raise FloatingPointError('RF loss')
        def on_train_epoch_end(self,tr,m):
            super().on_train_epoch_end(tr,m)
            if tr.current_epoch==49:tr.should_stop=True
    last=R/'last.ckpt'
    restore=last if last.exists() else None
    cb=FoldRF(R,recipe,restored=restore)
    tr=build_trainer(tc,mc,accelerator='gpu',devices=1,extra_callbacks=[cb],num_sanity_val_steps=0,limit_val_batches=0)
    tr.callbacks=[v for v in tr.callbacks if not isinstance(v,BestModelCallback)]
    install(tr)
    if restore is None or torch.load(last,map_location='cpu',weights_only=False)['epoch']<49:
        tr.fit(module,data,ckpt_path=str(restore) if restore else None)
    ck=torch.load(last,map_location='cpu',weights_only=False)
    assert ck['epoch']==49 and ck['rf_counts']['accumulation_boundaries']==2200 and ck['rf_recipe']==recipe
    write(R/'complete.json',dict(epochs=50,schedule_epochs=100,counts=ck['rf_counts'],checkpoint=str(last),
                                  sha=sha(last),peak_mib=torch.cuda.max_memory_reserved()/2**20))

def export_rf():
    from rfdetr.config import RFDETRMediumConfig,TrainConfig
    from rfdetr.training import RFDETRModelModule,RFDETRDataModule
    from r12_rf_export_recovery import convert_detections
    from types import SimpleNamespace
    cfg=read(R/'effective_config.json')
    mc=RFDETRMediumConfig(**cfg['model']);mc.pretrain_weights=None
    module=RFDETRModelModule(mc,TrainConfig(**cfg['train']),load_encoder_weights=False)
    assert sha(R/'last.ckpt')==read(R/'complete.json')['sha']
    ck=torch.load(R/'last.ckpt',map_location='cpu',weights_only=False)
    assert ck['epoch']==49 and ck['rf_recipe']==cfg['recipe']
    ema=next(v['average_model_state_dict'] for v in ck['callbacks'].values() if 'average_model_state_dict' in v)
    module.model.load_state_dict({k.removeprefix('module.model.'):v for k,v in ema.items() if k.startswith('module.model.')},strict=True)
    module.model.cuda().eval();del ck,ema
    for name in 'BAH':
        if (R/f'{name}.json').exists():continue
        t=CLOCK();tc=TrainConfig(**dict(cfg['train'],dataset_dir=str(DIR/'rfdata'/name)))
        data=RFDETRDataModule(mc,tc);data.setup('validate')
        images={r['id']:r for r in read(SPLITS[name])['images']};bank={}
        with torch.inference_mode():
            for samples,targets in data.val_dataloader():
                im=images[int(targets[0]['image_id'])];stem=Path(im['file_name']).stem
                sizes=torch.stack([r['orig_size'] for r in targets]).cuda()
                with torch.autocast('cuda',dtype=torch.float16):
                    raw=module.model(samples.to('cuda'));post=module.postprocess(raw,sizes)[0]
                bank[stem]=convert_detections(SimpleNamespace(xyxy=post['boxes'].float().cpu().numpy(),
                    confidence=post['scores'].float().cpu().numpy(),class_id=post['labels'].cpu().numpy()),im['width'],im['height'])
        publish(R,name,bank,t)

if __name__=='__main__':
    sys.path.append(str(ROOT/'.r45-envs/rfdetr-lowenc/lib/python3.10/site-packages'))
    sys.path.insert(0,str(RF_LIB))
    {'D':deim,'R':rf,'D-export':export_deim,'R-export':export_rf,'R-cpu':rf}[sys.argv[1]]()

