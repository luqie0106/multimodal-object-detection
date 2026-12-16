from assets import *
import math, time, torch
from r4b_collect_candidates import save_candidates
from e05_competition_eval import CLASSES
JOB=Path(__file__).resolve().parent.parent
PHASE=sys.argv[1]
assert PHASE in ('A','F','B')
IS_F=PHASE=='F'
R=JOB/('F' if IS_F else 'A')
SOURCE=json.loads((Path(__file__).resolve().parent/('original_f.json' if IS_F else 'original_a.json')).read_text())
W=1000 if IS_F else 352
N=W//8
TRAIN_DATA=JOB/'rf-data-full' if IS_F else DIR/'rfdata'/'B'
TRAIN_ANNO=TRAIN_DATA/'train'/'_annotations.coco.json'
TRAIN_SHA='7f9e98340850ac4531e705b43e81534bb3640b3f1889d736d4d048feb08da89e' if IS_F else '69f8802e854f4fb58b7cc062e6b04bbb57aa93d2f27dcb5d9896e55c9f661665'
LIMIT_MIB=4.8*1024 if IS_F else 3.5*1024
CLOCK=time.monotonic
torch.set_num_threads(2)
def check_reserved():
    assert torch.cuda.max_memory_reserved()/2**20 <= LIMIT_MIB, 'reserved CUDA limit reached'
def core_s():
    p=next(x.split('::',1)[1] for x in Path('/proc/self/cgroup').read_text().splitlines() if x.startswith('0::'))
    return int((Path('/sys/fs/cgroup')/p[1:]/'cpu.stat').read_text().split()[1])/1e6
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
    seed_everything(1,workers=True)
    opts=SOURCE['recipe'].get('schedule',SOURCE['recipe'].get('train')).copy()
    opts.update(seed=1,epochs=100)
    assert sha(TRAIN_ANNO)==TRAIN_SHA
    pre={'md5':'7223f764a87b863f02eb8d52bf0ce2ee'}
    wt=ROOT/'weights/pretrained/rfdetr/rf-detr-medium.pth'
    assert sha(wt,'md5')==pre['md5'] and opts['lr_encoder']==.00015 and opts['epochs']==100
    R.mkdir(exist_ok=True)
    recipe=dict(name='RF2_'+PHASE,weight_md5=pre['md5'],schedule=opts,train_sha=TRAIN_SHA,stop=50)
    mc=RFDETRMediumConfig(num_classes=12,resolution=1024,gradient_checkpointing=True,
                          pretrain_weights=str(wt),device='cuda')
    tc=TrainConfig(**opts,dataset_dir=str(TRAIN_DATA),output_dir=str(R),batch_size=2,
                   grad_accum_steps=8,class_names=list(CLASSES))
    mc0,tc0=SOURCE['model'].copy(),SOURCE['train'].copy()
    tc0.update(seed=1,dataset_dir=str(TRAIN_DATA),output_dir=str(R))
    assert mc.model_dump(mode='json')==mc0
    assert tc.model_dump(mode='json')==tc0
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
    assert len(trace)==1 and trace[0]['source_head']==91 and trace[0]['tensors']==509 and len(module.model.class_embed.bias)==13
    for t in trace:
        if set(t['missing'])-{'_kp_active_mask'} or t['unexpected']:raise RuntimeError(t)  # deterministic schema; rfdetr weights.py:195
    if len(sys.argv)>1 and sys.argv[1]=='R-cpu':
        print(trace);return
    class FoldRF(Evidence):
        def on_train_start(self,tr,m):
            super().on_train_start(tr,m)
            assert tr.max_epochs==100 and tr.estimated_stepping_batches==100*N and tr.num_training_batches==W
            assert set(data._dataset_train.ids)=={im['id'] for im in read(TRAIN_ANNO)['images']}
            assert tr.precision_plugin.scaler is not None and tr.accumulate_grad_batches==8
            write(R/'schedule.json',dict(max_epochs=100,total_boundaries=100*N,stop=50,stop_boundary=50*N,micro_epoch=W,warmup=2*N))
            self.probe=Admission(R,m,50,W,30000);self.marks=[];self.gc=core_s()
        def on_train_batch_start(self,tr,m,batch,idx):
            super().on_train_batch_start(tr,m,batch,idx)
            if idx % 8 == 0: check_reserved()
            if tr.current_epoch==0 and idx==32: self.gc=core_s()
            if tr.current_epoch==0 and idx in (20,32,160):
                c=counters(tr,self.ema)
                self.probe.record(idx,m,self.ema._average_model.module,c['successful_optimizer_updates'],
                                  c['ema_updates'],self.epoch_loss/self.batches)
                if idx==160:
                    cap=float(os.environ['RF2_CPU_CAP'])
                    used=core_s()-float(os.environ['RF2_CPU_S0'])
                    expected=used+(core_s()-self.gc)/128*(50*W-160)*1.04+(30 if IS_F else 480)
                    write(R/'core_admission.json',dict(used=used,expected=expected,limit=cap))
                    assert expected<cap, 'cgroup CPU extrapolation'
        def on_before_backward(self,tr,m,loss):
            if not torch.isfinite(loss).all():raise FloatingPointError('RF loss')
        def on_train_epoch_end(self,tr,m):
            super().on_train_epoch_end(tr,m)
            q=counters(tr,self.ema);done=tr.current_epoch+1
            assert tr.lr_scheduler_configs[0].scheduler.last_epoch==q['accumulation_boundaries']==N*done
            assert q['successful_optimizer_updates']==q['ema_updates']>0
            assert q['ema_updates']+q['amp_skips']==N*done
            assert q['successful_optimizer_updates']>getattr(self,'previous',0), 'no valid optimizer update this epoch'
            self.previous=q['successful_optimizer_updates']
            check_reserved()
            self.marks.append((CLOCK(),core_s()))
            if done>=3:
                t0,c0=self.marks[-3];tn,cn=self.marks[-1]
                wall_expected=tn-self.probe.tim[0]+(tn-t0)/2*(50-done)*1.02
                core_expected=cn-float(os.environ['RF2_CPU_S0'])+(cn-c0)/2*(50-done)*1.02+(30 if IS_F else 480)
                if done in (3,10,20,30,40,49):
                    print('COST',done,wall_expected,core_expected,flush=True)
                assert wall_expected < int(os.environ['LGF_TRAIN_CAP']) and core_expected < float(os.environ['RF2_CPU_CAP']), 'epoch cost overrun'
            if done==50:tr.should_stop=True
    last=R/'last.ckpt'
    assert not last.exists();restore=None
    cb=FoldRF(R,recipe,restored=restore)
    tr=build_trainer(tc,mc,accelerator='gpu',devices=1,extra_callbacks=[cb],num_sanity_val_steps=0,limit_val_batches=0)
    tr.callbacks=[v for v in tr.callbacks if not isinstance(v,BestModelCallback)]
    install(tr)
    if restore is None or torch.load(last,map_location='cpu',weights_only=False)['epoch']<49:
        tr.fit(module,data,ckpt_path=str(restore) if restore else None)
    ck=torch.load(last,map_location='cpu',weights_only=False)
    assert ck['epoch']==49 and ck['rf_counts']['accumulation_boundaries']==50*N and ck['rf_recipe']==recipe
    ema=next(v['average_model_state_dict'] for v in ck['callbacks'].values() if 'average_model_state_dict' in v)
    ep={k.removeprefix('module.model.'):v for k,v in ema.items() if k.startswith('module.model.')}
    assert set(ep)==set(module.model.state_dict())
    assert all(torch.isfinite(v).all().item() for v in ep.values() if v.is_floating_point())
    assert ck['rf_counts']['successful_optimizer_updates']==ck['rf_counts']['ema_updates']>0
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
    for name in 'B':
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
        check_reserved();publish(R,name,bank,t)

if __name__=='__main__':
    sys.path.append(str(ROOT/'.r45-envs/rfdetr-lowenc/lib/python3.10/site-packages'))
    sys.path.insert(0,str(RF_LIB))
    (export_rf if PHASE=='B' else rf)()

