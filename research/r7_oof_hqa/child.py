"""TX HQA scientific leaves; forward/admission only behind independently reviewed FIFO."""
from __future__ import annotations
from collections import Counter
import gzip, hashlib, json, os, statistics, subprocess as sp, sys, time, uuid
from pathlib import Path
import contract as K

def own(arm):
    K.need(arm in ('PLACEBO','HARD'),'unknown pair arm')
    return K.RUN/arm
def cap_left():
    return min(float(os.environ['HQA_HARD_UTC'])-time.time(),
               float(os.environ['HQA_HARD_MONO'])-time.monotonic())
def fn_guard(arm,stage):
    from dispatch import leaf_gate
    return leaf_gate(arm,stage)
def resource(guard,torch, pause=True):
    guard()
    K.need(cap_left()>10.,'native stage deadline; preserve verified artifacts')
    K.need(torch.cuda.max_memory_reserved()<=K.LIMIT['cuda_reserved'],'actual reserve exceeds signed GPU cap')
    if pause:K.need(not Path(os.environ['MMD_PAUSE_FILE']).exists(),'owner pause: E10/Banks retained; no implicit restart')
    return cap_left()
def torch_init():
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    K.need(torch.cuda.device_count()==1 and '5050' in torch.cuda.get_device_properties(0).name
        and torch.cuda.is_bf16_supported(),'wrong live accelerator')
    return torch

def saved(arm):
    o=own(arm);p=o/'fit-seal.json'; z=K.read(p)
    ck=o/'checkpoint'/'epoch-11.ckpt'; rd=o/'checkpoint'/'epoch-11.reader.json'
    K.need(z['outcome']=='HQA_E11_FULL_CHECKPOINT_SEALED' and z['arm']==arm and z['steps']==K.TARGET
         and z['start_checkpoint_sha256']==K.CK_SHA and z['pair_sha256']==K.PAIR_SHA
         and z['reader_sha256']==K.sha(rd) and ck.stat().st_size==z['bytes']
         and not ck.is_symlink() and not rd.is_symlink(),'wrong verified arm checkpoint')
    q=K.read(rd)
    K.need(q['checkpoint_sha256']==z['checkpoint_sha256'] and q['steps']==K.TARGET and
         q['outcome']=='HQA_INDEPENDENT_FULL_STATE_CPU_READBACK' and q['arm']==arm
         and q['cuda_initialized'] is False and q['pid']!=z['writer_pid'],'reader binding differs')
    return ck,z
def reader(arm,name,digest):
    """Exact old full-schema check, read-only CPU in separate Python; cannot write old store."""
    K.fusion()
    K.need(os.getenv('CUDA_VISIBLE_DEVICES')=='' and os.getenv('HQA_STAGE')=='fit' and
           os.getenv('HQA_BRANCH')==arm,'reader not a live narrow fit child')
    from dispatch import inner_identity
    inner_identity(arm,'fit')
    out=own(arm)/'checkpoint'
    p=out/name
    K.need(Path(name).name==name and name.startswith('.e11-') and name.endswith('.pending')
           and not p.is_symlink(),'reader outside own pending checkpoint')
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    stock=K.old_stock()
    z,_=stock.load_verified(torch,p,digest,K.TARGET)
    K.need(z['optimizer_steps']==K.TARGET and z['ema']['updates']==K.TARGET
       and z['sampler']==stock.A.sampler(None,K.TARGET) and not torch.cuda.is_initialized(),
       'independent old restore schema/clock mismatches')
    K.write(out/'epoch-11.reader.json',dict(outcome='HQA_INDEPENDENT_FULL_STATE_CPU_READBACK',arm=arm,
        checkpoint_sha256=digest,steps=K.TARGET,pid=os.getpid(),bytes=p.stat().st_size,optimizer_slots=len(z['optimizer']['state']),
        cuda_initialized=False,sampler=z['sampler'],scheduler=z['scheduler'],rng_fields=sorted(z['rng']),
        runnable_state_fields_verified=True, independently_instantiated_parent_model=False))
def freeze(arm,stock,fit,model,opt,ema,expo,seq,seconds,trace_sha,guard,torch,np):
    root=own(arm);d=root/'checkpoint';d.mkdir(mode=0o700)
    p=d/('.e11-'+uuid.uuid4().hex+'.pending');start=time.monotonic()
    resource(guard,torch,pause=False)
    K.need(cap_left()>35,'insufficient signed time to checkpoint plus independent reader')
    with p.open('xb') as f:
        torch.save(stock.save_checkpoint(torch,np,fit,model,opt,ema,K.TARGET),f)
        f.flush();os.fsync(f.fileno())
    K.sync(d);dg=K.sha(p)
    K.need(cap_left()>12,'own pending checkpoint preserved; no final seal without reader')
    check=d/'epoch-11.reader.json'
    sp.run([str(K.PY),'-Bu',str(Path(__file__)),'reader',arm,p.name,dg],
           env={**os.environ,'CUDA_VISIBLE_DEVICES':''},check=True,timeout=min(40,cap_left()-9))
    v=K.read(check);K.need(v['steps']==K.TARGET and v['pid']!=os.getpid() and v['checkpoint_sha256']==dg and
       v['outcome']=='HQA_INDEPENDENT_FULL_STATE_CPU_READBACK' and not v['cuda_initialized'],'false readback')
    ck=d/'epoch-11.ckpt';os.link(p,ck);K.sync(d);p.unlink();K.sync(d)
    # This marker cannot replace any unique arm artifact; reader always precedes it.
    z=K.write(root/'fit-seal.json',dict(outcome='HQA_E11_FULL_CHECKPOINT_SEALED',arm=arm,
       start_checkpoint_sha256=K.CK_SHA,checkpoint_sha256=dg,reader_sha256=K.sha(check),pair_sha256=K.PAIR_SHA,
       steps=K.TARGET,updates=K.TARGET-K.START,bytes=ck.stat().st_size,writer_pid=os.getpid(),
       exposure=expo,sampler_and_flip_sequence_sha256=seq,steady_step_s=seconds,trace_sha256=trace_sha,
       save_and_readback_s=time.monotonic()-start,peak_reserved=torch.cuda.max_memory_reserved(),
       no_automatic_resume=True))
    return z
def fit(arm):
    K.fusion();g=fn_guard(arm,'fit');out=own(arm)
    import numpy as np
    from assignment import final_only
    from identity import immutable_targets,fixed_marks,marks_for
    from pair_bank import exact_cover
    torch=torch_init()
    stock=K.old_stock();resource(g,torch)
    z,_=stock.load_verified(torch,K.CK,K.CK_SHA,K.START)
    a=stock.A
    f=stock.fit_source()
    cfg=f.cfg_variant('X','cuda'); model=cfg.model
    model.load_state_dict(z['model'],strict=True);model.cuda();f.set_modes(model)
    crit=cfg.criterion.cuda().train()
    opt=torch.optim.AdamW(f.groups(model,'X'));opt.load_state_dict(z['optimizer'])
    params=list(model.parameters())
    ema=[z['ema']['module'][k].to('cuda',copy=True) for k,_ in model.named_parameters()]
    ds=f.data()
    bank,pairs=exact_cover()  # only original Train1400 labels + three B OOF exports, never H labels or predictions
    K.need(bank['exact_same_image_placebo']['pair_table_content_sha256']==K.PAIR_SHA and len(pairs)==222,
           'frozen paired GT allocation changed')
    hard,ctrl=fixed_marks(pairs,K.PAIR_SHA)
    registry=immutable_targets(K.read(f.TRAIN),ds)
    plan=hard if arm=='HARD' else ctrl
    a.rng_set(torch,np,z['rng'])
    s=a.rng_get(torch,np)
    K.need(s['python']==z['rng']['python'] and s['numpy']==z['rng']['numpy'] and torch.equal(s['cpu'],z['rng']['cpu'])
       and torch.equal(s['cuda'],z['rng']['cuda']) and [g['lr'] for g in opt.param_groups]==z['scheduler']['last_lrs'],
       'must start both arms from the same full optimizer/EMA/RNG state')
    del z
    torch.cuda.synchronize()
    K.write(out/'restore.json',dict(parent=K.CK_SHA,steps=7000,optimizer_slots=len(opt.state),arm=arm,pair=K.PAIR_SHA,
                                     full_restore_model_ema_optim_all_rng=True,traindata=f.TRAIN_SHA))
    seq=hashlib.sha256()
    exp=Counter(images=0,eligible_images=0,selected_gt=0,modified=0,modified_within_reference=0,steps=0)
    seen=set();marked_seen=set();dur=[]
    logs=out/'updates.jsonl'
    with logs.open('x',buffering=1) as log:
        for i in range(K.START,K.TARGET):
            before=time.monotonic(); resource(g,torch)
            rows,flips=a.sampler(ds,i)
            record_ids=[v['id'] for v,_ in rows]
            K.need(len(record_ids)==len(set(record_ids))==2 and not set(record_ids)&seen, 'original single full epoch with batch 2')
            seen.update(record_ids)
            seq.update(json.dumps([i,record_ids,flips],separators=(',',':')).encode()+b'\n')
            for group in opt.param_groups:group['lr']=group['base_lr']*a.lr_scale(i)
            opt.zero_grad(set_to_none=True)
            x,t=f.batch(torch,rows,'cuda',flips)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                outputs=model(x,t)
            K.need(outputs['pred_logits'].shape==(2,300,12) and outputs['dn_meta']['dn_num_group']>0,
                   'stock native H2 detector shape/DN')
            used=[]
            with torch.autocast('cuda',enabled=False):
                pay=f.fp32(outputs,torch)
                if any(j in plan for j in record_ids):
                    masks=[marks_for(torch,registry,tp,flip,plan) for tp,flip in zip(t,flips)]
                    rr,trace=final_only(crit,pay,t,masks)
                    for j,mask,changes in zip(record_ids,masks,trace):
                        if not bool(mask.any()):continue
                        picked=int(mask.nonzero()[0].item())
                        aid=registry[j][picked][0]
                        K.need(aid==plan[j] and j not in marked_seen,'training target identity or cycle drift')
                        marked_seen.add(j);exp['selected_gt']+=1;exp['eligible_images']+=1
                        exp['modified']+=len(changes);exp['modified_within_reference']+=sum(x[3] for x in changes)
                        used.append(dict(image_id=j,annotation_id=aid,old_new_queries=changes))
                else:rr=crit(pay,t)
                loss=sum(rr.values())
            K.need(loss.dtype==torch.float32 and bool(torch.isfinite(loss)),'nonfinite exact BF16/FP32 branch')
            loss.backward()
            gn=torch.nn.utils.clip_grad_norm_(model.parameters(),.1,error_if_nonfinite=True)
            K.need(float(gn)>0.,'empty or nonfinite full detector gradient')
            opt.step()
            a.typed_ema(torch,ema,params,1-min(.999,(1+i)/(10+i)))
            torch.cuda.synchronize()
            exp['steps']+=1;exp['images']+=2;dur.append(time.monotonic()-before)
            log.write(json.dumps(dict(update=i+1,loss=float(loss.detach()),grad=float(gn),seconds=dur[-1],marked=used),allow_nan=False)+'\n')
            if i==K.START+31:
                p90=sorted(dur)[int(.90*(len(dur)-1))]
                dt_fit=1.2*p90*(K.TARGET-i-1)+35.
                K.write(out/'first32.json',dict(arm=arm,first32_successful_updates=32,measured_step_p90_s=p90,
                       exposure=dict(exp),warning=None if exp['modified'] else 'NO_ACTION_YET_DO_NOT_INFER_SCIENCE',
                       estimated_remaining_fit_s=dt_fit,remaining_s=cap_left(),no_ap_read=True))
                # Hold two detached native exports and any later untouched arm.
                other=700*max(.54,p90)*1.15+35. if arm=='PLACEBO' else 0.
                K.need(dt_fit+other+2*320.+30.<cap_left(),'first32 true resource projection exceeds combined fixed lease')
        log.flush();os.fsync(log.fileno())
    K.need(exp['steps']==700 and exp['images']==1400 and len(seen)==1400 and marked_seen==set(plan),'exact paired dose/image exposure')
    return freeze(arm,stock,f,model,opt,ema,dict(exp),seq.hexdigest(),statistics.median(dur[-128:]),K.sha(logs),g,torch,np)

def gz(p,value):
    q=p.with_name('.'+p.name+'.'+uuid.uuid4().hex+'.pending')
    with q.open('xb') as f:
        with gzip.GzipFile(filename='',mode='wb',fileobj=f,compresslevel=3,mtime=0) as z:
            z.write(json.dumps(value,separators=(',',':'),allow_nan=False).encode())
        f.flush();os.fsync(f.fileno())
    os.link(q,p);K.sync(p.parent);q.unlink();K.sync(p.parent)
    return K.sha(p)
def export(arm):
    K.fusion();g=fn_guard(arm,'export');out=own(arm)
    torch=torch_init()
    from PIL import Image
    from torchvision import transforms
    stock=K.old_stock()
    f=stock.fit_source()
    ck,v=saved(arm)
    z,_=stock.load_verified(torch,ck,v['checkpoint_sha256'],K.TARGET)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    cfg=f.cfg_variant('X','cuda');m=cfg.model;m.load_state_dict(z['ema']['module'],strict=True);m.eval().cuda()
    post=cfg.postprocessor.eval().cuda()
    K.need(post.use_focal_loss and post.num_top_queries==300 and post.num_classes==12 and not post.remap_mscoco_category,
           'native H2 exit contract')
    del z
    sys.path.insert(0,str(K.LEG))
    import native
    K.need(Path(native.__file__)==K.LEG/'native.py','wrong native serializer')
    M=K.module(K.LEG/'h2_h600.py','hqa_fixed_h2_native_inference')
    val,stems=K.dataset()
    tf=transforms.Compose([transforms.Resize((1024,1024),interpolation=transforms.InterpolationMode.BILINEAR),
         transforms.ToTensor(),transforms.Normalize((.485,.456,.406),(.229,.224,.225))])
    b=out/'h600';b.mkdir(mode=0o700); ch=b/'chunks';ch.mkdir(mode=0o700)
    rgb=K.ROOT/'datasets/Train2000/visible'
    rows={};part={};receipts=[];start=time.monotonic()
    for i,s in enumerate(stems,1):
        resource(g,torch)
        vv=val[s]
        with Image.open(rgb/vv['file_name']) as im:
            K.need(im.size==(vv['width'],vv['height']),'bad actual H600 dimensions')
            x=M.native_rows((m,post,tf),im.convert('RGB'),'cuda',('id','hflip'))
        K.need(list(x)==['id','hflip'] and all(0<=len(x[vv])<=300 for vv in x),'fixed OEM candidate interface')
        part[s]=rows[s]=x
        if i%32==0 or i==600:
            p=ch/f'{i:03d}.json.gz'
            lin=dict(arm=arm,endpoint_sha256=v['checkpoint_sha256'],first=i-len(part)+1,last=i,views=['id','hflip'])
            h=gz(p,dict(lineage=lin,rows=part))
            meta=dict(**lin,rows=len(part),sha256=h,path=p.name)
            K.write(p.with_suffix('.json'),meta);receipts.append(meta);part={}
        if i==32:
            est=(time.monotonic()-start)/32*568*1.12+20.
            reserve=320. if arm=='PLACEBO' else 0.
            K.write(b/'first32.json',dict(images=32,estimate_s=est,remaining_s=cap_left(),reserve_future_export_s=reserve))
            K.need(est+reserve+15.<cap_left(),'exact first32 remaining export estimate; checkpoint retained')
    K.need(list(rows)==stems and len(rows)==600,'H600 incomplete')
    h=gz(b/'native.json.gz',rows)
    K.write(b/'native.receipt.json',dict(outcome='HQA_H600_TWO_VIEW_COMPLETE_WITHOUT_LABELS',images=600,steps=K.TARGET,
       arm=arm,parent_sha256=K.CK_SHA,raw_sha256=h,endpoint_sha256=v['checkpoint_sha256'],pair_sha256=K.PAIR_SHA,
       manifest_sha256=K.H600[1],image_metadata_sha256=K.HIMAGE[1],views=['id','hflip'],mode='FP32',chunks=receipts,
       runtime_s=time.monotonic()-start,h600_labels_read=False,test1000_read=False))
if __name__=='__main__':
    a=sys.argv[1:]
    if len(a)==2 and a[0] in ('fit','export'):
        (fit if a[0]=='fit' else export)(a[1])
    elif len(a)==4 and a[0]=='reader':
        reader(*a[1:])
    else:raise SystemExit('only validated isolated fixed HQA modes')
