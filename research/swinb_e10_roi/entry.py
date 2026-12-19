"""Cold preparation and future-approval-only Swin-B E10 bridges; never enqueues."""
from collections import Counter
from pathlib import Path
import argparse,gzip,importlib,io,json,os,random,re,sys,time
import numpy as np
import torch
import bridge as B
import heads as H
import visual as V

ROOT=Path.home()/'projects/mmd'
R=ROOT/'runs/research'
OLD=R/'astra-codetr-swinb-last-stage-10e-dual-20261218a'
BACK=R/'astra-codetr-swinb-frozen-20261218a'
HIST=R/'astra-detector-cpu-20261219a'
ANN=ROOT/'runs/data/mmd-r11-coco/train.json'
E10=OLD/'fit/final-native.pth'
HOLD=OLD/'h-images-only.json'
FIX={'P2E2':R/'irx-r12-20261213a/train/fixed_pool/P2E2/predictions.json.gz',
     'P13E2':R/'irx-r12-20261213a/train/fixed_pool/P13E2/predictions.json.gz'}
PINS={'P2E2':'144c048edc8a3fc6a792388f67d4cee9efaa34fa4108efcb5139acd34e402388',
      'P13E2':'21a645b25f94d324d23c1e4cb213c709d511d945eae00b23e01967a927876db2'}
D={'formal_transfer.py':'425a390bd9e6aff8f7ff9459702812aefa548bcc88e477c066e63d90df1909f6',
   'dual_decode.py':'a586734de05b272bbc4688f89086c7d5df861b2014d241225a92bd59e2c77f9b'}
LOCK=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
Q=ROOT/'runs/ops/training-queue/state.json'
BUDGET={'B_hybrid':(4800,9<<30,int(6.8*(1<<30)),3<<30),
        'RoI_visual_single_and_perturb':(1500,8<<30,int(6.8*(1<<30)),3<<30)}
NATIVE_PINS={'co_deformable_detr_head.py':'f8e55d95cb8eb759687a9fb6b58821736b0138659afa7e71ef488608539aa7e1',
             'co_roi_head.py':'e93290a89042b229c0b7dd98848dec94b1c27733f8ea67160b669462db9646f8',
             'co_atss_head.py':'00adbc5e6709049c749fce3a4cbd2b982294ea1d9c567627ace4272bfbc9d43f'}
SRC=Path(__file__).resolve().parent

def write_atomic(p,new):
    p=Path(p);tmp=p.with_name('.'+p.name+'.pending')
    with tmp.open('xb') as f:
        f.write(new);f.flush();os.fsync(f.fileno())
    os.link(tmp,p);tmp.unlink()
    d=os.open(p.parent,os.O_DIRECTORY)
    try:os.fsync(d)
    finally:os.close(d)

def j(p):return json.loads(Path(p).read_bytes())
def pub(p,q):write_atomic(p,(json.dumps(q,indent=2,allow_nan=False)+'\n').encode())
def pinned(p,h):
    if B.digest(p)!=h:raise ValueError('unlocked source or asset '+str(p))
    return p

def cold_meta():
    """Shallow verification only; no E10 tensor loading, candidate arrays, labels or pixels."""
    for k,h in D.items():pinned(OLD/'code'/k,h)
    for k,h in NATIVE_PINS.items():pinned(BACK/'upstream/projects/models'/k,h)
    pinned(HOLD,B.H600_SHA)
    h=j(HOLD);rr=j(OLD/'fit/resume-release.json')
    B.require(len(h['images'])==len({Path(z['file_name']).stem for z in h['images']})==600 and
        rr['native_sha256']==B.E10_SHA and E10.stat().st_size==B.E10_BYTES,'independent B E10 path identity')
    return {'scope':'B_AND_FROZEN_VISUAL_COLD_ONLY','endpoint_sha256_from_prior_seal':B.E10_SHA,
            'endpoint_bytes':B.E10_BYTES,'train_annotations_bytes':ANN.stat().st_size,
            'H600_manifest_sha256':B.H600_SHA,'H600_metadata_only':True,
            'mature_RGB_pool_ref_bytes':{k:v.stat().st_size for k,v in FIX.items()},
            'Q32raw_historical_bytes':(HIST/'full/Q32raw.json.gz').stat().st_size,
            'inference':False,'test1000':False,'queue_write':False}

def admission(permit,pin):
    p=j(pinned(permit,pin));phase=p['phase']
    temp=BUDGET[phase]
    Hlimit,RAM,VRAM,D=temp
    B.require(p['budget']==list(temp) and p['B_report']==B.BTRAIN and p['visual_report']==B.VISUAL and
        p['endpoint_sha256']==B.E10_SHA and p['new_explicit_formal_approval'] is True and
        bool(re.fullmatch(r'Sentinel_[a-f0-9]{32}',p['authorization'])) and
        p['real_independent_ready'] is True and p.get('no_test1000') is True,'scope needs new actual approval')
    B.require(os.environ.get('CUDA_VISIBLE_DEVICES')=='0' and os.environ.get('INVOCATION_ID'),'no unmanaged GPU')
    out=Path(p['output']).resolve()
    B.require(out.is_relative_to(R) and not out.exists() and p.get('source_files') and
        set(p['source_files'])=={'bridge.py','heads.py','entry.py','visual.py','modal.py','visual_scores.py'},'unique approved closure')
    for k,h in p['source_files'].items():pinned(SRC/k,h)
    q=j(Q);t=[v for v in q['tasks'] if v['spec']['id']==p['task_id'] and v['status']=='running'
              and v.get('run_token')==os.environ.get('MMD_QUEUE_RUN_TOKEN')]
    B.require(len(t)==1 and t[0]['spec']['authorization']==p['authorization'] and
         q.get('release_fence',{}).get('token')==t[0]['run_token'],'lease/owner/spec differ')
    fd=int(os.environ['MMD_REAL_PARENT_GPU_FD']);pid=int(os.environ['MMD_REAL_PARENT_PID'])
    B.require(os.path.samestat(Path(f'/proc/{pid}/fd/{fd}').stat(),LOCK.stat()),'not original GPU lease')
    cg=Path('/sys/fs/cgroup')/next(x.split('::',1)[1] for x in Path('/proc/self/cgroup').read_text().splitlines()
                                  if x.startswith('0::')).lstrip('/')
    B.require((cg/'memory.swap.max').read_text().strip()=='0' and 0<int((cg/'memory.max').read_text())<=RAM,
              'exact formal resource protections')
    B.require(len(os.sched_getaffinity(0))==1,'single physical CPU core only')
    start=time.monotonic()
    rem=Hlimit-max(0,time.time()-t[0]['started'])-8
    B.require(rem>60.,'no remaining authorized GPU')
    cutoff=min(start+rem,float(os.environ['MMD_REVIEWED_GPU_MONOTONIC_DEADLINE']))
    B.require(p['max_reserve_bytes']<=VRAM and p['incremental_disk_bytes']<=D,'no allowance inflation')
    out.mkdir(mode=0o700)
    def guard():
        v=(time.monotonic(),torch.cuda.max_memory_reserved(),sum(q.stat().st_size for q in out.iterdir()))
        B.require(v[0]<cutoff-4 and v[1]<=p['max_reserve_bytes'] and v[2]<=p['incremental_disk_bytes'],'resource stop')
        return cutoff-v[0]
    return p,out,guard

def model_native(heads):
    cold_meta();pinned(E10,B.E10_SHA)
    ft=importlib.import_module('formal_transfer')
    for k,h in ft.KERNEL_SHA.items():
        fn={'cubin':'msda-sm120.cubin','shim':'fused_msda.py','manifest':'manifest.json'}[k]
        # Native prior manifest layout may be named differently; kernel/shim
        # used directly, no fallback. Runtime concrete manifest independently pinned.
        if k!='manifest':pinned(ft.KERNEL/fn,h)
    sys.path.insert(0,str(ft.KERNEL))
    m,_,_=ft.build(BACK/'upstream',BACK/'input/official.pth','fused_msda')
    m.load_state_dict(torch.load(E10,map_location='cpu',weights_only=True,mmap=True),strict=True)
    t=H.clone_original(m.roi_head[0]) if heads else {}
    ft.set_profile(m,'last_stage');m.eval().cuda();ft.pin_precision(m)
    for n,p in m.named_parameters():p.requires_grad_(False)
    return ft,m,{k:v.cuda() for k,v in t.items()}

def dump_pair(path,trainer,epoch,order_sha):
    rng=dict(torch_cpu=torch.get_rng_state(),torch_cuda=torch.cuda.get_rng_state(0),
             python=random.getstate(),numpy=[*np.random.get_state()[:1],
                np.random.get_state()[1].tolist(),*np.random.get_state()[2:]])
    state=dict(model={k:v.state_dict() for k,v in trainer.heads.items()},
          optimizer={k:v.state_dict() for k,v in trainer.opts.items()},rng=rng,completed_epoch=epoch,
          updates=epoch*700,parent_sha256=B.E10_SHA,epoch_order_sha256=order_sha,
          seed=H.SEED,accumulated_micro_in_update=0)
    b=io.BytesIO();torch.save(state,b)
    write_atomic(path,b.getvalue())
    q=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    B.require(q['completed_epoch']==epoch and q['updates']==epoch*700 and
          q['parent_sha256']==B.E10_SHA and set(q['optimizer'])==set(q['model'])=={'R','U'},
          'retained one true paired native checkpoint')

def historical_exact(roi,packet,stem):
    p=HIST/'gpu'/(stem+'.npz')
    with np.load(p,allow_pickle=False) as old:
        def order(d):
            b,k=d
            return torch.cat((k[:,None].float(),b.float()),1).cpu().numpy()
        B.require(np.array_equal(order(packet.native_query),old['Q'])
             and np.array_equal(order(packet.native_q32),old['Q32'])
             and np.array_equal(order(B.original_roi_readout(roi,packet)),old['ROI']),
             'same true native RPN ROI / Q32 H600 historical prefix; no coordinate tolerance')

def fit(out,ft,m,live,guard):
    pinned(ANN,B.TRAIN_SHA)
    x,l=ft.legal_rows();pair=H.Pair(m,live)
    clock=time.monotonic();actions=Counter()
    for ep in range(2):
        order=H.epoch_order(x,ep)
        order_tag=__import__('hashlib').sha256(json.dumps([(r['id'],flip) for r,flip in order]).encode()).hexdigest()
        for i in range(700):
            t=ep*700+i
            guard()
            def micro(row,flip):
                def go():
                    im,meta,gt,c=ft.pack_rgb(ft.read_rgb(row,ft.RGB),l[row['id']],flip)
                    return B.feature_once(m,im.cuda(),meta),gt.cuda(),c.cuda()
                return go
            z=pair.update(t,[micro(*v) for v in order[2*i:2*i+2]])
            for q in z['micro']:
                for k,a in q.items():
                    for n in ('positive','negative','gt_added','proposals'):actions[k+'_'+n]+=a[n]
            if t==15:
                elapsed=time.monotonic()-clock
                B.require(elapsed<720. and elapsed/16*(1400-16)*1.20+960.<guard(),
                    'first32 incl two-arm optimizer cost projects outside original budget')
                pub(out/'first32-train.json',dict(elapsed_s=elapsed,estimated_total_remaining_s=elapsed/16*(1400-16)*1.20+960.,
                    no_h600_training=True,actual=z))
        dump_pair(out/f'epoch-{ep+1:02d}-R-U.ckpt',pair,ep+1,order_tag)
    pub(out/'fit-seal.json',dict(outcome='FROZEN_E10_TWO_NATIVE_ROI_CLONES_COMPLETE',updates_per_arm=1400,
         final_pair_sha256=B.digest(out/'epoch-02-R-U.ckpt'),counts=actions,training='Train1400 only',no_test1000=True))
    for h in pair.heads.values():h.eval()
    return pair

def evaluation(out,ft,m,guard,pair=None):
    m.eval()
    im,root=ft.ready_manifest(j(pinned(HOLD,B.H600_SHA)),ft.legal_rows(False))
    refs={}
    if pair is None:
        for k,p in FIX.items():
            with gzip.open(pinned(p,PINS[k]),'rt') as f:refs[k]=json.load(f)
        B.require(all(set(q)=={Path(v['file_name']).stem for v in im} for q in refs.values()),'locked dual pool')
    roi=m.roi_head[0]
    t=time.monotonic();hashes={}
    for index,row in enumerate(im):
        guard()
        stem=Path(row['file_name']).stem
        rgb,meta,*_=ft.pack_rgb(ft.read_rgb(row,root),[],False)
        pkt=B.feature_once(m,rgb.cuda(),meta,need_proposals=pair is not None or index<32)
        if index<32:historical_exact(roi,pkt,stem)
        p=out/(stem+'.npz')
        if pair is not None:
            d=H.four_eval(pair,pkt)
            z={k+'__'+s:np.asarray(x.float().cpu()) for k,v in d.items() for s,x in v.items()}
            z['lineage_R']=np.asarray(pkt.menus[0].lineage,str)
            z['lineage_U']=np.asarray(pkt.menus[1].lineage,str)
        else:
            d,x=V.read_both_pools(roi,pkt,{k:v[stem] for k,v in refs.items()})
            z={k:v.cpu().numpy() for k,v in d.items()}
            z.update({k:np.asarray(ids,dtype=np.int32) for k,ids in x.items()})
        b=io.BytesIO();np.savez_compressed(b,**z);write_atomic(p,b.getvalue());hashes[stem]=B.digest(p)
        if index==31:
            active=time.monotonic()-t
            B.require(active/32*568*1.20+10<guard(),'true H600 first32 projection exceeds remaining allowance')
            pub(out/'first32-eval.json',dict(parity_count=32,seconds=active,one_native_backbone_per_image=True))
    torch.cuda.synchronize()
    pub(out/'sealed-h600.json',dict(outcome='ONE_SHARED_FEATURE_PASS_H600_SEALED_NO_LABELS',
        endpoint=B.E10_SHA,arms=sorted(z),sha256_by_stem=hashes,images=600,h600_labels_read=False,test1000=False))

def main():
    p=argparse.ArgumentParser()
    s=p.add_subparsers(dest='mode',required=True)
    s.add_parser('cold-meta')
    for phase in BUDGET:
        r=s.add_parser(phase);r.add_argument('permit',type=Path);r.add_argument('permit_sha')
    a=p.parse_args()
    if a.mode=='cold-meta':
        B.require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','explicit cold CPU only')
        print(json.dumps(cold_meta(),indent=2));return
    x,out,guard=admission(a.permit,a.permit_sha)
    B.require(x['phase']==a.mode,'entry and independently approved phase differ')
    sys.path[:0]=[str(OLD/'code'),str(BACK/'tx-pure')]
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    B.require(torch.cuda.get_device_capability(0)==(12,0) and torch.cuda.is_bf16_supported(),'native Blackwell/BF16 only')
    torch.cuda.set_per_process_memory_fraction(x['max_reserve_bytes']/torch.cuda.get_device_properties(0).total_memory)
    try:
        guard()
        ft,m,h=model_native(a.mode=='B_hybrid')
        ft.seed_everywhere()
        pair=fit(out,ft,m,h,guard) if h else None
        evaluation(out,ft,m,guard,pair)
    except Exception as e:
        pub(out/'engineering-stop.json',dict(outcome='STOP_KEEP_SEALED_CHECKPOINTS',error=repr(e),gpu_release='outer_native_dispatch_required'))
        raise
if __name__=='__main__':main()
