"""Exact user-approved E10 RoI B night stage; no queue, M or other model."""
from pathlib import Path
from collections import Counter
import argparse
import hashlib
import importlib.util
import json
import os
import random
import sys
import time

OWNER='Sentinel_e21ebeb436d0819180e26975c8660b95'
RECIPE='675e6591c1b6fd217729014d2248433dd5fc6990d3e85aca42af11d581eeae7e'
ROOT=Path.home()/'projects/mmd'
REPO=ROOT/'runs/research/astra-codetr-swinb-frozen-20261218a'
ENV=Path.home()/'miniconda3/envs/fusion'
HIST=ROOT/'runs/research/swinb-e10-frozen-visual-20261219a/historical-prefix.json'
HIST_PIN='d15973cb765453371c2ed0f92e8b0a99043c7304fe8b439eb817bf8e4104825c'
PINS={'upstream/mmdet/version.py':'6d797737e3fea65c5d195933f03197b04c7aadfa05b9e81d21ca44d0ce5736c7',
      'upstream/mmdet/__init__.py':'b69890a50922d8113a3c3064879b1c85d00bdbb4cdb0a2cc31067c37b627e8b3',
      'tx-pure/mmcv/version.py':'b59ab5d9c61d6ffeb68c68b05745d1b58874ac3794edcd65fff3b88f000402bf'}

def req(ok,msg):
    if not ok:raise ValueError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def abi(probe=False):
    # Pinned in native (not CPU scorer) process. Nothing is installed into fusion.
    req(Path(sys.prefix).resolve()==ENV.resolve() and sys.version_info[:2]==(3,10),'true fusion CPython 3.10; no implicit fallback')
    req(sha(HIST)==HIST_PIN and all(sha(REPO/k)==v for k,v in PINS.items()),'vendored 2.25.3 ABI or real archived prefix drift')
    sys.path[:0]=[str(REPO/'upstream'),str(REPO/'tx-pure')]
    import torch,mmdet,mmcv
    req(torch.__version__=='2.7.1+cu128' and torch.version.cuda=='12.8' and
        mmdet.__version__=='2.25.3' and Path(mmdet.__file__).resolve().is_relative_to(REPO/'upstream') and
        mmcv.__version__=='1.5.0' and Path(mmcv.__file__).resolve().is_relative_to(REPO/'tx-pure'),'actual fused CUDA/Torch/mmdet 2.25.3 origin')
    if probe:
        # Read exact frozen source/config and register original ABI in this
        # disposable CUDA-hidden interpreter; never load E10 or compute ops.
        sys.path.insert(0,str(REPO/'code'))
        import route_b
        req(Path(route_b.__file__).resolve()==REPO/'code/route_b.py','original B route ABI')
        route_b.verify_source(REPO/'upstream')
        route_b.ops.install(None)
        import projects.models
        from mmcv import Config
        from mmdet.models import build_head
        cfg=Config.fromfile(str(REPO/'upstream'/route_b.CONFIG)).model
        req(cfg.neck.num_outs==4 and cfg.query_head.num_query==300 and
            len(cfg.roi_head)==len(cfg.bbox_head)==1 and cfg.rpn_head.type=='RPNHead' and
            callable(build_head) and not torch.cuda.is_initialized(),'original native config/registry contract')
    return {'python':sys.executable,'prefix':sys.prefix,'torch':torch.__version__,
            'mmdet':mmdet.__version__,'mmcv':mmcv.__version__,'cuda_initialized':torch.cuda.is_initialized(),
            'original_config_registry_read':probe,'weights_or_images_read':False}

def permit_boot(path,pin):
    req(sha(path)==pin,'signed night permit drift')
    p=read(path)
    req(p['authorization']==OWNER and p['phase']=='B_hybrid' and p['b_night_real_prefix'] is True and
        Path(p['historical_manifest'])==HIST and p['historical_manifest_sha256']==HIST_PIN and
        p['budget']==[4800,9<<30,int(6.8*(1<<30)),3<<30] and p['no_test1000'] is True and
        p['native_night_scope']=='B_FROZEN_E10_RU_NIGHT' and p['b_train_total_updates_per_arm']==1400,
        'wrong night investment scope')
    loc=Path(__file__).resolve().parent
    req(p['b_recipe_sha256']==RECIPE and sha(loc/'B_NIGHT_RECIPE.json')==RECIPE and
        all(sha(loc/k)==h for k,h in read(loc/'B_NIGHT_RECIPE.json')['source_files'].items()),
        'original proposal, ordering and matched paired training recipe drift')
    extra=p['b_night_source']
    req(set(extra)=={'b_night_native.py','b_night_checkpoint.py'} and
        all(sha(loc/k)==h for k,h in extra.items()),'exact frozen lifecycle source')
    reviewer=Path(p['independent_review'])
    req(sha(reviewer)==p['independent_review_sha256'] and
        read(reviewer)['b_night_source']==extra and read(reviewer)['b_recipe_sha256']==RECIPE and
        read(reviewer).get('b_resume')==p.get('b_resume'),'independent lifecycle review must bind release bytes')
    return p

def orderhash(order):
    return hashlib.sha256(json.dumps([(r['id'],flip) for r,flip in order]).encode()).hexdigest()

def _epoch_hold(p,ep,out):
    # No automatic retry/advance. If an owner hold file exists, its bound
    # verified epoch ends the actual process before another optimizer step.
    s=Path(p['b_hold_request'])
    if not s.exists():return False
    require_identity=Path(p['output']).parent.resolve()
    req(s.parent.resolve()==require_identity and not s.is_symlink(),'owner request outside exact run')
    h=read(s)
    req(h['scope']=='B_RU_OWNER_EPOCH_HOLD' and h['task_id']==p['task_id'] and
        h['run_token']==os.environ['MMD_QUEUE_RUN_TOKEN'] and h['recipe']==p['b_recipe_sha256'] and
        h['owner_authorization'].startswith('Sentinel_') and len(h['owner_authorization'])==41 and
        len(h['nonce'])==32 and all(c in 'abcdef0123456789' for c in h['nonce']) and
        time.time()<h['expires_at'] and h['target_epoch'] in (1,2) and h['target_epoch']>=ep,
        'stale, malformed or foreign owner epoch request')
    if h['target_epoch']>ep:return False
    import b_night_checkpoint as C
    k=out/'checkpoints'/f'epoch-{ep:02}.json'
    rec=read(k)
    C.pub(out/'owner-hold-authenticated.json',dict(outcome='STOPPED_AFTER_OWNER_EPOCH_BOUNDARY',scope=h['scope'],
       request_sha256=sha(s),epoch=ep,updates=700*ep,checkpoint=rec['checkpoint'],checkpoint_sha256=rec['sha256'],
       readback_receipt_sha256=sha(k),no_next_update=True,no_auto_resume=True))
    return True

def fit(E,H,C,p,out,ft,m,clones,guard,parity_s):
    E.pinned(E.ANN,E.B.TRAIN_SHA)
    x,l=ft.legal_rows();pair=H.Pair(m,clones)
    clock=time.monotonic();actions=Counter()
    start=0; resume=p.get('b_resume')
    if resume is not None:
        base=Path(resume['output']).resolve(strict=True); start=resume['epoch']
        req(start in (1,2) and base.is_relative_to(E.R) and base!=out and
            sha(base/'checkpoints'/f'epoch-{start:02}.json')==resume['receipt_sha256'] and
            resume['explicit_owner_approval'].startswith('Sentinel_') and len(resume['explicit_owner_approval'])==41,
            'no implicit continuation; require complete immutable prior epoch and separate owner scope')
        tag=orderhash(H.epoch_order(x,start-1))
        z=C.restore(pair,base,start,p['b_recipe_sha256'],tag)
        actions.update(z['training_totals'])
        E.pub(out/'resume-readback.json',dict(status='STRICT_RESTORED_EPOCH',cursor=z['cursor'],sha256=z['sha256'],historical_parity_verified=True))
    for ep in range(start,2):
        order=H.epoch_order(x,ep); order_tag=orderhash(order)
        for i in range(700):
            t=ep*700+i
            guard()
            def micro(row,flip):
                def go():
                    im,meta,gt,c=ft.pack_rgb(ft.read_rgb(row,ft.RGB),l[row['id']],flip)
                    return E.B.feature_once(m,im.cuda(),meta,capture_historical=False),gt.cuda(),c.cuda()
                return go
            z=pair.update(t,[micro(*v) for v in order[2*i:2*i+2]])
            for q in z['micro']:
                for k,a in q.items():
                    for n in ('positive','negative','gt_added','proposals'):actions[k+'_'+n]+=a[n]
            if i==0 and ep==start:
                req(all(sum(q[k]['positive'] for q in z['micro'])>0 and sum(q[k]['negative'] for q in z['micro'])>0
                        for k in ('R','U')),'first native train batch lacks real positives/negatives')
                E.pub(out/'first-true-paired-update.json',dict(z,historical_parity_verified_before_update=True,seconds_parent_parity=parity_s))
            if i==15 and ep==start:
                elapsed=time.monotonic()-clock;projection=elapsed/16*(1400-t-1)*1.20+960.
                req(elapsed+parity_s<720 and projection<guard(),'first32 identity+optimizer/resources project outside frozen window')
                E.pub(out/'first32-train.json',dict(elapsed_s=elapsed,seconds_parent_parity=parity_s,
                    estimated_total_remaining_s=projection,no_h600_training=True,actual=z))
        r=C.seal(out,pair,ep+1,p['b_recipe_sha256'],order_tag,guard,dict(actions))
        if _epoch_hold(p,ep+1,out):return None
    # E2 can be resumed for separately approved export-only after earlier safe hold.
    checkpoint=read(out/'checkpoints/epoch-02.json') if start<2 else read(out/'resume-readback.json')
    u=E.seal_u(out,pair)
    E.pub(out/'fit-seal.json',dict(independent_u=u,outcome='FROZEN_E10_TWO_NATIVE_ROI_CLONES_COMPLETE',
        updates_per_arm=1400,final_pair_sha256=checkpoint['sha256'],counts=actions,
        training='Train1400 only',no_test1000=True,resume_prior_epoch=start))
    for h in pair.heads.values():h.eval()
    return pair

def run(path,pin):
    p=permit_boot(path,pin); identity=abi()
    import torch
    import entry as E
    import heads as H
    import b_night_checkpoint as C
    req(os.environ.get('CUDA_VISIBLE_DEVICES')=='0' and os.environ.get('MMD_QUEUE_RUN_TOKEN'),'real supervised GPU only')
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    pp,out,guard=E.admission(path,pin)
    req(pp==p and torch.cuda.get_device_capability(0)==(12,0) and torch.cuda.is_bf16_supported(),'wrong native lease and SM120 ABI')
    torch.cuda.set_per_process_memory_fraction(p['max_reserve_bytes']/torch.cuda.get_device_properties(0).total_memory)
    try:
        E.pub(out/'native-abi.json',identity)
        sys.path.insert(0,str(E.OLD/'code')); started=time.monotonic();guard()
        ft,m,h=E.model_native(True);ft.seed_everywhere()
        history=E.prepared_history(ft,p)
        parity=E.prove_prefix(out,ft,m,guard,history)
        req(time.monotonic()-started<720.,'first native prep plus 32 identities exceeds original admission bound')
        pair=fit(E,H,C,p,out,ft,m,h,guard,time.monotonic()-started)
        if pair is not None:E.evaluation(out,ft,m,guard,history,pair)
    except BaseException as exc:
        if not (out/'engineering-stop.json').exists():
            E.pub(out/'engineering-stop.json',dict(outcome='STOP_KEEP_SEALED_CHECKPOINTS',error=repr(exc),
                no_automatic_retry=True,gpu_release='actual native night parent must complete'))
        raise

def main():
    a=argparse.ArgumentParser();sp=a.add_subparsers(dest='mode',required=True);sp.add_parser('abi')
    r=sp.add_parser('run');r.add_argument('permit',type=Path);r.add_argument('sha')
    q=a.parse_args()
    if q.mode=='abi':
        req(os.environ.get('CUDA_VISIBLE_DEVICES')=='','cold ABI validation only')
        print(json.dumps(abi(True),allow_nan=False,sort_keys=True))
    else:run(q.permit,q.sha)
if __name__=='__main__':main()
