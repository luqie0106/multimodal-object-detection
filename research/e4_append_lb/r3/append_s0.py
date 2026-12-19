"""Minimal exact E4 Append -> existing LB production SAM tail. Reviewer preview only."""
import argparse
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import struct
import time

ROOT=Path.home()/'projects/mmd'
PR=ROOT/'runs/production'
RES=PR/'e4-append-lb-realhs-20261219a-r3'
LB=PR/'swin-lb-add2-realhs-20261218a-after-sidecar'
ORD_PRIOR=PR/'e4-append-lb-realhs-20261219a-r2'
ORD_TERMINAL='49c820239812aceea52ea4e33497b9e304daa356e0bcd08faa51cff03e6375b5'
ORD_SERVICE='05099a6b1a6a0dc2abd39956118f09a2f868d96d72e85d61a97412c4ba33a4d4'
ORD_PERMIT='ba0cca3a6bde75da7c2b073f53e6dc0308f5d64ce169f214ec83d400bd54d459'
ORD_SEAL='a1d53d86f2a86b35b9872d44d075c1bfb2ed9ea2241b59bc1ac901b478778441'
ORD_BANK='e0ffdaa9ff32d5c5e0a929b1385960fd2e7b8b25eaa493010cd87b08fbf288d1'
LB_ANCHOR='0efc526ecf91deaefa0d537f6af952adc538ddb77ee8473271a73af86fd71916'
OLD=PR/'r16-lb-realhs-20261218a/source'
E4=ROOT/'runs/research/e4-independent-set-20261219a-r2'
P=ROOT/'runs/research/ecdet-x-context-paired-20261219a-r1/arms/ORDINARY'
PROD_SHA='93e61055458002464ec169f6b578605fa28f8463283ed17598a7977846deb507'
LB_S0='53a7673491b362c43a4f708767203aa4e7b63feab5f8d73690bcc353ac83d5a0'
CHECKPOINT='741d7931d8e9ae0641afb5d508e1e6788c3e90d437797162886bb4564501e9fe'
E4_COMPLETE='ed7873af13adfc8a31664d8ccaa84afa27b23e5e55e12eeb7c9b518c5049269d'
E4_MECH='98fefa81e4f4052f158b84c54de751f07fc4802f39943dfaf1dd4753a52b59bc'
IMMUTABLE={
 'geometry.py':'686f424b2d1f2af4b51c18c26056b47fd625ff5c6b99dcc1f3bdaaf858ceee3e',
 'sealed.py':'eb18faff59d6fb7a13e6b7124044a243372d57197b04f1d8eb7f150655c1b6b0',
 'sam-contracts.json':'d6e7ee7d1f74dfb46d8ba6b0f46b29a199b6e798b8c33b408f07006e45ec3dc1',
 'inputs.json':'23ee67551cd64e09b9a292a49cfd6d5b80a055459983ed0741432f70c4b43902'}
TEST_ID='247dc78ba0ae15b9653ab25dec60cef3ef8b2efdd58acbc272852609dd971931'
DIMS='8cee7033f670b7c8ede40c0cafb0fd4b800593f36b6ec0e7caef4817388625b5'
HARD_UNIX=1797688800  # 2026-12-19 22:00 Beijing
LIM=dict(det_gpu_s=180,sam_gpu_s=540,gpu_total_s=720,cpu_s=1080,wall_s=1560,
         memory=8<<30,reserved=int(4.6*(1<<30)),disk=int(.55*(1<<30)),swap=0)
FROZEN='EXACT_E4_APPEND_ORDINARY_E2_ONLY_ON_SEALED_LB61_8'
RELEASE_OWNER='Sentinel_0654fa54f3fc8191b008b43e5aa25b04'

def ensure(b,m):
    if not b:raise ValueError(m)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def checked(p,h):
    ensure(p.is_file() and not p.is_symlink() and sha(p)==h,'changed pinned input: '+str(p))
    return p
def read(p):
    return json.loads(p.read_bytes())
def put(p,z):
    q=p.with_name('.'+p.name+'.pending')
    with q.open('x') as f:
        json.dump(z,f,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    os.link(q,p);q.unlink()
    d=os.open(p.parent,os.O_DIRECTORY)
    try:os.fsync(d)
    finally:os.close(d)
def gz(p,z):
    q=p.with_name('.'+p.name+'.pending')
    with q.open('xb') as f:
        with gzip.GzipFile(fileobj=f,filename='',mtime=0,compresslevel=2) as g:
            g.write(json.dumps(z,allow_nan=False,separators=(',',':')).encode())
        f.flush();os.fsync(f.fileno())
    os.link(q,p);q.unlink()
def load(p):
    with gzip.open(p,'rt') as f:return json.load(f)

def source(at,h,n):
    p=checked(at,h);m=importlib.util.spec_from_file_location(n,p)
    x=importlib.util.module_from_spec(m);m.loader.exec_module(x);return x

def approved(p,d):
    z=read(checked(p,d))
    ensure(RELEASE_OWNER is not None and z['authorization']==RELEASE_OWNER and z['scope']==FROZEN
       and z['hard_unix']==HARD_UNIX and z['approval_publish_at'] and z['checkpoint_sha256']==CHECKPOINT and z['frozen_e4_sha256']==E4_COMPLETE and
       z['lb_s0_sha256']==LB_S0 and z['lb_zip_sha256']==PROD_SHA and z['limits']==LIM
       and z['test_image_identity_sha256']==TEST_ID and z['dimensions_sha256']==DIMS and
       z['new_submission_package_count']==1 and z['no_auto_submit'] is True and
       z['code_sha256']['append_s0.py']==sha(Path(__file__)) and os.environ.get('INVOCATION_ID')
       and Path.cwd().resolve()==ROOT and p.resolve().parent==RES and not RES.is_symlink(),
       'requires later specific independent owner-approved release, not preparation')
    return z

def anchor_geometry():
    # Exactly the actual historical R16 path used to regenerate every LB TXT.
    # Only replace its output root and input S0 reader *before* any call.
    # Old sealed.verify still validates its immutable = LB parent.
    for n,h in IMMUTABLE.items():checked(OLD/n,h)
    sys.path.insert(0,str(OLD))
    g=source(OLD/'geometry.py',IMMUTABLE['geometry.py'],'exact_old_r16_geometry')
    ensure(g.LB==LB and g.LB_S0==LB_S0 and g.BASE_ZIP==PROD_SHA,'same original LB R16 geometry closure')
    g.RUN=RES;g.CACHE=RES/'geometry-cache'
    def replacement():
        x=read(RES/'fusion.json')
        ensure(x['scope']==FROZEN and x['lb_s0_sha']==LB_S0 and x['original_lb_s0_exact_images']==1000,
               'unsealed prepared append S0')
        return g.load_bank(RES/'append_s0.json.gz',x['prediction_sha256'])
    g.tr=replacement
    return g

def frozen_scope():
    sys.path.insert(0,str(ROOT))
    from postproc_eval import CUTOFF
    exact=source(E4/'source/mechanism.py',E4_MECH,'true_e4_append')
    prev=read(checked(E4/'result/complete.json',E4_COMPLETE))
    ensure(prev['outcome']=='COMPLETE_E4_FROZEN_H600' and prev['gpu']==0 and prev['Test1000'] is False and
           exact.LAM==.03 and exact.DUP==.98 and
           CUTOFF==exact.CUTOFF==struct.unpack('f',struct.pack('f',.001))[0],
           'actual E4 mechanism or canonical float32 cutoff identity mismatch')
    return exact

def prior_ord():
    # New invocation uses the previously authorized 1000-image bank exactly;
    # its producer receipt binds the original permit rather than the new retry.
    term=read(checked(ORD_PRIOR/'complete.json',ORD_TERMINAL))
    serv=read(checked(ORD_PRIOR/'service.json',ORD_SERVICE))
    old=read(checked(ORD_PRIOR/'authorized.json',ORD_PERMIT))
    p=read(checked(ORD_PRIOR/'ord-test-sealed.json',ORD_SEAL))
    ensure(term['outcome']=='ENGINEERING_STOP' and term['authorization']==old['authorization']==RELEASE_OWNER and
           term['scope']==old['scope']==FROZEN and term['stages']['ord_test1000']['exit']==0 and
           term['stages']['fixed_append']['exit']==1 and term['package'] is None and
           serv['terminal_sha256']==ORD_TERMINAL and serv['returncode']==1 and
           serv['actual_service']['MainPID']==serv['actual_service']['ControlPID']=='0' and
           not serv['actual_service']['ControlGroup'],'read original worker terminal with sealed ORD, not a package')
    ensure(p['outcome']=='ORD_E2_SINGLE_NATIVE_TEST1000_EXPORT' and p['images']==1000 and
           p['checkpoint_sha256']==old['checkpoint_sha256']==CHECKPOINT and p['split']=='Test1000' and
           p['labels_read'] is False and p['bf16_fp32_post'] is True and p['training'] is False and
           p['test_image_identity_sha256']==old['test_image_identity_sha256']==TEST_ID and
           p['permit_sha256']==ORD_PERMIT and p['bank_sha256']==ORD_BANK,'same previously sealed native ORD')
    bank=checked(ORD_PRIOR/'ord-test-native300.json.gz',ORD_BANK)
    ar=read(checked(ORD_PRIOR/'anchor.json',LB_ANCHOR))
    ensure(ar['lb_s0_sha']==LB_S0 and ar['lb_zip_sha']==PROD_SHA and ar['original_lb_final_txt_exact_images']==1000,
           'reuse verified byte-for-byte LB anchor, no replay')
    return p,bank

def append(approval):
    exact=frozen_scope()
    p,bank=prior_ord()
    from r9_cpu.d2_rt_duplicates_lib import nms
    from postproc_eval import submit
    g=anchor_geometry()
    doc=load(bank)
    parent=g.lb()
    ensure(len(parent)==1000 and set(parent)==set(doc['rows']) and doc['checkpoint_sha256']==CHECKPOINT and
           doc['schema']=='ORD_E2_TEST1000_BF16_FP32_RAW300','native row contract')
    count=Counter();rows={}
    journal=RES/'append-seat-lineage.jsonl.gz'
    with gzip.open(journal,'xt',compresslevel=1) as dst:
        for s,b in parent.items():
            # Exactly ORD source ingress of E4 H600: no early Top100, .001 then .70 score-stable NMS.
            d=doc['rows'][s]
            ensure(len(d)<=300,'not original postprocessor raw300')
            native=nms([exact.box(v) for v in d if v[5]>=.001],.70)
            ext,pos,orig,_,_,m=exact.prepare(b,native)
            r=[b[i] if k=='R' else ext[i] for k,i in pos]
            ensure(len(r)<=100 and submit(r,0)==r and len({orig[i] for k,i in pos if k=='E'})==sum(k=='E' for k,i in pos),
                   'immutable original E4 Append position / order / capacity')
            count.update(m)
            count['append_rows']+=sum(k=='E' for k,i in pos);count['images_changed']+=int(r!=b)
            count['old_displaced']+=len(b)-sum(k=='R' for k,i in pos)
            rows[s]=[exact.row(v) for v in r]
            dst.write(json.dumps([s,[[j,orig[i]] for j,(k,i) in enumerate(pos) if k=='E']],separators=(',',':'))+'\n')
    ff=RES/'append_s0.json.gz';gz(ff,rows)
    put(RES/'fusion.json',dict(scope=FROZEN,original_lb_s0_exact_images=1000,current_lb_zip_sha=PROD_SHA,
           lb_s0_sha=LB_S0,prediction_sha256=sha(ff),lineage_sha256=sha(journal),official_e4_sha256=E4_COMPLETE,
           donor_row_sha256=p['bank_sha256'],images=len(rows),source_count=28,source_weight_total=50.5,
           counts=dict(count),no_wbf_replay=True,no_new_vote=True,submitted=False))

def main():
    a=argparse.ArgumentParser();a.add_argument('stage',choices=('anchor','append','plan','sam','emit'))
    a.add_argument('permit',type=Path);a.add_argument('permit_sha')
    q=a.parse_args();p=approved(q.permit,q.permit_sha)
    ensure(q.permit==RES/'authorized.json' and time.time()<HARD_UNIX,'single authorization with absolute 22:00 Beijing closure')
    if q.stage=='append':
        ensure(os.environ.get('CUDA_VISIBLE_DEVICES')=='','Append CPU only')
        return append(p)
    g=anchor_geometry()
    if q.stage!='sam':ensure(os.environ.get('CUDA_VISIBLE_DEVICES')=='','non-SAM CPU-only stage')
    if q.stage=='anchor':raise ValueError('prior exact LB anchor retained; do not replay')
    if q.stage=='plan':return g.plan_sam()
    if q.stage=='sam':
        miss=read(RES/'prompt-plan.json')['new_unique_prompts']
        ensure(bool(miss)==(os.environ.get('CUDA_VISIBLE_DEVICES')=='0'),'zero additional SAM on exactly complete cache')
        if miss:
            rem=float(os.environ['K_SAM_DEADLINE'])-time.monotonic()
            ensure(10<rem<=min(LIM['sam_gpu_s'],HARD_UNIX-time.time()-1),'original one SAM phase bounded by 22:00')
        return g.sam()
    g.emit()
    z=read(RES/'package.json')
    ensure(z['images']==1000 and z['classes']==12 and z['crc_pass'] is True and
           z['max_rows']<=100 and z['submitted'] is False,'exact single preserved package')
    put(RES/'append-e4-receipt.json',dict(outcome='ONE_E4_APPEND_LB_OFFLINE_PACKAGE',parent_sha=PROD_SHA,
          package_sha=z['zip_sha256'],no_auto_submit=True,no_additional_variants=True,protocol=FROZEN))

if __name__=='__main__':main()
