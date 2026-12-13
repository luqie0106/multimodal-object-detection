"""HG1 HS once, on the finalized KD-e10 same-slot ZIP and its prompt cache. No model loading."""
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile
import os,sys,time,hashlib,json,resource
root=Path.cwd()
base=Path(__file__).resolve().parent
run=base/'delivery'
prod=root/'runs/production'
parent=prod/'kd-e10-production-20261213'
assert (parent/'exit').read_text().strip()=='0' and (parent/'stage').read_text().strip()=='complete'
pool='P13-swap3-KD10x2'
ident=pool+'-SAM33-Agree20'
orig=parent/'delivery'/ident/'results.zip'
cache=parent/'geometry-cache'/pool
s0=parent/'delivery'/pool/'fused_predictions.json.gz'
old_hs=prod/'kiro-hg1-20261213a'
g1=root/'runs/research/sam-geometry-20261212/src/research/sam_geometry_20261212'
sys.path[:0]=[str(old_hs/'research/kiro/hedge'),str(g1),str(root)]
import hedge as H
C,V,R,B=H.setup(g1)
from r15_score import read
from r32_cross_package import results_audit
from make_results_zip import check_archive
from e05_competition_eval import top_predictions
assert os.environ['CUDA_VISIBLE_DEVICES']==''
assert C.sha(H.__file__)=='775c64197222b8f89f104a9245fe2b113b8b663e0d0bf2498b8839ae927ee6b1'
assert C.sha(H.PROTOCOL)=='a80d70130cd7cfa399927840607e2db9e7a48c54b40d3aa1ee114c8091a5d104'
assert C.sha(R.__file__)=='07728110597f482daae015675b1d4b11e720c3476010dd3c877feb5a64c494da'
assert C.sha(old_hs/'delivery/P13-swap3-SAM33-Agree20-HS/results.zip')=='ddd8b273b3ff76f8f998a9e189de15573fba55bca66bb7937d7aa146cda0dcda'
f=read(s0.parent/'manifest.json')
p=read(orig.parent/'manifest.json')
assert f['exit_code']==p['exit_code']==0 and p['id']==ident and p['parent']==pool
assert f['plan_sha256']=='ebeb8e2e089106ba4ace87e757923fecf2d3106c328cc84509302061194b3dc6'
assert p['plan_sha256']=='adfbb4cde83bbc85999bb794a8c8020343603dfd93790fa46612889cc8b2f149'
assert f['extra_input']['ema_updates']==7000
assert (p['sam_alpha'],p['agree_strength'],p['agree_floor'])==(.33,.20,.001)
assert C.sha(orig)==p['results_sha256'] and C.sha(s0)==f['prediction_sha256']==p['parent_bank_sha256']
s=list(read(s0))
digest=hashlib.sha256()
for k in s:
    path=C.evidence_path(cache,k)
    for key in (path,path.with_suffix('.agree.npy')):
        digest.update(bytes.fromhex(C.sha(key)))
assert digest.hexdigest()==p['cache_sha256']
assert len(s)==1000
anchor=check_archive(orig,s)
assert all(b==top_predictions(b) for b in anchor.values())
native=H.assemble
def audited(prim,extra,limit=100):
    pred,flags=native(prim,extra,limit)
    keep=[b for b,f in zip(pred,flags) if not f]
    assert keep==prim[:len(keep)] and pred==top_predictions(prim+extra)
    audit.append((flags,len(keep)))
    return pred,flags
H.assemble=audited
arm='HS'
audit=[]
start=time.monotonic()
cpu=time.process_time()
out=run/(ident+'-'+arm)
H.cmd_produce(SimpleNamespace(arm=arm,s0=s0,member=None,
  member_selector='',package=orig,source_name='base',intensity=.33,evidence=cache,samg1=g1,out=out))
rc=read(out/'receipt.json')
qa=results_audit(out/'results.zip',s)
assert len(audit)==len(s) and rc['lambda']==.03 and rc['iou_window']==[.50,.995] and qa['boxes']==rc['archive_boxes']
c=rc['counts']
assert qa['boxes']==c['primaries']-c['primaries_displaced']+c['hedges_in_top100']
with ZipFile(orig) as old, ZipFile(out/'results.zip') as new:
    for k,(flags,n) in zip(sorted(s),audit):
        name=k+'.txt'
        lines=new.read(name).splitlines()
        assert len(flags)==len(lines) and [line for line,f in zip(lines,flags) if not f]==old.read(name).splitlines()[:n]
result=dict(**rc,qa=qa,id=out.name,parent=ident,parent_manifests={k:C.sha(x.parent/'manifest.json') for k,x in [('fusion',s0),('agree',orig)]},
    frozen_hg1='cda16af1a8ad5303604d8e600bb62c87a5d12373',same_slot='RGB60x2 -> KD-e10x2',sw1=False,extra_forward_passes=0,
    retained_originals=sum(n for f,n in audit),original_txt_rows_byte_exact=True,
    score_stable_top100=True,images_with_hedges=sum(any(f) for f,n in audit),
    images_displacing_originals=sum(n<len(anchor[k]) for k,(f,n) in zip(sorted(s),audit)),
    max_rows=max(len(f) for f,n in audit),cache_digest=digest.hexdigest(),cpu_s=time.process_time()-cpu,
    wall_s=time.monotonic()-start,process_peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    gpu=0,test_labels_read=False,submitted=False,online_score=None)
C.write_json(base/(arm+'.json'),result)
print('OK',arm,qa)
