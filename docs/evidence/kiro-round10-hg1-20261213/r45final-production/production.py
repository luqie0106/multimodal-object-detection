"""Single R45 Final-only member hypothesis using the HG1 generic member route to the same immutable ZIP; no model or split loading."""
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile
import os,sys,time,hashlib,json,resource
root=Path.cwd()
base=Path(__file__).resolve().parent
run=base/'delivery'
prod=root/'runs/production'
ident='P13-swap3-SAM33-Agree20'
orig=prod/'historical-sam-consistency-20261213/delivery'/ident/'results.zip'
cache=prod/'sam-dose-20261213/geometry-cache'
s0=prod/'full-fusion-20261213a/delivery/P13-swap3/fused_predictions.json.gz'
g1=root/'runs/research/sam-geometry-20261212/src/research/sam_geometry_20261212'
sys.path[:0]=[str(base/'research/kiro/hedge'),str(g1),str(root)]
import hedge as H
C,V,R,B=H.setup(g1)
from r15_score import read
from r32_cross_package import results_audit
from make_results_zip import check_archive
from e05_competition_eval import top_predictions
assert os.environ['CUDA_VISIBLE_DEVICES']==''
assert C.sha(H.__file__)=='775c64197222b8f89f104a9245fe2b113b8b663e0d0bf2498b8839ae927ee6b1'
assert C.sha(H.PROTOCOL)=='a80d70130cd7cfa399927840607e2db9e7a48c54b40d3aa1ee114c8091a5d104'
assert C.sha(orig)=='d05dc4d4adef491d44f687dcb5e2a7b679e654a889246cefd35f0779a6c20f62'
assert C.sha(s0)=='1536903f2f77b5f666da2b650ec664fae8b478cb54f1d6d46b89966b355417c7'
s=list(read(s0))
digest=hashlib.sha256()
for k in s: digest.update(bytes.fromhex(C.sha(C.evidence_path(cache,k))))
assert digest.hexdigest()=='a8bff43f6238316b02ca1a2ee10d154f5b46fc944830f81cdd9648dd76498682'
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
for arm in ('HR45Final',):
    audit=[]
    start=time.monotonic()
    cpu=time.process_time()
    out=run/(ident+'-'+arm)
    H.cmd_produce(SimpleNamespace(arm='HE',s0=s0,member=base/'r45final-member.json.gz',
      member_selector='',package=orig,source_name='base',intensity=.33,evidence=cache,samg1=g1,out=out))
    rc=read(out/'receipt.json')
    rc['kiro_internal_dispatch']=rc.pop('arm')
    rc.update(arm=arm,hedge_member='R45 Final72',HS=False,ECDet_hedge=False)
    assert rc['inputs_sha256']['member']==read(base/'member.json')['member_sha256']
    assert rc['iou_window']==[.5,.995]
    qa=results_audit(out/'results.zip',s)
    assert len(audit)==len(s) and rc['lambda']==.03 and qa['boxes']==rc['archive_boxes']
    c=rc['counts']
    assert qa['boxes']==c['primaries']-c['primaries_displaced']+c['hedges_in_top100']
    with ZipFile(orig) as old, ZipFile(out/'results.zip') as new:
        for k,(flags,n) in zip(sorted(s),audit):
            name=k+'.txt'
            lines=new.read(name).splitlines()
            assert len(flags)==len(lines) and [line for line,f in zip(lines,flags) if not f]==old.read(name).splitlines()[:n]
    result=dict(**rc,qa=qa,retained_originals=sum(n for f,n in audit),original_txt_rows_byte_exact=True,
        score_stable_top100=True,images_with_hedges=sum(any(f) for f,n in audit),
        images_displacing_originals=sum(n<len(anchor[k]) for k,(f,n) in zip(sorted(s),audit)),
        max_rows=max(len(f) for f,n in audit),cache_digest=digest.hexdigest(),cpu_s=time.process_time()-cpu,
        wall_s=time.monotonic()-start,process_peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        gpu=0,test_labels_read=False,submitted=False,online_score=None)
    C.write_json(base/(arm+'.json'),result)
    C.write_json(out/'receipt.json',result)
    print('OK',arm,qa)
