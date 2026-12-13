"""One CPU-only SAM50 replay of the already verified RPSB geometry."""
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path
from zipfile import ZipFile

start=time.monotonic()
root=Path.cwd()
stage=Path(__file__).resolve().parent
p=json.loads((stage/"frozen.json").read_text())
assert os.environ["CUDA_VISIBLE_DEVICES"]==""
prior=root/"runs/production/historical-sam-agree-20261213"
sys.path.insert(0,str(prior/"source"))
import produce as M

n=p["arm"]
reference=prior/"delivery"/(n+"-SAM33-Agree20")
z33=reference/"results.zip"
ref=M.P.read(reference/"manifest.json")
assert M.C.sha(z33)==p["reference_zip_sha256"]==ref["results_sha256"]
assert M.C.sha(Path(M.__file__))==ref["source_sha256"]
assert M.C.sha(prior/"source/frozen.json")==ref["plan_sha256"]
assert (ref["sam_alpha"],ref["agree_strength"],ref["agree_floor"])==(.33,.20,.001)
assert (p["alpha_from"],p["alpha_to"],p["agree"],p["agree_floor"])==(.33,.50,.20,.001)
bank_path=root/M.p["arms"][n]["parent"]/"fused_predictions.json.gz"
assert M.C.sha(bank_path)==ref["parent_bank_sha256"]
bank=M.E.unpack(M.P.read(bank_path))
cache=prior/"geometry-cache"/n
h=hashlib.sha256()
new={}
diff=0
with ZipFile(z33) as old:
    assert len(bank)==len(old.namelist())==1000
    for stem, boxes in bank.items():
        size=M.dims[stem]
        path=M.C.evidence_path(cache,stem)
        agree=path.with_suffix(".agree.npy")
        for f in (path,agree):
            h.update(bytes.fromhex(M.C.sha(f)))
        ev=M.C.read_evidence(cache,stem,{"base":bank},size)["base"]
        orig,q=M.adjust(boxes,ev,size)
        assert M.np.array_equal(M.np.load(agree,allow_pickle=False),q)
        original=old.read(stem+".txt")
        assert M.text(orig)==original
        target,_,_=M.C.apply(boxes,ev,size,"S2",M.params["strategies"]["S2"])
        # Same full-precision interpolation as the previous frozen SAM50 production.
        geometry=[x if x is y else M.C.Box(x.category,
                  tuple(i+.50*(j-i) for i,j in zip(x.xywh,y.xywh)),x.confidence)
                  for x,y in zip(boxes,target)]
        tmp=[]
        for b,v in zip(geometry,q):
            s=b.confidence
            u=s-.20*max(s-.001,0)*(1-float(M.np.clip(v,0,1)))
            tmp.append(M.C.Box(b.category,b.xywh,u))
        new[stem]=sorted(tmp,key=lambda b:-b.confidence)
        assert [(b.category,b.confidence) for b in new[stem]]==[(b.category,b.confidence) for b in orig]
        diff+=sum(a.xywh!=b.xywh for a,b in zip(new[stem],orig))
assert h.hexdigest()==ref["cache_sha256"] and diff>0
d=stage.parent/"delivery"/p["id"]
d.mkdir(parents=True,exist_ok=False)
z50=d/"results.zip"
M.write_archive(new,z50)
audit=M.results_audit(z50,list(bank))
with ZipFile(z50) as z:
    assert z.testzip() is None and len(z.namelist())==1000
    assert all(z.read(s+".txt")==M.text(rows) for s,rows in new.items())
r=dict(id=p["id"],parent=n,reference_results_sha256=ref["results_sha256"],
       original_bank_sha256=ref["parent_bank_sha256"],cache_sha256=h.hexdigest(),
       plan_sha256=M.C.sha(stage/"frozen.json"),source_sha256=M.C.sha(__file__),
       result_sha256=M.C.sha(z50),alpha=.50,agree=.20,agree_floor=.001,
       audit=audit,reference_txt_replayed=1000,changed_geometry_rows=diff,
       class_confidence_and_order_identical=True,gpu_forward=0,exit_code=0,
       wall_seconds=time.monotonic()-start,cpu_seconds=time.process_time(),
       max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
       submitted=False,online_score=None)
M.C.write_json(d/"manifest.json",r)
print(json.dumps(r,ensure_ascii=False))
