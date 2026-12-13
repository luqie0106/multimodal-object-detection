"""One frozen M1 retrieval shared by MG/MG_HS. Both calls delegate to Kiro's original producer."""
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile
import io, os, sys, hashlib, json, time
start=time.monotonic()
base=Path(__file__).resolve().parent
prod=Path('runs/production')
ident='P13-swap3-SAM33-Agree20'
ref=prod/'historical-sam-consistency-20261213/delivery'/ident/'results.zip'
hs=prod/'kiro-hg1-20261213a/delivery'/(ident+'-HS')/'results.zip'
cache=prod/'sam-dose-20261213/geometry-cache'
s0=prod/'full-fusion-20261213a/delivery/P13-swap3/fused_predictions.json.gz'
g1=Path('runs/research/sam-geometry-20261212/src/research/sam_geometry_20261212')
sys.path[:0]=[str(base/'research/kiro/memory'),str(g1.resolve()),str(Path.cwd())]
import memory as M
G=M.G
C,_,_,_=G.setup(g1)
import r15_score as P
from make_results_zip import check_archive,write_archive
from e05_competition_eval import top_predictions
assert os.environ['CUDA_VISIBLE_DEVICES']==''
assert C.sha(ref)=='d05dc4d4adef491d44f687dcb5e2a7b679e654a889246cefd35f0779a6c20f62'
assert C.sha(hs)=='ddd8b273b3ff76f8f998a9e189de15573fba55bca66bb7937d7aa146cda0dcda'
assert C.sha(s0)=='1536903f2f77b5f666da2b650ec664fae8b478cb54f1d6d46b89966b355417c7'
assert C.sha(M.__file__)=='d20f023d1522a2cbad2511016ffa97e29e4ecd983a1ff186df98695d74e1f554'
stems=list(P.read(s0))
digest=hashlib.sha256()
for s in stems: digest.update(bytes.fromhex(C.sha(C.evidence_path(cache,s))))
assert digest.hexdigest()=='a8bff43f6238316b02ca1a2ee10d154f5b46fc944830f81cdd9648dd76498682'
orig=check_archive(ref,stems)
assert len(orig)==1000 and all(v==top_predictions(v) for v in orig.values())
def verify_txt(rows,archive):
    buf=io.BytesIO()
    write_archive(rows,buf)
    with ZipFile(buf) as new,ZipFile(archive) as old:
        assert len(old.namelist())==len(new.namelist())==1000
        assert all(new.read(k)==old.read(k) for k in new.namelist())
verify_txt(orig,ref)
original_build=M.build_memory
shared=None
def once(q,t,cfg,log):
    global shared
    assert len(q)==1000 and len(set(t['stem']))==2000
    if shared is None:
        shared=original_build(q,t,cfg,log)
    else:
        assert tuple(q)==tuple(shared[0])
    return shared
M.build_memory=once
original_arm=M.arm_rows
original_assemble=G.assemble
records={}
def dual_check(prim,dims,stems,mem,plans,parts,rules,sam,hp):
    assert parts=='G' and rules['MG']['alpha']==.5
    if sam is not None:
        assert (hp['lambda'],hp['min_iou_to_primary'],hp['max_iou_to_primary'])==(.03,.5,.995)
        verify_txt(original_arm(prim,dims,stems,mem,plans,'',rules,sam,hp),hs)
    stats=[]; shifted=[]
    def audit(rows,extra,limit=100):
        out,flags=original_assemble(rows,extra,limit)
        assert out==top_predictions(rows+extra)
        s=stems[len(stats)]
        retained=[b for b,f in zip(out,flags) if not f]
        shifted.append(sum(old.xywh!=new.xywh for old,new in zip(prim[s],retained)))
        stats.append((len(extra),sum(flags),len(rows)-len(out)+sum(flags)))
        return out,flags
    G.assemble=audit
    try:
        out=original_arm(prim,dims,stems,mem,plans,parts,rules,sam,hp)
    finally:
        G.assemble=original_assemble
    records[arm]=dict(moved_primaries_retained=sum(shifted),images_retaining_moved=sum(x>0 for x in shifted),
                      eligible=sum(a for a,k,d in stats),kept=sum(k for a,k,d in stats),
                      displaced=sum(d for a,k,d in stats),max_rows=max(map(len,out.values())))
    return out
M.arm_rows=dual_check
sha_mem=None
for arm in ('MG','MG_HS'):
    out=base/'delivery'/(ident+'-'+arm)
    M.cmd_produce(SimpleNamespace(arm=arm,out=out,package=ref,s0=s0 if arm=='MG_HS' else None,
       evidence=cache if arm=='MG_HS' else None,source_name='base',samg1=g1,
       train_root=Path('datasets/Train2000'),images=Path('datasets/Test1000/visible')))
    assert sha_mem in (None,C.sha(out/'memory.json'))
    sha_mem=C.sha(out/'memory.json')
    parsed=check_archive(out/'results.zip',stems)
    records[arm].update(zip_sha256=C.sha(out/'results.zip'),archive_rows=sum(map(len,parsed.values())),
                        predictions_sha256=C.sha(out/'predictions.json.gz'),receipt_sha256=C.sha(out/'receipt.json'))
    if arm=='MG':
        changes=[]
        for s in stems:
            assert [(v.category,v.confidence) for v in orig[s]]==[(v.category,v.confidence) for v in parsed[s]]
            changes.append(sum(x!=y for x,y in zip(orig[s],parsed[s])))
        records[arm].update(moved_after_rounding=sum(changes),affected_images=sum(x>0 for x in changes))
    else:
        oldhs=check_archive(hs,stems)
        records[arm]['images_changed_vs_HS']=sum(parsed[s]!=oldhs[s] for s in stems)
mem,timing=shared
C.write_json(base/'production.json',dict(kiro='a6af35b573e2808e787897016dd93807657f6641',
    frozen=M.config()['hedge'],alpha=.5,ref_sha256=C.sha(ref),hs_sha256=C.sha(hs),s0_sha256=C.sha(s0),
    cache_digest=digest.hexdigest(),ref_hs_txt_byte_exact=True,stable_top100=True,
    train_images=2000,test_images=len(orig),memory_searches=1,memory_sha256=sha_mem,timing_shared_s=timing,
    images_with_neighbours=sum(bool(v['neighbours']) for v in mem.values()),
    neighbours=sum(len(v['neighbours']) for v in mem.values()),
    verified=sum(n['verified'] for v in mem.values() for n in v['neighbours']),
    package=records,gpu=0,submitted=False,online_score=None,seconds=time.monotonic()-start))
