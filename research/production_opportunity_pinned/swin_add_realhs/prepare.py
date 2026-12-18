"""Build private task-local source from the prior proven production modules."""
import hashlib,json,shutil,sys
from pathlib import Path

F='346cf62124e3ccb77d3bed40b2e3409e37a6b8fb7bf650d14e79eae27bab3c49'    # VP12 V0 actual append
G='2eca61d0037010bced34ef0736bb6448089eabacf654f5defeb1c67faac23bad'    # 1280 proven exact SAM
PINS={'inputs.json':'23ee67551cd64e09b9a292a49cfd6d5b80a055459983ed0741432f70c4b43902',
      'sam-contracts.json':'d6e7ee7d1f74dfb46d8ba6b0f46b29a199b6e798b8c33b408f07006e45ec3dc1',
      'anchor-plan.json':'d5c32e1ce0d64856d921eec747604c701996ddb8b6b4b9a1f75c9dc9d9d8b328'}
IDS=('swin-l-e6-add2-realhs-20261218a','swin-b-e10-add2-realhs-20261218a','swin-lb-add2-realhs-20261218a')


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def ref(p,h):assert sha(p)==h, ('known baseline code/inputs',p);return p.read_text()


def edit(s,a,b):assert s.count(a)==1,a;return s.replace(a,b)


def assemble(vp,high):
    f=ref(vp/'fusion.py',F)
    f=edit(f,'from sealed import (ROOT,RUN,SOURCE,LEFT,SLOT,ARM,RF_OLD,RF_OLD_CAND,CONTRACTS,sha,atomic,input_record)',
           'from sealed import (ROOT,RUN,SOURCE,LEFT,ARMS,ARM,RF_OLD,RF_OLD_CAND,CONTRACTS,sha,atomic,input_record,bank)')
    start=f.index(" q=read(RUN/'native/report.json')")
    end=f.index(' result={}',start)
    f=f[:start]+''' irx=load_bank(ROOT/LEFT['detector'],LEFT['candidate_sha256'],stems)
 extra['IRX-real']=shape(irx,stems)
 del irx
 native_shas={};dose=[];admitted={}
 for a in ARMS:
  path,release,digest=bank(a)
  extra['Swin-'+a]=shape(load_bank(path,release['prediction_sha'],stems),stems)
  dose.append(['Swin-'+a,2])
  admitted[a]=sum(map(len,extra['Swin-'+a].values()))
  assert admitted[a]>0
  native_shas[a]=dict(report_sha=digest,bank_sha=release['prediction_sha'])
 adds=[*job['r45'],['IRX-real',2],*dose]
 P._S['jobs'][ARM]=(case,adds,job['tau'],model)
'''+f[end:]
    f=edit(f,"st,rows=P.predict((s,SLOT))","st,rows=P.predict((s,ARM))")
    f=edit(f,"print('VP12_FUSED',j,flush=True)","print('SWIN_FIXED_FUSED',ARM,j,flush=True)")
    f=edit(f,"RUN/'vp12_s0.json.gz'","RUN/'swin_s0.json.gz'")
    f=edit(f,"reference_slots=26,source_count=27,source_weights=ww+[2],total_weight=48.5,",
           "reference_slots=26,source_count=26+len(ARMS),source_weights=ww+[2]*len(ARMS),total_weight=46.5+2*len(ARMS),")
    f=edit(f,"changed_s0_images=changes,new_source=SLOT,slot_weight=2,","changed_s0_images=changes,new_sources=list(ARMS),slot_weight=2,")
    f=edit(f,"raw_candidate_sha256=q['candidate_sha256']","native_shas=native_shas,admitted_rows=admitted")
    g=ref(high/'geometry.py',G)
    g=edit(g,"from sealed import ROOT, RUN, LEFT, CONTRACTS as c, LIM, sha, atomic","from sealed import ROOT, RUN, LEFT, CONTRACTS as c, LIM, sha, atomic, ARM, APPROVAL, task_path")
    g=edit(g,'return [("anchor",b,ROOT/LEFT["cache"])]','''ret=[("anchor",b,ROOT/LEFT["cache"])]
    for a in read(RUN/"donors.json")["verified"]:
        donor=task_path(a)
        f=read(donor/"fusion.json")
        ret.append((a,load_bank(donor/"swin_s0.json.gz",f["prediction_sha256"]),donor/"geometry-cache"))
    return ret


def donor_proof():
    good=[]; rejected={}
    for a in {"L":(), "B":("L",), "LB":("L","B")}[ARM]:
        try:
            root=task_path(a)
            old=read(root/"complete.json")
            assert old["approval"]==APPROVAL and old["arm"]==a and old["outcome"]=="COMPLETE"
            s0=load_bank(root/"swin_s0.json.gz",old["assets"]["swin_s0.json.gz"])
            assert read(root/"source/sam-contracts.json")==c
            assert read(root/"sam.json")["model_commit"]==params["model"]["commit"]
            xp=root/"delivery/results.zip"
            assert sha(xp)==old["package"]["zip_sha256"]
            with ZipFile(xp) as z:
                for stem,b in s0.items():
                    ev=C.read_evidence(root/"geometry-cache",stem,{"base":s0},dims[stem])["base"]
                    prim=[C.Box(row.category,tuple(float(f"{x:.8f}") for x in row.xywh),float(f"{row.confidence:.8f}"))
                          for row in adjusted(b,ev,dims[stem])]
                    final,_=do_hs(b,ev,dims[stem],prim)
                    assert text(final)==z.read(stem+".txt"), "previous donor final TXT"
            good.append(a)
        except (AssertionError,ValueError,KeyError,OSError) as e:
            rejected[a]=type(e).__name__
    atomic(RUN/"donors.json",dict(verified=good,rejected=rejected))''')
    assert g.count('RUN/"x1280_s0.json.gz"')==2
    g=g.replace('RUN/"x1280_s0.json.gz"','RUN/"swin_s0.json.gz"')
    g=edit(g,'{"anchor":replay,"sam":sam,"emit":emit}', '{"anchor":replay,"donors":donor_proof,"sam":sam,"emit":emit}')
    return f,g


def prepare(root,source,recovery=False):
    assert len(source)==40 and set(source)<=set('0123456789abcdef')
    base=root/'runs/production';vp=base/'vp12-v0-realhs-20261217a/source';hi=base/'highres1280-xfinal4-realhs-20261218a/source'
    for f,h in PINS.items():ref(vp/f,h)
    f,g=assemble(vp,hi)
    ids=[x+('-after-sidecar' if recovery else '') for x in IDS]
    for x in ids:assert not (base/x).exists(),x
    own=Path(__file__).resolve().parent
    for x in ids:
        d=base/x/'source';d.mkdir(mode=0o700,parents=True)
        for n in PINS:shutil.copyfile(vp/n,d/n)
        for n in ('sealed.py','native.py','run.py'):shutil.copyfile(own/n,d/n)
        for n,s in [('fusion.py',f),('geometry.py',g)]:(d/n).write_text(s)
        for n in d.glob('*.py'):compile(n.read_text(),str(n),'exec')
        (d/'ready.json').write_text(json.dumps(dict(source=source,files={p.name:sha(p) for p in sorted(d.iterdir())}),indent=2)+'\n')


if __name__=='__main__':prepare(Path(sys.argv[1]),sys.argv[2],sys.argv[3:]==['--recovery'])
