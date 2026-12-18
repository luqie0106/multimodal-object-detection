"""Materialize minimal AB changes from SHA-verified original 1280-only producer."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

BASIS = "6ab45312d3280aefe8792c2c303ebd77e99c1548"
APPROVAL = "Sentinel_69d119b9ad94819184c6bced8a02bbcd"
PINS = {
    "anchor-plan.json": "d5c32e1ce0d64856d921eec747604c701996ddb8b6b4b9a1f75c9dc9d9d8b328",
    "inputs.json": "23ee67551cd64e09b9a292a49cfd6d5b80a055459983ed0741432f70c4b43902",
    "sam-contracts.json": "d6e7ee7d1f74dfb46d8ba6b0f46b29a199b6e798b8c33b408f07006e45ec3dc1",
    "detector.json": "0450f341942067c85d4be8965a818bc1142034843af3aa703edbd7a444dc86e1",
    "fusion.py": "6f0db9b30605b30048b8744af42aec002a5edd81ef4e062e44de36b59278037e",
    "sealed.py": "a8de4fb845d37087f69c91ea9cd71ee60adb70d36422238aad1a3e093d646329",
    "geometry.py": "2eca61d0037010bced34ef0736bb6448089eabacf654f5defeb1c67faac23bad",
    "one_shot.py": "5a5bb47962b84b3a4702e5d13705a6b0ef0aeab28616d399a34eebae48a0cf2b",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rep(text, src, dst):
    assert text.count(src) == 1, src
    return text.replace(src, dst)


def stage(old, out, source):
    assert len(source) == 40 and set(source) <= set("0123456789abcdef")
    for name, pin in PINS.items():
        assert sha(old / name) == pin, ("fixed source", name)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name in PINS.keys() - {"fusion.py", "sealed.py", "geometry.py", "one_shot.py"}:
        shutil.copyfile(old / name, out / name)
    shutil.copyfile(Path(__file__).resolve().with_name("reserve.py"), out / "reserve.py")

    s = (old / "sealed.py").read_text()
    s = rep(s, 'ID="highres1280-xfinal4-realhs-20261218a"',
        'ID="complement-1280-b2-realhs-20261218a"\nA_ONLY=ROOT/"runs/production/highres1280-xfinal4-realhs-20261218a"')
    s = rep(s, 'APPROVAL="user-approved-xfinal4-p0"', f'APPROVAL="{APPROVAL}"')
    s = rep(s, 'DESIGN="f1a4c1425782368373459a80cd6d90c84b97fea8"',
        'DESIGN="cbe08bd8476c270a83d9d2950429b071ffe21a93"')
    s = rep(s, "cpu_s=3000.,wall_s=2100.,det_gpu_s=240.,sam_gpu_s=600.,gpu_total_s=900.,",
        "cpu_s=1800.,wall_s=2100.,det_gpu_s=240.,sam_gpu_s=600.,gpu_total_s=840.,")
    s = rep(s, "memory=10<<30,native_reserved=int(6.8*2**30),reserved=int(4.8*2**30),disk=2<<30",
        "memory=8<<30,native_reserved=int(4.8*2**30),reserved=int(4.8*2**30),disk=512<<20")
    (out / "sealed.py").write_text(s)

    s = (old / "fusion.py").read_text()
    s = rep(s, "from sealed import (ROOT,RUN,SOURCE,LEFT,SLOT,ARM,RF_OLD,RF_OLD_CAND,CONTRACTS,sha,atomic,input_record)",
        "from sealed import (ROOT,RUN,SOURCE,LEFT,SLOT,ARM,RF_OLD,RF_OLD_CAND,CONTRACTS,sha,atomic,input_record,A_ONLY)\nfrom collections import Counter")
    s = rep(s, "q=read(RUN/'native/report.json')",
        "q=read(checked(A_ONLY/'native/report.json','a442b912043e90787e03c325368ec4e1c97d22e6614a478ff296402d04e2a5b6'))\n assert q['candidate_sha256']=='85bc47897b681b4dfd3f62124a0f42feb66b2b4ba174702909ae847d86d10bb5'")
    s = rep(s, "new=shape(load_bank(RUN/'native',q['candidate_sha256'],stems),stems)",
        '''new=shape(load_bank(A_ONLY/'native',q['candidate_sha256'],stems),stems)
 receipt=read(RUN/'reserve-receipt.json')
 assert receipt['images']==receipt['exact_raw']==1000 and not receipt['learned_head']
 assert sha(RUN/'b2_pair.json.gz')==receipt['pair_sha']
 strict=read(checked(RUN/'b2_strict_reserve.json.gz',receipt['reserve_sha']))
 assert strict['guidance_sha']==receipt['pair_sha'] and set(strict['rows'])==set(stems)
 extra['B2-strict-reserve']=unpack({s:[r for _,r in v] for s,v in strict['rows'].items()})
 count=Counter(len(v) for v in extra['B2-strict-reserve'].values())
 assert sum(k*v for k,v in count.items())==receipt['count']['new_rows']
 assert 1000-count[0]==receipt['count']['active_images']>0
 a_anchor=unpack(read(checked(A_ONLY/'x1280_s0.json.gz',
     '4fa3760365f263567e6813c9cfb6fac87f93380783c7cfedf38998fc4626441e')))
 assert set(a_anchor)==set(stems)''')
    s = rep(s, "P._S['jobs']['treatment']=(case,aa,job['tau'],model)",
        "P._S['jobs']['treatment']=(case,aa,job['tau'],model)\n P._S['jobs']['reserve']=(case,[*aa,['B2-strict-reserve',2]],job['tau'],model)")
    s = rep(s, "st,rows=P.predict((s,'treatment'))",
        "active=bool(extra['B2-strict-reserve'][s])\n  st,rows=P.predict((s,'reserve' if active else 'treatment'))\n  if not active:assert rows==a_anchor[s],('exact inactive B2 fallback',j,s)")
    s = rep(s, "out=RUN/'x1280_s0.json.gz'", "out=RUN/'ab_s0.json.gz'")
    s = rep(s, "reference_slots=26,source_count=26,source_weights=ww,total_weight=46.5,",
        "reference_slots=26,source_counts=[26,27],source_weights=ww,total_weights=[46.5,48.5],\n   added_reserve=dict(active_images=1000-count[0],empty_images=count[0],weight=2,real_new_rows=receipt['count']['new_rows']),")
    (out / "fusion.py").write_text(s)

    s = (old / "geometry.py").read_text()
    s = rep(s, "from sealed import ROOT, RUN, LEFT, CONTRACTS as c, LIM, sha, atomic",
        "from sealed import ROOT, RUN, LEFT, CONTRACTS as c, LIM, sha, atomic, A_ONLY")
    s = rep(s, 'return [("anchor",b,ROOT/LEFT["cache"])]',
        '''ds=[("anchor",b,ROOT/LEFT["cache"])]
    if read(RUN/"donor-a.json")["exact_images"]==1000:
        ds.append(("old_a",previous_a(),A_ONLY/"geometry-cache"))
    return ds


def previous_a():
    h="4fa3760365f263567e6813c9cfb6fac87f93380783c7cfedf38998fc4626441e"
    cook=read(A_ONLY/"complete.json")
    assert cook["source"]=="6ab45312d3280aefe8792c2c303ebd77e99c1548"
    assert cook["outcome"]=="COMPLETE" and cook["assets"]["x1280_s0.json.gz"]==h
    assert cook["assets"]["sam.json"]==sha(A_ONLY/"sam.json")=="c243307d928ac36898970daadcfd1540c52dab0e8253787700dad06acb6d7de0"
    assert read(A_ONLY/"sam.json")["model_commit"]==params["model"]["commit"]
    assert read(A_ONLY/"source/sam-contracts.json")==c
    return load_bank(A_ONLY/"x1280_s0.json.gz",h)


def verify_old_a():
    cache=A_ONLY/"geometry-cache"; exact=0
    try:
        bank=previous_a()
        zip0=A_ONLY/"delivery/results.zip"
        assert sha(zip0)=="affce7827dac889472b44c018b0c53dad180ee20bf85408bcce28f2c2c17e3ce"
        with ZipFile(zip0) as z:
            for s,b in bank.items():
                ev=C.read_evidence(cache,s,{"base":bank},dims[s])["base"]
                prim=[C.Box(row.category,tuple(float(f"{x:.8f}") for x in row.xywh),float(f"{row.confidence:.8f}"))
                      for row in adjusted(b,ev,dims[s])]
                final,_=do_hs(b,ev,dims[s],prim)
                assert text(final)==z.read(s+".txt"), "old A final TXT"
                exact+=1
    except (AssertionError,ValueError,KeyError,OSError) as e:
        atomic(RUN/"donor-a.json",dict(exact_images=exact,rejected=True,check=type(e).__name__))
        return
    atomic(RUN/"donor-a.json",dict(exact_images=exact,rejected=False))''')
    assert s.count('RUN/"x1280_s0.json.gz"') == 2
    s = s.replace('RUN/"x1280_s0.json.gz"', 'RUN/"ab_s0.json.gz"')
    s = rep(s, '{"anchor":replay,"sam":sam,"emit":emit}', '{"anchor":replay,"donor":verify_old_a,"sam":sam,"emit":emit}')
    (out / "geometry.py").write_text(s)

    s = (old / "one_shot.py").read_text()
    s = rep(s, "'fusion.py','native.py','detector.json'", "'fusion.py','reserve.py','detector.json'")
    s = s.replace("x1280_xfinal4_realhs", "complement_1280_b2_realhs")
    s = rep(s, "assert 'MMD_GPU_LOCK_FD' not in os.environ",
        """assert 'MMD_GPU_LOCK_FD' not in os.environ
  older=[(i,t) for i,t in enumerate(q['tasks']) if t['spec']['id']=='w-lt-realhs-20261218a']
  here=[i for i,t in enumerate(q['tasks']) if t['spec']['id']==ID]
  assert len(older)==len(here)==1 and older[0][0]<here[0], 'W-LT must precede AB'
  assert older[0][1]['status']=='done', 'W-LT has not completed'
  predecessor=ROOT/'runs/production/w-lt-realhs-20261218a/complete.json'
  prev=read(predecessor)
  assert prev['outcome']=='COMPLETE' and prev['exit_code']==0, 'W-LT not delivered'
  note['wlt_complete_sha']=sha(predecessor)""")
    s = rep(s, "'MemoryMax=10G'", "'MemoryMax=8G'")
    s = rep(s, "'Restart=no','LimitFSIZE=2G'", "'Restart=no','LimitFSIZE=512M'")
    s = rep(s, "  gpu('native_export',NET,'native.py',('export',),LIM['det_gpu_s'])",
        "  child('old_a_cache_proof',SAM,'geometry.py',('donor',))\n  gpu('b2_reserve',NET,'reserve.py',(),LIM['det_gpu_s'])")
    s = rep(s, "'native/report.json','native/candidates.json.gz',\n      'fusion.json','x1280_s0.json.gz'",
        "'native_admission.json','reserve-receipt.json','b2_pair.json.gz','b2_strict_reserve.json.gz','donor-a.json',\n      'fusion.json','ab_s0.json.gz'")
    # A dispatch/pre-service guard can fail before the independently managed worker writes a result.
    s = rep(s, "except BaseException as e:note.update(outcome='ENGINEERING_STOP',error=repr(e))",
        """except BaseException as e:
  note.update(outcome='ENGINEERING_STOP',error=repr(e))
  if not (RUN/'complete.json').exists():
   atomic(RUN/'complete.json',dict(source=p['source'],approval=APPROVAL,design=DESIGN,
          outcome='ENGINEERING_STOP',error=repr(e),exit_code=1,limits=LIM,gpu_lock_seconds=0,
          stage='dispatch',no_auto_submit=True))""")
    # Preserve detailed guard outcomes but make transport failure also nonzero.
    s = rep(s, "print('TERMINAL',note['outcome'],flush=True)",
        "print('TERMINAL',note['outcome'],flush=True)\n raise SystemExit(int(note['outcome']!='COMPLETE'))")
    (out / "one_shot.py").write_text(s)
    for p in out.glob("*.py"):
        compile(p.read_text(), str(p), "exec")
    seal = dict(approval=APPROVAL, design="cbe08bd8476c270a83d9d2950429b071ffe21a93",
                source=source, original_1280=BASIS, files_sha={p.name: sha(p) for p in sorted(out.iterdir())})
    (out / "ready.json").write_text(json.dumps(seal, indent=2) + "\n")


if __name__ == "__main__":
    stage(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
