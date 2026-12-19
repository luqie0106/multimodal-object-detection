"""Independent pending CPU delivery path; original C4 GPU release is never changed."""
import hashlib,json
from pathlib import Path
import shutil,sys

NEW='c4-e25-e50-history-20261218a-score-v2'
OLD=NEW.removesuffix('-score-v2')
OLD_CPU_SHA='8c149aafe252e8ddbc83e9ca86e15812943744282bd33d27d4346611df6dc8d2'
AUTH='Sentinel_26cb7c96741c8191b3542dc516ccd0d1'
def sh(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def build(src,dst):
    assert src.name==OLD and sh(src/'cpu-release.json')==OLD_CPU_SHA
    native=json.loads((src/'cpu-release.json').read_bytes())
    assert all(sh(src/p)==h for p,h in native['files'].items())
    dst.mkdir()
    for f in ('score.py','cpu_dispatch.py','frozen.py'):
        shutil.copyfile(src/f,dst/f)
    shutil.copyfile(Path(__file__).with_name('atomic_banks.py'),dst/'atomic_banks.py')
    p=dst/'frozen.py';s=p.read_text().replace("R47='r47",f"C4_SCORE='{NEW}'\nC4_NATIVE=R/'runs/research'/C4\nR47='r47")
    p.write_text(s)
    p=dst/'score.py';s=p.read_text().replace('from frozen import *','from frozen import *\nfrom atomic_banks import atomic_json,save_prediction')
    s=s.replace("assert mode in ('c4','r47') and D.name==(C4 if mode=='c4' else R47)","assert mode=='c4' and D.name==C4_SCORE")
    s=s.replace("if sum(p.stat().st_size for p in D.rglob('*') if p.is_file())>=disk_limit:",
        "if sum(p.stat().st_size for a in (D,C4_NATIVE) for p in a.rglob('*') if p.is_file())>=disk_limit:")
    for f in ('complete.json','gpu-result.json'):
        s=s.replace(f"D/'{f}'",f"C4_NATIVE/'{f}'")
    s=s.replace("side=D/f'c4-e{x}.json'","side=C4_NATIVE/f'c4-e{x}.json'")
    s=s.replace("p=D/f'c4-e{x}.json.gz'","p=C4_NATIVE/f'c4-e{x}.json.gz'")
    s=s.replace("""  for k,v in cand.items():
   cap();save_bank(D/f's0-{k}.json.gz',v)
  gt,_=""","""  banks_sealed={}
  for k,v in cand.items():
   cap();banks_sealed[str(k)]=save_prediction(D/f's0-{k}.json.gz',v,stems)
  cap()
  seal=atomic_json(D/'prediction-seal.json',dict(outcome='C4_ALL_PREDICTION_BANKS_VERIFIED_BEFORE_SCORING',
      native_gpu_receipt_sha256=sha(C4_NATIVE/'complete.json'),ref_prediction_sha256=B0['output/Clean1400-25.json.gz'],
      banks=banks_sealed))
  gt,_=""")
    s=s.replace("cap();emit(D/'score-result.json',dict(outcome='COMPLETE',mode=mode,pool=ARM,images=600,gt=4028,",
        "cap();atomic_json(D/'score-result.json',dict(outcome='COMPLETE',mode=mode,pool=ARM,images=600,gt=4028,\n        prediction_seal_sha256=seal['sha256'],")
    p.write_text(s)
    p=dst/'cpu_dispatch.py';s=p.read_text().replace('from frozen import *','from frozen import *\nfrom atomic_banks import check_sealed_dir')
    s=s.replace("g=rd(D/'complete.json')","g=rd(C4_NATIVE/'complete.json')")
    s=s.replace("check(D/'gpu-result.json',g['service_sha256']);c=rd(D/'gpu-result.json')","check(C4_NATIVE/'gpu-result.json',g['service_sha256']);c=rd(C4_NATIVE/'gpu-result.json')")
    s=s.replace("tag=C4 if mode=='c4' else R47","assert mode=='c4'\n tag=C4_SCORE")
    s=s.replace("sha(D/'complete.json')","sha(C4_NATIVE/'complete.json')")
    s=s.replace("""   rc=p.returncode
 except Exception""","""   rc=p.returncode
   if rc==0:
    sealed=check_sealed_dir(D,native_gpu_sha=sha(C4_NATIVE/'complete.json'),
                           ref_sha=B0['output/Clean1400-25.json.gz'])
    z=rd(D/'score-result.json')
    assert z['outcome']=='COMPLETE' and z['prediction_seal_sha256']==sealed
 except Exception""")
    s=s.replace("ok=rc==0 and (D/'score-result.json').is_file()","ok=err is None and rc==0 and (D/'score-result.json').is_file()")
    p.write_text(s)
    record=dict(scope='c4',approval=native['approval'],additional_seal_contract='C4_CPU_PUBLISH_ONLY_NO_GPU_NO_RESCORING_OLD',
                old_cpu_release_sha256=OLD_CPU_SHA,
                files={p.name:sh(p) for p in dst.glob('*.py')},
                source_future_GPU_run=OLD,
                gpu=0,state='STAGED_ONLY_PENDING_REAL_SEALED_C4_TWO')
    (dst/'cpu-release.json').write_text(json.dumps(record,indent=2)+'\n')
    print(dict(CPU_release_sha=sh(dst/'cpu-release.json'),mode=record['state']))
if __name__=='__main__':build(*map(Path,sys.argv[1:]))
