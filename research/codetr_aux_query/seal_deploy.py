"""One immutable cold deployment. Never starts a GPU, consumes images, or writes FIFO."""
import argparse
from pathlib import Path
import re
import subprocess
import sys

from future_infer import IMAGES_SHA,PINS,WEIGHT_SHA
from bind_mature import CORE,Q_BANK,L_LOADER
from runtime import ROOT,RUN,OUT,SRC,FILES,CAP,AUTH,HOST,ready,spec,write,chk
from seal_frame import digest
from day_window import WINDOW

B='runs/research/astra-codetr-swinb-last-stage-10e-dual-20261218a/'
A='runs/research/astra-codetr-swinb-frozen-20261218a/'
L='runs/research/astra-codetr-l6-b10-append-dual-20261218a/'
C='runs/research/mature-replay-20261217a/joint/core.py'
H='runs/research/astra-detector-cpu-20261219a/'
DEPS={B+'h-images-only.json':IMAGES_SHA,C:CORE,L+'e6_mature_replay.py':L_LOADER,
      H+'gpu_end.json':'3e49106a3d7359bedd1e30184d369bbc09757dfe55a843c08c8d0c8595a044b4',
      H+'full/Q32raw.json.gz':Q_BANK,
      str(HOST.relative_to(ROOT)):'8eb2ff11951dd32dc4b09abfd09b5bae6a08848889b02f65f8711ec4a9d34042',
      **{A+'upstream/projects/models/'+k:v for k,v in PINS.items()}}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('revision');ap.add_argument('expected_sources');ap.add_argument('runtime_sha');ap.add_argument('decode_sha')
    a=ap.parse_args()
    import json,resource,time
    t=time.perf_counter()
    expected=json.loads(a.expected_sources)
    assert re.fullmatch('[a-f0-9]{40}',a.revision) and set(expected)==set(FILES) and Path(__file__).resolve().parent==SRC
    assert not (OUT/'ready.json').exists() and not (OUT/'gpu').exists() and not (OUT/'fifo').exists()
    for n,h in expected.items():
        chk(SRC/n,h);compile((SRC/n).read_bytes(),n,'exec')
    dep={**DEPS,B+'code/formal_transfer.py':a.runtime_sha,B+'code/dual_decode.py':a.decode_sha}
    for n,h in dep.items():chk(ROOT/n,h)
    ims=json.loads((ROOT/(B+'h-images-only.json')).read_bytes())['images']
    assert len(ims)==len({Path(x['file_name']).stem for x in ims})==600
    ep=ROOT/(B+'fit/final-native.pth')
    assert ep.is_file()
    a0=resource.getrusage(resource.RUSAGE_SELF)
    write(OUT/'cold-preflight.json',dict(outcome='NATIVE_CLOSURE_BYTES_ONLY',actual_gpu=False,
        actual_forward=False,actual_h600_pixels=False,labels=False,authorized_source=a.revision,
        candidate_parent=dict(bytes=ep.stat().st_size,expected_fixed_sha256=WEIGHT_SHA,full_hash_checked=False),
        h600_images_only=len(ims),real_runtime_paths=True,wall_s=time.perf_counter()-t,cpu_s=a0.ru_utime+a0.ru_stime))
    write(OUT/'ready.json',dict(source=a.revision,approval=AUTH,budget=CAP,dependencies=dep,files=expected,
        cold_preflight_sha256=digest(OUT/'cold-preflight.json'),gpu_calendar_window=WINDOW))
    tag=digest(OUT/'ready.json')
    ready(tag)
    write(OUT/'fifo-spec.json',spec(tag))
    print(tag,digest(OUT/'fifo-spec.json'),a.revision,sep='\n')
if __name__=='__main__':main()
