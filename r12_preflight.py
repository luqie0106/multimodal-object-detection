"""Read-only CPU gate for all inputs before the overnight queue owns the GPU."""
import argparse
import importlib.metadata as metadata
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from r11_deim import ROOT, DATA_ROOT, REGISTRY, recipe, prepared, weights
from r11_deim_setup import prepare_source, verify_torch
from r4b_collect_candidates import digest


def deim(profile):
    verify_torch(Path(sys.executable))
    if metadata.version('transformers') != '4.51.3': raise ValueError('DEIM transformers version differs')
    subprocess.run([sys.executable,'-m','pip','check'],check=True)
    plan,p=recipe(profile);prepare_source(plan)
    m=prepared()
    weights(SimpleNamespace(registry=REGISTRY),plan,p)
    for stem,entry in m['input_sha256'].items():
        for folder,key,suffix in (('visible','image',None),('labels','label','.txt')):
            if suffix: path=Path(m['dataset'])/folder/(stem+suffix)
            else:
                matches=list((Path(m['dataset'])/folder).glob(stem+'.*'))
                if len(matches)!=1: raise ValueError('DEIM RGB path identity differs: '+stem)
                path=matches[0]
            if digest(path)!=entry[key]: raise ValueError('DEIM data bytes changed: '+stem)
    import torch
    if torch.cuda.is_initialized(): raise RuntimeError('CPU DEIM preflight initialized CUDA')
    print('DEIM CPU source/data/weight/environment preflight passed')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile',required=True)
    a=parser.parse_args();deim(a.profile)
