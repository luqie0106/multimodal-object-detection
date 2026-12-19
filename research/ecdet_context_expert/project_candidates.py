"""Thin CPU input adapter, not a new fusion/post-processing implementation."""
import argparse,gzip,json,os
from pathlib import Path, PurePosixPath
from preflight import H600,H600_SHA,read_exact
from context import project_append

def project(z, mode):
    if not isinstance(z,dict) or not all(isinstance(k,str) for k in z):
        raise ValueError('native stems -> six-column rows required')
    if len(z)!=600 or any(len(rows)>300 for rows in z.values()):
        raise ValueError('only frozen H600 native raw Top300 format; not Test1000')
    return {s:project_append(rows,mode) for s,rows in z.items()}

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path);p.add_argument('mode',choices=('all12','target3'));p.add_argument('existing',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args()
    z=json.loads(gzip.decompress(a.existing.read_bytes()) if a.existing.suffix=='.gz' else a.existing.read_bytes())
    held={PurePosixPath(x.strip().replace('\\','/')).stem for x in read_exact(a.root/H600,H600_SHA).decode('utf-8-sig').splitlines() if x.strip()}
    if set(z)!=held:raise ValueError('candidate IDs not exactly the frozen H600 manifest')
    y=project(z,a.mode)
    tmp=a.out.with_suffix('.part')
    with tmp.open('xb') as f:
        f.write(gzip.compress(json.dumps(y,allow_nan=False,separators=(',',':')).encode(),mtime=0));f.flush();os.fsync(f.fileno())
    os.link(tmp,a.out);tmp.unlink()
