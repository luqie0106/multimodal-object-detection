"""Prepare only by default. The true DR457 export requires separate GPU authorization."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path.cwd().resolve()
NRF=ROOT/'runs/research/nrf-20261217a'
B=ROOT/'runs/research/c3r-20261214a/B.json'
SCENES=ROOT/'runs/val/mmd-r4a-scene-reviewed.json'
B_SHA='3a5e334c61ebf374c2dd00e3213503171b71564f71c5ac66ea538074ce12a34a'
SCENE_SHA='2f81b0167c74afae5fb2ae193dafdd32b49ffa26d9dcd754158fdb5207e9deb2'
EXTRACT_SHA='fb1784bcad383789fa190e5774bcfda89232d7d12fce75c91adf1a3c064556f5'
OLD={
 'D':'b4c0d2248004e2d2283fe173f4ae51f9c5c5e49850468a0b70a2203c81aaed49',
 'R':'2fe6fe1e26837c173bf11fe2e230bf211cbe3b835218aef07a5c011d6db169ab'}
WEIGHTS={
 'D':'00659103c74f26b7fcf16f10e2eb4400d18f80350c67ce6c5664a345d13866a6',
 'R':'debae63b7ca21c4446818547ad22c0ec1416c63d9d2eefeb9bb5d59d4bdc43e0'}
LIMITS=dict(gpu_s=360,cpu_s=360,wall_s=600,cuda_reserved=4<<30,ram=6<<30,swap=0,added_disk=250<<20)


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2<<20),b''):h.update(b)
    return h.hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def save(path, result):
    tmp=path.with_suffix('.part')
    with tmp.open('x') as f:json.dump(result,f,allow_nan=False,indent=2);f.write('\n')
    tmp.rename(path)


def scope(torch):
    if sha(B)!=B_SHA or sha(SCENES)!=SCENE_SHA or sha(NRF/'src/extract.py')!=EXTRACT_SHA:
        raise ValueError('pinned NRF/B700 source changed')
    b=read(B);scene=read(SCENES)['scene_groups']
    photos={Path(x['file_name']).stem:x for x in b['images']}
    backs=[];old_stats={}
    for n in ('D','R'):
        src=NRF/('features-'+n+'B.pt')
        x=torch.load(src,map_location='cpu',mmap=True,weights_only=True)
        backs.append(set(x));del x
        receipt=next(json.loads(s) for s in (NRF/('export-'+n+'B.log')).read_text().splitlines()
                     if s.startswith('{"kind"'))
        if receipt['images']!=243 or receipt['sha256']!=OLD[n] or receipt['weights']!=WEIGHTS[n]:
            raise ValueError('existing NRF asset identity')
        old_stats[n]=src.stat()
    if backs[0]!=backs[1] or len(backs[0])!=243 or not backs[0]<=photos.keys():
        raise ValueError('NRF B243 candidate identities differ')
    target={k:photos[k] for k in sorted(photos.keys()-backs[0])}
    if len(target)!=457 or len({scene[s] for s in target})!=127:
        raise ValueError('not the fixed B700 complement')
    if {scene[s] for s in target}&{scene[s] for s in backs[0]}:
        raise ValueError('crossed existing B243 scene boundary')
    identity=hashlib.sha256('\n'.join(f'{k}:{v["id"]}' for k,v in target.items()).encode()).hexdigest()
    return target,identity,old_stats


def prepare(out):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('CPU only prepare')
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    t=time.monotonic();c=time.process_time()
    target,identity,old_stats=scope(torch)
    meta=dict(mode='CPU_PREPARED_NOT_AUTHORIZED_FOR_GPU',cohort='B700 minus verified NRF B243, no H600 read',
              images=len(target),scenes=127,cohort_sha=identity,old_banks_sha=OLD,weights=WEIGHTS,
              source_sha=sha(Path(__file__)),inherited_exporter=EXTRACT_SHA,limits_proposed=LIMITS,
              planned_bytes={n:round(s.st_size*457/243) for n,s in old_stats.items()},
              seconds=dict(cpu=time.process_time()-c,wall=time.monotonic()-t))
    save(out,meta);print(json.dumps(meta),flush=True)


def export(kind, job):
    # Deliberately no "start"/enqueue path here. A later, separately approved
    # scheduler must bind the owner authorization, real lock and one deadline.
    gate=read(job/'owner-approved.json')
    meta=read(job/'prep.json')
    if (not gate.get('owner_approval_message') or not gate['owner_approval_message'].startswith('Sentinel_')
        or gate['source_sha']!=sha(Path(__file__)) or gate['limits']!=LIMITS
        or gate['cohort_sha']!=meta['cohort_sha']):
        raise ValueError('separate owner approval seal absent')
    fd=int(os.environ['MMD_GPU_LOCK_FD'])
    lock=ROOT/'runs/ops/mmd-next-stage-20261209.gpu.lock'
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='0' or not os.path.samestat(os.fstat(fd),lock.stat()):
        raise ValueError('verified TX lock required')
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    since=float(os.environ['MMD_DR457_GPU_SINCE'])
    deadline=float(os.environ['MMD_DR457_GPU_DEADLINE'])
    if not (since<=time.monotonic()<deadline<=since+LIMITS['gpu_s']):
        raise ValueError('not inside approved common GPU clock')
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    if torch.cuda.device_count()!=1 or '5050' not in torch.cuda.get_device_name(0):
        raise ValueError('not compatible TX GPU')
    torch.cuda.set_per_process_memory_fraction((4<<30)/torch.cuda.get_device_properties(0).total_memory)
    dest=job/('features-'+kind+'B457.pt')
    if dest.exists():raise FileExistsError(dest)
    target,identity,_=scope(torch)
    if identity!=meta['cohort_sha']:raise ValueError('prepared image list changed')
    # On actual export verify immutable prior D/R assets; no feature tensor loaded.
    for n,h in OLD.items():
        if sha(NRF/('features-'+n+'B.pt'))!=h:raise ValueError('old feature file identity changed')
    sys.path.insert(0,str(NRF/'src'))
    import extract
    if extract.WEIGHTS[kind][1]!=WEIGHTS[kind]:
        raise ValueError('wrong deterministic fold parent')
    extract.JOB=job  # keep any upstream compatibility artifacts out of the old NRF tree
    ids=sorted(f['id'] for f in target.values())
    photos={f['id']:f for f in target.values()}
    model,post,cap,dl=extract.loader(kind,'B',ids,'cuda')
    rows={}
    with torch.inference_mode():
        for n,(im,tgt) in enumerate(dl,1):
            f=photos[int(tgt[0]['image_id'])]
            W,H=f['width'],f['height'];stem=Path(f['file_name']).stem
            if stem in rows or tuple(tgt[0]['orig_size'].tolist())!=((H,W) if kind=='R' else (W,H)):
                raise ValueError('wrong frame identity/size')
            if n==1:cap.attach()
            with torch.autocast('cuda',enabled=kind=='R',dtype=torch.float16):
                raw=model(im.to('cuda'))
                final=cap.get(raw)
                sz=torch.tensor([tuple(tgt[0]['orig_size'].tolist())],device='cuda')
                native=post(raw,sz)[0]
                # Original NRF gather verifies exact native score and class,
                # bbox projection and unique real query_id × class per image.
                rows[stem]=extract.gather(raw,native,final,(W,H),post,kind)
            now=time.monotonic()
            if now>=deadline-4 or torch.cuda.max_memory_reserved()>LIMITS['cuda_reserved']:
                raise TimeoutError('shared GPU/VRAM hard limit')
            if n==8:sample0=now
            if n==32:
                estimate=(now-sample0)*1.20*(457-32)/24+15+(80 if kind=='D' else 0)
                save(job/('probe-'+kind+'.json'),dict(counted_images=32,gpu_elapsed=now-since,
                      expected_remaining=estimate,available=deadline-now,passed=now+estimate<deadline))
                if now+estimate>=deadline:
                    raise TimeoutError('counted feature probe exceeds shared proposed budget')
            if n%100==0:print(kind,n,now-since,flush=True)
    if rows.keys()!=target.keys():raise ValueError('incomplete D/R complementary area')
    extract.seal(dest,rows)
    save(job/('export-'+kind+'.json'),dict(cohort=identity,kind=kind,images=len(rows),
         rows=sum(len(a['rows']) for a in rows.values()),sha=sha(dest),seconds=time.monotonic()-since,
         reserved=torch.cuda.max_memory_reserved(),weights=WEIGHTS[kind]))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    s=p.add_subparsers(dest='mode',required=True)
    a=s.add_parser('prepare');a.add_argument('out',type=Path)
    a=s.add_parser('export');a.add_argument('kind',choices=('D','R'));a.add_argument('job',type=Path)
    a=p.parse_args()
    if a.mode=='prepare':prepare(a.out)
    else:export(a.kind,a.job)

