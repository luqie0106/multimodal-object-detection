"""Factor the already trained K into class-only Y and geometry-only R before decoding."""
import sys,time,json,gzip
from pathlib import Path
from common import write,sha,torch,OUT,resources
from landing import d,W,SIZE
from measure import ROOT,sealed
from field import split,files

@torch.no_grad()
def run(tag):
    tic=time.monotonic()
    folder=ROOT/'out'/tag
    dest=ROOT/'out'/('parts'+tag)
    names=split()[1] if tag=='B' else [p.stem for p in files[1400:]]
    banks=sealed(folder,names)
    if tag=='H':
        old=sealed(OUT/'regions',names)
        assert banks['F']==old['F']
        del old
    else:
        assert 'S' in banks
    dest.mkdir()
    (dest/'pre').mkdir()
    model=d.Profiles(W).eval()
    roi=model.base.roi_heads
    output={k:{} for k in ('FYR' if tag=='B' else 'JDKY')}
    for s in names:
        row=torch.load(folder/'pre'/(s+'.pt'),weights_only=True)
        raw={k:row[k] for k in output if k in row}
        raw['Y']=(row['K'][0],row['F'][1],row['F'][2])
        if tag=='B':raw['R']=(row['F'][0],row['K'][1],row['K'][2])
        for k,(a,r,p) in raw.items():
            b,t,l=roi.postprocess_detections(a,r.repeat(1,13),[p],[SIZE])
            v=d.native(dict(boxes=b[0],scores=t[0],labels=l[0]),SIZE)
            if k in banks:assert v==banks[k][s]
            output[k][s]=v
        torch.save(raw,dest/'pre'/(s+'.pt'))
    rec={k:dict(sha256=write(dest/(k+'.json.gz'),v),rows=sum(map(len,v.values()))) for k,v in output.items()}
    write(dest/'sealed.json',dict(arms=rec,images=len(names),labels_read=False,
          checkpoint=sha(folder/'epoch-5.pt'),parent_equal=True,resources=resources(tic)))
    print('COMPLETE',rec,resources(tic))

if __name__=='__main__':run(sys.argv[1])
