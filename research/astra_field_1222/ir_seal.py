"""Finish immutable IR export and compare O to the archived CPU F."""
import json,time
from pathlib import Path
from common import write,sha,torch,OUT,files,resources
from box_score import read
from region import E5
from measure import ROOT
def main():
    tic=time.monotonic()
    folder=ROOT/'out/irH'
    pre=folder/'pre'
    shards=[json.loads((pre/f'shard-{j}.json').read_bytes()) for j in range(4)]
    assert sum(v['images'] for v in shards)==600
    assert all(v['source']==sha(ROOT/'src/infra_h.py') and v['checkpoint']==sha(E5) for v in shards)
    old=read(OUT/'regions')[1]['F']
    banks={k:{} for k in ('V','I','M','OV','OI','OM')}
    for p in files[1400:]:
        s=p.stem
        row=torch.load(pre/(s+'.pt'),weights_only=True)
        assert row['key']==s and row['banks']['O']==old[s]
        for k in banks:banks[k][s]=row['banks'][k]
    for dest,keep in [(folder,('OV','OI','OM')),(folder/'aux',('V','I','M'))]:
        dest.mkdir(exist_ok=True)
        rec={k:dict(sha256=write(dest/(k+'.json.gz'),banks[k]),rows=sum(map(len,banks[k].values()))) for k in keep}
        write(dest/'sealed.json',dict(arms=rec,images=600,labels_read=False,shards=shards,
            checkpoint=sha(E5),parent_equal=True,resources=resources(tic)))
    print('COMPLETE',resources(tic))
if __name__=='__main__':main()
