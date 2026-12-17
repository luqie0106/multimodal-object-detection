"""RealHS S0 consumer; source-missing means missing, never a guessed QR identity."""
import argparse,hashlib,json,os,sys
from pathlib import Path
import torch

from stage_a import build,cached,fromrow,sha,JOB,ROOT
from residual import Frame,Residual,select

ANCHOR_ZIP='4c40c712141d2b979ea98515d959c297d7e3f609cf71314f42cab1250ec5473a'
ANCHOR_S0='b78ef0b7314f23e3a7fb27761abab3daec6c8271c558c58212a6002faa308b74'
RECORD=ROOT/'runs/production/irbag-t-realhs-20261217a/source/inputs.json'
P13=ROOT/'runs/research/irx-r12-20261213a/train/fixed_pool/P13E2/predictions.json.gz'
P13_SHA='21a645b25f94d324d23c1e4cb213c709d511d945eae00b23e01967a927876db2'

def bypass(original_bytes,enabled):
    if enabled:raise ValueError('call the active S0 integration explicitly')
    return original_bytes

def bind_frame(anchor,parts,witness=None):
    """witness: for every S0 row, hash-bound true (source,native_row_index) IDs.
    Three A700 detectors are not identical to the RealHS slot weights. Without verified
    provenance, pass [] per anchor. Do not call overlapping queries actual members."""
    n=len(anchor);assert n<=100
    witness=witness if witness is not None else [[] for _ in anchor]
    assert len(witness)==n
    groups=list(witness);rows=[list(r) for r in anchor]
    for s,p in enumerate(parts):
        for j,r in enumerate(p['rows'].tolist()):
            from e05_competition_eval import valid_box
            if valid_box(fromrow(r)):rows.append(r);groups.append([(s,j)])
    x=torch.zeros(len(rows),3,256,dtype=torch.float16);l=torch.zeros(len(rows),3,12,dtype=torch.float16)
    m=torch.zeros(len(rows),3,dtype=torch.bool); lineage=[]
    for i,gs in enumerate(groups):
        lineage.append([(s,j,int(parts[s]['query_id'][j]),int(parts[s]['rows'][j,0])) for s,j in gs])
        assert all(int(parts[s]['rows'][j,0])==int(rows[i][0]) for s,j in gs)
        for s in range(3):
            js=[j for t,j in gs if t==s]
            if not js:continue
            x[i,s]=parts[s]['native_feature'][js].float().mean(0)
            l[i,s]=parts[s]['native_logits'][js,:12].float().mean(0);m[i,s]=True
    return Frame(rows,n,x,l,m,lineage,[len(z) for z in groups])

def contract():
    """Sealed original archives only; no Test1000 image read, no package creation."""
    left=json.loads(RECORD.read_text())
    assert left['zip_sha']==ANCHOR_ZIP and left['s0_sha']==ANCHOR_S0
    p=ROOT/left['zip_hs']; old=p.read_bytes(); kept=bypass(old,False)
    assert hashlib.sha256(kept).hexdigest()==ANCHOR_ZIP and old==kept
    print(json.dumps(dict(exact_realhs_bypass=True,zip_sha256=ANCHOR_ZIP,byte_count=len(kept),new_package=False)))

def mature_fixture():
    # Existing locked H600 candidates, no mature label read/score.
    import gzip
    assert sha(P13)==P13_SHA
    t=cached('H');k=sorted(t[0])[0]
    with gzip.open(P13,'rt') as f:raw=json.load(f)
    anchor=raw[k]; assert len(anchor)<=100
    fr=bind_frame(anchor,[d[k] for d in t])
    assert select(Residual(),fr)==anchor
    print(json.dumps(dict(p13_anchor_hash=P13_SHA,exact_zero=True,anchor_frames_checked=1,
                          production_anchor_membership_available=False,anchor=len(anchor),true_native=len(fr.rows)-len(anchor))))

def mature_score(headfile,out):
    import gzip
    from e05_competition_eval import score_competition
    from relation import build_gt
    from stage_a import tobox,atomic
    assert sha(P13)==P13_SHA
    with gzip.open(P13,'rt') as f:raw=json.load(f)
    h=cached('H');gt=build_gt()['H']
    assert set(h[0])==set(gt) and len(gt)==371 and set(gt)<=set(raw)
    truth=tobox({k:[r+[1.] for r in v] for k,v in gt.items()})
    head=Residual();head.load_state_dict(torch.load(headfile,map_location='cpu',weights_only=True));head.eval()
    base={};pred={}
    for k in gt:
        base[k]=raw[k];f=bind_frame(raw[k],[d[k] for d in h])
        pred[k]=select(head,f)
    ap={k:score_competition(truth,tobox(v)) for k,v in (('base',base),('pred',pred))}
    atomic(out,dict(arms=ap,delta_pp=100*(ap['pred']['mAP50-95']-ap['base']['mAP50-95']),
        scope='P13E2 mature H600 scene-isolated 371; baseline anchors missing exact cached-source lineage; native competitors true A700 features'))
    
def active(s0,bank,headfile,out,manifest):
    """Must be called from a separately authorized production/locked replay job.
    Writes S0 only. Caller owns the original SAM/Agree20/HS and zip validator.
    No production labels may be passed in this API."""
    m=json.loads(manifest.read_text())
    assert m['scope'] in ('LOCKED_H600','AUTHORIZED_PRODUCTION') and m['labels_read'] is False
    assert sha(s0)==m['s0_sha256'] and sha(headfile)==m['head_sha256'] and sha(bank)==m['feature_index_sha256']
    if m['scope']=='AUTHORIZED_PRODUCTION':assert m['s0_sha256']==ANCHOR_S0 and m['production_authorization']
    def load(p):
        import gzip
        with (gzip.open if p.suffix=='.gz' else open)(p,'rt') as f:return json.load(f)
    base=load(s0)
    index=load(bank)
    paths=[Path(z['path']) for z in index['sources']]
    assert len(paths)==3 and all(sha(p)==z['sha256'] for p,z in zip(paths,index['sources']))
    docs=[torch.load(p,map_location='cpu',weights_only=True,mmap=True) for p in paths]
    assert set(base)==set(docs[0])==set(docs[1])==set(docs[2])
    head=Residual();head.load_state_dict(torch.load(headfile,map_location='cpu',weights_only=True));head.eval()
    from r24_data import write_predictions
    assert not out.exists() and out.resolve()!=s0.resolve()
    pred={}
    for k,v in base.items():
        fr=bind_frame(v,[d[k] for d in docs],index.get('witness',{}).get(k))
        pred[k]=[fromrow(x) for x in select(head,fr)]
    write_predictions(out,pred)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('mode',choices=['bypass-contract','mature-fixture','mature-score','active'])
    for k in ('s0','bank','head','out','manifest'):a.add_argument('--'+k,type=Path)
    z=a.parse_args();torch.set_num_threads(1);assert os.environ['CUDA_VISIBLE_DEVICES']==''
    if z.mode=='bypass-contract':contract()
    elif z.mode=='mature-fixture':mature_fixture()
    elif z.mode=='mature-score':mature_score(z.head,z.out)
    else:active(z.s0,z.bank,z.head,z.out,z.manifest)
