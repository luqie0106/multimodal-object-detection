"""Read-only family audit; no training, labels used only after all candidate and baseline seals verify."""
from pathlib import Path
from collections import Counter
import hashlib,json,gzip,itertools,sys,csv
import numpy as np
X=Path("runs/research"); sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def pin(p,h):
    assert p.is_file() and not p.is_symlink() and sha(p)==h,p
    return p
def rd(p):return json.loads(p.read_text())
def gz(p):
    with gzip.open(p,"rt") as f:return json.load(f)
arms={}; ev={}
Y=X/"astra-round7-yolo26m-p2-stock-e40-20261220a/h600/p2/e40"
s=rd(Y/"receipt.json"); f=pin(Y/"candidates.jsonl.gz","b1450a96e98b1474ee7b6c67ed4e8d97bdd27629540877c2b329824dcc6a9259")
assert s["candidate_sha256"]==sha(f) and not s["read_labels"] and s["image_count"]==600
with gzip.open(f,"rt") as fp:
    arms["YOLO_P2_E40"]={Path(z["image"]).stem:z["rows"] for z in map(json.loads,fp)}
ev["YOLO_P2_E40"]=(str(f),sha(f))
P=X/"astra-r7-gap-p3-paired-20261220a-temp-off-r1/export"
s=rd(pin(P/"complete.json","2149032041de07a2845f0f2ee62c8e3250041d4e957cacef32de24f74a7f04b5"))
f=pin(P/"HARD.json.gz",s["branches"]["HARD"])
arms["P3_HARD"]={k:[r for q in ("id","hflip") for r in v[q]["rows"]] for k,v in gz(f).items()}
ev["P3_HARD"]=(str(f),sha(f))
G=X/"astra-r7-guided-c2-paired-20261220a-temp-off-r2/candidate-export"
f=pin(G/"complete.json","bbb3684dcb6d4e069c5a7ea4928e5b167baffeabfa44191a39e4135e8c861c7a")
s=rd(f); b={}
for q in s["chunks"]:
    z=rd(pin(G/q["receipt"],q["sha256"]))
    with gzip.open(pin(G/z["bank"],z["sha256"]),"rt") as fp:
        for r in map(json.loads,fp):
            assert r["stem"] not in b
            b[r["stem"]]=[u["row"] for u in r["arms"]["hard"]["native"]]
arms["GUIDED_HARD"]=b; ev["GUIDED_HARD"]=(str(f),sha(f))
base={}; A=X/"astra-fusion-round3-a-20261219a-r1"
for pool,h in (("P13E2","bef9ea7f82af5c50ad1a2e30e10ed0b1cd837a30c073805bf71b015291d994cd"),("P2E2","a471bfec85dddadcd447ff63d56962e891352be110ac2434679a4dca09be9d95")):
    with np.load(pin(A/(pool+"-paired.npz"),h),allow_pickle=False) as a:
        stems=a["stems"].tolist()
        assert len(stems)==len(set(stems))==600
        base[pool]=a["winners"]>=0
        assert base[pool].shape==(4028,10)
        assert all(set(z)==set(stems) for z in arms.values())
truth=gz(pin(Path("runs/val/mmd-r9b/joint-v1/truth.json.gz"),"3594c504c0e639baf0ffa68aa3a1f0462392aa50733d4341759e8c129a2cc42d"))["truth"]
assert set(truth)==set(stems) and sum(map(len,truth.values()))==4028
def xy(a):
    x=np.asarray(a,dtype="d").reshape(-1,6)
    return x[:,0],np.c_[x[:,1:3]-x[:,3:5]/2,x[:,1:3]+x[:,3:5]/2]
def maxi(t,b):
    n,p=xy(t); m,q=xy(b)
    if not len(m):return np.zeros(len(n))
    x=np.maximum(0,np.minimum(p[:,None,2:],q[None,:,2:])-np.maximum(p[:,None,:2],q[None,:,:2])).prod(-1)
    u=(p[:,2:]-p[:,:2]).prod(1)[:,None]+(q[:,2:]-q[:,:2]).prod(1)[None,:]-x
    return np.where(n[:,None]==m[None,:],np.divide(x,u,out=np.zeros_like(x),where=u>0),0).max(1)

# Additional selected-threshold archive bookkeeping, not inference, fusion, AP,
# promotion or threshold tuning. Exact published family extraction above.
import pickle,struct
from e05_competition_eval import Box,top_predictions,iou,IOU_THRESHOLDS
from r9_cpu.d2_rt_duplicates_lib import nms
def box(r):return Box(int(r[0]),tuple(r[1:5]),float(r[5]))
def seq(x):return [(v.category,*v.xywh,v.confidence) for v in x]
def gmask(t,b,tau=.75):return maxi(t,b)>=tau
def pair_mat(t,b):
    n,p=xy(t);m,q=xy(b)
    if len(q)==0:return np.zeros((len(p),0)),n,m
    x=np.maximum(0,np.minimum(p[:,None,2:],q[None,:,2:])-np.maximum(p[:,None,:2],q[None,:,:2])).prod(-1)
    u=(p[:,2:]-p[:,:2]).prod(1)[:,None]+(q[:,2:]-q[:,:2]).prod(1)[None,:]-x
    return np.divide(x,u,out=np.zeros_like(x),where=u>0),n,m
def greedy(t,b):
    # Within a class, E05's across-image score order cannot consume another
    # image's GT. Per-image stable score traversal yields identical winners.
    t=[box(q) for q in t]; winners=np.full(len(t),-1,dtype=np.int32)
    for j,p in sorted(enumerate(b),key=lambda kv:-kv[1].confidence):
        m=[(i,iou(p.xyxy,g.xyxy)) for i,g in enumerate(t) if g.category==p.category]
        for ix,v in sorted(m,key=lambda kv:-kv[1]):
            if v>=IOU_THRESHOLDS[5] and winners[ix]<0:
                winners[ix]=j;break
    return winners
class SafeArchive(pickle.Unpickler):
    def find_class(self,m,n):
        import numpy.core.multiarray as npma
        table={('e05_competition_eval','Box'):Box,('numpy','dtype'):np.dtype,
          ('numpy.core.multiarray','scalar'):npma.scalar,('numpy._core.multiarray','scalar'):npma.scalar}
        if (m,n) not in table:raise pickle.UnpicklingError((m,n))
        return table[m,n]
def archive(p,h):
    with pin(p,h).open('rb') as f:return SafeArchive(f).load()
P=X/'astra-r7-gap-p3-paired-20261220a-temp-off-r1/export'
PS=rd(pin(P/'complete.json','2149032041de07a2845f0f2ee62c8e3250041d4e957cacef32de24f74a7f04b5'))
cover={k:[r for q in ('id','hflip') for r in v[q]['rows']] for k,v in gz(pin(P/'COVERABLE.json.gz',PS['branches']['COVERABLE'])).items()}
rawstock=gz(pin(X/'astra-h2x-step52-e10-20261219a/h600/native.json.gz','f9de9a8f45e710756ee25e82520d34d27f63a5696b930dea3644697763ef24f6'))
assert set(rawstock)==set(cover)==set(stems)
OLD=archive(X/'astra-h2x-e10-score-20261219a/out/sealed-arms.pkl','4ce5df6894b5ed2d0929cf096704dc5298ec50448e7b265c3e0f5b7e61046e69')
SD=X/'astra-r7-gap-p3-report-independent-20261220a/score'
Z=rd(pin(SD/'terminal.json','a16f065967f16494a979a4a9d107d46096c5f7d8cf438f716153313c53f4b93b'))
SRC=archive(SD/'candidate-only-s0.pkl','6c5b425b672665f253fc616801caae5d5b3d6117b37bd1c4915c091f0079c3da')
assert set(SRC)=={'roles','native'}
pin(Path('e05_competition_eval.py'),'22e1ed8895aa9081875fd4385369caa3cf64fad89a6a3bbbd102f1f57ce728a2')
pin(Path('r9_cpu/d2_rt_duplicates_lib.py'),'57a903a5451e3ab2c4992ed86dc4ed98b4dfe59ee84e1b32a9da1ac82528c394')
# Current-A official HP winner ledgers; P3 official pipeline uses old25 and must never occupy a current-A S0 column.
zsrc=(X/'astra-r7-yolo26m-paired-e20-e40-mature-a-s0-20261220a',
      X/'astra-r7-guided-c2-cpu-score-20261220a')
terms=(rd(pin(zsrc[0]/'complete.json','2b84877d66ce9fddad03d6746a4c68294ba30cab93a6c5ff5cacf8aa996cf311')),
       rd(pin(zsrc[1]/'complete.json','f7f81f8c4347ff146ce76b921b6ae8a7ff23ee55ab817ca615f5c8cd38bb929c')))
def npwin(p,h):
    with np.load(pin(p,h),allow_pickle=False) as q:
        assert q['stems'].tolist()==stems and q['winners'].shape==(4028,10)
        return q['winners'][:,5]>=0
pools=('P13E2','P2E2')
cur={}
for q in pools:
    for k,d,term,branch in zip(('YOLO_P2_E40','GUIDED_HARD'),zsrc,terms,('p2_e40','hard')):
        ref=q+'-A.npz'; path=q+'-'+branch+'.npz'
        assert np.array_equal(npwin(d/ref,term['paired_assets'][ref]),base[q][:,5])
        cur[q,k]=npwin(d/path,term['paired_assets'][path])
gt_table=[]; p3_table=[]; trans=Counter(); nadded=Counter(); ix=-1
for stem in stems:
    t=truth[stem]
    if not t:continue
    rows={k:[r for r in v[stem] if r[5]>=.001] for k,v in arms.items()}
    top={k:sorted(v,key=lambda r:-r[5])[:100] for k,v in rows.items()}
    hits={k:(maxi(t,v),maxi(t,top[k])) for k,v in rows.items()}
    raw=[r for view in ('id','hflip') for r in rawstock[stem][view] if r[5]>=.001]
    stock=nms([box(r) for r in raw],.70)
    assert seq(top_predictions(stock))==seq(SRC['native']['E10'][stem])==seq(OLD['native-id-hflip'][stem])
    per={'E10':{'postnms':seq(stock),'native':SRC['native']['E10'][stem]}}
    app={}
    for a,extra in [('HARD',rows['P3_HARD']),('COVERABLE',[r for r in cover[stem] if r[5]>=.001])]:
        i,n,m=pair_mat(extra,seq(stock))
        eligible=[r for r,ok in zip(extra,~((i>=.70)&(n[:,None]==m[None,:])).any(1)) if ok]
        post=sorted(nms([box(r) for r in eligible],.70),key=lambda x:-x.confidence)[:300]
        nat=SRC['native'][a][stem]
        assert seq(top_predictions(stock+post))==seq(nat),'P3 preserved native Top100 exact '
        nadded[a]+=len(post)
        postid=set(seq(post))
        app[a]=([r for r in seq(nat) if r in postid],postid)
        per[a]={'raw_extra_floor':extra,'stock_duplicate_gate':eligible,
          'aux_NMS70_cap300':seq(post),'native_aux_top100':app[a][0],'native':nat}
    cov={a:{name:gmask(t,b) for name,b in d.items() if name!='native'} for a,d in per.items()}
    nw={a:greedy(t,d['native']) for a,d in per.items()}
    old={(q,a):greedy(t,OLD[q+'-C3'][stem] if a=='E10' else SRC['roles'][q,a][stem]) for q in pools for a in per}
    for j,g in enumerate(t):
        ix+=1
        bothmiss=not (base['P13E2'][ix,5] or base['P2E2'][ix,5])
        if bothmiss:
            d=dict(gt_flat_index=ix,stem=stem,gt_within_image_index=j,category=int(g[0]))
            for k,(m,u) in hits.items():
                d[k+'_best_iou_full']=f'{m[j]:.9f}'; d[k+'_best_iou_Top100']=f'{u[j]:.9f}'
                d[k+'_covers_full']=int(m[j]>=.75);d[k+'_covers_Top100']=int(u[j]>=.75)
                for q in pools:d[k+'_official_current_A_'+q]=int(cur[q,k][ix]) if (q,k) in cur else ''
            d['P3_HARD_current_A_S0_evaluated']=False
            gt_table.append(d)
        d=dict(gt_flat_index=ix,stem=stem,gt_within_image_index=j,category=int(g[0]),A_P13_hit=int(base['P13E2'][ix,5]),A_P2_hit=int(base['P2E2'][ix,5]))
        d['stock_E10_raw_same_class_cov75']=int(gmask([g],raw)[0])
        d['stock_E10_source_NMS70_cov75']=int(cov['E10']['postnms'][j]);d['stock_E10_native_TP75']=int(nw['E10'][j]>=0)
        for a in ('HARD','COVERABLE'):
            picks=tuple(bool(y[j]) for y in cov[a].values())
            for name,b in cov[a].items():d[a+'_'+name+'_cov75']=int(b[j])
            d[a+'_native_TP75']=int(nw[a][j]>=0)
            d[a+'_native_aux_winner_TP75']=int(nw[a][j]>=0 and seq([per[a]['native'][int(nw[a][j])]])[0] in app[a][1])
            if bothmiss:
                for name,b in cov[a].items():trans['A_bothmiss_'+a+'_'+name]+=int(b[j])
                trans['A_bothmiss_'+a+'_native_aux_winner']+=d[a+'_native_aux_winner_TP75']
                if picks[0]:
                    transitions=('stock_duplicate_rejected','aux_NMS70_cap300','native_Top100','no_first_loss_before_native_Top100')
                    first=next((name for name,yes in zip(transitions,picks[1:]) if not yes),transitions[-1])
                    trans['A_bothmiss_'+a+'_first_'+first]+=1
                    d[a+'_first_aux_geometric_loss_among_common_A_miss']=first
        for q in pools:
            e=old[q,'E10'][j]>=0
            d[q+'_old25_E10_TP75']=int(e)
            for a in ('HARD','COVERABLE'):
                h=old[q,a][j]>=0;d[q+'_old25_'+a+'_TP75']=int(h)
                trans[q+'_'+a+'_minus_E10_new']+=bool(h and not e)
                trans[q+'_'+a+'_minus_E10_lost']+=bool(e and not h)
            a=old[q,'HARD'][j]>=0;b=old[q,'COVERABLE'][j]>=0
            trans[q+'_HARD_minus_COVERABLE_new']+=bool(a and not b)
            trans[q+'_HARD_minus_COVERABLE_lost']+=bool(b and not a)
        p3_table.append(d)
assert ix==4027 and len(gt_table)==762 and len(p3_table)==4028
assert dict(nadded)=={a:Z['standalone'][a]['diagnostics']['after_same_slot_duplicate_reject_rows'] for a in ('HARD','COVERABLE')},nadded
for q in pools:
    for cmp in ('HARD_minus_E10','COVERABLE_minus_E10','HARD_minus_COVERABLE'):
        r=Z['mature'][q][cmp.lower().replace('e10','E10').replace('coverable','covered')]
        assert (trans[q+'_'+cmp+'_new'],trans[q+'_'+cmp+'_lost'])==(r['true_new_matches'][5],r['true_lost_matches'][5]),(q,cmp)
out=Path(sys.argv[1])
for fn,tab in [('p3-gt-iou75-old25-vs-current-a.csv',p3_table)]:
    names=list(dict.fromkeys(k for r in tab for k in r))
    with (out/fn).open('x') as f:
        w=csv.DictWriter(f,fieldnames=names,lineterminator='\n')
        w.writeheader();w.writerows(tab)
with (out/'p3-trace-summary.json').open('x') as f:
    json.dump({'results':dict(trans),'source_anchors':ev,'actual_only_current_A_S0_missing':['P3_HARD','DLA_NATIVE_S4/both corrected mature pools'],
     'new_inference_or_fusion':False,'new_full_scorer_or_AP':False,'GTs':4028,'common_A_miss_iou75':762,
     'old25_matches_verified_against_sealed_scores':True},f,ensure_ascii=False,sort_keys=True,indent=2);f.write('\n')
