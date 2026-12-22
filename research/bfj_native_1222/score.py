"""Post-seal candidate audit; no RGB or model imported. Actual native Top100 assigned one-to-one; not mature pool."""
from pathlib import Path
import sys,json,gzip,hashlib,time
import numpy as np
from collections import Counter,defaultdict
R=Path.home()/'projects/mmd';P=Path.home()/'.local/share/mmd-q-ssd-20261221/dot-bfj-native-1222'
sys.path[:0]=[str(R),str(R/'runs/research/astra-r7-guided-c2-paired-20261220a/source')]
import census, e05_competition_eval as E
assert R==Path.cwd()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def jsonable(o):return o.item() if isinstance(o,np.generic) else list(o)

# Verify each committed shard before exposing labels.
safe=json.loads((P.parent/'d-thermal-r18-20261222/payload/b700-image-only.json').read_bytes());order={}
for row in sorted(safe['images'],key=lambda z:hashlib.sha256(('46|'+z['file_name']).encode()).digest()):order.setdefault(str(safe['scenes'][Path(row['file_name']).stem]),Path(row['file_name']).stem)
stems=list(order.values())[:96];bank={k:{} for k in ('T','P','TS','PS')};hs={}
for k in ('T','P'):
 rb=json.loads((P/('readback-'+k+'.json')).read_bytes());assert rb['native_first_image_equal'] and not rb['B_labels_read']
 path=P/('before-'+k+'.json');a=json.loads(path.read_bytes());hs[k]=sha(path);assert not a['B_labels_read'] and list(a['shards'])==stems
 for s,h in a['shards'].items():
  path=P/'B'/k/(s+'.json.gz');assert sha(path)==h;z=json.loads(gzip.decompress(path.read_bytes()));assert z['stem']==s and z['weight_sha']==a['weight_sha']
  bb=[E.Box(int(c),tuple(x),float(sc)) for c,*x,sc in z['rows']];assert len(bb)<=z['pre_nms'] and all(q.category==0 and q.confidence >.00999 for q in bb)
  bank[k][s]=bb;bank[k+'S'][s]=[E.Box(q.category,(1-q.xywh[0],*q.xywh[1:]),q.confidence) for q in bb]
seal=dict(B_labels_read=False,B=96,arm_seals=hs)
sp=P/'before-labels.json'
if not sp.exists():sp.write_text(json.dumps(seal,sort_keys=True))
assert json.loads(sp.read_bytes())==seal
B=census.load('B'); groups=census.load('S')['scene_groups']
IM={r['id']:r for r in B['images']}
old={k:census.load(k) for k in 'FRD'};old['F']=old['F']['rows']
gt=defaultdict(list); ids=defaultdict(list)
for a in B['annotations']:
    if a['iscrowd']:continue
    im=IM[a['image_id']];s=Path(im['file_name']).stem;w=im['width'];h=im['height'];x,y,ww,hh=a['bbox'];c=int(a['category_id']); ids[s].append(int(a['id']))
    gt[s].append(E.Box(c,((x+ww/2)/w,(y+hh/2)/h,ww/w,hh/h)))
ims=sorted(bank['T']);assert len(ims)==seal['B'] and all(set(d)==set(ims) for d in bank.values()) and all(set(ims)<=set(d) for d in old.values()); im_widths={Path(i['file_name']).stem:(i['width'],i['height']) for i in B['images']};side=[];TT=E.IOU_THRESHOLDS;n=0; cats=[];sg=[];aids=[];oldg=[];oldc=[]
wins={k:[] for k in bank};rows={k:0 for k in bank};r_top={k:0 for k in bank};fp={k:np.zeros((12,10),int) for k in bank}
extra_geom={k:[] for k in ('T', 'P')}
for s in ims:
    target=gt[s]; sw,sh=im_widths[s];side.extend([1024/max(sw,sh)*(q.xywh[2]*sw*q.xywh[3]*sh)**.5 for q in target]); c=np.array([q.category for q in target],int); b=np.array([q.xyxy for q in target]).reshape(-1,4)
    for k in extra_geom:
        bb=np.asarray([q.xyxy for q in bank[k][s]],float).reshape(-1,4)
        extra_geom[k].extend(census.iou(b,bb).max(1,initial=0))
    a0=np.zeros(len(c)); a1=a0.copy()
    for v in old.values():
        v=np.asarray(v[s],float).reshape(-1,6);z=census.iou(b,census.xy(v[:,1:5]))
        a0=np.maximum(a0,z.max(1,initial=0));a1=np.maximum(a1,(z*(v[:,0]==c[:,None])*(v[:,5]>=.001)).max(1,initial=0))
    oldg.extend(a0);oldc.extend(a1);cats.extend(c);sg.extend([str(groups[s])]*len(c));aids.extend(ids[s])
    for k,d in bank.items():
        rows[k]+=len(d[s]);p=E.top_predictions(d[s]);r_top[k]+=len(p);win=np.zeros((len(target),10),bool)
        for q in p:
            match=[(j,E.iou(q.xyxy,t.xyxy)) for j,t in enumerate(target) if t.category==q.category];match.sort(key=lambda z:-z[1])
            for ti,t in enumerate(TT):
                for j,x in match:
                    if x<t:break
                    if not win[j,ti]:win[j,ti]=True;break
                else:pass
                # explicit labels correspond to a one-to-one uncovered match (no image duplication)
        wins[k].append(win)
n=len(cats);cls=np.array(cats);group=np.array(sg);gid=np.array(aids);oa=np.array(oldg);oc=np.array(oldc);assert len(set(aids))==n;side=np.asarray(side)
w={k:np.concatenate(v,axis=0) for k,v in wins.items()}
def pop(x):return {'GT':int(x.sum()),'scenes':len(set(group[x].tolist())),'class_counts':{E.CLASSES[j]:int(np.sum(x&(cls==j))) for j in range(12) if np.any(x&(cls==j))}}
masks={'strict_old_geometry_missing':lambda t:(oa<t),'old_class_missing_despite_geometry':lambda t:(oa>=t)&(oc<t),'old_already_covered':lambda t:oc>=t,'all':lambda t:np.ones(n,bool),'small_le32':lambda t:side<=32,'small_strict_old_missing':lambda t:(side<=32)&(oa<t),'small_le64':lambda t:side<=64}
masks['strict_old_and_P_body_geometry_missing']=lambda t:(oa<t)&(np.asarray(extra_geom['P'])<t)
masks['strict_old_and_T_body_geometry_missing']=lambda t:(oa<t)&(np.asarray(extra_geom['T'])<t)
by={}
for ti,t in enumerate(TT):
    by[str(t)]={}
    for m,sel in masks.items():
        z=sel(t)&(cls==0)
        by[str(t)][m]={'eligible':pop(z)}
        for one,two in [('T','P'),('T','TS'),('P','PS')]:
            wi,wj=w[one][:,ti],w[two][:,ti];by[str(t)][m][one+'-'+two]={'left_only':pop(z&wi&~wj),'right_only':pop(z&~wi&wj),'both':pop(z&wi&wj)}
ap={};tot={}
for k in bank:
    ak=E.score_competition({s:gt[s] for s in ims},{s:bank[k][s] for s in ims})
    a=np.array([[ak['per_class'][c]['by_iou'][f'{t:.2f}'] for t in TT] for c in E.CLASSES]);assert a.shape==(12,10) and abs(a.mean()-ak['mAP50-95'])<1e-10
    ap[k]={'mAP':a.mean()*100,'class_AP':dict(zip(E.CLASSES,(a.mean(1)*100).tolist()))}
    tot[k]={'raw_rows':rows[k],'top100_rows':r_top[k],'native_TP_at_t':w[k].sum(0).tolist(),'unmatched_top100_at_t':(r_top[k]-w[k].sum(0)).tolist()}
out=dict(scope='First 96 B700 independent scenes. Native one-to-one top100, not mature pooled TP. Opportunity conditioned on A-fit F/R/D sealed raw candidates.',scenes=len(set(sg)),GT=n,images=len(ims),map=ap,counts=tot,cohorts=by,blind_seal=sha(P/'before-labels.json'))
f=P/'audit.json'; f.write_text(json.dumps(out,default=jsonable,indent=2,allow_nan=False));print('audit',sha(f),{k:ap[k]['mAP'] for k in ap},flush=True)
