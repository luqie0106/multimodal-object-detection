"""Count actual one-to-one native TP identities unique to the intact component and its matched controls."""
from probe import *
sys.path.insert(0,str(ROOT))
import e05_competition_eval as E
sdir=P/'classified';seals=json.loads((P/'classified-seal.json').read_bytes());names,sc=st(192);B=getdb(load('B'));old=load('F')['rows'],load('R'),load('D');out=Counter();scs=defaultdict(set);classes=defaultdict(Counter)
th=np.array([.5,.75,.85,.9,.95]);den=0
for s in names:
 p=sdir/(hashlib.sha256(s.encode()).hexdigest()+'.json.gz'); assert sh(p)==seals['shards'][s]; banks=json.loads(gzip.decompress(p.read_bytes()));z=B[s];y=xy(z[:,1:]);cat=z[:,0].astype(int);den+=len(y)
 oldgeo=iou(y,xy(np.concatenate([np.asarray(x[s]) for x in old])[:,1:5])).max(1)
 tp={}
 for a,rows in banks.items():
  seq=E.top_predictions([E.Box(int(p[0]),tuple(p[1:5]),float(p[-1])) for p in rows]);h=np.zeros((len(z),len(th)),bool)
  if seq:
   v=iou(np.array([p.xyxy for p in seq]),y)
   for j,k in enumerate(th):
    for row,box in zip(v,seq):
     ok=(row>=k)&(cat==box.category)&~h[:,j]
     if ok.any():h[np.where(ok,row,-1).argmax(),j]=True
  tp[a]=h
 t=tp['T'];r=tp['same_image_center_permutation'];c=tp['cross_scene'];f=tp['E5']
 for nm,mask in [('same_class_T',t),('T_only',t&~(r|c)),('same_class_R',r),('R_only',r&~(t|c)),('unique_to_T',t&~(r|c|f)),('unique_to_R',r&~(t|c|f))]:
  for gm,bm in [('all',np.ones_like(t)),('strict_50',oldgeo[:,None]<.5),('strict_at_threshold',oldgeo[:,None]<th)]:
   for j,k in enumerate(th):
    m=mask[:,j] & bm[:,j if bm.shape[1]>1 else 0];key=f'{gm}/{k}/{nm}';out[key]+=int(m.sum());classes[key].update(cat[m].astype(str))
    if m.any(): scs[key].add(str(sc[s]))
pub(P/'native-matches.json',json.dumps(dict(den=den,native_E05_not_fused=True,receipt=sh(P/'classified-seal.json'),counts=dict(out),classes={k:dict(v) for k,v in classes.items()},scenes={k:len(v) for k,v in scs.items()}),indent=1).encode())
