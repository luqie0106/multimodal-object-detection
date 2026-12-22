"""GT pairs allowed only to learn/evaluate, never to create an inference-time detection."""
from pairs import *
S=load('S')['scene_groups']; db0,db=database('B');z=json.loads(gzip.decompress((T/'pairs.private.json.gz').read_bytes()))['B']
banks=(load('F')['rows'],load('R'),load('D'));stats={};raw={}
for stem,rows in db0.items():
 g=np.asarray([v['b'] for v in rows]);cs=np.asarray([v['c'] for v in rows])
 cur=[]
 for bank in banks:
  b=np.asarray(bank[stem]);j=iou(g,xy(b[:,1:5])); v=j>=.5
  sc=(np.where(v,b[None,:,5],-1)).argmax(1);choice=b[sc,0].astype(int); covered=v.any(1)
  cls=((j*(cs[:,None]==b[None,:,0]))>=.5).any(1)
  cur.append(np.c_[covered,cls,covered&(choice==cs)])
 cur=np.stack(cur,axis=1)
 for i,r in enumerate(rows):raw[r['id']]=cur[i].tolist()+[db[r['id']]['c'],str(S[stem])]
per=defaultdict(set)
for a,b in z:per[a].add(b)
r={}
for k in [0,1,2,'union']:
 groups=Counter();sel=defaultdict(set);by=defaultdict(Counter);drivers=Counter()
 for i,jj in per.items():
  r0=np.asarray(raw[i][:3]);c=raw[i][3];scn=raw[i][4]
  def flat(z):return np.any(z,axis=0) if k=='union' else z[k]
  oo,cc,top=flat(r0);ss=np.stack([flat(np.asarray(raw[j][:3])) for j in jj]);same_both=any(np.any(row,axis=0) for row in ss)
  for key,p in [('any',True),('destination_missing_geometry',not oo),('destination_has_geometry_wrong_all_labels',oo and not cc),('destination_geom_missing_peer_geometric',not oo and ss[:,0].any()),('destination_geom_missing_peer_semantic',not oo and ss[:,2].any()),('destination_geom_has_wrong_winner',oo and not top),('wrong_winner_but_peer_can_recognize',oo and not top and ss[:,2].any()),('no_eligible_semantics_but_peer_wins',oo and not cc and ss[:,2].any())]:
   if not p:continue
   groups[key]+=1;sel[key].add(scn);by[key][str(c)]+=1
 r[str(k)]=dict(targets=dict(groups),scenes={x:len(y) for x,y in sel.items()},classes={x:dict(y) for x,y in by.items()})
jsonfile(T/'transfer.json',dict(scope='held-out A-fit FRD detections on B, 312 annotated and confidently registered destination instances; winner highest confidence among IoU .5 geometry, independent of own class; peer availability is upper bound not prediction',results=r))
