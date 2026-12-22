from common import *
from collections import defaultdict,Counter
C=census();GRADE=np.array([.5,.75,.85,.9,.95])
def main():
 assert Path.cwd()==R and os.environ['CUDA_VISIBLE_DEVICES']==''
 sealed=json.loads((D/'sealed-before-annotations.json').read_text());assert digest(D/'input-image-list.json')==sealed['manifest_sha']
 plan=json.loads((D/'input-image-list.json').read_text())
 results={}
 for sp in 'AB':
  material={}
  for fn,hh in sealed['splits'][sp]['sha'].items():
   p=D/sp/fn;assert digest(p)==hh
   z=json.loads(p.read_bytes());material.update(z['rows'])
  assert set(material)==set(plan[sp])
  # All proposals sealed and verified before accessing annotations or old candidate banks.
  data=C.load(sp);ann=defaultdict(list)
  for a in data['annotations']:
   if not a.get('iscrowd'):ann[a['image_id']].append(a)
  if sp=='B':banks={k:C.load(k) for k in 'FRD'};banks['F']=banks['F']['rows']
  rows=[]; ids=set(); combos=Counter(); hit_s=set()
  for im in data['images']:
   name=im['file_name'];s=plan[sp][name];p=material[name];registered=p['ref'] is not None
   if registered:combos['registered_images']+=1;hit_s.add(s)
   if len(p['T']):combos['nonnull_motion_images']+=1
   if len(p['G']):combos['nonnull_gradient_images']+=1
   tb=np.array([q[1:] for q in p['T']],float).reshape(-1,4);gb=np.array([q[1:] for q in p['G']],float).reshape(-1,4);k=min(len(tb),len(gb));com=tb[:k];grad=gb[:k];mir=tb.copy();mir[:,[0,2]]=1-tb[:,[2,0]]
   combos['motion_proposals']+=len(tb);combos['static_proposals']+=len(gb);combos['matched_N']+=k
   if len(ann[im['id']])==0:continue
   vals=ann[im['id']];boxes=np.array([r['bbox'] for r in vals]);boxes[:,2:]+=boxes[:,:2];boxes=boxes/np.array([im['width'],im['height']]*2)
   qs={'T':tb,'mirror':mir,'matched_T':com,'gradient':grad}
   if sp=='B':
    nat=np.vstack([np.array(bk[Path(name).stem]) for bk in banks.values()]);nat=nat[(nat[:,3]>0)&(nat[:,4]>0)];qs['old']=C.xy(nat[:,1:5])
   out={key:C.iou(boxes,b).max(1) if len(b) else np.zeros(len(vals)) for key,b in qs.items()}
   for j,r in enumerate(vals):
    assert r['id'] not in ids;ids.add(r['id']);rows.append(dict(scene=s,i=im['id'],cls=r['category_id'],gt=r['id'],reg=registered,**{key:float(v[j]) for key,v in out.items()}))
  def group(rs):
   def metric(rs,one,two):
    res={}
    for g in GRADE:
     t=[r for r in rs if r[one]>=g];u=[r for r in t if r[two]<g]
     v=[r for r in rs if r[two]>=g and r[one]<g]
     ww=[r for r in t if sp=='B' and r['old']<g]
     res[str(g)]=dict(hit=len(t),T_only=len(u),ref_only=len(v),hit_scenes=len({r['scene'] for r in t}),unique_vs_old_OOF=len(ww) if sp=='B' else None,unique_old_scenes=len({r['scene'] for r in ww}) if sp=='B' else None,unique_old_classes={str(k):int(v) for k,v in Counter(r['cls'] for r in ww).items()} if sp=='B' else None)
    return res
   return dict(n=len(rs),scenes=len({r['scene'] for r in rs}),images=len({r['i'] for r in rs}),motion_vs_mirror=metric(rs,'T','mirror'),motion_vs_gradient=metric(rs,'matched_T','gradient'))
  res=dict(registration=combos,registered_scenes=len(hit_s),all=group(rows),registered=group([r for r in rows if r['reg']]))
  if sp=='B':
   gap=[r for r in rows if r['old']<.5];assert len(gap)==169 and len(set(r['i'] for r in gap))==87
   res['gap169']=group(gap);res['registered_gap169']=group([r for r in gap if r['reg']])
  put(D/f'targetrows-{sp}.json',rows);results[sp]=res
 put(D/'aggregate.json',dict(seal_sha=digest(D/'sealed-before-annotations.json'),perGT_sha={s:digest(D/f'targetrows-{s}.json') for s in 'AB'},results=results))
 print('DONE',json.dumps({s:v['registration'] for s,v in results.items()}));print(json.dumps(results['B']['gap169']))
if __name__=='__main__':main()
