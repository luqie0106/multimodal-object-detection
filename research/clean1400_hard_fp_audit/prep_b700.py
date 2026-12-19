"""Build a B700-only hard-negative adjudication plan for sealed crop-feature rows.

Running this utility does not fit a model, read H600, fetch pixels or assert
that low-IoU rows are true negatives. Inputs use exact historical SHA pins.
"""
import argparse,collections,csv,hashlib,json,math
from pathlib import Path
import legacy_clean_inputs as old

SEED='20261219-b700-hn-review-a0'
PLAN='8fbac5c75d662c69bbab4e2a407660a37a2eca0f4b451c14e5bc3a63f1583ac7'
CLASSES={4:'sign',6:'car',8:'light'}
STATUS={'pending','confirmed_background','confirmed_wrong_class',
        'possible_missing','class_convention','extent','ambiguous','unusable'}
def digest(x):
 return hashlib.sha256(json.dumps(x,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def sz(p):return 1024*math.sqrt(p[3]*p[4])
def dump(path,val):
 with path.open('x') as f:json.dump(val,f,indent=1,allow_nan=False)
def prep(src,out):
 # The old routine already pins both legal A/B plan and the B700 prediction bank.
 # It does not read a holdout; no fit/selection on H600 even for a control.
 rows=old.training(src,{})
 records=old.read(src/old.ALIGN/'plan.json',PLAN)['records']
 by={r['stem']:r for r in records};groups=collections.defaultdict(set)
 C=collections.defaultdict(list);positive=[]
 for i,(s,ordinal,p,y) in enumerate(rows):
  r=by[s];scene=r['group'];f=r['valid_fold']
  if not isinstance(f,int) or not 0<=f<5:raise ValueError('not frozen scene split')
  groups[scene].add(f)
  item=dict(stem=s,ordinal=ordinal,descriptor_row=i,fold=f,scene=scene,cls=p[0],score=p[5],
            box=p,scale=sz(p),dimensions=[r['width'],r['height']],present=any(t['class_id']==p[0] for t in r['boxes']))
  if y==1:
   if max((old.iou(p,g) for g in old.norm_gt(r) if g[0]==p[0]),default=0.)>=.75:positive.append(item)
  else:
   C[p[0]].append(item)
 if any(len(z)!=1 for z in groups.values()):raise ValueError('scene overlaps held-out folds')
 chosen=[];seen=set()
 for c in CLASSES:
  neg=C[c];med=sorted(x['score'] for x in neg)[(len(neg)-1)//2]
  for tiny in (True,False):
   pool=sorted((x for x in neg if x['score']>=med and (x['scale']<32)==tiny),
           key=lambda x:digest((SEED,x['fold'],x['stem'],x['ordinal'])))
   count=0
   # Set every next fold by least accumulated quota, without outcome-based mining.
   fold_counts=collections.Counter()
   while count<16:
    legal=[x for x in pool if x['scene'] not in seen]
    if not legal:break
    pick=min(legal,key=lambda x:(fold_counts[x['fold']],pool.index(x)))
    seen.add(pick['scene']);fold_counts[pick['fold']]+=1;count+=1;chosen.append(pick)
 # No compensation from a different confidence band or scene if a cell is empty.
 chosen.sort(key=lambda x:digest((SEED,'blinded',x['stem'],x['ordinal'])))
 for i,x in enumerate(chosen,1):x['id']=f'D{i:03}'
 if len(chosen)!=96:raise ValueError('frozen B700 sample support missing (96 requested)')
 out.mkdir(parents=True,exist_ok=False)
 dump(out/'positive-private.json',positive)
 dump(out/'review-private.json',chosen)
 with (out/'review-template.tsv').open('x') as f:
  w=csv.writer(f,delimiter='\t');w.writerow(('id','decision','note'))
  for x in chosen:w.writerow((x['id'],'pending',''))
 report=dict(confirmed_negatives=0,no_fit=True,no_h600=True,seed=SEED,prefix_sha=digest(rows),
    original_train_rows=len(rows),old_folds=dict(collections.Counter(by[s]['valid_fold'] for s,_,_,_ in rows)),
    positive_by_class=dict(collections.Counter(CLASSES[x['cls']] for x in positive)),
    candidates_by_class=dict(collections.Counter(CLASSES[x['cls']] for x in chosen)),
    candidate_folds={CLASSES[c]:dict(collections.Counter(x['fold'] for x in chosen if x['cls']==c)) for c in CLASSES},
    selection_sha=digest(chosen))
 dump(out/'prep.json',report);print(json.dumps(report))

def seal_consensus(work,one,two,out):
 rows=json.loads((work/'review-private.json').read_bytes());ready=json.loads((work/'prep.json').read_bytes())
 if digest(rows)!=ready['selection_sha'] or one.resolve()==two.resolve():raise ValueError('bad immutable plan or same reviewer file')
 def load(p):
  with p.open() as f:
   seq=list(csv.DictReader(f,delimiter='\t'))
  if len(seq)!=len(rows) or len({x['id'] for x in seq})!=len(rows) or any(x['decision'] not in STATUS for x in seq):
   raise ValueError('bad reviewer file')
  d={x['id']:x for x in seq}
  if set(d)!={x['id'] for x in rows}:raise ValueError('IDs not from legal B700')
  return d
 a,b=load(one),load(two)
 hard=[x for x in rows if a[x['id']]['decision']==b[x['id']]['decision'] and
       a[x['id']]['decision'] in {'confirmed_background','confirmed_wrong_class'} and
       a[x['id']]['note'].strip() and b[x['id']]['note'].strip()]
 n={CLASSES[c]:sum(x['cls']==c for x in hard) for c in CLASSES}
 folds={CLASSES[c]:len({x['fold'] for x in hard if x['cls']==c}) for c in CLASSES}
 dump(out,dict(eligibility=all(n[k]>=12 and folds[k]>=3 for k in n),confirmed_hard=n,folds=folds,no_fit=True,
               prediction_row_indices=[x['descriptor_row'] for x in hard],reviewed=len(rows),original_plan_sha=ready['selection_sha']))

if __name__=='__main__':
 p=argparse.ArgumentParser()
 sub=p.add_subparsers(dest='mode',required=True)
 a=sub.add_parser('prepare');a.add_argument('src',type=Path);a.add_argument('out',type=Path)
 b=sub.add_parser('seal');b.add_argument('work',type=Path);b.add_argument('a',type=Path);b.add_argument('b',type=Path);b.add_argument('out',type=Path)
 z=p.parse_args()
 if z.mode=='prepare':prep(z.src,z.out)
 else:seal_consensus(z.work,z.a,z.b,z.out)
