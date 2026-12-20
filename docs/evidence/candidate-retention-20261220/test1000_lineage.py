"""Read-only exact #157/Guided closed-archive lifecycle. Test1000 is label-free."""
import collections as co,gzip,hashlib,json,math,os,runpy,struct,sys
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
R=Path.home()/'projects/mmd'; P=R/'runs/production'
B=P/'swin-lb-add2-realhs-20261218a-after-sidecar'; D=P/'astra-guided-hard-plus2-lb-realhs-20261220a-r2'
S=P/'astra-guided-hard-plus2-lb-realhs-20261221a-source'
PIN={
 'mother_zip':'93e61055458002464ec169f6b578605fa28f8463283ed17598a7977846deb507',
 'mother_s0':'53a7673491b362c43a4f708767203aa4e7b63feab5f8d73690bcc353ac83d5a0',
 'guided_zip':'910342b2f89c8ca49691948aeb29b31a93bbb30032cde9df18384de6e2247e27',
 'guided_s0':'88ddd0719f88db86b85bc7936ecfd6310f2e29edf0b25ce3ada81b46e98491c3',
 'guide_det_terminal':'03197c3f5099298d977b2bbcc889562676305ffb328be5906808318f470c719a',
 'guide_native':'eff4bbf57329d2753a8718d9e849c8fc4a7ce45e32eb5c8454aa75a6f8406810',
 'guide_sam':'11e087802eb5d5ba7ea7739015b06527b105f2f39147168a790a1181020224ee',
 'guide_package':'2b9b828036499ce6d0d9b2d079c2cc111b213634d66bcf7a91c716128e30ca44',
 'old_geometry_anchor':'9c7e147844aa8529545ca0f17d1821e8c8b17b9c8da7cb03bcbaf3b1d17d677d',
 'code':'399381321cfe2029ddd514af729241393ea95d0bf25d35e50061edef754d43e4',
 'mother_fusion':'a6cec0404a02e43f3a29b89afb68aac11749a105bd0194a9f9dafe9b74684680',
 'guide_fusion':'0c9c9e63f499db292bc16fcf0b406b4b113a9b280e1a5fa8a77532f6769c33f5',
 'backend':'d235111e327aa4ad58ff0204b2d17eafceeacc5f1b8e5f8d2c218fdcc5d819fe'}
os.chdir(R)
assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)=={7}
def block(e,x):
 if e=='open' and isinstance(x[0],(str,bytes,os.PathLike)):
  n=Path(os.fsdecode(x[0])).name
  if n in {'truth.json.gz','gt.json','labels.json'}:raise RuntimeError('Test1000 label-free audit')
sys.addaudithook(block)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def pin(p,h):assert p.is_file() and sha(p)==h,p;return p
def get(p,h):return json.loads(pin(p,h).read_bytes())
def packed(b):return [int(b.category),*b.xywh,float(b.confidence)]
def bytes_row(b):return struct.pack('!B5d',*packed(b))
def tr(rows):
 a=np.array(rows,float).reshape(-1,6);x=a[:,1:3];w=a[:,3:5]/2
 return a[:,0],np.column_stack((x-w,x+w))
def overlaps(a,b):
 ca,x=tr(a);cb,y=tr(b)
 z=(np.minimum(x[:,None,2:],y[:,2:])-np.maximum(x[:,None,:2],y[:,:2])).clip(0).prod(2)
 area=(x[:,2:]-x[:,:2]).prod(1)[:,None]+(y[:,2:]-y[:,:2]).prod(1)-z
 return np.where(ca[:,None]==cb,z/area.clip(1e-15),-1.)
def maxcard(m,th):
 if not m.size:return 0
 return int((maximum_bipartite_matching(csr_matrix(m>=th),perm_type='column')>=0).sum())
def top_geo(m,ix):
 if m.shape[1]==0:return [-1,0.]
 j=int(m[ix].argmax());v=float(m[ix,j])
 return [j,v] if v>0 else [-1,0.]
def idsame(a,b):return sum((co.Counter(tuple(x[:5]) for x in a)&co.Counter(tuple(x[:5]) for x in b)).values())
def hedge_ids(g,prim,a,size):
 W,H=size
 x=np.array(a,float);x=np.stack([np.clip(x[:,0],0,W),np.clip(x[:,1],0,H),np.clip(x[:,2],0,W),np.clip(x[:,3],0,H)],1)
 ok=np.isfinite(x).all(1)&np.array([g['valid_box'](b) for b in prim])
 ok &= np.where(ok,x[:,2]>x[:,0],False)&np.where(ok,x[:,3]>x[:,1],False)
 u=g['C'].to_pixel(prim,size);iou=np.zeros(len(prim))
 if ok.any():iou[ok]=g['H'].pairwise_iou(u[ok],x[ok]).diagonal()
 ids=[];out=[]
 for i in np.flatnonzero(ok&(iou>=.50)&(iou<.995)):
  a1=g['C'].to_box(x[i],size,prim[i]);bb=g['C'].Box(a1.category,a1.xywh,.03*prim[i].confidence)
  if g['valid_box'](bb):ids.append(int(i));out.append(bb)
 oracle=g['H'].hedges(prim,a,size,.03,.50,.995)
 assert list(map(bytes_row,out))==list(map(bytes_row,oracle))
 return ids,oracle
def arm(g,raw,ev,size,zipbuf,c,collection,key):
 C=g['C'];H=g['H'];R0=g['R']
 geo=g['interpolate'](raw,ev,size,g['params']['strategies']['S2'],33)
 assert len(geo)==len(raw)==100
 q=C.iou_pairs(ev['prompt'],ev['sam']);q[ev['area']==0]=1.
 same=[]
 for i,(b,iv) in enumerate(zip(geo,q,strict=True)):
  s=b.confidence;v=s-.20*max(s-.001,0)*(1-float(np.clip(iv,0,1)))
  assert b.category==raw[i].category and b.confidence==raw[i].confidence
  same.append(C.Box(b.category,b.xywh,v))
 order=sorted(range(len(same)),key=lambda i:-same[i].confidence)
 tr=[same[i] for i in order]
 assert list(map(bytes_row,tr))==list(map(bytes_row,g['adjusted'](raw,ev,size)))
 prim=[C.Box(b.category,tuple(float(f'{v:.8f}') for v in b.xywh),float(f'{b.confidence:.8f}')) for b in tr]
 alt_order=H.align(R0.apply_rows(raw,ev,size,{'intensity':.33,'groups':'global'})[0],prim,tol=1e-8)
 assert alt_order is not None and len(alt_order)==100
 src,extra=hedge_ids(g,prim,H.sam_alt(ev)[alt_order],size)
 ff,flags=H.assemble(prim,extra)
 orig,_=g['do_hs'](raw,ev,size,prim)
 assert list(map(bytes_row,ff))==list(map(bytes_row,orig))
 assert g['text'](ff)==zipbuf
 ref={id(b):('primary',j) for j,b in enumerate(prim)}
 oth={id(b):('hedge',src[j],j) for j,b in enumerate(extra)}
 identity=[oth[id(b)] if is_h else ref[id(b)] for b,is_h in zip(ff,flags,strict=True)]
 all_prim={ix[1]:i for i,ix in enumerate(identity) if ix[0]=='primary'}
 all_hedge={ix[2]:i for i,ix in enumerate(identity) if ix[0]=='hedge'}
 age={v:i for i,v in enumerate(order)}
 stats=[]
 g_iou=overlaps(list(map(packed,raw)),list(map(packed,geo))).diagonal()
 c[key,'rows']+=100;c[key,'hedges_proposed']+=len(extra);c[key,'hedges_kept']+=len(all_hedge)
 c[key,'primaries_dropped']+=len(prim)-len(all_prim)
 c[key,'hedge_alt_order_ambiguous']+=sum(x!=y for x,y in zip(order,alt_order))
 for i,b in enumerate(raw):
  ar=age[i];v=geo[i];u=same[i];f=all_prim.get(ar)
  geometry_changed=b.xywh!=v.xywh;score_changed=b.confidence!=u.confidence
  c[key,'sam_geometry_changed']+=geometry_changed
  c[key,'sam_geometry_iou_below_95']+=float(g_iou[i])<.95
  c[key,'sam_geometry_iou_below_90']+=float(g_iou[i])<.90
  c[key,'sam_geometry_iou_below_75']+=float(g_iou[i])<.75
  c[key,'agree_score_changed']+=score_changed
  c[key,'agree_rank_changed']+=i!=ar
  c[key,'agree_rank_worse']+=ar>i
  c[key,'agree_rank_better']+=ar<i
  for n in (10,25,50):
   c[key,f'agree_exit_top{n}']+=i<n<=ar
   c[key,f'agree_enter_top{n}']+=ar<n<=i
  c[key,'txt8_geom_rounded']+=prim[ar].xywh!=u.xywh
  c[key,'txt8_score_rounded']+=prim[ar].confidence!=u.confidence
  c[key,f'hs_drop_class_{b.category}']+=f is None
  c[key,'hs_drop_in_prior_top95']+=f is None and ar<95
  if f is None:collection[key,'dropped_prior_rank'].append(ar)
  collection[key,'sam_iou'].append(float(g_iou[i]));collection[key,'agree_score_drop'].append(float(b.confidence-u.confidence));collection[key,'agree_rank_abs_shift'].append(abs(ar-i))
  stats.append([i,packed(b),packed(v),float(g_iou[i]),float(q[i]),packed(u),ar,packed(prim[ar]),f])
 extras=[]
 for i,x in enumerate(extra):
  ar=src[i];a1=all_hedge.get(i)
  c[key,f'hs_hedge_kept_class_{x.category}']+=a1 is not None
  # Distinguish the detector-row behind the primary from the HS alternative's historical align identity.
  extras.append([i,order[ar],alt_order[ar],ar,packed(x),a1])
 finish=[packed(b) for b in ff]
 return stats,extras,finish
def main():
 a=get(D/'geometry-anchor.json',PIN['old_geometry_anchor']);q=get(D/'sam.json',PIN['guide_sam'])
 get(D/'detector-terminal.json',PIN['guide_det_terminal']);get(D/'backend-production-seal.json',PIN['backend'])
 orig=get(D/'anchor-fusion.json',PIN['mother_fusion']);work=get(D/'fusion.json',PIN['guide_fusion']);p=get(D/'package.json',PIN['guide_package'])
 assert orig['original_s0_exact_images']==1000 and work['source_count']==29 and work['total_weight']==52.5
 m=runpy.run_path(str(pin(S/'geometry_guided_r5.py',PIN['code'])),run_name='observed_frozen_geometry')
 g,w,old,_=m['load'](D)
 new=g['load_bank'](pin(D/'swin_s0.json.gz',PIN['guided_s0']),PIN['guided_s0'])
 with gzip.open(pin(D/'hard-test-native300.json.gz',PIN['guide_native']),'rt') as n:hard=json.load(n)
 assert len(g['ids'])==len(hard)==1000 and sum(map(len,hard.values()))==232705
 c=co.Counter();nums=co.defaultdict(list);sha_all=hashlib.sha256();header={
  'scope':'Two separate true Test1000 archives: #157 LB versus same+Guided hard×2. NO GT and NO new inference. Cross-arm IoU is geometry only, physical lineage within arm only. No claims about correct replacement or leaderboard.',
  'pin':PIN,'native_fields':['ordinal','class','score','max_iou_original_S0:[ordinal,iou]','max_iou_guided_S0:[ordinal,iou]','max_iou_guided_final:[ordinal,iou]'],
  'physical_fields':['S0_ordinal','S0_row','SAM33_row','S0_to_SAM_IoU','agree_mask_IoU','Agree20_unrounded_row','Agree20_rank','TXT8_rounded_primary','HS_final_rank_or_null'],
  'hedge_fields':['HS_proposal_ordinal','parent_primary_S0_ordinal','aligned_SAM_prompt_S0_ordinal','parent_primary_Agree20_rank','proposed_HS_row','final_rank_or_null']}
 with ZipFile(pin(B/'delivery/results.zip',PIN['mother_zip'])) as bz,ZipFile(pin(D/'delivery/results.zip',PIN['guided_zip'])) as nz,gzip.GzipFile(fileobj=sys.stdout.buffer,mode='wb',mtime=0,compresslevel=1) as f:
  def put(x):
   b=json.dumps(x,allow_nan=False,separators=(',',':')).encode()+b'\n';f.write(b);sha_all.update(b)
  put({'header':header})
  for s,size in ((s,g['dims'][s]) for s in g['ids']):
   C=g['C']
   a_ev=C.read_evidence(B/'geometry-cache',s,{'base':old},size)['base']; pin(C.evidence_path(B/'geometry-cache',s),a['geometry_donor_npz'][s])
   d_ev=C.read_evidence(D/'geometry-cache',s,{'base':new},size)['base']; pin(C.evidence_path(D/'geometry-cache',s),q['evidence_sha256'][s])
   bt,bh,bf=arm(g,old[s],a_ev,size,bz.read(s+'.txt'),c,nums,'LB157')
   dt,dh,df=arm(g,new[s],d_ev,size,nz.read(s+'.txt'),c,nums,'Guided_plus2')
   br=[t[1] for t in bt];dr=[t[1] for t in dt]
   # Compare two archives at the same stage with classwise one-to-one max cardinality.
   for stage,(x,y) in dict(S0=(br,dr),SAM33=([t[2] for t in bt],[t[2] for t in dt]),Agree20=([t[7] for t in bt],[t[7] for t in dt]),HS_final=(bf,df)).items():
    mm=overlaps(x,y)
    c[stage,'cross_arm_exact_unrounded_class_geometry']+=idsame(x,y)
    for h in (.50,.75,.90,.95):
     n=maxcard(mm,h);c[stage,f'cross_arm_sameclass_match_IoU{h:.2f}']+=n
     c[stage,f'cross_arm_old_unmatched_IoU{h:.2f}']+=len(x)-n
     c[stage,f'cross_arm_new_unmatched_IoU{h:.2f}']+=len(y)-n
   # Output ZIP evidence is rounded. A different decimal representation is not a geometry failure.
   bx=[[int(v[0]),*map(float,v[1:])] for l in bz.read(s+'.txt').splitlines() for v in [l.split()]]
   dx=[[int(v[0]),*map(float,v[1:])] for l in nz.read(s+'.txt').splitlines() for v in [l.split()]]
   c['TXT8_final','cross_arm_exact_class_geometry']+=idsame(bx,dx)
   c['TXT8_final','images_changed_bytes']+=bz.read(s+'.txt')!=nz.read(s+'.txt')
   high=[]
   old_i=overlaps(hard[s],br);new_i=overlaps(hard[s],dr);fin_i=overlaps(hard[s],df)
   for i,h in enumerate(hard[s]):
    before,after,fin=[top_geo(z,i) for z in (old_i,new_i,fin_i)]
    for th in (.5,.75,.9):
     a1,b1,c1=(z[1]>=th for z in (before,after,fin))
     c[f'raw_hard_native_overlap_IoU{th:.2f}','overlap_to_LB_S0']+=a1
     c[f'raw_hard_native_overlap_IoU{th:.2f}','overlap_to_new_S0']+=b1
     c[f'raw_hard_native_overlap_IoU{th:.2f}','overlap_to_new_final']+=c1
     c[f'raw_hard_native_overlap_IoU{th:.2f}','new_S0_overlap_where_LB_lacked']+=b1 and not a1
     c[f'raw_hard_native_overlap_IoU{th:.2f}','new_final_overlap_where_new_S0_lacked']+=c1 and not b1
     c[f'raw_hard_native_overlap_IoU{th:.2f}','new_S0_overlap_no_new_final_overlap']+=b1 and not c1
    high.append([i,h[0],h[-1],before,after,fin])
   put({'image':s,'LB157':dict(primaries=bt,hedges=bh),'Guided_plus2':dict(primaries=dt,hedges=dh),'hard_native_overlap':high})
  assert c['Guided_plus2','hedges_kept']==p['hedges_in_top100'] and c['TXT8_final','cross_arm_exact_class_geometry']==p['shared_final_class_geometry_rows'] and c['TXT8_final','images_changed_bytes']==1000
  assert 'torch' not in sys.modules
  quant=[[list(k),{n:float(v) for n,v in zip(('min','p10','p50','p90','p95','max'),np.quantile(x,[0,.10,.50,.90,.95,1]))}] for k,x in sorted(nums.items()) if x]
  result={'summary':dict(images=1000,source_native=232705,counts=[[list(k),v] for k,v in sorted(c.items())],quantiles=quant,preceding_jsonl_uncompressed_sha256=sha_all.hexdigest(),both_full_production_TXT8_bitwise_reproduced=True,no_test_gt=True,gpu_or_model=False)}
  put(result)
if __name__=='__main__':main()
