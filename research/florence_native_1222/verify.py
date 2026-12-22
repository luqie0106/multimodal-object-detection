from blind import D,read,hashf,emit,MAP
import sys,math,json
K=int(sys.argv[1]);s=read(D/f'before-labels-{K}.json');x=read(D/f'audit-{K}.json')
assert s['B_labels_read'] is False and K==s['B']==len(s['B_shards'])==x['images'] and x['blind_seal']==hashf(D/f'before-labels-{K}.json')
counts=dict(native=0,mapped=0,unknown=0,degenerate=0,unpaired=0)
for k,h in s['B_shards'].items():
 f=D/'progress'/f'{k}.json.gz';assert hashf(f)==h;r=read(f);pp=r['decoded']; n=r['verified_native_boxes'];assert n==len(pp['bboxes'])==len(pp['labels'])==len(pp.get('scores',[]))
 assert n==sum(r['unmapped'].values())+r['degenerate']+len(r['T']); assert len(r['T'])==len(r['S']) and all(t[0]==v[0] and t[2:]==v[2:] and abs(t[1]+v[1]-1)<1e-10 for t,v in zip(r['T'],r['S']))
 counts['native']+=n;counts['mapped']+=len(r['T']);counts['unknown']+=sum(r['unmapped'].values());counts['degenerate']+=r['degenerate'];counts['unpaired']+=r['decoded_boxes_no_class']
for a in ('T','S'):
 c=x['counts'][a];assert c['raw_rows']==counts['mapped'] and abs(sum(x['map'][a]['class_AP'].values())/12-x['map'][a]['mAP'])<1e-9 and all(t+f==c['top100_rows'] for t,f in zip(c['native_TP_at_t'],c['unmatched_top100_at_t']))
 for j,(th,z) in enumerate(x['cohorts'].items()):
  v=z['all'][a+'_only']['GT'];assert v+z['all']['both']['GT']==c['native_TP_at_t'][j] and v==sum(z[g][a+'_only']['GT'] for g in ['strict_old_geometry_missing','old_class_missing_despite_geometry','old_already_covered'])
emit(D/f'readback-{K}.json',dict(independent='PASS',images=K,totals=counts,sha256=hashf(D/f'audit-{K}.json'),blind_sha=hashf(D/f'before-labels-{K}.json')))
