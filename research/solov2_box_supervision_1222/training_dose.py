"""Post-training effective-dose audit. Only observed optimizer/loss/label support; no launch, labels for H600, nor fit."""
import json,statistics,collections,hashlib
from pathlib import Path as P
R=P.home()/'projects/mmd'; D=P.home()/'.local/share/mmd-q-ssd-20261221/truncation-1222/solo'; z=D/'formal-v4/train'; hist=[json.loads(v) for v in (z/'train-progress.jsonl').read_text().splitlines()]
assert [a['step'] for a in hist]==list(range(1,701)) and len(set(i for a in hist for i in a['rgb_images']))==1400
data=json.loads((R/'runs/data/mmd-r11-coco/train.json').read_text());imap={i['id']:i['file_name'] for i in data['images']}; cat=[c['name'] for c in data['categories']]; gt=collections.defaultdict(collections.Counter)
for a in data['annotations']:gt[imap[a['image_id']]][cat[a['category_id']]]+=1
rows={}
for cl in cat:
 seen=[a['step'] for a in hist if any(gt[p][cl] for p in a['rgb_images'])]
 rows[cl]={'train_targets':sum(v[cl] for v in gt.values()),'real_batches_with_target':len(seen),'last100_positive_batches':sum(i>600 for i in seen)}
out={'updates':700,'distinct_train_images':1400,'train_targets':sum(a['original_gt'] for a in hist),'grid_positive_sites':sum(a['positive_grid_sites'] for a in hist),'grid_assignments_overwritten':sum(a['overlaps'] for a in hist),'worst_cuda_reserved_B':max(a['reserved'] for a in hist),'clock':{a:[hist[0]['arms'][a]['lr'],hist[-1]['arms'][a]['lr']] for a in ('O','S','T')},'class_target_dose':rows,'loss_windows':{}}
for a in ['O','S','T']:
 out['loss_windows'][a]=[]
 for lo,hi in ((0,100),(300,400),(600,700)):
  rs=hist[lo:hi];out['loss_windows'][a].append({'steps':[lo+1,hi],'mean_cls_proj_pair':[statistics.mean(v['arms'][a]['loss'][j] for v in rs) for j in range(3)],'grad_kernel_mean':statistics.mean(v['arms'][a]['grad']['k.weight'] for v in rs)})
with (D/'training-dose.json').open('x') as f:json.dump(out,f,indent=1)
