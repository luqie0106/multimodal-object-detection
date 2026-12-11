"""Conservative small/medium primary scope correction from inference-visible original image dimensions; no GT/AP reads."""
import json
from pathlib import Path
R=Path('/home/luqie/projects/mmd');O=R/'runs/ops/frozen-inference-20261211'
route=json.loads((O/'C-route/route.json').read_text());info={Path(x['file_name']).stem:x for x in json.loads((R/'runs/data/mmd-r11-coco/val.json').read_text())['images']}
selected=[];excluded=[]
for r in route:
    im=info[r['stem']];area=r['anchor'][2]*im['width']*r['anchor'][3]*im['height']
    if area<96**2:selected.append(r)
    else:excluded.append(dict(id=r['id'],stem=r['stem'],original_bbox_area=area))
(O/'C-route/route-smallmedium.json').write_text(json.dumps(selected,indent=2)+'\n')
(O/'C-scope-correction.json').write_text(json.dumps(dict(primary_scope='Original-image bbox area <96^2 pixels; small/medium only',reason='Original canvas-side cap admitted 29 original-image large targets; preserve them as implementation scope deviation, exclude from primary analysis.',inference_visible_only=True,gt_read=False,AP_read=False,primary_pairs=len(selected),primary_high=sum(r['group']=='high' for r in selected),primary_low=sum(r['group']=='low' for r in selected),excluded=excluded,additional_gpu_forwards=0),indent=2)+'\n')
print('C primary scope',len(selected),'excluded',len(excluded),flush=True)
