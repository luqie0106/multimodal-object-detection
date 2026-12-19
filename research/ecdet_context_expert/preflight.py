"""Read-only audit of exact legal Train1400 boxes and owner-pinned split identities."""
from collections import Counter,defaultdict
from hashlib import sha256
import json,resource,sys,time
from pathlib import Path,PurePosixPath
from context import (CLASSES,cap_box,area,inter,kept_xyxy,crop_plan,target_scale)

ANN='runs/data/mmd-r11-coco/train.json'
ANN_SHA='c5447da8e96a149a91bf7fd6007258b99fa7ba01e26193ce26f785dd50b1c694'
SCENE='runs/val/mmd-r4a-scene-reviewed.json'
SCENE_SHA='2f81b0167c74afae5fb2ae193dafdd32b49ffa26d9dcd754158fdb5207e9deb2'
H600='.e02-split/multimodal_val_30.txt'
H600_SHA='eff91a912bd953f812860ab6747b2c83f575b08ac9cb68e9f9a83ef32db771aa'

def read_exact(path,h):
    b=path.read_bytes()
    if sha256(b).hexdigest()!=h:raise ValueError('unexpected identity: '+str(path))
    return b


def assemble(root):
    z=json.loads(read_exact(root/ANN,ANN_SHA))
    scenes=json.loads(read_exact(root/SCENE,SCENE_SHA))['scene_groups']
    held={PurePosixPath(x.strip().replace('\\','/')).stem for x in read_exact(root/H600,H600_SHA).decode('utf-8-sig').splitlines() if x.strip()}
    keys=lambda x:PurePosixPath(x['file_name']).stem
    ims={x['id']:x for x in z['images']}
    assert len(ims)==1400 and len(held)==600 and len({keys(x) for x in ims.values()})==1400
    assert not (held&{keys(x) for x in ims.values()})
    names={x['id']:x['name'] for x in z['categories']}
    assert set(names)==set(range(12)) and tuple(names[i] for i in CLASSES)==('sign','bicycle','light')
    assert names[7]=='ball'
    bank=defaultdict(list); masks=Counter()
    for a in z['annotations']:
        if a.get('iscrowd',0):continue
        x,y,w,h=a['bbox']; im=ims[a['image_id']]; box=cap_box((x,y,x+w,y+h),im['width'],im['height'])
        if area(box):bank[a['image_id']].append((box,a['category_id']))
        if a.get('segmentation'):
            masks['has_segmentation']+=1
            masks['polygons']+=isinstance(a['segmentation'],list)
    totals=Counter();frames=defaultdict(set);scenes_by_class=defaultdict(set);bins=defaultdict(Counter)
    counts=defaultdict(Counter);crowded=defaultdict(Counter)
    for i,im in ims.items():
        seq=bank[i]
        per=Counter(t for b,t in seq)
        W,H=im['width'],im['height']
        for j,(b,c) in enumerate(seq):
            totals[c]+=1;frames[c].add(i)
            if keys(im) in scenes:scenes_by_class[c].add(scenes[keys(im)])
            s=target_scale(b,W,H);bins[c]['small_<32' if s<32 else 'medium_32-96' if s<96 else 'large_>=96']+=1
            if len(seq)>=8:counts[c]['images_ge8_boxes']+=1
            if per[c]>=2:counts[c]['at_least_two_same_class_in_image']+=1
            if any(inter(b,a)/area(b)>=.20 for k,(a,other) in enumerate(seq) if k!=j):
                crowded[c]['target_overlap_ge20pct_any']+=1
            if any(inter(b,a)/area(b)>=.20 for k,(a,other) in enumerate(seq) if k!=j and other!=c):
                crowded[c]['target_overlap_ge20pct_different_class']+=1
    legs=[]
    for ep in range(2):
        reasons=Counter(); picked=Counter(); kept_target=Counter(); other=Counter()
        for i,im in ims.items():
            seq=bank[i]; boxes=[x[0] for x in seq]; labels=[x[1] for x in seq]
            p=crop_plan(boxes,labels,im['width'],im['height'],i,ep,expert=True)
            reasons[p.reason]+=1
            if p.rect is not None:
                picked[names[p.target]]+=1
                k=kept_xyxy(boxes,p);x,y,x2,y2=p.rect
                assert all(0<=a[0]<a[2]<=x2-x and 0<=a[1]<a[3]<=y2-y for a in k)
                other['wholly_outside_instances_removed']+=len(boxes)-len(p.kept)
                other['inside_instances_preserved']+=len(p.kept)
                for k in p.kept:
                    if labels[k] in CLASSES:kept_target[names[labels[k]]]+=1
        legs.append(dict(epoch=ep+1,reasons=reasons,crop_anchor_class=picked,retained_target_instances=kept_target,other=other))
    byclass={}
    for c,n in names.items():
        byclass[n]=dict(instance_count=totals[c],image_count=len(frames[c]),matched_reviewed_scenes=len(scenes_by_class[c]),
                 scale_bins=bins[c],overlap_proxy_counts=crowded[c],density_counts=counts[c])
    return dict(official_training_images=1400,h600_ids_only=600,shared_image_ids=0,
                training_reviewed_scene_coverage=sum(keys(im) in scenes for im in ims.values()),
                training_total_reviewed_scene_groups=len({scenes[keys(im)] for im in ims.values() if keys(im) in scenes}),
                native_valid_training_boxes=sum(totals.values()),training_mask_annotation_keys_with_payload=masks,
                by_class=byclass,actual_metadata_transform_audit=legs,
                coverage_limit='Scene groups when present only; XYXY overlap is ambiguity proxy, not confirmed occlusion.',
                targets=list(CLASSES),gpu=0,feature_forward=False,h600_labels_opened=False)

if __name__=='__main__':
    t=time.monotonic()
    r=assemble(Path(sys.argv[1]))
    r['wall_s']=time.monotonic()-t;r['rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps(r,indent=2,allow_nan=False))
