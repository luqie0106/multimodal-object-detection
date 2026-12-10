"""CPU full-Train1400 cache coverage gate, no student forward or H600 inputs."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
import argparse,json,sys,time,resource
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from research.heterogeneous_kd.cache import TeacherCache,validate_joint,sha256_file,TRAIN_MANIFEST_SHA256,CLASSES

def native_gt_boxes(rows,width,height,torch):
    """Pinned COCO loader semantics: FP32 pixel xywh -> xyxy, clip, normalize.

    Keep every frozen GT row; any row the native loader would drop fails here.
    """
    if any(row.get('iscrowd',0) for row in rows):raise ValueError('unexpected crowd GT changes native denominator')
    boxes=torch.tensor([row['bbox'] for row in rows],dtype=torch.float32).reshape(-1,4)
    boxes[:,2:]+=boxes[:,:2]
    boxes[:,0::2].clamp_(min=0,max=width);boxes[:,1::2].clamp_(min=0,max=height)
    if (boxes[:,2:]<=boxes[:,:2]).any():raise ValueError('native GT clipping would drop a frozen GT row')
    return boxes/torch.tensor([width,height,width,height],dtype=torch.float32)

def audit(root,caches):
    import torch
    from scipy.optimize import linear_sum_assignment
    from research.heterogeneous_kd.response import build_targets,pair_iou,validate_boxes
    torch.set_num_threads(1)
    path=root/'runs/data/mmd-r11-coco/train.json'
    if sha256_file(path)!=TRAIN_MANIFEST_SHA256:raise ValueError('Train1400 annotation SHA')
    coco=json.loads(path.read_text());anns={im['id']:[] for im in coco['images']}
    for row in coco['annotations']:anns[row['image_id']].append(row)
    records=caches[0].dataset['images'];counts={'gt':0,'consensus':0,'full_response':0};classes={n:dict(counts) for n in CLASSES};sizes={n:dict(counts) for n in ('small','medium','large')}
    rejects={'zero_family_match':0,'single_family_match':0,'teacher_disagreement':0,'missing_full_response':0};families={c.teacher_id:{'same_class_iou50_gt':0,'excluded_degenerate_queries':0} for c in caches}
    for rec in records:
        rows=anns[rec['image_id']];w,h=rec['width'],rec['height'];labels=[]
        if len(rows)!=rec['annotation_count']:raise ValueError('cache annotation count changed')
        for r in rows:
            labels.append(r['category_id'])
        gb=native_gt_boxes(rows,w,h,torch);gl=torch.tensor(labels,dtype=torch.int64);validate_boxes(gb)
        teachers=[];matched=[]
        for c in caches:
            data=c.get(rec['file_name']);families[c.teacher_id]['excluded_degenerate_queries']+=int((~data['valid_query_mask']).sum());p=torch.from_numpy(data['class_probabilities']);b=torch.from_numpy(data['boxes']);lab=p.argmax(-1)
            teachers.append(dict(family=c.family,boxes=b,labels=lab,scores=p.max(-1).values,instance_ids=data['query_ids'].tolist(),class_probs=p))
            ious=pair_iou(b,gb);legal=(lab[:,None]==gl[None])&(ious>=.5)
            rr,cc=linear_sum_assignment(torch.where(legal,1-ious,1e6).numpy());matched.append({int(g) for q,g in zip(rr,cc) if legal[q,g]})
            families[c.teacher_id]['same_class_iou50_gt']+=len(matched[-1])
        targets=build_targets(gb,gl,teachers)
        for j,r in enumerate(rows):
            target=targets[j];area=r['bbox'][2]*r['bbox'][3];size='small' if area<32**2 else 'medium' if area<96**2 else 'large'
            present=sum(j in m for m in matched)
            if target is None:rejects['zero_family_match' if present==0 else 'single_family_match' if present==1 else 'teacher_disagreement']+=1
            elif target['class_conditional'] is None:rejects['missing_full_response']+=1
            for counter in (counts,classes[CLASSES[r['category_id']]],sizes[size]):
                counter['gt']+=1;counter['consensus']+=int(target is not None);counter['full_response']+=int(target is not None and target['class_conditional'] is not None)
    counts['geometry_fraction']=counts['consensus']/max(counts['gt'],1);counts['full_response_fraction']=counts['full_response']/max(counts['consensus'],1)
    passed=counts['geometry_fraction']>=.10 and counts['full_response_fraction']>=.80
    return {'schema':'mmd-train1400-kd-coverage-v1','status':'passed' if passed else 'failed','coverage_passed':passed,'dataset_sha256':TRAIN_MANIFEST_SHA256,
       'cache_manifest_sha256':{c.teacher_id:sha256_file(c.root/'manifest.json') for c in caches},'coverage':counts,'by_class':classes,'by_size':sizes,'by_family':families,'rejections':rejects,
       'gt_box_policy':'pinned COCO FP32 pixel xywh to xyxy, clip to original image, normalize; no GT rows dropped','gates':{'min_geometry_fraction':.10,'min_full_response_fraction':.80},'scope':'Full Train1400 actual native full-response query matching and cross-family consensus only; student advantage/box-gradient gates are measured by actual trainer; no H600-derived supervision.',
       'source_sha256':{str(p):sha256_file(p) for p in [Path(__file__),Path(__file__).with_name('cache.py'),Path(__file__).with_name('response.py')]},'cuda_initialized':torch.cuda.is_initialized()}

def main(a):
    if a.out.exists():raise FileExistsError('unique receipt required')
    start=time.monotonic();caches=validate_joint([TeacherCache(p) for p in a.caches],required_ids={'C4','ECDet'});r=audit(a.root.resolve(),caches)
    r.update(seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n');print(json.dumps({'status':r['status'],'coverage':r['coverage']}))
    if not r['coverage_passed']:raise SystemExit(4)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--caches',type=Path,nargs=2,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
