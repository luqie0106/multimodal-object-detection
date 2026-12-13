"""CPU-only trace of the AP95 crossing, from existing b1 and --trace-b2 receipts. Run from tx repo root."""
import json
from pathlib import Path
import e05_competition_eval as ev

root = Path('runs/research/ecdet_bn_s0_20261213')
export = Path('runs/research/ecdet_x_migration_20261209/formal-final-20261209a/final_export')
def read(path):
    return json.loads(path.read_text())

archive = read(export/'final_ema_h600_nms70_top100.json')
base = read(export/'final_ema_h600_score.json')['primary_metrics_nms70_top100']
old = read(root/'full-01/s0.json')['scores']['eval2']
report = read(root/'trace-01/s0.json')
new = report['scores']['eval2']
ann = read(Path('runs/data/mmd-r11-coco/val.json'))
trace = read(root/'trace-01/tricycle.json')
images = {r['id']:r for r in ann['images']}
gt = {i:[] for i in sorted(images)}
for r in ann['annotations']:
    if r['category_id'] == 11:
        i = r['image_id']
        w, h = images[i]['width'], images[i]['height']
        x, y, a, b = r['bbox']
        gt[i].append((r['id'], ev.Box(11, ((x+a/2)/w,(y+b/2)/h,a/w,b/h))))
assert set(trace['checked']) == {i for i in gt if gt[i]} and not trace['post_mismatch']
assert all(archive['images'][str(i)] == im['file_name'] for i,im in images.items())
assert set(map(int,trace['tricycle'])) == set(images)
def scan(rows, expected):
    pred = {i:[ev.Box(11,tuple(r[1:5]),r[5]) for r in rows[i] if r[0]==11] for i in gt}
    got = ev.score_competition({i:[b for _,b in v] for i,v in gt.items()},pred)
    ap = got['per_class']['tricycle']['by_iou']['0.95']
    assert ap == expected['per_class']['tricycle']['by_iou']['0.95']
    order = sorted([(i,b) for i,boxes in pred.items() for b in ev.top_predictions(boxes)], key=lambda t:-t[1].confidence)
    used, trace_rows, matches = set(), [], []
    for rank,(i,b) in enumerate(order,1):
        overlap = sorted([(idx,ev.iou(b.xyxy,t.xyxy)) for idx,t in gt[i]], key=lambda p:-p[1])
        hit = next((idx for idx,q in overlap if q>=.95 and idx not in used),None)
        if hit is not None:
            used.add(hit)
        matches.append(hit is not None)
        if rank <= 10 or hit is not None:
            w,h = images[i]['width'],images[i]['height']
            trace_rows.append(dict(rank=rank, image=i, score=b.confidence, best_gt=overlap[0][0] if overlap else None, iou=overlap[0][1] if overlap else 0, xyxy_px=[round(v*d,5) for v,d in zip(b.xyxy,[w,h,w,h])],tp=hit is not None))
    assert ev.ap101(matches,sum(map(len,gt.values()))) == ap
    return dict(ap95=ap, tp_ranks=[j for j,v in enumerate(matches,1) if v], trace=trace_rows)
a = scan({i:archive['rows'][Path(images[i]['file_name']).stem] for i in gt},base)
b = scan({int(i):v for i,v in trace['tricycle'].items()},new)
record = dict(b1=a,b2=b,max_120_ap_replay_error=max(abs(v-new['per_class'][c]['by_iou'][k]) for c,z in old['per_class'].items() for k,v in z['by_iou'].items()),
              checked_b1_input_post_images=len(trace['checked']),tricycle_gt=sum(map(len,gt.values())),b1_map=base['mAP50-95'],b2_map=new['mAP50-95'],
              delta_pp=100*(new['mAP50-95']-base['mAP50-95']),cell_pp=100*(b['ap95']-a['ap95'])/120,
              probe_seconds=report['seconds'],peak_mib=report['peak_mib'],reserved_mib=report['reserved_mib'])
print(json.dumps(record))
with (root/'trace-01/contrast.json').open('x') as out:
    out.write(json.dumps(record,indent=2)+'\n')
