"""Print a compact breakdown of previously sealed scores. No candidate regeneration."""
import csv
import json
import subprocess
import sys

P1 = '8a78e917:docs/evidence/dot-astra62-depth-ordinal-20261221/official-score.json'
P2 = 'cab22c57:docs/evidence/p2-swapguard-20261221/formal-aggregate.json'


def derive(filename, arms):
    obj = json.loads(subprocess.check_output(['git','show',filename]))
    for a in arms:
        for name in ['single','P2E2','P13E2']:
            scores = (obj['native'] if name=='single' else obj['pools'][name])['scores']
            t, c = scores[a], scores['O']
            by_iou = [x-y for x,y in zip(t['by_iou_pct'], c['by_iou_pct'], strict=True)]
            diff = {k:v-c['classes_pct'][k] for k,v in t['classes_pct'].items()}
            total = t['mAP_pct'] - c['mAP_pct']
            assert abs(total-sum(by_iou)/10)<1e-7 and abs(total-sum(diff.values())/12)<1e-7
            top = max(diff,key=diff.get)
            row = [a+'-O',name,total,sum(by_iou[:5])/10,sum(by_iou[5:8])/10,sum(by_iou[8:])/10,
                   total-diff['light']/12,top,total-diff[top]/12,sum(v>0 for v in diff.values())]
            yield row+list(diff.values()), list(diff)


if __name__ == '__main__':
    out = csv.writer(sys.stdout,lineterminator='\n')
    keys = None
    for path, arms in [(P1,'ST'),(P2,'IX')]:
        for row, classes in derive(path, arms):
            if keys is None:
                keys=classes
                out.writerow(['arm','pool','total','50_70','75_85','90_95','without_light','max_class',
                              'without_max','n_positive'] + keys)
            assert classes==keys
            out.writerow([f'{v:.6f}' if isinstance(v,float) else v for v in row])
