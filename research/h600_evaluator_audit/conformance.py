"""Toy evaluation semantics only; no candidate bank, images, labels, fit or submission."""
import json
from math import isclose

from e05_competition_eval import Box, score_competition, top_predictions

T=(.5,.5,.5,.5); X=(.125,.125,.125,.125)
p=Box(0,T,.8); f=Box(0,X,.8)
def ap(gt,pred):
    return score_competition(gt,pred)["per_class"]["person"]["AP50"]

a=ap({"image":[p]},{"image":[p,f]})
b=ap({"image":[p]},{"image":[f,p]})
c=ap({"image":[p],"empty":[]},{"image":[p],"empty":[f]})
e=ap({"image":[p],"empty":[]},{"empty":[f],"image":[p]})
r=ap({"image":[p],"other":[p]},{"image":[p]})
at_limit=score_competition({"image":[p]},{"image":[Box(0,(.375,.5,.25,.5),.8)]})["per_class"]["person"]["by_iou"]
z=score_competition({"image":[p]},{"image":[p]})
assert isclose(a,100/101) and isclose(b,50/101) and c==a and e==b
assert r==b and at_limit["0.50"]==a and at_limit["0.55"]==0 and isclose(z["mAP50"],a/12)
q=[Box(1,X,.8)]*100+[p]
u=top_predictions(q); v=top_predictions([p]+q[:-1])
assert len(u)==len(v)==100 and all(x.category==1 for x in u) and v[0].category==0
outside=Box(0,(.9,.9,.4,.4),.8)
assert outside.xyxy[2]>1 and top_predictions([outside])==[outside]
print(json.dumps(dict(local_contract_only=True,labels_and_predictions="synthetic",perfect_ap_strict=a,
                       perfect_ap_if_inclusive_only=1.,half_recall_ap_strict=r,half_recall_ap_if_inclusive_only=51/101,
                       same_score_tp_then_fp=a,same_score_fp_then_tp=b,
                       same_score_cross_image_image_then_empty=c,same_score_cross_image_empty_then_image=e,
                       onlyone_gt_class_macromap=z["mAP50"],exact_iou_50_ap=at_limit["0.50"],exact_iou_55_ap=at_limit["0.55"],
                       global_100th_tie_can_exclude_or_admit=True,valid_cxcywh_outside_corner_accepted_by_local=True),indent=2))
