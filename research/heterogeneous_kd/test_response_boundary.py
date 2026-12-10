"""Only the new native class/response boundary; old mathematical tests reused."""
import json,copy,torch
from research.heterogeneous_kd.response import build_targets

def run():
    boxes=torch.tensor([[.1,.2,.5,.6]])
    probs=torch.full((1,12),.01);probs[0,0]=.8
    t=dict(family="C4",boxes=boxes,labels=torch.tensor([0]),scores=torch.tensor([.8]),instance_ids=[0],class_probs=probs)
    assert build_targets(boxes,torch.tensor([0]),[t,dict(t,family="ECDet")])[0] is not None
    for change in ({"labels":torch.tensor([1])},{"labels":torch.tensor([0.])},{"labels":torch.tensor([12])}):
        try:build_targets(boxes,torch.tensor([0]),[dict(t,**change),dict(t,family="ECDet")])
        except ValueError:pass
        else:raise AssertionError("inconsistent class identity accepted")
    assert not torch.cuda.is_initialized()
    return {"passed":True,"positive":1,"negative":3,"cuda_initialized":False}
if __name__=="__main__":print(json.dumps(run()))
