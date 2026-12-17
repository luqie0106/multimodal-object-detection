"""CPU interface check on real stride-8 tensors. No training, no AP inference claim."""
import json
from pathlib import Path
import sys
import zipfile
import cv2
import numpy as np
import torch
from ultralytics import YOLO
from density import maps,source_view,restore
from foveate import raw
from split import get_a
from transport import Transport,pullback


def main(root,ann,manifest,archive):
    torch.manual_seed(1217)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    doc,_ = get_a(ann,root/'runs/val/mmd-r4a-scene-reviewed.json',manifest)
    model = YOLO(root/'weights/pretrained/yolo11s.pt').model.cpu().float().eval()
    store = []
    handle = model.model[16].register_forward_hook(lambda m,i,o: store.append(o.detach()))
    ident = maps(np.empty((0,6)),1024,1024,'uniform')
    results = []
    with zipfile.ZipFile(archive) as z:
        for im in [i for i in doc['images'] if i['width']==1920][:6]:
            rgb = cv2.imdecode(np.frombuffer(z.read('visible/'+im['file_name']),np.uint8),1)[:,:,::-1].copy()
            clean = source_view(rgb,ident)
            guide = restore(raw(model,clean),ident)
            axes = maps(guide,1024,1024,'edge')
            raw(model,source_view(rgb,axes))
            # Same deformation on the already resized view. No invented native pixels.
            raw(model,source_view(clean,axes))
            c,h,l = [v.clone() for v in store]
            store.clear()
            assert c.shape[2:]==(128,128)
            h0 = pullback(h,[axes])
            l0 = pullback(l,[axes])
            adapter = Transport(c.shape[1])
            out = adapter(c,h,[axes])
            assert torch.equal(out,c)
            # A linear functional tests reachability only. No optimizer step.
            grad = torch.autograd.grad((out*(h0-l0)).mean(),adapter.write.weight)[0]
            results.append([float((pullback(c,[ident])-c).abs().max()),
                            float((h0-l0).norm()/c.norm()),float(grad.norm())])
    handle.remove()
    print(json.dumps(dict(images=len(results),shape=list(c.shape),identity_max=max(r[0] for r in results),
                          H_L_relative_norm=[r[1] for r in results],
                          nonzero_projection_grad=sum(r[2]>0 for r in results),
                          ecdet_adapter_parameters=sum(p.numel() for p in Transport().parameters())),indent=2))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
