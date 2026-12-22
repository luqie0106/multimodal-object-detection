"""CPU-only memory/load envelope; two first seeded pairs and the highest-GT seeded pair, no training artifact reuse."""
import os,resource,json,time,random
import solo
import torch,numpy as np
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
torch.set_num_threads(1);solo.cv2.setNumThreads(1);random.seed(46);np.random.seed(46);torch.manual_seed(46)
rows,anns=solo.load_data();order=np.random.default_rng(46).permutation(1400).tolist();pairs=[order[i:i+2] for i in range(0,1400,2)];count=[sum(len(anns[rows[i]['id']]) for i in p) for p in pairs]
rank=int(np.argmax(count)); p=pairs[rank];model=solo.boot();env=solo.start(model,'cpu');ta=time.monotonic()
samples=[rows[i] for i in p];paths=[solo.R/'datasets/Train2000/visible'/r['file_name'] for r in samples]; xx,labs,metas=solo.prep(paths,'cpu');t1=time.monotonic();cache=solo.encode(model,xx);t2=time.monotonic();z=[solo.targets(anns[r['id']],m,l,'cpu') for r,m,l in zip(samples,metas,labs)];ts=[e[0] for e in z];t3=time.monotonic();perf={}
for a,(m,e,o,s) in env.items():
 t=time.monotonic();val,l=solo.obj(m(cache),ts,a);t0=time.monotonic();val.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),35,error_if_nonfinite=True);o.step();s.step()
 with torch.no_grad():
  for q,v in zip(e.parameters(),m.parameters()):q.lerp_(v,.1)
 perf[a]=dict(forward_s=t0-t,backward_s=time.monotonic()-t0,losses=l)
print(json.dumps(dict(seed_pair_index=rank,gt_total=sum(count),largest_batch_gt=count[rank],median_batch_gt=float(np.median(count)),p95_batch_gt=float(np.percentile(count,95)),grid_pos=sum(map(len,ts)),load_s=t1-ta,frozen_encoder_s=t2-t1,targets_s=t3-t2,per_arm=perf,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,peak_input=list(xx.shape),cuda=False)))
