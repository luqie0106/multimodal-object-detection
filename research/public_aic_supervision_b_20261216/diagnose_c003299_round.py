import hashlib, importlib.util, json, os, pathlib, sys
import numpy as np
root=pathlib.Path.cwd()
paths = [
(root/'runs/ops/r45-production-20261207/prodenv/lib/python3.10/site-packages/ensemble_boxes/ensemble_boxes_wbf.py',
 '967bc5d3b464aebba1624e60379035f48cd4eaab70681f3e8f02088837cfde47'),
(root/'.r45-envs/ltdetr/lib/python3.10/site-packages/ensemble_boxes/ensemble_boxes_wbf.py',
 '6189c54cf9582d1f7afadcb1ceb751c39e86e8e2ae7a35b7f0f44db1c2fe4efb'),
]
rank=json.loads(os.environ['PH_MEMBERS'])
def row(m):
    k,x,y,w,h,_=m['raw']
    return [k,m['vote'],[2,4,4][m['source']],m['source'],
            *[min(1.,max(0.,v)) for v in (x-w/2,y-h/2,x+w/2,y+h/2)]]
rows=np.array([row(m) for m in rank],dtype=np.float64)
numerator=np.zeros(4,dtype=np.float32)
denominator=0
for b in rows:
    numerator += b[1]*b[4:]
    denominator += b[1]
def box(a):
    x,y,r,b=map(float,a)
    return [(x+r)/2.,(y+b)/2.,r-x,b-y]
results=[]
for i,(path,sh) in enumerate(paths):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==sh
    s=importlib.util.spec_from_file_location('wbf_diagnostic_'+str(i),path)
    m=importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    result=m.get_weighted_box(rows,'avg')
    results.append(dict(wbf_package=['1.0.11','1.0.9'][i],file_sha256=sh,
                        corners=result[4:].tolist(),box=box(result[4:]),weighted_box_dtype=str(result.dtype)))
out=dict(numpy=np.__version__,exe=sys.executable,member_rows=rows.tolist(),
         numerator_fp32=numerator.tolist(),denominator_float64=float(denominator),
         denominator_float32=float(np.float32(denominator)),
         natural_divide_dtype=str((numerator/denominator).dtype),
         float32_divide_then_round=box(numerator/np.float32(denominator)),
         float64_divide_then_round=box((numerator.astype(np.float64)/denominator).astype(np.float32)),
         results=results)
print(json.dumps(out,indent=2,allow_nan=False))
