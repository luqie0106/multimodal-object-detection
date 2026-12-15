from assets import *
from r9_cpu.d2_rt_duplicates_lib import nms
from e05_competition_eval import Box, top_predictions
import r38_r39_evaluate as E
from r15_score import read as load

def candidates(p,stems):
    doc=load(p)
    raw=E.unpack(doc.get('rows',doc));assert set(raw)==set(stems)
    return {s:nms([v for v in raw[s] if v.confidence>=.001],.7) for s in stems}

def annotation(k):
    data=read(SPLITS[k])
    imgs={x['id']:x for x in data['images']}
    dims={Path(x['file_name']).stem:(x['width'],x['height']) for x in imgs.values()}
    if k=='H':
        # Use historical validation order, including the original tie order.
        spec=read(ROOT/'mmd_r38_r39_v16.json')
        stems=[p.stem for p in E.validation_images(E.checked(ROOT,spec['manifest']),ROOT)]
        gt,_=E.truth_inputs(ROOT,spec,stems)
        return stems,gt,dims
    gt={s:[] for s in dims}
    for a in data['annotations']:
        im=imgs[a['image_id']];s=Path(im['file_name']).stem
        x,y,w,h=a['bbox'];W,H0=dims[s]
        gt[s].append(Box(a['category_id'],((x+w/2)/W,(y+h/2)/H0,w/W,h/H0),1.))
    return list(dims),gt,dims

def score(m):
    path=DIR/m; out={}
    for k in 'BH':
        names,gt,_=annotation(k)
        for who,p in [('fold',path/f'{k}.json.gz')]+([('full',XH if m=='D' else RFH)] if k=='H' else []):
            rows=candidates(p,names); r=E.metrics(gt,{s:top_predictions(rows[s]) for s in names})
            out[k+'_'+who]=dict(path=str(p),sha=sha(p),metrics=r)
    out['delta_pp']=100*(out['H_fold']['metrics']['mAP50-95']-out['H_full']['metrics']['mAP50-95'])
    out['review']=out['delta_pp'] < -12
    write(path/'single.json',out)
    print(m,out['delta_pp'],out['review'],flush=True)

if __name__=='__main__':score(sys.argv[1])

