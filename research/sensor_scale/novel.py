"""Fixed-scene and frequency sensitivity for DINO vs Mask E5. No subset selection for fitting."""
from points import np,HERE,json,gzip,E,E5,RUN,sys
from assess import truth,groups
gt=truth()
_,scene,sets=groups(gt)
idx=sets['novel']
scenes=json.loads((RUN.parent/'val/mmd-r4a-scene-reviewed.json').read_bytes())['scene_groups']
from points import train
seen={scenes[p.stem] for p in train if p.stem in scenes}
img=[s for s in gt if s in scenes and scenes[s] not in seen]
assert len(img)==145
cls=np.array([q.category for seq in gt.values() for q in seq])
result={}
for tag,o,k in [('E5',E5/'score','vanilla'),('DINO',HERE/'score','mask'),('Zoom',HERE/'local/score','mask')]:
    a=np.load(o/('single-'+k+'.npz'))
    assert list(a['stems'])==list(gt)
    with gzip.open(o/('single-'+k+'-noGT.json.gz')) as f:
        native=json.load(f)
    pred={s:[E.Box(int(c),tuple(r[:4]),r[4]) for c,*r in native[s]] for s in gt}
    scores=E.score_competition({s:gt[s] for s in img},{s:pred[s] for s in img})
    d={'novel_map':scores['mAP50-95']*100,'classes':{}}
    for i,name in enumerate(E.CLASSES):
        hit=a['winners']>=0
        def sub(sel):
            ss=sel&(cls==i)
            return dict(n=int(ss.sum()),scenes=len(set(scene[ss])),hits=hit[ss][:,[0,5,8]].sum(0).tolist(),
                        hit_scenes=[len(set(scene[ss&hit[:,j]])) for j in (0,5,8)])
        d['classes'][name]=dict(whole=sub(cls>=0),novel=sub(idx),
                AP_all=float(a['per_class'][i].mean()),AP_novel=scores['per_class'][name]['AP50-95']*100)
    result[tag]=d
    print(tag,d['novel_map'],d['classes']['light'])
(HERE/'novel.json').write_text(json.dumps(result,separators=(',',':'))+'\n')
