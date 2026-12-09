"""Summarize retained corner exports; only CPU arrays, no inference or AP recomputation."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def main(root):
    result={'scope':'Fixed mother Hungarian query-GT pairs on Train1400 fold0; l,t,r,b errors at square1024 scale', 'arms':{},'contrasts':{}}
    groups={}
    reference_matches=None
    reference_off=None
    reference_config=None
    result['script_sha256']=sha(Path(__file__))
    for arm in ('ir','rgb'):
        path=root/f'corners3000-{arm}/export/matched_edges.json.gz'
        with gzip.open(path,'rt') as f: data=json.load(f)
        current_matches={r['stem']:(r['query_ids'],r['gt_ids'],r['mother_error_px1024']) for r in data['rows'] if r['mode']=='off'}
        if reference_matches is None: reference_matches=current_matches
        assert current_matches==reference_matches, 'Mother matching changed across arms'
        for r in data['rows']:
            assert (r['query_ids'],r['gt_ids'],r['mother_error_px1024'])==reference_matches[r['stem']], 'Mother matching changed across modes'
        for family in ('','score_only','box_only'):
            bank=root/f'corners3000-{arm}/export'/family/'off/candidates.json.gz'
            with gzip.open(bank,'rt') as f: off=json.load(f)
            if reference_off is None: reference_off=off
            assert off==reference_off, 'Off changed across decomposition or arms'
        complete_path=root/f'corners3000-{arm}/train/complete.json'
        complete=json.loads(complete_path.read_text())
        cfg=dict(complete['identity']['config'])
        assert cfg.pop('source')==arm and cfg['batch']==2 and cfg['accumulate']==1 and cfg['head']['corners']
        if reference_config is None: reference_config=cfg
        assert cfg==reference_config and complete['updates']==3000 and complete['ema_updates']==3000
        assert complete['mother_unchanged'] and complete['exit_code']==0
        assert sha(complete_path.parent/'final.pt')==complete['final_sha256']
        result['arms'][arm]={'sha256':sha(path),'modes':{},'training':complete,'training_receipt_sha256':sha(complete_path)}
        groups[arm]={}
        for mode in ('real','off','zero_keepmask','shuffle_keepmask'):
            rows=[r for r in data['rows'] if r['mode']==mode]
            base=np.concatenate([np.asarray(r['mother_error_px1024'],dtype=np.float64).reshape(-1,4) for r in rows])
            final=np.concatenate([np.asarray(r['final_error_px1024'],dtype=np.float64).reshape(-1,4) for r in rows])
            delta=np.concatenate([np.asarray(r['delta_edges_px1024'],dtype=np.float64).reshape(-1,4) for r in rows])
            result['arms'][arm]['modes'][mode]={'matched_gt':len(final),'mean_abs_error_ltrb_px1024':np.abs(final).mean(0).tolist(),
                'mean_signed_error_ltrb_px1024':final.mean(0).tolist(),'delta_rms_ltrb_px1024':np.sqrt((delta**2).mean(0)).tolist(),
                'mean_abs_error_delta_from_mother':(np.abs(final)-np.abs(base)).mean(0).tolist(),
                'fraction_gt_lower_mean_abs_edge_error':float((np.abs(final).mean(1)<np.abs(base).mean(1)).mean())}
            scene_sums={}
            for row in rows:
                x=np.asarray(row['final_error_px1024'],dtype=np.float64).reshape(-1,4)
                scene=row['scene']
                sums,count=scene_sums.get(scene,(np.zeros(4),0))
                scene_sums[scene]=(sums+np.abs(x).sum(0),count+len(x))
            groups[arm][mode]=scene_sums
    scene_ids=sorted(groups['ir']['real'])
    rng=np.random.default_rng(20261209)
    draws=rng.multinomial(len(scene_ids),np.ones(len(scene_ids))/len(scene_ids),size=1000)
    for name,other_arm,mode in [('ir_real_minus_off','ir','off'),('ir_real_minus_zero','ir','zero_keepmask'),('ir_real_minus_shuffle','ir','shuffle_keepmask'),('ir_real_minus_rgb','rgb','real')]:
        left,right=groups['ir']['real'],groups[other_arm][mode]
        assert set(left)==set(right)
        counts=np.asarray([left[s][1] for s in scene_ids])
        assert all(left[s][1]==right[s][1] for s in scene_ids)
        diffs=np.stack([left[s][0]-right[s][0] for s in scene_ids])
        boot=(draws@diffs)/(draws@counts)[:,None]
        result['contrasts'][name]={'mean_abs_edge_error_delta_ltrb_px1024':(diffs.sum(0)/counts.sum()).tolist(),
            'ci95_ltrb_px1024':np.quantile(boot,[.025,.975],axis=0).T.tolist(),
            'lower_is_better':True,'bootstrap_scenes':len(scene_ids),'bootstrap_draws':1000,'seed':20261209}
    scores={}
    for arm in ('ir','rgb'):
        for family in ('full','score_only','box_only'):
            tag=f'qcorner-{arm}' + ('' if family=='full' else '-'+family)
            path=root/f'corners3000-{arm}/score/{tag}.json'
            x=json.loads(path.read_text())
            scores[f'{arm}/{family}']={'sha256':sha(path),'metrics':x['metrics'],'pairs':x['pairs']}
    result['scores']=scores
    result['invariants']={'fixed_mother_query_gt_matches_all_modes_and_arms':True,'off_candidates_exact_across_decompositions_and_arms':True,'matched_config_except_content_source':True}
    (root/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'out':str(root/'summary.json'),'arms':list(result['arms'])}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);main(p.parse_args().root)
