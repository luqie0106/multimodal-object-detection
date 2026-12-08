"""Merge disjoint bounded attempts and summarize existing R46 JSON evidence."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import statistics as S


def read(p): return json.loads(p.read_text())
def save(p,v): p.write_text(json.dumps(v,indent=2,allow_nan=False))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def main(a):
    out=a.output;out.mkdir(parents=True,exist_ok=False)
    inputs=[read(p/'inputs.json') for p in a.attempt]
    names=[n for d in inputs for n in d['selected']]
    assert len(names)==len(set(names))
    merged={**inputs[0],'selected':names,'samples':[s for d in inputs for s in d['samples']],
            'attempts':[dict(path=str(p),inputs_sha256=sha(p/'inputs.json')) for p in a.attempt]}
    save(out/'inputs.json',merged)
    summary=dict(sample_images=len(names),selection='H600 manifest ordinals 0,75,...,525; no outcome-based selection',
                 limitations=['Descriptive small-sample diagnostics, not H600 AP estimates',
                              'Offsets saturation is fraction of x/y components, not fraction of points with either component saturated',
                              'Ratios and gates averaged equally by image, no causal attribution'],roles={},resources=[])
    for p in a.attempt:
        c=read(p/'complete.json');b=read(p/'baseline.json')
        r=[json.loads(l) for l in (p/'resources.jsonl').read_text().splitlines()]
        save(out/(p.parent.name+'-complete.json'),c)
        summary['resources'].append(dict(attempt=str(p),exit_code=c['exit_code'],seconds=c['seconds'],
            peak_rss_mib=c['peak_rss_kib']/1024,baseline_median_seconds=c['baseline_median_seconds'],
            during_median_seconds=c['r45_during_median_seconds'],
            during_delta_percent=100*(c['r45_during_median_seconds']/c['baseline_median_seconds']-1),
            cuda_initialized=c['cuda_initialized'],
            min_available_mib=min(x['memory_available_kib'] for x in r)/1024,
            initial_available_mib=b['memory_kib']['MemAvailable']/1024))
    for role in ('Best79','Final100'):
        candidates={};diagnostics=[];timings=[]
        for p in a.attempt:
            for mode,bank in read(p/(role+'-candidates.json')).items():
                assert not set(candidates.setdefault(mode,{}))&set(bank)
                candidates[mode].update(bank)
            diagnostics+=read(p/(role+'-diagnostics.json'))
            timings+=read(p/(role+'-timings.json'))
        save(out/(role+'-candidates.json'),candidates)
        save(out/(role+'-diagnostics.json'),diagnostics)
        save(out/(role+'-timings.json'),timings)
        actual=[x for x in diagnostics if x['mode']=='actual']
        scales={}
        for i,stride in enumerate((8,16,32)):
            rows=[x['scales'][i] for x in actual]
            scales[str(stride)]=dict(gate_mean=S.mean(x['gate']['mean'] for x in rows),
                gate_image_range=[min(x['gate']['mean'] for x in rows),max(x['gate']['mean'] for x in rows)],
                residual_rgb_l2_mean=S.mean(x['residual_rgb_l2_ratio'] for x in rows),
                residual_rgb_l2_range=[min(x['residual_rgb_l2_ratio'] for x in rows),max(x['residual_rgb_l2_ratio'] for x in rows)],
                points=[dict(point=k,saturated_095=S.mean(x['points'][k]['bound_fraction_ge_095'] for x in rows),
                    saturated_099=S.mean(x['points'][k]['bound_fraction_ge_099'] for x in rows),
                    validity_mean=S.mean(x['points'][k]['sampled_validity']['mean'] for x in rows),
                    in_bounds_mean=S.mean(x['points'][k]['in_bounds'] for x in rows),
                    weight_mean=S.mean(x['points'][k]['weight']['mean'] for x in rows),
                    dx_mean_px=S.mean(x['points'][k]['dx_input_px']['mean'] for x in rows),
                    dy_mean_px=S.mean(x['points'][k]['dy_input_px']['mean'] for x in rows)) for k in range(4)],
                gated_bias_residual_l2_mean=S.mean(x['gated_bias_residual_l2_ratio'] for x in rows if 'gated_bias_residual_l2_ratio' in x),
                bias_ratio_images=sum('gated_bias_residual_l2_ratio' in x for x in rows))
        bb=[x['backbone_seconds'] for x in timings if x['mode']=='actual']
        head=S.mean(x['seconds'] for x in timings)
        summary['roles'][role]=dict(scales=scales,backbone_mean_seconds=S.mean(bb),
            diagnostic_head_mean_seconds=head,
            estimated_600_images_five_modes_hours=600*(S.mean(bb)+5*head)/3600,
            note='Estimate includes diagnostic hook overhead; no full H600 run executed')
        shutil.copyfile(a.attempt[-1]/(role+'-parameters.json'),out/(role+'-parameters.json'))
    shutil.copyfile(a.attempt[-1]/'optimizer_reconstruction.json',out/'optimizer_reconstruction.json')
    save(out/'complete.json',dict(exit_code=0,results={role:dict(checkpoint_sha256=
        read(a.attempt[-1]/(role+'-parameters.json'))['checkpoint_sha256']) for role in ('Best79','Final100')},
        attempts=merged['attempts']))
    save(out/'summary.json',summary)
    save(out/'manifest.json',{p.name:sha(p) for p in out.iterdir() if p.is_file()})


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--attempt',type=Path,nargs='+',required=True)
    ap.add_argument('--output',type=Path,required=True);main(ap.parse_args())
