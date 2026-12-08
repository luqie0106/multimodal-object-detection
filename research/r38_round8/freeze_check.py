"""Resolve/verify frozen production configuration without reading Test predictions."""
import os
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
if os.name!='nt':raise RuntimeError('Windows CPU only')
os.environ['CUDA_VISIBLE_DEVICES']='-1'
import argparse
import r15_score as P
from r38_r39_evaluate import checked


def main(out):
    out.mkdir(parents=True,exist_ok=False)
    file=Path('mmd_r38_round8_production.json');f=P.read(file)
    assert f['state']=='frozen' and not f['test_execution_authorized'] and not f['test_parameter_selection']
    sources=P.read(checked(Path('.'),f['production_sources']))
    evidence=P.read(checked(Path('.'),f['joint_evidence']))
    protocol=P.read(checked(Path('.'),f['protocol']))
    for name,h in f['code'].items():assert P.sha(name)==h,name
    base=P.read(checked(Path('.'),sources['baseline']['recipe']))['versions']['V20']
    stream=sources['ordered_baseline']
    assert [r['id'] for r in stream]==base['members']
    assert [r['weight'] for r in stream]==base['weights']
    assert sum(r['weight'] for r in stream)==24.5
    resolved={}
    for name,v in f['versions'].items():
        case=evidence['results'][v['case']]
        assert v['additions']==protocol['cases'][v['case']]['additions']==case['recipe']['additions']
        assert case['prediction_sha256']==v['h600_prediction_sha256']
        assert round(case['metrics']['mAP50-95']*100,6)==v['diagnostic_percent']['V20_training_overlap']
        rows=[*stream,*[dict(id=p,checkpoint=p,weight=w) for p,w in v['additions'].items()]]
        assert len(rows)==v['members'] and sum(r['weight'] for r in rows)==v['total_weight']
        resolved[name]=dict(streams=[{**r,'checkpoint_identity':sources['checkpoints'][r['checkpoint']]} for r in rows],
            total_weight=v['total_weight'],postprocessing=sources['postprocessing'],test_candidates=v['new_test_candidates_required'])
    P.write(out/'resolved_versions.json',resolved)
    P.write(out/'report.json',dict(passed=True,freeze_sha256=P.sha(file),sources_sha256=f['production_sources']['sha256'],
        evidence_sha256=f['joint_evidence']['sha256'],resolved_sha256=P.sha(out/'resolved_versions.json'),
        versions=list(resolved),baseline_unchanged=True,test_rows_read=0,detector_forwards=0,exit_code=0))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();main(a.output)
