"""Materialize the two selected R32 versions on the Windows producer, before Test1000."""
import json
from pathlib import Path
from r32_production import code_hashes, read, sha, validate


def main():
    study = Path('runs/research/mmd-r32-astra/study')
    x = study / 'x-01/evidence'
    deploy = study / 'deploy-01/evidence/deployment.json'
    prep = Path('runs/ops/r32-preparation')
    admission = Path('runs/ops/r32-production/admit-XFinal-01/admission.json')
    freeze = prep / 'v14-v15-freeze.json'
    selection = prep / 'v14-v15-selection.json'

    def ref(p):
        return {'path': Path(p).as_posix(), 'sha256': sha(p)}

    def publish(p, data):
        raw = (json.dumps(data, indent=2, allow_nan=False) + '\n').encode()
        if p.is_file():
            if p.read_bytes() != raw:
                raise ValueError('Existing freeze/selection differs: ' + str(p))
        else:
            with p.open('xb') as f:
                f.write(raw)

    for e in (x.parent/'logs/exit_code.txt', deploy.parent.parent/'logs/exit_code.txt', admission.parent/'exit_code.txt'):
        if int(e.read_text().strip()) != 0:
            raise ValueError(f'Unsuccessful task: {e}')
    paired = read(x/'paired.json'); mm = paired['absolute']; h = read(deploy)
    assert max(mm, key=lambda k:mm[k]['mAP50-95']) == 'Refit-Final-transfer'
    assert abs(mm['LocalCredit-Final']['mAP50-95']-.588620269)<1e-8 and abs(mm['V12-Final']['mAP50-95']-.588207312)<1e-8
    assert h['name']=='LocalCredit-Final' and h['scored_on_training_labels'] is False and sha(h['path'])==h['sha256']
    decision = {'scope':'H600 only, before production; no platform upload', 'paired_evidence':ref(x/'paired.json'),
      'research_leader':'Refit-Final-transfer: Cross+XFinal add4 plus original RealCredit head; R6/R7 checkpoints absent',
      'V14':'LocalCredit-Final: strongest executable score, fixed scene OOF. New full head for deployment only.',
      'V15':'V12-Final: no learned head, identical one-checkpoint GPU cost. Similar mAP, higher AP95 than V14.',
      'no_best_export':'V12-Best improves fixed V12-Final by only 0.009112pp, H600-selected checkpoint; no second GPU export.',
      'rules':'Official Train2000 labels only for head; offline automatic fusion; original RGBDT (RGB+IR+Depth) retained. Public pretrained weights: user confirmation, not a written organizer exception.',
      'metrics':{k:mm[k] for k in ('LocalCredit-Final','V12-Final','V12-Best','Refit-Final-transfer','RealCredit','V12')},
      'paired':{k:v for k,v in paired['pairs'].items() if k in ('LocalCredit-Final - V12','V12-Final - V12','LocalCredit-Final - V12-Final','Refit-Final-transfer - RealCredit')}}
    publish(selection,decision)
    head={**ref(h['path']), 'kind':'LocalCredit-Final','deployment':ref(deploy),'training':ref(x/'training/LocalCredit-Final.json'),'witness':ref(x/'local-witness.json')}
    f={'schema':'mmd-r32-freeze-v1','state':'frozen','selection':ref(selection),
       'sources':{'XFinal':{'profile':ref(prep/'XFinal-profile.json'),'admission':ref(admission)}},
       'versions':{v:{'route':'none','x':'XFinal','head':hh} for v,hh in [('V14',head),('V15',None)]}, 'code':code_hashes()}
    validate(f);publish(freeze,f)
    print('R32 freeze:',freeze.as_posix(),sha(freeze))


if __name__ == '__main__':
    main()
