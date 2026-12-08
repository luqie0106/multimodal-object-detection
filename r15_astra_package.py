"""Hash and resource inventory for Astra outputs; stdlib only, no model loading."""
import ctypes
from ctypes import wintypes
import hashlib
import json
import os
from pathlib import Path
import shutil
from datetime import datetime, timezone

ROOT=Path('runs/val/mmd-r15-astra')
if os.name=='nt':
    ctypes.windll.kernel32.SetPriorityClass.argtypes=[wintypes.HANDLE,wintypes.DWORD]
    assert ctypes.windll.kernel32.SetPriorityClass(wintypes.HANDLE(-1),0x4000)


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):
            h.update(b)
    return h.hexdigest()


def main():
    import gzip
    from e05_competition_eval import Box,valid_box
    from postproc_eval import CUTOFF
    quality={}
    ledger=json.loads((ROOT/'ledger.json').read_text(encoding='utf8'))
    for name,v in ledger.items():
        data=json.loads(gzip.decompress(Path(v['prediction_path']).read_bytes()))
        invalid=below=0
        for rows in data.values():
            assert len(rows)<=100
            for r in rows:
                b=Box(int(r[0]),tuple(r[1:5]),float(r[5]))
                invalid+=not valid_box(b)
                below+=b.confidence<=CUTOFF
        quality[name]={'images':len(data),'invalid_box_rows':invalid,'below_cutoff':below,
                       'prediction_hash_matches':sha(Path(v['prediction_path']))==v['prediction_sha256']}
        assert len(data)==600 and invalid==0 and below==0 and quality[name]['prediction_hash_matches']
    (ROOT/'prediction_contract_audit.json').write_text(json.dumps(quality,indent=2)+'\n',encoding='utf8')
    decisions={
        'V10':'not formed; retain V09',
        'OOF_quality_rank':'stopped: -0.0012866pp overall, paired interval crosses zero; no parameter sweep',
        'OOF_geometry':'stopped: -1.8682199pp, all five folds negative',
        'Large_fixed_fusion':'reused completed public controls; four failures, not rerun',
        'Best70_learning':'not started: same-H600 checkpoint selection bias; diagnostics only',
        'higher_capacity_models':'not started: bounded simple tests did not justify further H600 search',
        'class_specific_rules':'not started: tricycle has 10 GT / 5 scenes; macro AP95 highly sensitive',
        'non_WBF_full_recluster':'not started: old pool already covers nearly all objects; first tested decoupled ranking and geometry',
        'Full_fit':'not started: no positive OOF candidate',
        'new_GPU_or_submission':'not started: not authorized in this CPU study'}
    (ROOT/'decisions.json').write_text(json.dumps(decisions,indent=2)+'\n',encoding='utf8')
    source={str(p):sha(p) for p in [Path('r15_astra_research.py'),Path('mmd_r15_astra_frozen.json'),
                                  Path('run_mmd_r15_astra_windows.ps1'),Path('r15_astra_package.py')]}
    (ROOT/'source').mkdir(exist_ok=True)
    for p in source:
        shutil.copy2(p,ROOT/'source'/Path(p).name)
    report=Path('docs/MMD_R15_astra_research.md')
    if report.is_file():
        shutil.copy2(report,ROOT/'source'/report.name)
    records=[]
    for p in sorted(ROOT.rglob('*')):
        if p.is_file() and p.name not in ['artifact_manifest.json','local_acceptance.json'] and not p.parent.name.startswith('package'):
            records.append({'path':p.relative_to(ROOT).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)})
    result={'created_utc':datetime.now(timezone.utc).isoformat(),'records':records,
            'count':len(records),'bytes':sum(r['bytes'] for r in records),'sources':source,'exit_code':0,
            'exclusions':'Self manifest and its live package logs; package logs retained but not self-hashed'}
    (ROOT/'artifact_manifest.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print('Astra package files',len(records),'bytes',result['bytes'],flush=True)


if __name__=='__main__':
    main()
