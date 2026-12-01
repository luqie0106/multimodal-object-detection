"""Read-only R29 delivery audit, except its own evidence manifest/archive. CPU only."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
from pathlib import Path
import zipfile
from r24_data import read,save,sha
from r29_astra_infer import source_identity


def main():
    cfg=read('r29_astra_protocol.json'); out=Path(cfg['output']); pre=read(out/'preflight.json')
    assert pre['passed'] and pre['cpu_only'] and pre['no_detector_forward']
    assert pre['source']==source_identity()
    assert pre['plan_sha256']==sha(out/'plan.json')
    assert read(out/'contracts.json')['passed']
    assert read(out/'scoring_contract.json')['identity_exact']
    assert read(out/'evaluation_contract.json')['passed']
    assert read(out/'evaluation_contract.json')['source_sha256']==sha('r29_astra_cpu.py')
    assert not (out/'gpu_budget.json').exists() and not (out/'inference/index.json').exists()
    pub=Path(cfg['public_data'])/'baseline.json.gz'
    assert sha(pub)==cfg['reference_sha256']
    for s in read(out/'diagnostics.json')['sources']:
        if not s.get('unavailable'): assert sha(s['path'])==s['sha256']
    files=sorted([*Path('.').glob('r29_astra_*'),Path('docs/MMD_R29_astra_research.md')])
    manifest={str(p).replace('\\','/'):dict(sha256=sha(p),bytes=p.stat().st_size) for p in files if p.is_file()}
    save(out/'delivery_manifest.json',dict(files=manifest,passed=True,no_gpu_execution=True,public_inputs_unchanged=True))
    archive=out/'readiness_evidence.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.glob('*.json')): z.write(p,p.relative_to(out).as_posix())
        z.write(out/'objects.json.gz','objects.json.gz')
        for p in sorted((out/'logs').rglob('*')):
            if p.is_file(): z.write(p,p.relative_to(out).as_posix())
    print('R29 CPU readiness audit passed; evidence: '+str(archive),flush=True)


if __name__=='__main__': main()
