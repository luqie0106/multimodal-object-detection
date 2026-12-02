"""Build an immutable two-parent Windows job; run only its frozen stages. No credentials."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import r32_route2_export as E
from r32_production import ROOT, checked, require, sha

BASE = Path('runs/ops/r32-cross')
IDENTITY = Path('runs/data/mmd-test1000-identity/identity.json')
X_ARCHIVE = Path('runs/ops/r15-research/deimv2/DEIMv2-f005f50ce565e63f6c298feccb51901a98c3d035.zip')
DEFAULT_PY = ROOT/'.r11-envs/deim/Scripts/python.exe'
FUSION_PY = 'C:/Users/96451/.conda/envs/fusion/python.exe'
PARITY = BASE/'parity'
LEARNED = {'V16':'cross-x-realcredit', 'V17':'cross-realcredit'}
FIXED = {'V18':'codex-cross'}


def read(p):
    return json.loads(Path(p).read_bytes().decode('utf-8-sig'))


def ref(p):
    p = Path(p).resolve(strict=True)
    return {'path':str(p), 'sha256':sha(p)}


def seal(p, data):
    if p.exists():
        require(read(p) == data, 'Existing record differs: '+str(p))
    else:
        p.parent.mkdir(parents=True, exist_ok=True)
        E.save(p, data)


def bound(r):
    return checked(r['path'], r['sha256'])


def run_export(args):
    # Child belongs to launcher's private Windows Job Object. Release all CUDA state between phases.
    subprocess.run([sys.executable,'-B','r32_route2_export.py',*map(str,args)],check=True)


def job_path(versions):
    return BASE/('fixed-cross' if versions == FIXED else 'v16-v17')


def build(a):
    # The custodian's independently recorded archive/patch digests are mandatory, even on import.
    selection=read(checked(ROOT/'r32_cross_recipe.json','8406bcf24903a06ab8557a1841667c06ab30592bbf03d37e767cd0532f836408'))
    require(selection['versions']==LEARNED and selection['fallback_if_learned_postprocessing_blocked']==FIXED,'Not the authorized version allocation')
    E.archive_id('R6', a.r6_archive_sha256)
    checked(a.r6_archive, a.r6_archive_sha256); checked(X_ARCHIVE, E.R7_ZIP)
    checked(a.r7_patch,a.r7_patch_sha256)
    target=Path(a.r7_patch_target)
    require(a.r7_patch.suffix=='.py' and '\\' not in a.r7_patch_target and target.parts and target.parts[0]=='engine' and '..' not in target.parts and target.suffix=='.py','Use the actual changed server .py and its upstream-relative engine/*.py path')
    versions=FIXED if a.fixed_only else LEARNED
    work=job_path(versions); plan=work/'plan.json'
    inputs={}; parents={}
    archives={'R6':ref(a.r6_archive),'R7':ref(X_ARCHIVE)}
    patch=ref(a.r7_patch)
    # Exercise packaging inputs now, before scheduling any detector. These are source files only.
    import r32_cross_package as pkg
    pkg.r6_files(Path(a.r6_archive).read_bytes(),a.r6_archive_sha256)
    pkg.server_patch({pkg.DEIM_ZIP:X_ARCHIVE.read_bytes()},a.r7_patch.read_bytes(),str(a.r7_patch),a.r7_patch_target)
    for n,h in {**E.FILES,**pkg.EXTRA_TEAM}.items(): checked(E.FROZEN/n,h)
    for n in ('export','fusion','package'): require((ROOT/'docs/evidence/r32_cross'/(n+'.md')).is_file(),'Missing packaging notes: '+n)
    for v in [*archives.values(),patch]: inputs[v['path']]=v['sha256']
    cfg=read(ROOT/'r31_astra_config.json')
    for k in ('R6','R7'):
        src=getattr(a,k.lower()+'_import'); hh=getattr(a,k.lower()+'_report_sha256')
        require(bool(src)==bool(hh),'Import needs both directory and trusted producer receipt SHA')
        if src:
            rr=E.validate_export(k,src,IDENTITY,hh)
            verify_provenance(dict(archives=archives,r7_patch=patch,r7_patch_target=a.r7_patch_target),k,rr)
            inputs[str((src/'report.json').resolve())]=hh
            parents[k]={'mode':'import','input':str(src.resolve()),'report_sha256':hh}
        else:
            spec=E.PARENTS[k]; name='best_stg2.pth' if k=='R6' else 'epoch100.pth'
            ck=BASE/'assets'/k/spec['checkpoint_sha256']/name
            require(ck.stat().st_size==spec['checkpoint_bytes'],'Wrong checkpoint length: '+k)
            checked(ck,spec['checkpoint_sha256']); inputs[str(ck)]=spec['checkpoint_sha256']
            n,h,_=cfg['sources'][k]; native=Path('runs/research/mmd-r31-astra/input')/(n+'.json.gz')
            checked(native,h); inputs[str(native)]=h
            parents[k]=dict(mode='collect',checkpoint=str(ck),h600=str(native))
    from r32_cross_fusion import CODE,runtime
    runtime()
    # Refuse accidental use of a stale version allocation if a destination was delivered elsewhere.
    for pattern in ('runs/ops/*/*/delivery/V*','runs/val/*production/*/V*'):
        for old in ROOT.glob(pattern):
            require(old.name not in versions or old.parent==(ROOT/work/'delivery'),'Version conflict: '+str(old))
    code=dict(CODE)
    for n in ('r32_cross_job.py','r32_cross_windows.ps1','r32_route2_export.py','r32_cross_fusion.py','r32_cross_package.py',
              'r5a_windows_process.ps1','r18_windows_gpu.ps1','r12_deim_transforms.py','r32_cross_recipe.json'):
        code[n]=sha(ROOT/n)
    for n,h in {**E.FILES,**pkg.EXTRA_TEAM}.items():
        path='tools/route2_frozen/'+n; checked(ROOT/path,h); code[path]=h
    for n,h in code.items(): checked(ROOT/n,h)
    stages=[]
    local_pair=all(v['mode']=='collect' for v in parents.values())
    if local_pair:
        stages.append(dict(id='parity-both',python=FUSION_PY,gpu=True,argv=['r32_cross_job.py','parity-both','--plan',str(plan)]))
    for k,source in parents.items():
        py=str(getattr(a,k.lower()+'_python') or DEFAULT_PY) if source['mode']=='collect' else FUSION_PY
        require(Path(py).is_file(),'Missing selected parent environment: '+py)
        stages.append(dict(id=k,python=py,gpu=source['mode']=='collect',argv=['r32_cross_job.py','parent','--plan',str(plan),'--source',k]))
    stages.append(dict(id='finish',python=FUSION_PY,gpu=False,argv=['r32_cross_job.py','finish','--plan',str(plan)]))
    p=dict(schema='mmd-r32-cross-job-v1',versions=versions,parents=parents,archives=archives,r7_patch=patch,
           r7_patch_target=a.r7_patch_target,code=code,inputs=inputs,stages=stages)
    seal(plan,p); print(str(plan),sha(plan),flush=True)


def receipt(k): return BASE/'cache'/k/'accepted-report.json'


def admitted(k,p):
    cache=BASE/'cache'/k
    h=read(receipt(k))['sha256']; r=E.validate_export(k,cache,IDENTITY,h)
    s=p['parents'][k]
    if s['mode']=='import': require(h==s['report_sha256'],'Cache receipt differs from trusted producer')
    # Check even on restart: a valid source may not substitute a different patch/archive.
    verify_provenance(p,k,r)
    return cache,h,r


def verify_provenance(p,k,record):
    native=record['provenance']
    require(native['archive_sha256']==p['archives'][k]['sha256'],'Parent runtime archive differs from plan')
    if k=='R7':
        patch=native['r7_server_patch']; require(patch['server_sha256']==p['r7_patch']['sha256'] and patch['target']==p['r7_patch_target'], 'R7 patch differs from plan')


def native_args(p,k):
    s=p['parents'][k]; archive=p['archives'][k]
    common=['--source',k,'--checkpoint',s['checkpoint'],'--archive',bound(archive),'--archive-sha256',archive['sha256']]
    if k=='R7': common+=['--r7-patch',bound(p['r7_patch']),'--r7-patch-target',p['r7_patch_target'],'--r7-patch-sha256',p['r7_patch']['sha256']]
    return common


def parity_pair(p):
    failed=[]
    for k in ('R6','R7'):
        anchor=PARITY/(k+'.json'); s=p['parents'][k]
        try:
            if not anchor.exists():
                py=next(st['python'] for st in p['stages'] if st['id']==k)
                args=['parity',*native_args(p,k),'--train-root','datasets/Train2000','--h600',s['h600'],'--out',anchor]
                subprocess.run([py,'-B','r32_route2_export.py',*map(str,args)],check=True)
            report=read(anchor); E.production_provenance(k,report);verify_provenance(p,k,report)
            checked(anchor.with_suffix('.actual.json'),report['actual_bank_sha256'])
        except (subprocess.CalledProcessError,ValueError,OSError,KeyError) as exc:
            print(f'{k} parity failed: {exc}',file=sys.stderr,flush=True);failed.append(k)
    require(not failed,'Native parity refused: '+','.join(failed))


def parent(p,k):
    cache=BASE/'cache'/k; s=p['parents'][k]; archive=p['archives'][k]
    if receipt(k).is_file():
        admitted(k,p); print('Reused verified',k); return
    if s['mode']=='import':
        verify_provenance(p,k,read(Path(s['input'])/'report.json'))
        run_export(['import','--source',k,'--input',s['input'],'--report-sha256',s['report_sha256'],'--identity',IDENTITY,'--out',cache])
        h=s['report_sha256']
    else:
        anchor=PARITY/(k+'.json'); common=native_args(p,k)
        if not anchor.exists():
            run_export(['parity',*common,'--train-root','datasets/Train2000','--h600',s['h600'],'--out',anchor])
        verify_provenance(p,k,read(anchor))
        run_export(['collect',*common,'--parity',anchor,'--parity-sha256',sha(anchor),
                    '--identity',IDENTITY,'--test-root','datasets/Test1000','--out',cache,'--authorize-production'])
        h=read(cache.with_name(k+'.partial')/'complete.json')['report_sha256']
    E.validate_export(k,cache,IDENTITY,h); seal(receipt(k),{'sha256':h}); admitted(k,p)


def finish(p,plan):
    from r32_cross_fusion import DEFAULT_HEAD, fuse_many
    from r24_data import write_predictions
    import r32_cross_package as pkg
    versions=p['versions']; work=job_path(versions); rr={k:admitted(k,p) for k in ('R6','R7')}
    assets=work/'assets.json'; dst=work/'delivery'
    reports={k:{'path':str((d/'report.json').resolve()),'sha256':h} for k,(d,h,_) in rr.items()}
    meta=dict(schema='mmd-r32-cross-package-assets-v1',freeze_sha256=sha(plan),reports=reports,versions={},r6_archive=p['archives']['R6'],
              r7_patch=p['r7_patch'],r7_patch_target=p['r7_patch_target'],code=p['code'])
    if versions==LEARNED: meta['head']=ref(DEFAULT_HEAD)
    rows={v:work/'rows'/(v+'.json.gz') for v in versions}
    if not assets.exists():
        banks=fuse_many(tuple(versions.values()),r6=rr['R6'][0]/'candidates.json.gz',r7=rr['R7'][0]/'candidates.json.gz',
                        expected={k:r['candidate_sha256'] for k,(_,_,r) in rr.items()})
        for v,arm in versions.items(): write_predictions(rows[v],banks[arm]); del banks[arm]
    for v,arm in versions.items(): meta['versions'][v]=dict(arm=arm,kind='rows',sha256=sha(rows[v]))
    seal(assets,meta)
    for v in versions:
        if not (dst/v).exists(): pkg.package(v,dst,plan,assets,rows=rows[v])
        pkg.verify(v,dst,plan,assets)
    print('Verified paired ZIPs:',dst, sorted(versions),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__); cmd=parser.add_subparsers(dest='action',required=True)
    b=cmd.add_parser('build'); b.add_argument('--fixed-only',action='store_true',help='Compliance fallback only; fixed V18')
    for n in ('r6-archive','r7-patch'): b.add_argument('--'+n,type=Path,required=True);b.add_argument('--'+n+'-sha256',required=True)
    b.add_argument('--r7-patch-target',required=True)
    for k in ('r6','r7'):
        b.add_argument('--'+k+'-python',type=Path); b.add_argument('--'+k+'-import',type=Path); b.add_argument('--'+k+'-report-sha256')
    par=cmd.add_parser('parent');par.add_argument('--source',choices=['R6','R7'],required=True)
    for m in (par,cmd.add_parser('finish'),cmd.add_parser('parity-both')): m.add_argument('--plan',required=True,type=Path)
    a=parser.parse_args(); require(__debug__ and os.name=='nt' and Path.cwd()==ROOT,'Windows project root required')
    if a.action=='build': return build(a)
    checked(a.plan,os.environ['MMD_CROSS_AUTH_PLAN_SHA']); p=read(a.plan)
    require(p['versions'] in (LEARNED,FIXED),'Unfrozen recipes')
    if a.action=='parity-both': parity_pair(p)
    elif a.action=='parent': parent(p,a.source)
    else: finish(p,a.plan)


if __name__=='__main__': main()
