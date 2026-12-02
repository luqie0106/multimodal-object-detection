"""CPU replay/packaging for explicitly frozen R32 selections. See r32_production.md.

`check` follows no artifact references. `ready` validates H600/model evidence.
Only `finish` opens sealed production inputs.
"""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
R29 = ROOT/'runs/val/mmd-r29-production/v12-v13-01'
V12_RESULT = 'cdf5d1b93a2e141134ff28cdbef601186dd9fd74a19eec98453250b248b79ba6'
V12_PROJECT = 'f764044bbf15eeff992c47bddae835aa721183ee0b43eaf2d9fffa75bfc36866'
R31_HEAD = 'de8913d3781816ebd0369246bd9c7cbafada08d15304b01ab189a5f2dff4fc78'
STATIC = {'mmd_r29_v12.json':'9bfd782311d55cc09eb8d50fb03932551439b742cc005682567198de281ef294',
          'r29_astra_production.py':'4dcec6e778771dae2d5b2807ba28d853d72cfc711c44179892eebbd365e252f5',
          'mmd_r29_production_assets.json':'b76825ae1f282ea675c5c4e5801b2c8bddb30aa319ec7f46b2fd4a982253b2d5',
          'r31_astra.py':'6213a9cdc2987bd14e44932b2c84ec0cdff48586e95130019243e48ccbdcb7d4',
          'r31_astra_config.json':'b716e2c7e89474924a012b4a99de629fb0c7201734b8da3f66298984cd7ae4a5'}
R32_FILES = ('r32_production.py', 'r32_production_export.py', 'r32_production.md',
             'r32_production_windows.ps1','r5a_windows_process.ps1','r18_windows_gpu.ps1',
             'r32_astra.py', 'r32_astra_config.json', 'r32_astra_x.py','r32_astra_x_config.json',
             'r7_rtdetr.py','r4b_collect_candidates.py','r15_score.py','r15_deimv2.py',
             'r28_deimv2.py','r11_deim.py','r11_deim_runtime.py','r12_deim_transforms.py','r29_astra_infer.py','r9_cpu/d2_rt_duplicates_lib.py','r9_cpu/util.py',
             'mmd_r28_deimv2_x.json','mmd_r28_deimv2_x_b1.json','postproc_eval.py','r24_data.py','e05_competition_eval.py','r29_astra_core.py')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def check_hash(h):
    require(isinstance(h, str) and re.fullmatch('[0-9a-f]{64}', h), 'Invalid SHA-256')


def checked(path, h):
    check_hash(h)
    require(sha(path) == h, f'Hash mismatch: {path}')
    return Path(path)


def read(path):
    return json.loads(Path(path).read_bytes())


def bound(record):
    return checked(record['path'], record['sha256'])


def code_hashes():
    return {n:sha(ROOT/n) for n in R32_FILES}


def validate(f):
    require(f['schema']=='mmd-r32-freeze-v1' and f['state']=='frozen' and __debug__, 'Unfrozen recipe or optimized Python')
    check_hash(f['selection']['sha256'])
    used=set()
    require(isinstance(f['versions'],dict) and f['versions'], 'No selected versions')
    for name, case in f['versions'].items():
        require(re.fullmatch(r'V(?:1[4-9]|[2-9][0-9])', name), 'New version ID required')
        require(set(case)=={'route','x','head'}, 'Unexpected version options')
        require(case['route']=='none', 'Blocked: no production-admitted R6/R7 checkpoint bytes')
        require(case['x'] in ('XFinal','XBest'), 'Select one admitted X endpoint at weight 4')
        used.add(case['x'])
        head = case['head']
        if head is not None:
            require(head['kind']=='LocalCredit-Final' and case['x']=='XFinal', 'Head incompatible with proposals/witnesses')
            check_hash(head['sha256'])
            require(head['sha256']!=R31_HEAD, 'LocalCredit requires its own deployment head')
            for n in ('deployment','training','witness'): check_hash(head[n]['sha256'])
    require(set(f['sources'])==used, 'Missing or extra detector admissions')
    for k,r in f['sources'].items():
        check_hash(r['profile']['sha256']); check_hash(r['admission']['sha256'])
    return f


def freeze(path, digest):
    f=validate(read(checked(path,digest)))
    for n,h in STATIC.items(): checked(ROOT/n,h)
    require(f['code']==code_hashes(), 'R32 adapter/research code changed since freeze')
    return f


def text(rows):
    return ''.join(f'{b.category} '+' '.join(f'{x:.8f}' for x in (*b.xywh,b.confidence))+'\n' for b in rows).encode()


def base(job, P):
    # Published, externally pinned V12 code ZIP authenticates the original production manifest.
    root=job/'V12'; archive=checked(root/'project_version.zip',V12_PROJECT)
    checked(root/'results.zip', V12_RESULT)
    with ZipFile(archive) as z:
        m=json.loads(z.read('V12/submission_manifest.json'))
    require(m['version']=='V12' and m['recipe']==P.recipes()['V12'] and m['archive_sha256']==V12_RESULT, 'Wrong historical V12')
    checked(job/'identity.json',m['shared_identity_sha256']); checked(job/'shared/index.json',m['shared_index_sha256'])
    checked(P.ASSET_FILE,m['source_assets_sha256']); index=read(job/'shared/index.json')
    plan=read(checked(job/'shared/plan.json',index['plan_sha256']))
    a,_,ids,ss=P.historical()
    require(index['binding']==m['shared_identity_sha256'] and set(plan)==set(ss) and index['views']==4000 and index['images']==1000 and
            set(index['shards'])=={f'{s}/{k}' for s in ss for k in range(4)}, 'Wrong historical view coverage/binding')
    for n,h in index['shards'].items(): checked(job/'shared/views'/(n+'.json.gz'),h)
    banks=P.banks(ss)
    require(len(banks)==16 and a['members'][0]['id']=='a1024' and [v['id'] for v in a['members'][12:]]==['R','D','F','W'], 'Historical V12 member order changed')
    weights=[v['weight']*3.5/11 for v in a['members'][:12]]+[2,2,4,4]
    def streams(s):
        views=P.views_for(job,s,plan,index['binding'])
        require(all(v['plan_sha256']==index['plan_sha256'] for v in views.values()), 'View/plan binding differs')
        enhanced=P.enhanced_parent(banks[-1][s],views,plan[s]['selected'],'A')
        return [b[s] for b in banks[:12]]+[P.old_nms(b[s],.7) for b in banks[12:15]]+[enhanced]
    return ids,ss,weights,streams,m


def predict(case, per, weights, new, head):
    from postproc_eval import fuse,submit
    pool=fuse(per+[new[case['x']]],.75,weights+[4])
    if head is None: return submit(pool,0)
    from r32_astra import pretop,features,rerank
    rows=pretop(pool)
    if not rows: return []
    x=features(rows,per[0],new['XFinal'])
    return rerank(rows,head.predict(x))


def load_head(case):
    head=case['head']
    if head is None: return None
    import joblib
    from importlib.metadata import version
    from sklearn.ensemble import HistGradientBoostingRegressor
    for k,v in {'scikit-learn':'1.7.2','joblib':'1.6.0'}.items():
        require(version(k)==v,'Wrong full-head environment: '+k)
    name='LocalCredit-Final'; deployment=read(bound(head['deployment']))
    require(deployment['sha256']==head['sha256'] and deployment['name']==name and deployment['features']==32 and deployment['scored_on_training_labels'] is False, 'Selected full-head deployment record differs')
    witness=read(bound(head['witness'])); require(witness['additional_nms'] is False and witness['production_v12_index']==0 and
            witness['production_manifest_sha256']==STATIC['mmd_r29_production_assets.json'] and witness['witness_order']==['a1024-as-is','XFinal-NMS70'] and
            witness['production_member_spec']==read(ROOT/'mmd_r29_production_assets.json')['members'][0], 'Wrong native witness/order')
    trainpath=bound(head['training']); train=read(trainpath)
    require(trainpath.name==name+'.json' and train['features']==32 and train['rows']==deployment['rows'] and train['params']==read(ROOT/'r31_astra_config.json')['head'] and
            head['sha256'] not in train['models'].values() and len(train['models'])==5 and train['full_head_used'] is False and
            train['fold_manifest']==read(ROOT/'r32_astra_config.json')['r31_split'], 'Wrong LocalCredit H600 training evidence')
    fit=read(trainpath.parent.parent/'fit-input'/(name+'.json'))
    require(fit==deployment['fit_input'], 'Deployment not bound to studied LocalCredit training matrix')
    model=joblib.load(bound(head))
    require(type(model) is HistGradientBoostingRegressor and model.n_features_in_==32, 'Expected full deployment regression head')
    return model


def source_files(P):
    files=dict(P.code_files()); pending=list(R32_FILES)+['r31_astra.py','r31_astra_config.json']; seen=set()
    while pending:
        n=pending.pop()
        if n in seen: continue
        seen.add(n); data=(ROOT/n).read_bytes(); files[n]=data
        if not n.endswith('.py'): continue
        for node in ast.walk(ast.parse(data)):
            names=[m.name for m in node.names] if isinstance(node,ast.Import) else [node.module] if isinstance(node,ast.ImportFrom) and not node.level else []
            for mod in filter(None,names):
                dep=mod.replace('.','/')+'.py'
                if (ROOT/dep).is_file(): pending.append(dep)
    from r7_f2_code_package import check_local_dependencies
    check_local_dependencies(files)
    return files


def finish(f, digest, freeze_path, cache, out, receipts):
    import r29_astra_production as P
    import r32_production_export as export
    from r24_data import save,write_predictions
    from r15_score import read_candidate_rows
    from r4b_submission import verify_package
    from make_results_zip import write_archive,check_archive
    from postproc_eval import fuse,submit
    bound(f['selection']); require(not out.exists(), 'Use a fresh output directory')
    require(set(receipts)==set(f['sources']),'Missing or extra producer receipts')
    ids,ss,weights,streams,manifest=base(R29,P)
    banks={}; provenance={}; extra_files={}
    for k,r in f['sources'].items():
        root=cache/k; profile,admission=export.admitted(k,r)
        rep=read(checked(root/'report.json',receipts[k])); assets=read(ROOT/'mmd_r29_production_assets.json')
        expected=export.binding(k,r,digest,assets,admission)
        require(all(rep.get(n)==v for n,v in expected.items()) and rep['images']==1000,'Export identity differs: '+k)
        p=checked(root/'candidates.json.gz',rep['candidate_sha256']); raw=read_candidate_rows(p,ss)
        require(rep['rows']==sum(map(len,raw.values())), 'Raw count mismatch: '+k)
        banks[k]={s:P.old_nms(raw[s],.7) for s in ss}; del raw
        provenance[k]=dict(report_sha256=sha(root/'report.json'),candidate_sha256=rep['candidate_sha256'])
        extra_files['sources/'+k+'/report.json']=(root/'report.json').read_bytes()
        for name in ('profile','admission'): extra_files['sources/'+k+'/'+name+'.json']=bound(r[name]).read_bytes()
        for n,h in export.snapshot_hashes(k,profile).items():
            extra_files['sources/'+k+'/'+n]=checked(root/'source'/n,h).read_bytes()
    files=source_files(P); files.update(extra_files)
    files['r32_freeze.json']=Path(freeze_path).read_bytes(); files['selection_record.json']=bound(f['selection']).read_bytes()
    models={v:load_head(case) for v,case in f['versions'].items()}
    for v,case in f['versions'].items():
        if case['head']:
            for n in ('deployment','training','witness'): files['deployment/'+v+'-'+n+'.json']=bound(case['head'][n]).read_bytes()
            files['deployment/'+v+'-full.joblib']=bound(case['head']).read_bytes()
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent,prefix='.r32-stage-') as tmp:
        stage=Path(tmp)/'job'; stage.mkdir(); outputs={v:{} for v in models}
        with ZipFile(R29/'V12/results.zip') as baseline:
            for s in ss:
                per=streams(s); new={k:b[s] for k,b in banks.items()}
                require(baseline.read(s+'.txt')==text(submit(fuse(per,.75,weights),0)), 'Sealed V12 replay differs: '+s)
                for v,case in f['versions'].items(): outputs[v][s]=predict(case,per,weights,new,models[v])
        for v,output in outputs.items():
            dst=stage/v; dst.mkdir(); write_predictions(dst/'fused_predictions.json.gz',output)
            write_archive(output,dst/'results.zip'); parsed=check_archive(dst/'results.zip',ss)
            with ZipFile(dst/'results.zip') as z:
                for s in ss:
                    # Rebuild from the untruncated historical banks and sealed source views, not the saved predictions.
                    case=f['versions'][v]; per=streams(s); witness=banks[case['x']][s]
                    pool=fuse([*per,witness],.75,[*weights,4]); rows=submit(pool,0)
                    if case['head']:
                        from r32_astra import H,np,pretop,rerank
                        candidates=pretop(pool)
                        if candidates:
                            xx=np.column_stack((H.context(candidates),H.credit(candidates,per[0]),H.credit(candidates,witness))).astype(np.float32)
                            rows=rerank(candidates,models[v].predict(xx))
                    require(z.read(s+'.txt')==text(rows),'R32 row replay differs: '+s)
            h=sha(dst/'results.zip'); audit=dict(images=len(ss),v12_rows_match=True,production_rows_match=True,archive_sha256=h)
            m=dict(schema='mmd-r32-submission-v1',version=v,recipe=f['versions'][v],freeze_sha256=digest,
                   sources=provenance,base_archive_sha256=V12_RESULT,base_shared_index_sha256=manifest['shared_index_sha256'],
                   boxes=sum(map(len,parsed.values())),images=len(ss),archive_sha256=h,fused_sha256=sha(dst/'fused_predictions.json.gz'),manual_submission_only=True)
            save(dst/'test_ids.json',ids); save(dst/'submission_manifest.json',m); save(dst/'replay_audit.json',audit)
            packaged=dict(files); packaged['README.md']=(ROOT/'r32_production.md').read_bytes()
            for n in ('test_ids.json','submission_manifest.json','replay_audit.json'): packaged[n]=(dst/n).read_bytes()
            packaged['SHA256.json']=json.dumps({n:dict(bytes=len(b),sha256=hashlib.sha256(b).hexdigest()) for n,b in packaged.items()},sort_keys=True).encode()
            project=dst/'project_version.zip'; P.write_project(project,v,packaged)
            require(verify_package(project)==(v,len(packaged)),'Project ZIP contract differs')
            save(dst/'final_validation.json',dict(version=v,exit_code=0,results_sha256=h,project_sha256=sha(project),**audit))
        stage.rename(out)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('phase',choices=['code-hashes','check','ready','finish'])
    p.add_argument('--freeze',type=Path); p.add_argument('--sha256'); p.add_argument('--cache',type=Path); p.add_argument('--out',type=Path)
    p.add_argument('--receipts',type=Path); p.add_argument('--authorize-production',action='store_true'); a=p.parse_args(); os.chdir(ROOT)
    if a.phase=='code-hashes': print(json.dumps(code_hashes(),indent=2)); return
    if a.phase=='finish' and not (a.authorize_production and a.cache and a.out and a.receipts): p.error('finish requires current authorization, --cache, --receipts and --out')
    if not a.freeze or not a.sha256: p.error('Missing approved --freeze file and independent --sha256')
    f=freeze(a.freeze,a.sha256)
    if a.phase=='check': print('Freeze/code verified; no artifact reads.'); return
    os.environ['CUDA_VISIBLE_DEVICES']='-1'
    if a.phase=='ready':
        from r32_production_export import admitted,assets
        bound(f['selection'])
        for k,r in f['sources'].items():
            profile,_=admitted(k,r); assets(k,profile)
        for case in f['versions'].values(): load_head(case)
        print('CPU source/head/admission bindings verified.'); return
    finish(f,a.sha256,a.freeze,a.cache,a.out,read(a.receipts))


if __name__=='__main__': main()
