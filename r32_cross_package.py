"""Package or verify completed Cross fusion outputs, without opening images or loading models.

See docs/evidence/r32_cross/package.md for the producer/receiver contract.
"""
import argparse
import ast
import difflib
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
import tarfile
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

from e05_competition_eval import Box, CLASSES, MAX_BOXES, valid_box
from make_results_zip import check_archive, write_archive
from r4b_submission import verify_package
from r14_test_identity import IDENTITY_SHA256
from r32_production import R31_HEAD, ROOT, check_hash, require, sha, text
from r32_cross_fusion import D, FIXED, WITH_X, X_TEST
import r32_route2_export as E

BASE = ROOT/'runs/ops/r32-production/v14-v15-01/delivery/V15/project_version.zip'
BASE_SHA = '23073bd68795d94b431ce2283729d70239c2c1974f66f1ab249023e07e62c455'
BASE_INDEX = '3108bdfb8408699ab843b5e6aa7ece49ff145caae4f91ed200f5c656b3759101'
VERSIONS = {'V16':WITH_X,'V17':D,'V18':FIXED}
MAX_MEMBER = 16 << 20
CORNER_TOL = 2 * 2**-23 + 0.75e-8  # r32_delivery_verify.check: FP32 WBF + eight decimal wire rounding
CORE = {'r32_cross_package.py', 'r32_route2_export.py', 'r32_cross_fusion.py'}
EXTRA_TEAM = {'train_rgbir.py': '9f35d03a08875105eee89b62f19ec7f048bfb2cdd895f3579630ef14e0938dd3',
              'dfine_prepare.py': '0fc9c5732af79ba0121b2a51c348a8985714d5a98b11e30f141d4c67ad51c263'}
DEIM_ZIP = 'runs/ops/r15-research/deimv2/DEIMv2-f005f50ce565e63f6c298feccb51901a98c3d035.zip'
STALE = {'SHA256.json','submission_manifest.json','test_ids.json','README.md','replay_audit.json',
         'r32_freeze.json','selection_record.json'}


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def parse(raw):
    def pairs(items):
        result = dict(items)
        require(len(result) == len(items), 'Duplicate JSON key')
        return result
    return json.loads(raw, object_pairs_hook=pairs)


def record(raw):
    return {'bytes': len(raw), 'sha256': sha256(raw).hexdigest()}


def plain(path, limit=MAX_MEMBER):
    p = Path(path)
    require(p.is_file() and not p.is_symlink() and 0 <= p.stat().st_size <= limit, f'Expected limited regular file: {p}')
    with p.open('rb') as f:
        raw = f.read(limit + 1)
    require(len(raw) <= limit, f'Oversized file: {p}')
    return raw


def ref_bytes(ref, root, *, pin=None, limit=MAX_MEMBER):
    path = root/ref['path']; raw = plain(path, limit)
    require(record(raw)['sha256'] == ref['sha256'] and (pin is None or pin == ref['sha256']) and
            len(raw) == ref.get('bytes', len(raw)), f'Asset differs: {path}')
    return raw


def member(n):
    p = PurePosixPath(n); w = PureWindowsPath(n)
    require(str(p) == n and p.parts and not p.is_absolute() and not w.drive and not w.root and
            not any(x in n for x in ('\\', ':', '\x00')) and '..' not in p.parts, f'Invalid member name: {n!r}')
    return n


def txt_files(directory):
    files = {}
    for p in Path(directory).iterdir():
        require(p.name.endswith('.txt'), 'Non-TXT in output directory: '+p.name)
        files[member(p.name)] = plain(p, 64 << 10)
    return files


def index_sha(files):
    return sha256(encode({n:record(b) for n,b in files.items()})).hexdigest()


def txt_digest(directory):
    return index_sha(txt_files(directory))


def identity(raw):
    require(sha256(raw).hexdigest() == IDENTITY_SHA256, 'Wrong official identity')
    ids = parse(raw)['official_visible_ids']; stems = [PurePosixPath(s).stem for s in ids]
    require(ids == sorted(set(ids)) and len(stems) == len({s.casefold() for s in stems}) == 1000, 'Invalid official IDs')
    return ids, stems


def selection(version, freeze_raw, assets_raw):
    require(version in VERSIONS, 'Unknown Cross version ID')
    f, a = parse(freeze_raw), parse(assets_raw)
    require(a['schema'] == 'mmd-r32-cross-package-assets-v1' and a['freeze_sha256'] == sha256(freeze_raw).hexdigest(),
            'Wrong asset receipt/freeze')
    arm = f['versions'][version]; output = a['versions'][version]
    require(arm == VERSIONS[version] == output['arm'] and output['kind'] in ('txt','rows'), 'Wrong version/arm binding')
    for k in ('r7_patch','r7_patch_target'):
        if k in f: require(f[k]==a[k], 'Frozen source patch differs: '+k)
    if 'archives' in f:
        require(f['archives']['R6']==a['r6_archive'] and f['archives']['R7']['sha256']==E.R7_ZIP,'Frozen archives differ')
    check_hash(output['sha256'])
    return arm, output, f, a


def write_results(path, rows, txt_dir, stems, expected):
    require((rows is None) != (txt_dir is None), 'Specify exactly one results input')
    if txt_dir is not None:
        files = txt_files(txt_dir)
        require(expected['kind']=='txt' and index_sha(files)==expected['sha256'] and
                set(files)=={s+'.txt' for s in stems}, 'TXT identity/coverage differs')
        with ZipFile(path, 'w', ZIP_DEFLATED) as z:
            for n in sorted(files): z.writestr(n, files[n])
    else:
        raw = plain(rows, 48 << 20)
        require(expected['kind']=='rows' and sha256(raw).hexdigest()==expected['sha256'], 'Fused rows digest differs')
        if Path(rows).suffix=='.gz':
            with gzip.GzipFile(fileobj=io.BytesIO(raw)) as g: raw = g.read((48 << 20)+1)
        require(len(raw) <= 48 << 20, 'Fused rows too large')
        bank = parse(raw); require(set(bank)==set(stems), 'Fused output ID set differs')
        boxes = {}
        for s, rr in bank.items():
            require(type(rr) is list and len(rr)<=MAX_BOXES, 'Expected final top100: '+s)
            boxes[s] = []
            for row in rr:
                require(type(row) is list and len(row)==6 and type(row[0]) is int and
                        all(type(x) in (int,float) for x in row[1:]), 'Invalid packed output row: '+s)
                b = Box(row[0], tuple(row[1:5]), row[5]); require(valid_box(b), 'Invalid packed values: '+s)
                boxes[s].append(b)
        write_archive(boxes, path); files = {s+'.txt':text(rr) for s,rr in boxes.items()}
    # Bind the actual wire rows (including order, whitespace and empty files), independently of ZIP timestamps.
    return index_sha(files)


def results_audit(path, stems):
    parsed = check_archive(path, stems)  # legacy grader: exact flat names, normalized xywh/score/class, <=100
    files = {}
    with ZipFile(path) as z:
        require(z.testzip() is None, 'Corrupt results ZIP')
        for s, rr in parsed.items():
            name = s+'.txt'; files[name] = z.read(name)
            for b,line in zip(rr, files[name].decode().splitlines()):
                require(line.split()[0]==str(b.category), 'Non-canonical class: '+name)
                x1,y1,x2,y2 = b.xyxy
                require(max(-x1,-y1,x2-1,y2-1)<=CORNER_TOL, 'Box extends outside image: '+name)
    return dict(images=len(parsed), boxes=sum(map(len,parsed.values())), classes_allowed=len(CLASSES),
                max_boxes_contract=MAX_BOXES, txt_sha256=index_sha(files))


def historical_files(raw, arm):
    require(sha256(raw).hexdigest() == BASE_SHA, 'Wrong sealed V15 code base')
    verify_package(io.BytesIO(raw))
    with ZipFile(io.BytesIO(raw)) as z:
        files={n[4:]: z.read(n) for n in z.namelist() if keep_base(n[4:],arm)}
        files['provenance/V15-index.json']=z.read('V15/SHA256.json')
        return files


def keep_base(n,arm):
    return n not in STALE and not n.startswith('deployment/') and (arm==WITH_X or not n.startswith('sources/XFinal/'))


def r6_files(raw, expected):
    """Copy code and YAML from the authenticated *original D-FINE*, not the DEIM fork."""
    E.archive_id('R6', expected); require(sha256(raw).hexdigest()==expected, 'D-FINE source hash differs')
    files = {}
    with tarfile.open(fileobj=io.BytesIO(raw), mode='r:*') as t:
        entries = [(PurePosixPath(m.name),m) for m in t if m.isfile()]
        roots = [n.parents[1] for n,m in entries if n.parts[-2:]==('src','__init__.py')]
        require(len(roots)==1, 'Original D-FINE src root missing or ambiguous')
        for n,m in entries:
            if not n.is_relative_to(roots[0]): continue
            p = n.relative_to(roots[0]); name = str(p)
            if not (p.suffix in ('.py','.yml','.yaml','.sh','.cpp','.h','.cu','.cuh','.toml') or
                    name in ('LICENSE','requirements.txt','setup.cfg')): continue
            name = 'sources/R6/D-FINE/'+member(name)
            require(name not in files and m.size<=MAX_MEMBER, 'Duplicate/oversized D-FINE source')
            with t.extractfile(m) as stream: files[name] = stream.read()
    for n in ('train.py','src/core/__init__.py','configs/runtime.yml','configs/dataset/custom_detection.yml',
              'configs/dfine/include/dataloader.yml','configs/dfine/include/optimizer.yml','configs/dfine/include/dfine_hgnetv2.yml'):
        require('sources/R6/D-FINE/'+n in files, 'Incomplete D-FINE source/config: '+n)
    return files


def server_patch(files, raw, path, target):
    target = E.patch_target(target); require(Path(path).suffix=='.py', 'Original server .py snapshot required')
    archive = files[DEIM_ZIP]; require(sha256(archive).hexdigest()==E.R7_ZIP, 'Wrong R7 upstream archive')
    with ZipFile(io.BytesIO(archive)) as z:
        original = z.read('DEIMv2-f005f50ce565e63f6c298feccb51901a98c3d035/'+target)
    ast.parse(raw); require(raw != original, 'Unmodified upstream file is not the R7 server patch')
    diff = ''.join(difflib.unified_diff(original.decode().splitlines(True), raw.decode().splitlines(True),
                                        fromfile='a/'+target, tofile='b/'+target)).encode()
    require(b'_dynamo' in diff and b'@@ ' in diff, 'Not a torch._dynamo server compatibility change')
    files['sources/R7/server.patch'] = diff
    files['sources/R7/server/'+target] = raw
    return {'target':target, 'upstream_sha256':sha256(original).hexdigest(), 'server_sha256':sha256(raw).hexdigest()}


def team_file(name, pin):
    path = ROOT/'tools/route2_frozen'/name
    data = plain(path)
    require(sha256(data).hexdigest()==pin, 'Different historical team source: '+name)
    return data


def code_map(f, a):
    code = {**f.get('code', {}), **a.get('code', {})}
    require(all(code[k]==v for k,v in f.get('code', {}).items()), 'Asset manifest overrides frozen code')
    require(CORE<=set(code), 'Missing producer source hashes')
    return code


def build_files(f, a, root, arm):
    base = ref_bytes(a['base_project'], root, pin=BASE_SHA) if 'base_project' in a else plain(BASE)
    files = historical_files(base, arm)
    for n,h in code_map(f,a).items():
        member(n); require(PurePosixPath(n).suffix in ('.py','.ps1','.yml','.yaml','.md','.json'), 'Expected project source/config: '+n)
        data = plain(ROOT/n); require(sha256(data).hexdigest()==h, 'Production source changed: '+n)
        require(n not in files or data==files[n], 'Collision with authenticated historical runtime: '+n)
        files[n] = data
    for name,h in {**E.FILES, **EXTRA_TEAM}.items(): files['tools/route2_frozen/'+name] = team_file(name,h)
    for n in ('package','fusion','export'):
        rel = 'docs/evidence/r32_cross/'+n+'.md'; files[rel] = plain(ROOT/rel)
    raw = ref_bytes(a['r6_archive'],root,limit=128<<20); files.update(r6_files(raw,a['r6_archive']['sha256']))
    cfg = files['tools/route2_frozen/'+E.DF_CONFIG]
    files['sources/R6/D-FINE/configs/dfine/custom/'+E.DF_CONFIG] = cfg
    patch = a['r7_patch']; server_patch(files,ref_bytes(patch,root,limit=1<<20),patch['path'],a['r7_patch_target'])
    if arm!=FIXED: files['deployment/RealCredit-full.joblib'] = ref_bytes(a['head'],root,pin=R31_HEAD,limit=1<<20)
    for k in ('R6','R7'):
        r = a['reports'][k]; files[f'sources/{k}/report.json'] = ref_bytes(r,root)
        rep = parse(files[f'sources/{k}/report.json']); path = (root/r['path']).parent/'parity.json'
        if rep['parity_sha256'] is not None:
            parity = plain(path); require(sha256(parity).hexdigest()==rep['parity_sha256'], 'Parity evidence differs: '+k)
            files[f'sources/{k}/parity.json'] = parity
    return files


def content_check(files, arm, f, a):
    base_index=files['provenance/V15-index.json']; require(sha256(base_index).hexdigest()==BASE_INDEX,'Different historical code index')
    for n,v in parse(base_index).items():
        if keep_base(n,arm): require(record(files[n])==v,'Different historical source/config: '+n)
    for n,h in code_map(f,a).items(): require(sha256(files[member(n)]).hexdigest()==h, 'Frozen source differs: '+n)
    require({n for n in files if n.endswith('.joblib')} == (set() if arm==FIXED else {'deployment/RealCredit-full.joblib'}),
            'Unpaired learned head')
    if arm!=FIXED: require(record(files['deployment/RealCredit-full.joblib'])=={'bytes':201696,'sha256':R31_HEAD}, 'Different full head')
    require(('sources/XFinal/report.json' in files) == (arm==WITH_X), 'Wrong XFinal provenance')
    if arm==WITH_X: require(parse(files['sources/XFinal/report.json'])['candidate_sha256']==X_TEST,'Different XFinal bank')
    patched = {DEIM_ZIP:files[DEIM_ZIP]}; target=E.patch_target(a['r7_patch_target'])
    raw=files['sources/R7/server/'+target]; ref=a['r7_patch']
    require(sha256(raw).hexdigest()==ref['sha256'],'Different R7 server snapshot')
    patch=server_patch(patched,raw,ref['path'],target)
    require(files['sources/R7/server.patch']==patched['sources/R7/server.patch'],'Different R7 source diff')
    for k in ('R6','R7'):
        raw=files[f'sources/{k}/report.json']; rep=parse(raw); prov=rep['provenance']
        require(sha256(raw).hexdigest()==a['reports'][k]['sha256'], 'Report mismatch: '+k)
        E.validate_provenance(k,prov)
        require(prov['archive_sha256']==(a['r6_archive']['sha256'] if k=='R6' else E.R7_ZIP) and
                prov['r7_server_patch']==(None if k=='R6' else patch), 'Producer archive/patch differs: '+k)
        required=E.binding(k,prov,rep['parity_sha256']); name=f'sources/{k}/parity.json'
        if rep['schema']=='mmd-r32-route2-external-native-v1':
            required.update(schema=rep['schema'], parity_sha256=None, producer_completed_export=True,
                            producer_checkpoint_sha256_verified=True,producer_rgb_ir_payload_sha256_verified=True)
            require(name not in files, 'External export cannot claim local parity')
        else:
            require(rep['schema']=='mmd-r32-route2-native-export-v1' and E.valid_sha(rep['parity_sha256']) and name in files,
                    'Missing native parity evidence or unknown producer schema: '+k)
            par=files[name]; receipt=parse(par); require(sha256(par).hexdigest()==rep['parity_sha256'] and receipt['provenance']==prov,
                                                       'Native parity receipt differs: '+k)
            E.validate_parity(k,receipt)
        require(all(type(rep.get(n)) is type(v) and rep[n]==v for n,v in required.items()), 'Wrong production report: '+k)
        check_hash(rep['candidate_sha256']); check_hash(rep['index_sha256'])
    for name,h in {**E.FILES, **EXTRA_TEAM}.items():
        require(sha256(files['tools/route2_frozen/'+name]).hexdigest()==h, 'Wrong native code/config: '+name)
    require('sources/R6/D-FINE/src/core/__init__.py' in files and 'sources/R6/D-FINE/configs/runtime.yml' in files,
            'Missing original D-FINE source/includes')


def submission(version,arm,output,assets_raw,freeze_raw,results,audit):
    return dict(schema='mmd-r32-cross-submission-v1',version=version,arm=arm,manual_submission_only=True,
                freeze_sha256=sha256(freeze_raw).hexdigest(),asset_manifest_sha256=sha256(assets_raw).hexdigest(),
                archive_sha256=sha(results),archive_bytes=results.stat().st_size,source_output=output,
                runtime_base_v15_project_sha256=BASE_SHA,**audit)


def receiver(dst, version, freeze_raw, assets_raw):
    arm, output, f, a = selection(version,freeze_raw,assets_raw)
    project=dst/'project_version.zip'; results=dst/'results.zip'
    prefix,count=verify_package(project); require(prefix==version, 'Wrong project prefix')
    with ZipFile(project) as z:
        names = z.namelist()
        require(len({member(n).casefold() for n in names})==len(names)==count, 'Duplicate project entries')
        files={n[len(prefix)+1:]:z.read(n) for n in names}
    require(files['freeze.json']==freeze_raw and files['asset_manifest.json']==assets_raw, 'Wrong immutable production records')
    ids,stems=identity(files['test1000_identity.json']); require(parse(files['test_ids.json'])==ids,'Different packaged IDs')
    content_check(files,arm,f,a); audit=results_audit(results,stems)
    manifest=submission(version,arm,output,assets_raw,freeze_raw,results,audit)
    require(parse(files['submission_manifest.json'])==manifest, 'Results and project manifest do not match')
    if output['kind']=='txt': require(output['sha256']==audit['txt_sha256'], 'Wrong TXT source')
    return dict(schema='mmd-r32-cross-validation-v1',version=version,arm=arm,**audit,
                exit_code=0,crc_ok=True,project_files=count,results_sha256=manifest['archive_sha256'],results_bytes=results.stat().st_size,
                project_sha256=sha(project),project_bytes=project.stat().st_size)


def package(version,delivery_root,freeze,asset_manifest,*,rows=None,txt_dir=None,staging_root=None):
    """Stage and publish one validated pair. Does not reproduce fusion or detector inference."""
    from r29_astra_production import write_project
    freeze_raw,assets_raw=plain(freeze),plain(asset_manifest); arm,output,f,a=selection(version,freeze_raw,assets_raw)
    out=Path(delivery_root); out.mkdir(parents=True,exist_ok=True); dst=out/version
    if dst.exists() or dst.is_symlink(): raise FileExistsError(dst)
    parent=Path(staging_root) if staging_root else out; parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.r32-cross-',dir=parent) as td:
        stage=Path(td)/version; stage.mkdir(); files=build_files(f,a,Path(asset_manifest).resolve().parent,arm)
        ids,stems=identity(files['test1000_identity.json']); result=stage/'results.zip'
        expected_txt=write_results(result,rows,txt_dir,stems,output); audit=results_audit(result,stems)
        require(audit['txt_sha256']==expected_txt, 'Packaged TXT differs from selected output')
        files.update({'freeze.json':freeze_raw,'asset_manifest.json':assets_raw,'test_ids.json':encode(ids)})
        files['submission_manifest.json']=encode(submission(version,arm,output,assets_raw,freeze_raw,result,audit))
        files['README.md']=(f'# {version}: {arm}\n\n'+
            'Untruncated V12 (includes RGB, infrared and depth); native normal-RGB+IR R6 Best640 and R7 Final100/1024 '+
            'at .5 each after classwise NMS .70, WBF .75. '+
            ('R28 XFinal last, +4. ' if arm==WITH_X else '')+
            ('Fixed top100; no learned head.\n' if arm==FIXED else 'Original full-H600 R31 RealCredit deployment head; R6 then R7 witnesses on pretop200. H600 OOF scores are not scores of this deployment file.\n')+
            '\nR6: official D-FINE-L COCO initialization. R7: official DEIMv2-L COCO initialization with DINOv3 backbone. '+
            'Frozen identities and native runtime/EMA evidence: sources/{R6,R7}. The R7 server patch records the historical environment; '+
            'the export report specifies the actual producer runtime. See docs/evidence/r32_cross/{export,fusion,package}.md. '+
            'Restore external detector checkpoints, original source archive, official data, hash-bound candidate banks, V12 shared views and runtime environments for replay. '+
            'No automatic upload.\n').encode()
        files['SHA256.json']=encode({n:record(b) for n,b in files.items()})
        write_project(stage/'project_version.zip',version,files)
        validation=receiver(stage,version,freeze_raw,assets_raw)
        (stage/'final_validation.json').write_bytes(encode(validation))
        if dst.exists() or dst.is_symlink(): raise FileExistsError(dst)
        stage.rename(dst)
    return validation


def verify(version,delivery_root,freeze,asset_manifest):
    """Revalidate a transported pair; requires original freeze/asset JSON, no external model/source files."""
    freeze_raw,assets_raw=plain(freeze),plain(asset_manifest); selection(version,freeze_raw,assets_raw)
    dst=Path(delivery_root)/version; expected=parse(plain(dst/'final_validation.json'))
    for key,name in (('results','results.zip'),('project','project_version.zip')):
        p=dst/name
        require(p.is_file() and not p.is_symlink() and p.stat().st_size==expected[key+'_bytes'] and
                sha(p)==expected[key+'_sha256'], 'Transport SHA/size differs: '+name)
    audit=receiver(dst,version,freeze_raw,assets_raw)
    require(expected==audit, 'Producer validation differs')
    return audit


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='op',required=True)
    for op in ('pack','verify'):
        q=sub.add_parser(op); q.add_argument('--version',required=True)
        for n in ('delivery-root','freeze','asset-manifest'): q.add_argument('--'+n,type=Path,required=True)
        if op=='pack':
            s=q.add_mutually_exclusive_group(required=True); s.add_argument('--rows',type=Path); s.add_argument('--txt-dir',type=Path)
            q.add_argument('--staging-root',type=Path)
    args=vars(p.parse_args()); fn=package if args.pop('op')=='pack' else verify
    print(json.dumps(fn(**args),indent=2))


if __name__=='__main__': main()
