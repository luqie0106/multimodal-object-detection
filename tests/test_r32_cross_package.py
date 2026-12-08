"""Exercise complete Cross package/transport with synthetic inputs; no Test images or weights."""
from contextlib import ExitStack
import gzip
import io
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch
from zipfile import BadZipFile, ZipFile, ZIP_STORED

import r32_cross_package as P


class CrossWire(unittest.TestCase):
    def test_wire_contract_after_legacy_grader(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'r.zip'
            for payload in (b'12 .5 .5 .2 .2 1', b'1 .01 .5 .4 .1 .2', b'1 nan .5 .2 .2 1',
                            b'1 .5 .5 .2 0 .1', b'1 .5 .5 .2 .2 inf', b'01 .5 .5 .2 .2 .5',
                            b'0 .5 .5 .2 .2 0\n'*101):
                with self.subTest(payload=payload[:24]):
                    with ZipFile(p,'w') as z: z.writestr('s.txt',payload)
                    with self.assertRaises(ValueError): P.results_audit(p,['s'])
            with ZipFile(p,'w') as z: z.writestr('sub/s.txt',b'')
            with self.assertRaisesRegex(ValueError,'names must be flat'): P.results_audit(p,['s'])
            row=b'11 .50000006 .5 1 1 .5\n'
            with ZipFile(p,'w',ZIP_STORED) as z: z.writestr('s.txt',row)
            self.assertEqual(P.results_audit(p,['s'])['boxes'],1)
            corrupt=p.read_bytes().replace(row,row.replace(b'11',b'10')); p.write_bytes(corrupt)
            with self.assertRaises(BadZipFile): P.results_audit(p,['s'])

    def test_packed_row_int_coercion_and_duplicates(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'rows.json'
            for raw in (b'{"s":[[1.5,0.5,0.5,0.2,0.2,1]]}', b'{"s":[],"s":[]}'):
                p.write_bytes(raw)
                with self.assertRaises(ValueError):
                    P.write_results(p.with_suffix('.zip'),p,None,['s'],dict(kind='rows',sha256=P.sha(p)))


class SyntheticDelivery(unittest.TestCase):
    """Replace only trust-anchor bytes: run actual tar/glue/patch/format/ZIP/receiver logic."""
    def setUp(self):
        stack=ExitStack(); self.addCleanup(stack.close); self.root=Path(stack.enter_context(tempfile.TemporaryDirectory()))
        r=self.root; self.ids=[f'visible/synthetic{i:04}.jpg' for i in range(1000)]
        idraw=P.encode({'official_visible_ids':self.ids}); self.target='engine/synthetic.py'
        upstream=b'torch._dynamo.reset_code_caches()\n'; self.patched=b'if hasattr(torch._dynamo,"reset_code_caches"):\n    '+upstream
        self.server=r/'server.py'; self.server.write_bytes(self.patched)
        with io.BytesIO() as buf:
            with ZipFile(buf,'w') as z: z.writestr('DEIMv2-f005f50ce565e63f6c298feccb51901a98c3d035/'+self.target,upstream)
            deim=buf.getvalue()
        self.base=r/'v15.zip'; base={'test1000_identity.json':idraw,P.DEIM_ZIP:deim,
            'sources/XFinal/report.json':P.encode({'candidate_sha256':P.X_TEST}), 'deployment/V14-full.joblib':b'STALE'}
        base['SHA256.json']=P.encode({n:P.record(b) for n,b in base.items()})
        with ZipFile(self.base,'w') as z:
            for n,b in base.items(): z.writestr('V15/'+n,b)
        self.r6=r/'original.tar.gz'
        with tarfile.open(self.r6,'w:gz') as t:
            for n in ('train.py','src/__init__.py','src/core/__init__.py','configs/runtime.yml','configs/dataset/custom_detection.yml',
                      'configs/dfine/include/dataloader.yml','configs/dfine/include/optimizer.yml','configs/dfine/include/dfine_hgnetv2.yml',
                      'not-source/weights.pth','not-source/data.jpg'):
                b=b'# synthetic\n'; m=tarfile.TarInfo('D-FINE/'+n); m.size=len(b); t.addfile(m,io.BytesIO(b))
        self.head=r/'head.joblib'; self.head.write_bytes(b'fixture'.ljust(201696,b'.'))
        for key,val in dict(BASE=self.base,BASE_SHA=P.sha(self.base),BASE_INDEX=P.record(base['SHA256.json'])['sha256'],
                            IDENTITY_SHA256=P.record(idraw)['sha256'],R31_HEAD=P.sha(self.head)).items():
            stack.enter_context(patch.object(P,key,val))
        stack.enter_context(patch.object(P.E,'R7_ZIP',P.record(deim)['sha256']))
        r6_pin=P.sha(self.r6)
        def fixture_archive_id(k,h):
            if h!=(r6_pin if k=='R6' else P.E.R7_ZIP): raise ValueError('wrong synthetic archive')
        stack.enter_context(patch.object(P.E,'archive_id',fixture_archive_id))
        patch_info=dict(target=self.target,server_sha256=P.sha(self.server),upstream_sha256=P.record(upstream)['sha256'])
        self.freeze=r/'plan.json'; self.freeze.write_bytes(P.encode({'versions':P.VERSIONS,'code':{n:P.sha(P.ROOT/n) for n in P.CORE}}))
        self.assets=r/'assets.json'; self.out=r/'transport'; self.reports={}
        for k in ('R6','R7'):
            prov=dict(contract=P.E.contract(k),archive_sha256=P.sha(self.r6) if k=='R6' else P.E.R7_ZIP,
                      adapter_sha256=P.sha(P.ROOT/'r32_route2_export.py'),loaded_ema_sha256='a'*64,
                      r7_server_patch=None if k=='R6' else patch_info,
                      runtime={x:'synthetic' for x in ('python','platform','torch','torchvision','numpy','pillow','hardware')})
            prov['runtime']['device']='cpu'; rep=P.E.binding(k,prov,None)
            rep.update(schema='mmd-r32-route2-external-native-v1',producer_completed_export=True,
                       producer_checkpoint_sha256_verified=True,producer_rgb_ir_payload_sha256_verified=True,
                       index_sha256='b'*64,candidate_sha256=('a' if k=='R6' else 'b')*64)
            path=r/k/'report.json'; path.parent.mkdir(); path.write_bytes(P.encode(rep)); self.reports[k]=self.ref(path)
        self.meta=dict(schema='mmd-r32-cross-package-assets-v1',freeze_sha256=P.sha(self.freeze),versions={},
                       r6_archive=self.ref(self.r6),r7_patch=self.ref(self.server),r7_patch_target=self.target,
                       reports=self.reports,head=self.ref(self.head))
        self.rows=r/'rows.json.gz'; bank={Path(s).stem:([[(i//2)%12,.5,.5,.25,.2,.75]] if i%2 else []) for i,s in enumerate(self.ids)}
        self.rows.write_bytes(gzip.compress(P.encode(bank),mtime=0)); self.txt=r/'txt'; self.txt.mkdir()
        for s,rr in bank.items():
            (self.txt/(s+'.txt')).write_bytes(b'' if not rr else f'{rr[0][0]} .5 .5 .25 .2 .75\r\n'.encode())
        for v,arm in P.VERSIONS.items():
            self.meta['versions'][v]=dict(arm=arm,kind='txt' if v=='V18' else 'rows',
                                         sha256=P.txt_digest(self.txt) if v=='V18' else P.sha(self.rows))
        self.assets.write_bytes(P.encode(self.meta))

    @staticmethod
    def ref(p): return dict(path=str(p),sha256=P.sha(p))

    def test_all_arms_external_attestation_and_receiver(self):
        for v in P.VERSIONS:
            with self.subTest(version=v):
                inp=dict(txt_dir=self.txt) if v=='V18' else dict(rows=self.rows)
                args=(v,self.out,self.freeze,self.assets); actual=P.package(*args,**inp,staging_root=self.root/'staging')
                self.assertEqual(actual,P.verify(*args)); self.assertEqual((actual['images'],actual['boxes']),(1000,500))
                with ZipFile(self.out/v/'project_version.zip') as z:
                    names=z.namelist(); has=lambda n:v+'/'+n in names
                    self.assertTrue(has('sources/R6/D-FINE/train.py') and has('sources/R7/server.patch') and has('tools/route2_frozen/train_rgbir.py'))
                    self.assertEqual(has('deployment/RealCredit-full.joblib'),v!='V18'); self.assertEqual(has('sources/XFinal/report.json'),v=='V16')
                    self.assertFalse(any(x.endswith(('.pth','.jpg','parity.json','V14-full.joblib')) for x in names))
                    m=P.parse(z.read(v+'/submission_manifest.json')); self.assertNotIn('class_counts',m); self.assertNotIn('empty_images',m)
                with self.assertRaises(FileExistsError): P.package(*args,**inp)
        # Verification needs original receipt bytes but not any referenced producer files.
        self.head.unlink(); self.r6.unlink(); self.server.unlink(); self.rows.unlink()
        P.verify('V17',self.out,self.freeze,self.assets)
        with (self.out/'V17'/'results.zip').open('ab') as f: f.write(b'corrupt zip transport')
        with self.assertRaisesRegex(ValueError,'Transport SHA/size differs'): P.verify('V17',self.out,self.freeze,self.assets)

    def test_external_source_evidence_cannot_be_omitted_or_relabelled(self):
        self.meta['versions']['V16']['arm']=P.D; self.assets.write_bytes(P.encode(self.meta))
        with self.assertRaisesRegex(ValueError,'arm binding'): P.package('V16',self.out,self.freeze,self.assets,rows=self.rows)
        rep=Path(self.reports['R7']['path']); obj=P.parse(rep.read_bytes()); obj['producer_completed_export']=False
        rep.write_bytes(P.encode(obj)); self.reports['R7']=self.ref(rep); self.assets.write_bytes(P.encode(self.meta))
        with self.assertRaisesRegex(ValueError,'production report'): P.package('V17',self.out,self.freeze,self.assets,rows=self.rows)
        self.assertFalse((self.out/'V17').exists())
        obj['producer_completed_export']=True; obj['provenance']['r7_server_patch']['target']='engine/incorrect.py'
        rep.write_bytes(P.encode(obj)); self.reports['R7']=self.ref(rep); self.assets.write_bytes(P.encode(self.meta))
        with self.assertRaisesRegex(ValueError,'Producer archive/patch differs'): P.package('V17',self.out,self.freeze,self.assets,rows=self.rows)

    def test_mixed_native_parity_and_attested_import(self):
        # R6 locally admitted vs R7 originally attested. Preserve evidence per source, not per job.
        names=[Path(n).name for n in self.ids[:600]]; rows=[[0,.5,.5,.1,.1,.9-i/1000] for i in range(300)]
        sample={n:dict(count=300,input_sha256=['a'*64,'b'*64],reference_rows_sha256=P.E.fp(rows),
                       actual_rows_sha256=P.E.fp(rows),**P.E.compare_rows(rows,rows)) for n in names[::75]}
        key=P.E.fp({n:v['reference_rows_sha256'] for n,v in sample.items()})
        with patch.object(P.E,'h600_names',return_value=names),patch.dict(P.E.PARENTS['R6'],sample_hashes=key):
            path=Path(self.reports['R6']['path']); prov=P.parse(path.read_bytes())['provenance']; prov['contract']=P.E.contract('R6')
            parity=path.with_name('parity.json'); parity.write_bytes(P.encode(dict(schema=P.E.PARITY_SCHEMA,
                passed=True,source='R6',provenance=prov,split_sha256=P.E.HOLDOUT,atol_xywh=P.E.ATOL,atol_score=P.E.ATOL,
                rtol=0,row_alignment=P.E.ROW_ALIGNMENT,actual_bank_sha256='e'*64,sample=sample)))
            rep=P.E.binding('R6',prov,P.sha(parity)); rep.update(candidate_sha256='a'*64,index_sha256='b'*64)
            path.write_bytes(P.encode(rep)); self.reports['R6']=self.ref(path); self.assets.write_bytes(P.encode(self.meta))
            P.package('V18',self.out,self.freeze,self.assets,txt_dir=self.txt)
            with ZipFile(self.out/'V18/project_version.zip') as z:
                self.assertEqual(z.read('V18/sources/R6/parity.json'),parity.read_bytes()); self.assertNotIn('V18/sources/R7/parity.json',z.namelist())
            parity.write_bytes(b'{}'); self.assertRaisesRegex(ValueError,'Parity evidence differs',P.package,'V17',self.out,self.freeze,self.assets,rows=self.rows)


if __name__=='__main__': unittest.main()
