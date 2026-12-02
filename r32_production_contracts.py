"""Synthetic R32 contracts; no detector/model loads and no historical artifact reads."""
import copy
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import r32_production as P


class Contracts(unittest.TestCase):
    def setUp(self):
        ref={'sha256':'a'*64,'path':'unused'}
        self.freeze=dict(schema='mmd-r32-freeze-v1',state='frozen',selection=ref,versions={
            'V14':dict(route='none',x='XFinal',head=dict(kind='LocalCredit-Final',deployment=ref,training=ref,witness=ref,**ref)),
            'V15':dict(route='none',x='XFinal',head=None)},sources={'XFinal':{'profile':ref,'admission':ref}})

    def test_share_export_but_never_substitute_head_or_checkpoint(self):
        P.validate(self.freeze)
        for field,value in [('x','XBest'),('route','Cross'),('route','R7')]:
            f=copy.deepcopy(self.freeze); f['versions']['V14'][field]=value
            with self.assertRaises(ValueError): P.validate(f)
        self.freeze['versions']['V14']['head']['sha256']=P.R31_HEAD
        with self.assertRaises(ValueError): P.validate(self.freeze)

    def test_pre_cap_and_witness_order(self):
        n=list(range(234)); a=[object(),object()]; b=[object()]; per=[a]+[[] for _ in range(15)]
        weights=[.5]*16; fuse=Mock(return_value=n); features=Mock(return_value='columns'); head=Mock(); head.predict.return_value=n[:200]
        deps={'postproc_eval':SimpleNamespace(fuse=fuse,submit=lambda pool,k:pool[:100]),
              'r32_astra':SimpleNamespace(pretop=lambda pool:pool[:200],features=features,rerank=lambda rows,u:rows[-100:])}
        with patch.dict(sys.modules,deps):
            results=P.predict(self.freeze['versions']['V14'],per,weights,{'XFinal':b},head)
        self.assertEqual(results,n[100:200]); self.assertIs(features.call_args.args[1],a); self.assertIs(features.call_args.args[2],b)
        self.assertEqual(len(features.call_args.args[0]),200); self.assertEqual(fuse.call_args.args,(per+[b],.75,weights+[4]))

    def test_finish_requires_authorization_before_even_opening_freeze(self):
        import contextlib,io
        with patch.object(sys,'argv',['r32_production','finish','--freeze','does-not-exist.json','--sha256','0'*64]), \
             patch.object(P,'freeze',side_effect=AssertionError('freeze was opened')),contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit): P.main()

    def test_synthetic_txt_package(self):
        import hashlib,json
        from zipfile import ZipFile
        from make_results_zip import check_archive,write_archive
        from r4b_submission import verify_package
        from r29_astra_production import write_project
        from e05_competition_eval import Box
        rows={f'fixture_{i}':([Box(0,(.5,.5,.1,.2),.3)] if i%2 else []) for i in range(1000)}
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); write_archive(rows,root/'results.zip'); self.assertEqual(check_archive(root/'results.zip',rows),rows)
            with ZipFile(root/'results.zip') as z:
                self.assertTrue(all(z.read(k+'.txt')==P.text(v) for k,v in rows.items()))
            data={'a.py':b'# synthetic'};data['SHA256.json']=json.dumps({k:dict(bytes=len(b),sha256=hashlib.sha256(b).hexdigest()) for k,b in data.items()}).encode()
            write_project(root/'project_version.zip','V14',data);self.assertEqual(verify_package(root/'project_version.zip'),('V14',2))


if __name__=='__main__': unittest.main(verbosity=2)
