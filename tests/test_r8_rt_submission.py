import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import subprocess
import sys
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from e05_competition_eval import Box, CLASSES
from make_results_zip import write_archive
from r4b_collect_candidates import digest, inputs, save_candidates
import r7_f2_runtime as f2
import r8_rt_submission as rt
from tests.test_r8_f3 import save_synthetic_cache


class RTSubmissionTests(unittest.TestCase):
    def test_variant_changes_exactly_one_slot_or_appends_one_route(self):
        original=rt.frozen_plan()['variants']['F2-replace']['members']
        for name in rt.VARIANTS:
            rows=rt.members_for(name)
            self.assertEqual(len(rows),12 if name.startswith('replace') else 13)
            self.assertEqual([r for r in rows if r['source']!='rt'],
                             [r for r in original if name!='replace-r0-w1' or r['channel']!='r0_1024'])
            self.assertEqual(next(r['weight'] for r in rows if r['source']=='rt'), .5 if name=='add-w0.5' else 1)
            banks={rt.candidate_id(r):{'x':[Box(0,(.5,.5,.2,.2),.8)]} for r in original}
            with patch.object(rt,'fuse',wraps=rt.fuse) as fuse:
                rt.fuse_rows(rows,banks,{'x':[Box(1,(.3,.3,.1,.1),.9)]},['x'])
            self.assertEqual(fuse.call_args.args[2],[r['weight'] for r in rows])

    def test_selection_needs_e0_and_explicit_confirmation_matching_last(self):
        with TemporaryDirectory() as tmp:
            a=SimpleNamespace(confirm_selection=False,variant='add-w0.5',e0_result=Path(tmp)/'e0.json')
            a.e0_result.write_text(json.dumps({'protocol':'mmd-r8-e0-v2','delta_pp':{'add-w0.5':{}},'provenance':{'complete':{'checkpoint_sha256':'correct'}}}))
            with self.assertRaisesRegex(ValueError,'Explicit'):
                rt.selection(a,{'checkpoint_sha256':'correct'})
            a.confirm_selection=True
            with self.assertRaisesRegex(ValueError,'same RT'):
                rt.selection(a,{'checkpoint_sha256':'other'})
            self.assertTrue(rt.selection(a,{'checkpoint_sha256':'correct'})['user_confirmed'])
            a.e0_result.write_text(json.dumps({'protocol':'r7-joint-score','delta_pp':{}}))
            with self.assertRaises(ValueError): rt.selection(a,{'checkpoint_sha256':'correct'})

    def test_current_job_uses_completed_epoch100_inspector_and_successful_exit(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);run=root/'runs/rgbdt'/rt.RUN_NAME;run.mkdir(parents=True)
            done={'checkpoint_sha256':'last100','completed_epochs':100}
            (run/'r7_rtdetr_complete.json').write_text(json.dumps(done))
            exit_file=root/'exit.txt';exit_file.write_text('0')
            a=SimpleNamespace(config=Path('config.json'),train_dataset=Path('Train2000'),rt_initial_weights=Path('rtdetr.pt'),training_exit=exit_file)
            recipe={'batch':2,'imgsz':1024,'workers':2,'epochs':100,'nbs':16,'amp':True}
            with patch.object(rt,'ROOT',root),patch('r7_rtdetr_configured.configure',return_value=(recipe,'hash')),patch('r7_rtdetr.inspect_checkpoint',return_value=done) as inspect:
                self.assertEqual(rt.rt_checkpoint(a),done)
                self.assertEqual(inspect.call_args.args[1],run.resolve())
                self.assertTrue(inspect.call_args.kwargs['complete'])
                exit_file.write_text('80')
                with self.assertRaisesRegex(ValueError,'exit successfully'):rt.rt_checkpoint(a)

    def fixture(self,root):
        dataset=root/'Test1000'
        stems=[f'im{i:04}' for i in range(1000)]
        for folder in ('visible','infrared','depth'):
            (dataset/folder).mkdir(parents=True)
            for s in stems: (dataset/folder/f'{s}.png').write_bytes(b'')
        official=root/'Test1000.zip'
        with ZipFile(official,'w') as z:
            for s in stems: z.writestr(f'visible/{s}.png',b'')
        images,image_hash=inputs('test',dataset)
        run=root/'mmd-r7-r1-full-synthetic-train'; (run/'weights').mkdir(parents=True)
        ck=run/'weights/last.pt';ck.write_bytes(b'r1')
        marker={'run':run.name,'planned_epochs':150,'completed_epochs':150,'train_images':2000,
                'health_images':600,'modality':'rgb','checkpoint_sha256':digest(ck)}
        (run/'bt_complete.json').write_text(json.dumps(marker))
        old,new=root/'old',root/'r1cache'
        for row in f2.registration()['variants']['F2-replace']['members']:
            if row['source']=='r1_full':
                meta=f2._new_expected(ck,digest(ck),'test',row,1000,image_hash,f2._runtime_recipe()['runtime_sha256'])
                save_synthetic_cache(new,f2.candidate_id(row),meta,stems,tiled=bool(row['grid']))
            else:
                save_synthetic_cache(old,row['channel'],f2._f1_expected(row['channel'],'test',images,image_hash),stems,tiled=bool(row['grid']))
        base=root/'F2-replace'
        f2.pack_test1000(ck,old,new,dataset,official,'F2-replace',base)
        checked={'checkpoint_sha256':'rt-last100','completed_epochs':100}
        e0=root/'e0.json'; e0.write_text(json.dumps({'protocol':'mmd-r8-e0-v2','delta_pp':{n:{'mAP50-95':.8} for n in rt.VARIANTS},
                                                  'provenance':{'complete':checked}}))
        cache=root/'rtcache';cache.mkdir()
        rows={s:[Box(1,(.2,.2,.1,.1),.8)] for s in stems}
        save_candidates(cache/'candidates.json.gz',rows);write_archive(rows,cache/'results.zip')
        report={'protocol':'r7-rtdetr-candidates-v1','scope':'test','preview':False,'images':1000,'image_stems':stems,
                'image_list_sha256':image_hash,'checkpoint_sha256':'rt-last100','classes':list(CLASSES),'nms':False,
                'collector_sha256':digest(rt.ROOT/'r7_rtdetr.py'),
                'prediction_options':{'imgsz':1024,'conf':.001,'max_det':300,'batch':1,'half':False,'rect':False},
                'candidate_sha256':digest(cache/'candidates.json.gz'),'archive_sha256':digest(cache/'results.zip')}
        (cache/'report.json').write_text(json.dumps(report))
        a=SimpleNamespace(dataset=dataset,test_zip=official,f2_result=base,old_cache_root=old,r1_cache_root=new,r1_checkpoint=ck,
                          variant='add-w0.5',confirm_selection=True,e0_result=e0,rt_cache=cache,result_dir=root/'result',stop_file=None)
        return a,checked

    def test_all_variants_pack_verify_and_project_cpu_recovery_from_same_cache(self):
        with TemporaryDirectory() as tmp:
            a,checked=self.fixture(Path(tmp))
            original=digest(a.rt_cache/'candidates.json.gz')
            with patch.object(rt,'rt_checkpoint',return_value=checked), patch('r7_rtdetr.collect',side_effect=AssertionError('No GPU during CPU packaging')):
                for variant in rt.VARIANTS:
                    a.variant=variant;a.result_dir=Path(tmp)/variant
                    rt.pack(a)
                    m=rt.verify(a)
                    self.assertEqual(m['images'],1000)
                    self.assertEqual(m['variant'],variant)
                    self.assertEqual(m['rt_candidate']['candidate_sha256'],original)
                rt.project(a);rt.project(a)
                package=a.result_dir/'project_version.zip'
                prefix,count=rt.verify_package(package)
                self.assertGreater(count,250)
                extracted=Path(tmp)/'extracted'
                with ZipFile(package) as z:
                    self.assertIn(prefix+'/r7_rtdetr.py',z.namelist())
                    self.assertIn(prefix+'/mmd_r7_rtdetr_b2_1024_amp.json',z.namelist())
                    z.extractall(extracted)
                command=subprocess.run([sys.executable,'r8_rt_submission.py','--help'],cwd=extracted/prefix,capture_output=True,text=True)
                self.assertEqual(command.returncode,0,command.stderr)
                manifest=a.result_dir/'submission_manifest.json';bad=json.loads(manifest.read_bytes());bad['weights'][-1]=2
                manifest.write_text(json.dumps(bad))
                with self.assertRaisesRegex(ValueError,'manifest differs'):rt.verify(a)
                # A new output directory recovers on CPU from the retained valid cache.
                a.result_dir=Path(tmp)/'recovered';rt.pack(a);rt.verify(a)
            self.assertEqual(digest(a.rt_cache/'candidates.json.gz'),original)

    def test_collect_reuses_valid_cache_without_exporting_again(self):
        with TemporaryDirectory() as tmp:
            a,checked=self.fixture(Path(tmp))
            with patch.object(rt,'preflight',return_value=checked), patch('r7_rtdetr.collect',side_effect=AssertionError('Duplicate GPU pass')):
                rt.collect(a)
            report=a.rt_cache/'report.json';r=json.loads(report.read_bytes());r['scope']='holdout';report.write_text(json.dumps(r))
            with patch.object(rt,'preflight',return_value=checked),patch('r7_rtdetr.collect',side_effect=AssertionError('Invalid caches must fail, not infer')):
                with self.assertRaisesRegex(ValueError,'provenance'):rt.collect(a)

    def test_project_sources_fail_early_for_missing_local_dependency(self):
        with patch.object(rt,'check_local_dependencies',side_effect=ValueError('missing dependency')):
            with self.assertRaisesRegex(ValueError,'missing dependency'):rt.project_sources()


if __name__=='__main__':unittest.main()
