"""Only the three final-review defects; no detector, scheduler steps or CUDA."""
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import r18_cascade as cascade
import r18_handoff as handoff


class StageTimestampTests(unittest.TestCase):
    def test_real_rf_dotnet_times_in_actual_stage_validation(self):
        # Exact values from RF Large train/process.json, not generated timestamps.
        from test_r18_handoff import fixture, get, write
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/('job-'+handoff.JOB_ID);fixture(root)
            task='rf-large-1400'
            name=task+'/evidence/logs/'+task+'-train-20261129-003316/process.json'
            process=get(root,name)
            process.update(StartedUtc='2026-11-28T16:33:29.1127231Z',
                           EndedUtc='2026-11-29T01:32:43.2632338Z')
            write(root,name,process)
            before=(root/name).read_bytes()
            handoff.stages_check(handoff.Reader(root),task,get(root,'stages.json'))
            self.assertEqual((root/name).read_bytes(),before)
            process['EndedUtc']='2026-11-27T01:32:43.2632338Z';write(root,name,process)
            with self.assertRaisesRegex(ValueError,'Invalid process times'):
                handoff.stages_check(handoff.Reader(root),task,get(root,'stages.json'))

    def test_shared_utc_contract_and_live_gate(self):
        from test_r18_handoff import live
        expected=datetime(2026,11,28,16,33,29,112723,tzinfo=timezone.utc)
        self.assertEqual(handoff.parse_utc('2026-11-28T16:33:29.1127231Z'),expected)
        self.assertEqual(handoff.parse_utc('2026-11-28T16:33:29.1127231+00:00'),expected)
        for invalid in ('2026-11-28T16:33:29','2026-11-28T16:33:29+08:00','not-a-time',None):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):handoff.parse_utc(invalid)
        observed=live();observed['sampled_utc']=datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%S.%f')+'7Z'
        self.assertIsNone(handoff.live_gate(observed))


def memory(phase, images, free=768, reserved=7424):
    return {'phase':phase,'device':'cuda','images':images,'samples':3,'minimum_free_mib':free,
            'device_total_mib':8192,'peak_reserved_mib':reserved,'peak_allocated_mib':7000}


def memory_fixture():
    validation={'cuda_memory':memory('validation',600)}
    history=[{'epoch':1,'cuda_memory':{'training':memory('training',1400,900)}},
             {'epoch':2,'cuda_memory':{'training':memory('training',1400,850),
                                     'validation':deepcopy(validation['cuda_memory'])}}]
    return history,validation,{'cuda_memory':memory('export',24,800)}


class MemoryAdmissionTests(unittest.TestCase):
    def test_sampling_aggregates_minimum_and_allocator_peak_without_cuda(self):
        cuda=SimpleNamespace(mem_get_info=lambda:(800*2**20,8192*2**20),
            max_memory_reserved=lambda:7300*2**20,max_memory_allocated=lambda:7000*2**20)
        observation={'samples':0,'minimum_free_mib':float('inf')}
        with patch.dict('sys.modules',{'torch':SimpleNamespace(cuda=cuda)}):
            cascade.sample_cuda_memory(observation)
            cuda.mem_get_info=lambda:(900*2**20,8192*2**20)
            cuda.max_memory_reserved=lambda:7424*2**20
            cascade.sample_cuda_memory(observation)
        self.assertEqual(observation,{'samples':2,'minimum_free_mib':800,
            'peak_reserved_mib':7424,'peak_allocated_mib':7000})

    def test_all_four_phases_and_exact_768_boundary(self):
        result=cascade.smoke_memory(*memory_fixture())
        self.assertEqual(set(result['observations']),{'train_epoch1','train_epoch2','validation','preview'})
        self.assertEqual(result['minimum_free_mib'],768)
        self.assertEqual(result['minimum_allocator_headroom_mib'],768)

    def test_low_free_or_allocator_headroom_in_any_phase_blocks(self):
        for phase in ('train1','train2','validation','preview'):
            for field,value in (('minimum_free_mib',767.99),('peak_reserved_mib',7424.01)):
                h,v,p=memory_fixture()
                target={'train1':h[0]['cuda_memory']['training'],'train2':h[1]['cuda_memory']['training'],
                        'validation':v['cuda_memory'],'preview':p['cuda_memory']}[phase]
                target[field]=value;h[1]['cuda_memory']['validation']=deepcopy(v['cuda_memory'])
                with self.subTest(phase=phase,field=field), self.assertRaises(cascade.CascadeAdmissionError):
                    cascade.smoke_memory(h,v,p)

    def test_missing_nonfinite_cpu_or_mismatched_evidence_fails_closed(self):
        for field,value in (('samples',0),('minimum_free_mib',float('nan')),('device','cpu'),('images',1)):
            h,v,p=memory_fixture();p['cuda_memory'][field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):cascade.smoke_memory(h,v,p)
        h,v,p=memory_fixture();del p['cuda_memory']
        with self.assertRaises(KeyError):cascade.smoke_memory(h,v,p)
        h,v,p=memory_fixture();v['cuda_memory']['minimum_free_mib']=1000
        with self.assertRaisesRegex(ValueError,'differs'):cascade.smoke_memory(h,v,p)


class FailureClassificationTests(unittest.TestCase):
    def test_only_explicit_engineering_or_admission_failures_are_eligible(self):
        for error in (cascade.CascadeAdmissionError('Insufficient measured CUDA headroom: preview'),
                      ImportError('missing operator dependency'),NotImplementedError('unsupported op')):
            record=cascade.failure_record(error,'cascade-smoke-admit','admit')
            self.assertTrue(record['fallback_eligible']);self.assertEqual(record['reason'],str(error))
        for error in (PermissionError('approval'),ValueError('Checkpoint identity changed'),
                      RuntimeError('GPU query failed'),OSError('disk failure'),
                      RuntimeError('CUDA out of memory; unknown runtime error')):
            with self.subTest(error=error):
                self.assertFalse(cascade.failure_record(error,'cascade-smoke-epoch1','fit')['fallback_eligible'])

    def test_real_admit_entry_records_typed_failure_and_original_traceback(self):
        # Execute the actual CLI catch path, with only the admission body injected.
        with tempfile.TemporaryDirectory() as tmp:
            report=Path(tmp)/'failure.json'
            argv=['r18_cascade.py','admit','--output',tmp,'--failure-report',str(report),
                  '--stage-id','cascade-smoke-admit']
            error=cascade.CascadeAdmissionError('Insufficient measured CUDA headroom: validation')
            with patch('sys.argv',argv),patch.object(cascade,'admit',side_effect=error):
                with self.assertRaises(cascade.CascadeAdmissionError):cascade.main()
            result=json.loads(report.read_text())
            self.assertTrue(result['fallback_eligible'])
            self.assertEqual(result['stage'],'cascade-smoke-admit')
            self.assertEqual(result['runtime_sha256'],cascade.sha(cascade.__file__))


if __name__=='__main__':unittest.main()
