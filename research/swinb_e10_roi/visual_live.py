"""GPU child only: one sealed E10 feature packet/image, independent B/C clocks."""
import argparse
from collections import Counter
import gzip
import io
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import torch
import bridge as B
import entry as E
import historical as H
import visual as V
from visual_release import ABS_STOP_UTC, ABS_DRAIN

AUTH='Sentinel_669adfb96b308191b69d1c07732320a8'
PATH=E.R/'swinb-e10-frozen-visual-20261219a'
GPU_CAPS=(900.,600.)
RAM=8<<30;RES=int(6.8*(1<<30));DISK=3<<30

def clock():
    return time.clock_gettime(time.CLOCK_BOOTTIME)  # elapsed survives suspend

def set_path():
    sys.path[:0]=[str(E.OLD/'code'),str(E.BACK/'tx-pure')]

def binding(permit,pin):
    p=E.j(E.pinned(permit,pin))
    base=p['phase'] if 'phase' in p else None
    B.require(base=='RoI_visual_single_and_perturb' and p['authorization']==AUTH and p['task_id']==PATH.name and
            E.j(PATH/'ready.json')['source_files']==p['release_files'] and
            p['block']=='E10_VISUAL_AND_FOUR_PERTURBATIONS_ONLY','scope excludes B train and M')
    B.require(p['parent_lock_boottime']<=clock() and 0<clock()-p['parent_lock_boottime']<60
              and p['hard_stop_utc']==ABS_STOP_UTC and p['hard_stop_drain_s']==ABS_DRAIN
              and time.time()<ABS_STOP_UTC-ABS_DRAIN,'original physical launch and absolute hard stop')
    return p

def save(path,fields):
    mem=io.BytesIO();np.savez_compressed(mem,**fields)
    E.write_atomic(path,mem.getvalue())
    return B.digest(path)

def export(permit,pin):
    p=binding(permit,pin);_,full,outer_guard=E.admission(permit,pin)
    set_path()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    B.require(torch.cuda.get_device_capability(0)==(12,0) and torch.cuda.is_bf16_supported(),
            'original RTX5050 SM120/BF16 only')
    torch.cuda.set_per_process_memory_fraction(RES/torch.cuda.get_device_properties(0).total_memory)
    base=full/'base';base.mkdir(mode=0o700)
    begin=p['parent_lock_boottime'];added=0.
    bh={};ch={};initial_c=True;ce=[];fail=None
    middle=[]
    def elapsed():return clock()-begin
    def protect():
        outer_guard()
        B.require(time.time()<ABS_STOP_UTC-ABS_DRAIN and elapsed()<=sum(GPU_CAPS)-8 and elapsed()-added<=GPU_CAPS[0]-5
          and added<=GPU_CAPS[1] and sum(q.stat().st_size for q in full.rglob('*') if q.is_file())<DISK,
          'real B/C budget or sealed payload limit')
    try:
        protect()
        ft,m,_=E.model_native(False);ft.seed_everywhere()
        rows,root=ft.ready_manifest(E.j(E.pinned(E.HOLD,B.H600_SHA)),ft.legal_rows(False))
        names={Path(q['file_name']).stem:q for q in rows}
        hist=H.Ref(E.OLD,E.HIST,Path(p['historical_manifest']),p['historical_manifest_sha256'],list(names),prefix_only=True)
        refs={}
        for k,f in E.FIX.items():
            with gzip.open(E.pinned(f,E.PINS[k]),'rt') as gz:refs[k]=json.load(gz)
            B.require(set(refs[k])==set(names),'fixed second original pool identities only')
        ft0=elapsed()
        for i,(s,r) in enumerate(names.items(),1):
            protect()
            packet=E.actual_feature(ft,m,r,root,need_proposals=i<=32,capture_historical=i<=32)
            if i<=32:hist.check(m.roi_head[0],packet,s)
            out,ind,aux=V.read_both_pools(m.roi_head[0],packet,{k:x[s] for k,x in refs.items()},do_perturb=False,carry=True)
            fields={k:v.cpu().numpy() for k,v in out.items()}
            fields.update({k:np.asarray(x,dtype=np.int32) for k,x in ind.items()})
            bh[s]=save(base/(s+'.npz'),fields)
            protect()
            if initial_c and added<GPU_CAPS[1]-5:
                torch.cuda.synchronize()
                x=clock()
                try:
                    part=V.perturb_from_same_roi(m.roi_head[0],packet,*aux)
                    z={k:v.cpu().numpy() for k,v in part.items()}
                    if clock()-x+added<GPU_CAPS[1]-5:
                        ch[s]=save(full/(s+'.npz'),dict(fields,**z))
                    else:initial_c=False;ce.append('clock_before_frame_commit')
                except (ValueError,RuntimeError) as exc:
                    # A real CUDA failure or OOM may affect shared device state; never swallow it.
                    if isinstance(exc,torch.cuda.OutOfMemoryError) or ('CUDA' in str(exc) and isinstance(exc,RuntimeError)):
                        raise
                    initial_c=False;ce.append(repr(exc))
                finally:
                    torch.cuda.synchronize()
                    added+=clock()-x
            if i==32:
                base_sample=elapsed()-ft0-added
                forecast_base=elapsed()-added+1.20*568*base_sample/32+10
                forecast_extra=added*600/32*1.20+4
                E.pub(full/'prefix32.json',dict(outcome='REAL_PREFIX32_HISTORICAL_EXACT',first32=32,
                   old_raw_Q32_RPN_and_RoI_exact=True,no_labels=True,shared_backbone_only_once=True,
                   active_base_s=elapsed()-added,active_added_s=added,base_forecast=forecast_base,
                   perturb_forecast=forecast_extra))
                B.require(forecast_base<GPU_CAPS[0],'base 600-image forecast exceeds 15min')
                if forecast_extra>=GPU_CAPS[1]:
                    initial_c=False;ce.append('full_perturb_forecast_exceeds_10min')
        import fused_msda
        B.require(fused_msda.COUNTS.get('fused_forward')==7200 and not fused_msda.COUNTS.get('cpu_reference',0),
                'exact 600 native backbone passes, no CPU reference fallback')
        status='BASE_AND_PERTURB' if len(ch)==600 else 'BASE_COMPLETE_PERTURB_INCOMPLETE'
    except BaseException as exc:
        status='PARTIAL_KEEP_SEALED_VISUAL_ROWS';fail=repr(exc)
    t=elapsed()
    E.pub(base/'base-seal.json',dict(outcome='BASE_COMPLETE' if len(bh)==600 and t-added<=GPU_CAPS[0] else 'BASE_PARTIAL',
        endpoint=B.E10_SHA,images=len(bh),sha256_by_stem=bh,h600_labels_read=False,test1000=False,
        output_stage='ORIGINAL_FROZEN_VISUAL_ONLY',old_refs=E.PINS,gpu_active_seconds=t-added))
    E.pub(full/'child-resources.json',dict(status=status,reason=fail,perturb_issues=ce,
          base_active_seconds=t-added,perturb_active_seconds=added,base_images=len(bh),perturb_images=len(ch),
          invocation=os.environ['INVOCATION_ID'],gpu_elapsed_seconds=t))
    if status=='BASE_AND_PERTURB' and t-added<=GPU_CAPS[0] and added<=GPU_CAPS[1] and t<=sum(GPU_CAPS)-5:
        E.pub(full/'sealed-h600.json',dict(outcome='ONE_SHARED_FEATURE_PASS_H600_SEALED_NO_LABELS',
          scope='FROZEN_ROI_VISUAL_BC',endpoint=B.E10_SHA,images=600,sha256_by_stem=ch,
          original_pool_refs=E.PINS,fit_seal_sha256=None,
          historical_manifest_sha256=p['historical_manifest_sha256'],h600_labels_read=False,test1000=False))
    if fail is not None:raise RuntimeError(fail)
    return 0

if __name__=='__main__':
    g=argparse.ArgumentParser();g.add_argument('permit',type=Path);g.add_argument('sha')
    p=g.parse_args();raise SystemExit(export(p.permit,p.sha))
