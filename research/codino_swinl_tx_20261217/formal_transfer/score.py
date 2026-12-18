"""Locked H600 score-only tail: standalone and exact mature C3 substitution."""
import gzip
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

import formal as F

ROOT = Path('/home/luqie/projects/mmd')
VAL = ROOT / 'runs/data/mmd-r11-coco/val.json'
VAL_SHA = '0c57974a0a4e56f102a8da8deffcb10e99875bccddc73449291139133ade304d'
CORE = ROOT / 'runs/research/mature-replay-20261217a/joint/core.py'
CORE_SHA = '59890746152df9d25786f367b4cd44c51ad08b572ca02e684729448d17a5ebea'
SCORE_SHA = '22e1ed8895aa9081875fd4385369caa3cf64fad89a6a3bbbd102f1f57ce728a2'
C3_SHA = '168e1c920eed4ef801ebb4ce8435debaf43f839ab4abf1fce173bd291466d9cc'
ANCHORS = {'P2E2': '144c048edc8a3fc6a792388f67d4cee9efaa34fa4108efcb5139acd34e402388',
           'P13E2': '21a645b25f94d324d23c1e4cb213c709d511d945eae00b23e01967a927876db2'}


def image_manifest():
    # COCO source identity is streamed separately. Decode only its first
    # images array. The importer never materializes annotations for inference.
    assert F.digest(VAL) == VAL_SHA
    text = VAL.read_text()
    i = text.index('"images"')
    assert text[:i].strip() == '{'
    rows, _ = json.JSONDecoder().raw_decode(text.split(':', 1)[1].lstrip())
    keys = ('id', 'file_name', 'width', 'height')
    assert len(rows) == 600
    return dict(images=[{k: r[k] for k in keys} for r in rows])


def read(p):
    return json.loads(Path(p).read_text())


def write(p, d):
    t = p.with_suffix(p.suffix+'.tmp')
    with t.open('x') as fd:
        fd.write(json.dumps(d, indent=2, allow_nan=False)+'\n')
        fd.flush()
        os.fsync(fd.fileno())
    t.replace(p)


def cpu_cgroup():
    rel = next(s[3:] for s in Path('/proc/self/cgroup').read_text().splitlines()
               if s.startswith('0::'))
    return Path('/sys/fs/cgroup') / rel.lstrip('/')


def stats_cgroup(g):
    kv = dict(l.split() for l in (g/'cpu.stat').read_text().splitlines())
    return dict(cpu_s=int(kv['usage_usec'])/1e6,
                memory_peak=int((g/'memory.peak').read_text()),
                swap_peak=int((g/'memory.swap.peak').read_text()))


def main(run, epoch=None):
    sys.path.insert(0, str(ROOT))
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and os.sched_getaffinity(0) == {6}
    assert F.digest(ROOT/'e05_competition_eval.py') == SCORE_SHA
    from e05_competition_eval import Box, score_competition

    now = time.monotonic()
    gpu = read(run/'gpu-complete.json')
    assert gpu['safe_gpu_handoff'] and gpu['outcome'] == 'GPU_COMPLETE'
    if epoch is None:
        seal = read(run/'export/export-result.json')
        assert seal['status'] == 'EXPORT_COMPLETE_NOT_SCORED'
        path = run/'export/native.jsonl'
        assert F.digest(path) == seal['pred_sha256']
        assert seal['checkpoint_sha256'] == read(run/'train/train-result.json')['endpoint_sha256']
        pred_sha=seal['pred_sha256']
        other=None
        with path.open() as stream: batch=[json.loads(row) for row in stream]
    else:
        # This selector is for a separately approved milestone only. The old
        # e6 scorer and historical assets are left byte-for-byte as deployed.
        from preflight_dual_banks import read_pair
        seal,batch,other=read_pair(run/'export',epoch)
        train=read(run/'train/segment-terminal.json')
        assert train['epoch']==epoch and train['absolute_updates']==epoch*700
        assert seal['checkpoint_sha256']==train['boundary_state_sha256']
        pred_sha=seal['native_top100_sha256']
    assert F.digest(VAL) == VAL_SHA
    truth = read(VAL)  # first interpretation of label rows in this chain
    shape = {v['id']: v for v in truth['images']}
    gt = {Path(v['file_name']).stem: [] for v in truth['images']}
    assert len(gt) == 600
    def xywh(x1, y1, x2, y2, w, h):
        return ((x1+x2)/(2*w), (y1+y2)/(2*h), (x2-x1)/w, (y2-y1)/h)
    for a in truth['annotations']:
        if a.get('iscrowd', 0):
            continue
        q = shape[a['image_id']]
        x, y, w, h = a['bbox']
        stem = Path(q['file_name']).stem
        gt[stem].append(Box(int(a['category_id']), xywh(x,y,x+w,y+h,q['width'],q['height'])))
    def normalized(records):
        d={}
        for r in records:
            q=shape[r['image_id']]
            assert r['image']==q['file_name']
            assert r.get('original_wh',[q['width'],q['height']])==[q['width'],q['height']]
            stem=Path(r['image']).stem
            assert stem not in d and len(r['boxes'])<=300
            v=[]
            for (x1,y1,x2,y2),conf,c in zip(r['boxes'],r['scores'],r['labels']):
                assert conf>=0 and conf<=1 and 0<=c<12
                if conf<.001:continue
                w,h=q['width'],q['height']
                b=xywh(max(0,x1),max(0,y1),min(w,x2),min(h,y2),w,h)
                if b[2]>0 and b[3]>0:v.append([c,*b,conf])
            d[stem]=v
        assert set(d)==set(gt)
        return d
    normalized_native=normalized(batch)
    native_rows=normalized_native if other is None else normalized(other)
    pred={stem:[Box(c,tuple(b),conf) for c,*b,conf in v] for stem,v in normalized_native.items()}
    result = dict(status='NATIVE_SCORED',native=score_competition(gt,pred),
                  h600_annotation_sha256=VAL_SHA,predictions_sha256=pred_sha,
                  checkpoint_sha256=seal['checkpoint_sha256'],gpu=gpu)
    if epoch is not None:
        result.update(epoch=epoch,mature_candidate_bank='raw-top300 original C3 ingress',
                      raw_predictions_sha256=seal['raw_top300_sha256'],
                      bank_comparability='epoch6 historical mature result was post-softNMS, not raw')
    write(run/'native-score.json', result)
    try:
        assert F.digest(CORE) == CORE_SHA
        pins = read(ROOT/'runs/ops/rpsb-final60-pool-20261208/attempt-06/results/manifest.json')
        slot = pins['inputs']['C3']
        assert slot['sha256']==C3_SHA and F.digest(ROOT/slot['path'])==C3_SHA
        spec = importlib.util.spec_from_file_location('frozen_mature_c3_replay', CORE)
        core = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(core)
        assert set(core.stems) == set(pred) and core.labels.count('C3') == 1
        i = core.labels.index('C3')
        candidate = core.take(native_rows,thr=.7,minp=.001)
        core.OUT = run/'mature-score-assets'
        core.OUT.mkdir(exist_ok=False)
        pool_result = {}
        for name, expected in ANCHORS.items():
            original = core.DATA/'fixed_pool'/name/'predictions.json.gz'
            assert F.digest(original) == expected
            core.switch(name)
            ref, new = {}, {}
            for stem in core.stems:
                streams = [v[stem] for _,v,_ in core.streams]
                x = core.compose(streams,stem,'REF')['REF']
                if x != core.refs[name][stem]:
                    raise ValueError(f'{name}: original mature outputs not exactly reproducible')
                ref[stem] = x
                streams[i] = candidate[stem]
                new[stem] = core.compose(streams,stem,'REF')['REF']
            # Exact reference must pass in both pools before claiming a mature
            # comparison. No reconstruction of scores, weights or source tags.
            a = core.evaluate(new,name+'-replace-c3')
            b = core.evaluate(ref,name+'-exact-ref')
            pool_result[name] = dict(
                original_sha256=expected,ref=core.stat(b),replacement=core.stat(a),
                paired=core.delta(a,b),slot='C3',weight=float(core.ww[i]))
            with gzip.open(core.OUT/(name+'-prediction.json.gz'),'xt') as o:
                json.dump({s:[[b.category,*b.xywh,b.confidence] for b in v] for s,v in new.items()},o,allow_nan=False)
        result.update(status='FULLY_SCORED',mature=pool_result)
    except Exception as exc:
        result.update(status='NATIVE_SCORED_MATURE_BLOCKED',mature_error=repr(exc))
    import numpy as np
    def adapt(x):
        if isinstance(x,dict):return {k:adapt(v) for k,v in x.items()}
        if isinstance(x,np.ndarray):return x.tolist()
        if isinstance(x,np.generic):return x.item()
        return x
    result=adapt(result)
    result.update(score_cpu=stats_cgroup(cpu_cgroup()),score_wall_s=time.monotonic()-now,
                  total_wall_s=time.time()-gpu['started_unix'])
    write(run/'complete.json',result)
    print(result['status'],flush=True)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('--milestone',type=int,choices=(10,20,24))
    a=p.parse_args();main(a.run,a.milestone)
