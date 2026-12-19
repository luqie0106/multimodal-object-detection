"""Pin actual preceding visual CPU handoff. Does not dispatch or resume anything."""
import argparse,fcntl,hashlib,importlib.util,json,os,sys,time
from pathlib import Path

ROOT=Path.home()/'projects/mmd';Q=ROOT/'runs/ops/training-queue';OPS=Q/'e7-visual-after-production-20261219a'
CODE=OPS/'e7_visual_reviewed_async.py';PLAN=OPS/'reviewed-three-short-specs.json'
C_SHA='b1402cb58f6b3c4c49c83a91ae99091f5eeba61fd6f37258a6604ab7fc3c4f7f'
P_SHA='9655d19b7b70999d9a0048bdb059e209b307896db87b08acdbef6f7df1898a1a'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())

def close(section):
    assert sha(CODE)==C_SHA and sha(PLAN)==P_SHA
    m=importlib.util.spec_from_file_location('checked_visual_actual',CODE)
    v=importlib.util.module_from_spec(m);m.loader.exec_module(v)
    native=v.load_worker(v.WORKER)
    plan,sp=v.reviewed_plan(PLAN,P_SHA,native)
    bars=[v.barrier_spec(PLAN,P_SHA,j) for j in (1,2,3)]
    with v.lock_state():
        q=read(Q/'state.json');v.state_safe(q)
        assert q[v.KEY]['plan_sha256']==P_SHA and q[v.KEY]['active_section']==section
        row=v.named(q,sp[section-1]['id'])
        if row['status'] in ('blocked','failed','cancelled','interrupted'):
            return v.close_prior(q,section,plan,sp,bars,native,P_SHA,None,None),None
        assert row['status']=='done' and row['formal_terminal']['kind']=='fresh' and row['release_proof']['safe']
        g=row['formal_terminal'];a=plan['items'][section-1];t=Path(a['cpu_terminal_path'])
        p=OPS/f'section-{section}-actual-cpu-close.json'
        if t.is_file() and not t.is_symlink():
            ev=dict(disposition='CPU_TERMINAL',terminal_sha256=sha(t))
        elif a['clock_kind']=='continuous-monotonic':
            src=read(Path(g['path']))
            boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
            origin=src[a['extract_monotonic_origin_key']]
            assert src.get('boot_id',boot)==boot and time.monotonic()-origin>=sp[section-1]['resource_envelope']['wall_s']
            ev=dict(disposition='ORIGINAL_CONTINUOUS_WALL_EXPIRED',boot_id=boot)
        else:
            raise ValueError('pending CPU score or unresolved active-service ledger; no automatic shortcut')
        x=ev|dict(approval=v.AUTH,plan_sha256=P_SHA,section=section,extraction_sha256=g['sha256'])
        if not p.exists():v.atomic(p,x)
        else:assert read(p)==x
        try:
            result=v.close_prior(q,section,plan,sp,bars,native,P_SHA,p,sha(p))
        except BaseException:
            # A currently live CPU unit can have emitted its terminal but not
            # exited yet. Preserve a truthful proof; next invocation may check.
            raise
        return result,dict(path=str(p),sha256=sha(p))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('section',type=int,choices=(1,2,3));a=p.parse_args()
    os.umask(0o077);x,e=close(a.section)
    print(json.dumps(dict(actual_closed_scope=x,formal_evidence=e,not_activated_any_next_gpu=True)))
