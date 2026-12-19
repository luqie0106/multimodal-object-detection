"""Exercise the exact production reservation logic on sandboxed ledgers."""
import contextlib, hashlib, importlib.util, io, json,time
from pathlib import Path
PREFIX='mmd-native-fifo-acceptance-20261219a'
PIN='c95954c3611b23fb9f26b8d647768995d4439d166f13e00a2e12af9470adaf23'
def check(here):
    real=Path.home()/'projects/mmd/runs/ops/cpu-sidecar-guard-20261217a'
    source=real/'control.py'
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    assert sha(source)==PIN
    sp=importlib.util.spec_from_file_location('unaltered_original_live_reservation_logic',source)
    m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
    orig=sha(real/'state.json');p=here/'guard-sandbox';p.mkdir()
    old=PREFIX+'-fixture-never-launched.service'
    live=PREFIX+'.service' # this actual bounded CUDA-hidden systemd process
    assert not m.live(m.cgroup(m.props(old))) and m.live(m.cgroup(m.props(live)))
    result={}
    for title,unit,age,success in [('fresh-pending',old,0,False),('expired-inactive',old,123,True),('old-but-live',live,123,False)]:
        d=p/title;d.mkdir()
        m.RUN=d # only isolation location; snapshots and code unchanged
        f=d/'state.json'
        f.write_text(json.dumps({'units':{unit:dict(memory_ceiling=128<<20,swap_ceiling=0,priority=1,cpus=[7],reserved_at=time.time()-age)}}))
        b=sha(f)
        text=io.StringIO()
        try:
            with contextlib.redirect_stdout(text):
                m.reserve(PREFIX+'-fixture-dummy-new.service',1,[7],128,0)
            assert success,'real reserve unexpectedly admitted a conflict'
            r=json.loads(text.getvalue())
            after=json.loads(f.read_text())
            assert set(after['units'])=={PREFIX+'-fixture-dummy-new.service'} and unit not in after['units']
            result[title]=dict(accepted=True,receipt=r,prior_sha=b,after_sha=sha(f),input_age_s=age)
        except AssertionError as ex:
            assert not success and str(ex)=='Sidecar physical CPU masks overlap or exceed three cores',(title,ex)
            assert sha(f)==b,'failed reservation changed isolated ledger on disk'
            result[title]=dict(accepted=False,reason=str(ex),prior_sha=b,after_sha=sha(f),input_age_s=age)
    # None of the scratch guard actions wrote to the canonical registry.
    assert sha(real/'state.json')==orig
    return dict(production_code_sha256=PIN,canonical_registry_sha_before_after=orig,
                real_systemd_live_detected=True,synthetic_timestamp_fixture=True,scope='scratch_registry_only',cases=result)
