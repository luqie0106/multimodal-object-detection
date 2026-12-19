"""Read prior real CPU receipts/verified weight inode, validate cumulative debit, no GPU."""
from pathlib import Path
import os,resource,time
from checkpoint import publish,sha
from runtime import ROOT,OUT,SOURCE,LIMIT,parent_verified
from revised_budget import DEBIT,PRIOR_TERMINAL,bounded_projection,previous
from export_native import images


def run():
    t=time.perf_counter()
    old,_=previous(ROOT)
    assert OUT.name.endswith('-r1') and SOURCE==OUT/'source'
    assert not (OUT/'arms').exists() and not (OUT/'ready.json').exists() and not (OUT/'fifo').exists()
    keep={}
    for n in ('initialization-check.json','predeploy-parent.json','predeploy-shape.json'):
        assert not (OUT/n).exists()
        os.link(old/n,OUT/n)  # same already sealed real receipt, never copy or reopen the source parent bytes
        keep[n]=sha(OUT/n)
    h=parent_verified(ROOT,OUT)
    assert h['full_sha'] and len(images(ROOT))==600
    # Deterministic resource contract canary: first interval is 3.6 seconds,
    # steady core .40 remains separate and the .80 late variant fails.
    assert LIMIT['gpu_seconds']==2520 and LIMIT['cpu_core_seconds']==3600 and LIMIT['wall_seconds']==3900
    for arm in ('ORDINARY','CONTEXT'):
        def ticks(step):return [100+3.6+i*step for i in range(32)]
        q=bounded_projection(ticks(.40),100,arm,0,2580)
        assert q['outcome']=='WITHIN_PROJECTED_SCOPE' and abs(q['late_24_mean_s']-.40)<1e-9
        stop=bounded_projection(ticks(1.25),100,arm,0,2000)
        assert stop['outcome']=='PROJECTED_RESOURCE_STOP'
    r=resource.getrusage(resource.RUSAGE_SELF)
    doc=dict(outcome='CARRY_EXACT_COLD_ASSETS_NO_FORMAL_UPDATES',retained=keep,old_terminal_sha256=PRIOR_TERMINAL,
             weights_inode=h['inode'],weights_full_sha256=h['sha256'],debit=DEBIT,model_build=False,cuda=False,
             new_GPU=0,native_queue_modified=False,wall_s=time.perf_counter()-t,cpu_core_s=r.ru_utime+r.ru_stime)
    publish(OUT/'predeploy-carry.json',doc)
    print(doc)
if __name__=='__main__':run()
