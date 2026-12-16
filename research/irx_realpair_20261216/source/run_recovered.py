"""Only the provenance gate changes; IRX execution goes through immutable run.py."""
import subprocess
from pathlib import Path
import run as original
from sealed import ROOT, RUN, SOURCE, atomic
from recovered_a import verdict

def recovered():
    c=original.cg
    original.need(c.name==original.UNIT and (c/"memory.max").read_text().strip()==str(8*2**30) and
                  (c/"memory.swap.max").read_text().strip()=="0","Wrong persistent service/cgroup")
    original.need(subprocess.check_output(["loginctl","show-user",str(original.os.getuid()),"-p","Linger","--value"],text=True).strip()=="yes",
                  "Linger not enabled")
    off=verdict()
    original.need(original.rec(SOURCE/"handoff.json")==off,"Repaired A receipt/handoff mismatch")
    return off

if __name__=='__main__':
    assert __debug__
    try:
        original.need(not any((RUN/f).exists() for f in ('started','complete.json','failure.json')),"Already invoked")
        subprocess.run(["sha256sum","-c","--quiet","SHA256SUMS"],cwd=SOURCE,check=True)
        subprocess.run(["sha256sum","-c","--quiet","RECOVERY_SHA256SUMS"],cwd=SOURCE,check=True)
        original.handoff=recovered
        original.main()
    except BaseException as exc:
        if not (RUN/"complete.json").exists() and not (RUN/"failure.json").exists():
            atomic(RUN/"failure.json",dict(status="failed",exit_code=1,error=repr(exc),resources=original.resources()))
        raise
