"""Print immutable prospective READY; this command never opens historical data/GPU."""
import argparse,json
from pathlib import Path
from run_archive import AUTH,PRIORITY,PROTOCOL,CAP,NAME,RAM,DISK,sha
p=argparse.ArgumentParser();p.add_argument('mode',choices=CAP);p.add_argument('commit');p.add_argument('--core',choices=(5,6),type=int,required=True);a=p.parse_args()
assert len(a.commit)==40 and set(a.commit)<=set('0123456789abcdef')
c,w=CAP[a.mode];src=Path(__file__).parent
print(json.dumps(dict(approved=AUTH,priority=PRIORITY,protocol=PROTOCOL,study=a.mode,release_source=a.commit,core=a.core,
   unit=NAME[a.mode]+'.service',caps=dict(cpu_s=c,wall_s=w,ram_bytes=RAM,swap_bytes=0,gpu_s=0,disk_bytes=DISK),
   files={x:sha(src/x) for x in ('launch.sh','rank_arms.py','run_archive.py','queue_gate.py')}),sort_keys=True,indent=2))
