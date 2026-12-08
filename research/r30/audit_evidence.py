"""Audit saved R30 evidence without rerunning diagnostics or fitting models."""
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import platform
import resource
import sys
from time import perf_counter
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'runs/research/mmd-r30-astra'


def sha(p):
    return sha256(Path(p).read_bytes()).hexdigest()


t=perf_counter()
m=json.loads((ROOT/'runs/val/mmd-r26-local/data/manifest.json').read_text())
hashes=json.loads((OUT/'E01/label_hashes.json').read_text())
with ZipFile('/Users/hualaiwu/Downloads/Train2000.zip') as z:
    names={Path(n).stem:n for n in z.namelist() if 'labels' in Path(n).parts[:-1] and n.endswith('.txt') and not n.startswith('__MACOSX/')}
    assert set(hashes)<=set(names)
    mismatches=[]
    for stem,h in hashes.items():
        data=z.read(names[stem])
        if sha256(data).hexdigest()!=h: mismatches.append(stem)
    assert not mismatches, mismatches
verified=[]
for p in sorted(OUT.glob('E*/run.json')):
    run=json.loads(p.read_text())
    for name,h in run['outputs'].items():
        assert sha(p.parent/name)==h,(p,name)
    verified.append({'experiment':p.parent.name,'exit_code':run['exit_code'],'seconds':run['seconds'],'peak_rss_mib':run['peak_rss_mib']})
split=json.loads((OUT/'E05/split_proposal.json').read_text())
ev=set(split['evaluation']); tr=set(split['larger_training']); small=set(split['smaller_training'])
assert len(ev)==400 and len(tr)==1600 and len(small)==1120
assert ev|tr==set(hashes) and not ev&tr and small<=tr
assert not {m['scenes'][s] for s in ev}&{m['scenes'][s] for s in tr}
q=json.loads((OUT/'E04/per_image.json').read_text())
assert {r['stem'] for r in q}==set(hashes) and len(q)==2000
source=[p for p in (ROOT/'research/r30').iterdir() if p.is_file()]
snapshot=OUT/'source'; snapshot.mkdir(exist_ok=False)
for p in source: (snapshot/p.name).write_bytes(p.read_bytes())
local_sources=[ROOT/'mmd_r20_v10.json',ROOT/'docs/MMD_current_status.md',ROOT/'docs/MMD_R28_implementation_report.md',
    ROOT/'docs/MMD_R29_cross_review.md',ROOT/'docs/MMD_R29B_astra_research.md',ROOT/'docs/MMD_R19_multimodal_research.md',
    ROOT/'docs/MMD_R23_cross_review.md',ROOT/'docs/MMD_R25_cross_review.md',ROOT/'docs/MMD_R27_cross_review.md']
result={'id':'R30-E06-evidence-audit','utc':datetime.now(timezone.utc).isoformat(),'python':sys.version,'platform':platform.platform(),
    'original_archive_labels_byte_equal':2000,'saved_result_hashes_verified':True,'split_group_isolation':True,
    'quality_images':len(q),'experiments':verified,'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in source+local_sources},
    'seconds':perf_counter()-t,'peak_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2,'exit_code':0}
(OUT/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
(OUT/'audit.exit_code.txt').write_text('0\n')
print(json.dumps(result,indent=2))
