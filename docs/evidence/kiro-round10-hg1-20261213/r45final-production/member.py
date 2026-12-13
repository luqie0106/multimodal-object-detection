"""Original RGB Test1000 R45 Final cache → exact H600 HG1-followup member."""
import sys,os,time,hashlib,json,resource
from pathlib import Path
from r38_r39_evaluate import unpack,save_bank
from r15_score import read
from e05_competition_eval import top_predictions,CLASSES
from r9_cpu.d2_rt_duplicates_lib import nms
start=time.monotonic();cpu=time.process_time()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert os.environ["CUDA_VISIBLE_DEVICES"]==""
base=Path(__file__).resolve().parent
src=Path('runs/ops/r45-test1000-20261207/full-01/Final')
ref=Path('/mnt/mmdtraining/r45-large-1616-01/endpoint-final/report.json')
rep=src/'report.json';raw=src/'candidates.json.gz'
assert sha(rep)=='30b7368895b79e7bb92c4632daa90c2991634f32efe72d0722360d5e8ea42abe'
assert sha(ref)=='dd88f90ceb59731824b5850c034bb3e61a28755f8048163aa8d27920fdeed804'
m=read(rep);h=read(ref)
assert sha(raw)==m['candidate_sha256']=='6d7fa7b84a1913203114090723b1564619e9f84f587a5d7073c62992c624dd55'
assert m['role']=='Final' and m['split']=='Test1000' and m['images']==1000 and m['exit_code']==0 and not m['labels_read']
assert m['checkpoint_sha256']==h['checkpoint_sha256'] and h['training_images']==1400 and h['checkpoint_step']==6300
assert m['classes']==h['classes']==list(CLASSES) and m['row_format']==h['row_format']
assert all(v==h['candidate_contract'][k] for k,v in m['candidate_contract'].items())
assert sha('r9_cpu/d2_rt_duplicates_lib.py')=='57a903a5451e3ab2c4992ed86dc4ed98b4dfe59ee84e1b32a9da1ac82528c394'
# Same floor, class greedy NMS and Top100, streaming one image's Box conversion at a time.
data=read(raw)
assert set(data)==set(m['image_stems']) and len(data)==1000
kept={}
for s,rows in data.items():
    assert len(rows)==m['emitted_rows'][s]
    b=unpack({s:[r for r in rows if r[5]>=.001]})[s]
    kept[s]=top_predictions(nms(b,.70))
dst=base/'r45final-member.json.gz';save_bank(dst,kept)
out={k:m[k] for k in ('role','checkpoint_sha256','checkpoint_path','candidate_contract','candidate_sha256','source_sha256','labels_read','images','identity_sha256','classes','row_format')}
out.update({k:h[k] for k in ('checkpoint_step','checkpoint_epoch','checkpoint_selection','training_images')})
out.update(source_commit=(src.parent/'repository_commit.txt').read_text().strip(),raw=str(raw),report_sha256=sha(rep),h600_report_sha256=sha(ref),
    weights=h['candidate_contract']['weights'],native_rows=sum(map(len,data.values())),member_sha256=sha(dst),
    floor=.001,class_aware_nms=.7,top100_rows=sum(map(len,kept.values())),nms_sha256=sha('r9_cpu/d2_rt_duplicates_lib.py'),
    wall_s=time.monotonic()-start,cpu_s=time.process_time()-cpu,peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,gpu=0,exit_code=0)
(base/'member.json').write_text(json.dumps(out,indent=1)+'\n')
print('member',out['top100_rows'],out['member_sha256'])
