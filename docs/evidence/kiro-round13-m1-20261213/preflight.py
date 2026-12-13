import json, os, sys
from pathlib import Path
r=Path.cwd()
s=Path(__file__).resolve().parent
sys.path.insert(0,str(s/'research/kiro/memory'))
import memory as M
C,V,R,B=M.G.setup(os.environ['SAMG1'])
import r38_r39_evaluate as E
g=C.load_protocol()
spec,stems,images,dims,scene,fold=C.h600(r,g)
manifest=r/'.e02-split/multimodal_train_70.txt'
train=M.rebase(manifest,r/g['dataset'])
names={p.stem.casefold() for p in train}
hset={s.casefold() for s in stems}
assert len(train)==len(names)==1400 and len(hset)==600 and not names & hset
groups=json.loads(Path(os.environ['SCENE_GROUPS']).read_text())['scene_groups']
assert names|hset <= groups.keys()
banks={k:C.sha(v) for k,v in B.parse_pairs(os.environ['SCORE_BANK']).items()}
orig=r/'runs/research/kiro-hedge-hg1-20261213-01/hg1-h600/report.json'
assert C.sha(orig)=='573cc0ed315d8454131630958a2556c1f2306ead55b360a01c94d2190d8445a4'
assert banks==json.loads(orig.read_text())['reference']['score_bank_sha256']
assert not os.environ['CUDA_VISIBLE_DEVICES']
C.write_json(s/'preflight.json',dict(kiro=(s/'pinned.txt').read_text().strip(),main='a124e7db9dfa189dd6b69d37829c611b3ec37bfc',train_images=len(names),query_images=len(hset),overlap=len(names&hset),train_sha=C.sha(manifest),h600_sha=C.sha(E.checked(r,spec['manifest'])),folds_sha=C.sha(E.checked(r,spec['folds'])),r4a_sha=C.sha(os.environ['SCENE_GROUPS']),shared_images=sum(B.shared_flags(os.environ['SCENE_GROUPS'],stems,r).values()),hg1_report_sha=C.sha(orig),score_bank_sha=banks))
