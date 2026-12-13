from pathlib import Path
import json, os,sys
r=Path.cwd()
s=Path(__file__).resolve().parent
sys.path.insert(0,str(s/'research/kiro/witness'))
import witness as W
C,V,R,B=W.G.setup(os.environ['SAMG1'])
import r38_r39_evaluate as E
spec,stems,_,dims,scene,fold=C.h600(r,C.load_protocol())
groups=json.loads(Path(os.environ['SCENE_GROUPS']).read_text())['scene_groups']
same=B.shared_flags(os.environ['SCENE_GROUPS'],stems,r)
assert len(stems)==len(set(stems))==600
q=[]
for i in range(5):
    a={k for k in stems if fold[k]==i}; b=set(stems)-a
    n=len({scene[k] for k in a}&{scene[k] for k in b})
    m=len({groups[k.casefold()] for k in a}&{groups[k.casefold()] for k in b})
    assert n==m==0 and a and b,(i,n,m)
    q.append(dict(fold=i,oof_images=len(a),train_images=len(b),oof_scenes=len({scene[k] for k in a}),train_scenes=len({scene[k] for k in b}),overlap=n,r4a_overlap=m))
banks={k:C.sha(v) for k,v in B.parse_pairs(os.environ['SCORE_BANK']).items()}
orig=r/'runs/research/kiro-hedge-hg1-20261213-01/hg1-h600/report.json'
assert banks==json.loads(orig.read_text())['reference']['score_bank_sha256']
assert os.environ['CUDA_VISIBLE_DEVICES']==''
C.write_json(s/'preflight.json',dict(commit=(s/'deployed-commit.txt').read_text().strip(),main='224388ee102a9c05fe8f26479c2b153f028cbcb6',folds_sha256=C.sha(E.checked(r,spec['folds'])),scene_groups_sha256=C.sha(os.environ['SCENE_GROUPS']),folds=q,unique_scenes=len(set(scene.values())),shared_images=sum(same.values()),HG1_report_sha256=C.sha(orig),score_bank_sha256=banks,src_sha=C.sha(W.__file__)))
