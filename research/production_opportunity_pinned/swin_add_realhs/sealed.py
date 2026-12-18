"""Fixed identities for the three explicitly approved independent production arms."""
import hashlib,json,os
from pathlib import Path

ROOT=Path.cwd().resolve()
SOURCE=Path(__file__).resolve().parent
RUN=SOURCE.parent
FIRST={a:f'swin-{suffix}-add2-realhs-20261218a' for a,suffix in [('L','l-e6'),('B','b-e10'),('LB','lb')]}
RETRY=RUN.name.endswith('-after-sidecar')
IDS={a:i+('-after-sidecar' if RETRY else '') for a,i in FIRST.items()}
FIRST_SHA={'L':'1b5d4d8d9a788d708baf94f127e8bab0036a89decccee58565b0b806e1679c3b',
           'B':'f430f7d2c141b31743b0fb3c58bb32b8e5781337015495cfa4a646ebe0e986c8',
           'LB':'c6bd733341b7806d0643af49b7f6c2e35b11cdbd23b481b7b759df648bfaa59e'}
DEBIT=dict(gpu_total_s=0,cpu_s=1,wall_s=16,disk=1<<20)
ARM=next(a for a,i in IDS.items() if i==RUN.name)
ID=IDS[ARM]
ARMS={'L':('L',),'B':('B',),'LB':('L','B')}[ARM]
APPROVAL='Sentinel_086d9a776c8c8191a4ccb3ee63636717'
DESIGN='94cf78292aa1bfb8cdaf190dbc8d3e781215c819'
LEFT=json.loads((SOURCE/'inputs.json').read_text())
CONTRACTS=json.loads((SOURCE/'sam-contracts.json').read_text())
IDENT=CONTRACTS['identity_sha']; DIM=CONTRACTS['dimensions_sha']
ANCHOR=LEFT['zip_sha']
G=1<<30
C={'L':'6df1872d992d8e647f1d124ba408d2cdd7c09d65110f301afbbc673c39364482','B':'8d6cbb8eecae731b3bd973aaf48d8919d8bc5a0ecdfb3900bc982f9bbc251ebc'}
CAP={'L':(21,36,40,1.5,11),'B':(16,32,35,1.0,6),'LB':(10,28,30,1.0,0)}
a=CAP[ARM]
LIM=dict(gpu_total_s=60*a[0],cpu_s=60*a[1],wall_s=60*a[2],disk=int(a[3]*G),
         det_gpu_s=60*a[4],sam_gpu_s=600,memory=9*G,reserved=int(4.6*G))
GROUP=dict(gpu_total_s=47*60,cpu_s=96*60,wall_s=105*60,disk=int(3.5*G))
if RETRY:
    for name,debit in DEBIT.items():LIM[name]-=debit
RF_OLD='f1d0f8c670a4825e13f2067d25211e366d5c93a37361db57e5353635a7f5bb56'
RF_OLD_CAND='5c52933009e2570ebdccd0d3719ebf8387618f706ed8de8fe2fc5fde00332267'


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()


def check(p,h):
    assert sha(p)==h, ('trusted SHA256 mismatch',p.name)
    return p


def read(p):
    return json.loads(p.read_text())


def atomic(p,x):
    t=p.with_suffix('.tmp')
    with t.open('x') as f:
        json.dump(x,f,indent=2,allow_nan=False)
        f.write('\n'); f.flush();os.fsync(f.fileno())
    t.replace(p)


def input_record(contract):
    p=ROOT/contract['detector']/'report.json'
    r=read(check(p,contract['report_sha256']))
    for k in ('split','ir_mode','images','rows_total','checkpoint_sha256','train_split','ema_used','ema_updates',
              'identity_sha256','candidate_contract','labels_read','exit_code','candidate_sha256','row_format'):
        assert r[k]==contract[k],('Real asset',k)
    assert r['ir_mode']=='real' and not r['labels_read'] and r['ema_used']
    return contract


def task_path(a):
    return ROOT/'runs/production'/IDS[a]


def bank(a):
    n=task_path(a)
    paths=(n/'native/report.json',n/'native/native-source.jsonl.gz',n/'native/candidates.json.gz')
    r=read(paths[0])
    assert (r['arm'],r['checkpoint'],r['identity'],r['dimensions'],r['images'])==(a,C[a],IDENT,DIM,1000)
    assert r['before_ingress'] and not r['labels_read'] and r['exit_code']==0
    rp=sha(paths[0])
    if ARM!=a:
        parent=read(n/'complete.json')
        hashes=parent['assets']
        assert parent['arm']==a and parent['approval']==APPROVAL
        assert parent['source']==read(SOURCE/'ready.json')['source']
        assert (hashes['native/report.json'],hashes['native/native-source.jsonl.gz'],hashes['native/candidates.json.gz'])==(rp,r['raw_sha'],r['prediction_sha'])
    check(paths[1],r['raw_sha']);check(paths[2],r['prediction_sha'])
    return n/'native',r,rp
