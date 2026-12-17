"""CPU verification on the recovered copy; never train, export or score."""
import json,math,time
t,c=time.monotonic(),time.process_time()
import dispatch as d
import torch
from model import RegisterBridge
assert d.os.environ['CUDA_VISIBLE_DEVICES']==''
old=d.prior()
event=json.loads(d.event_line("stage_terminal",old["cpu_core_seconds"],old["wall_seconds"],**old["phases"][0]))
assert event["cpu"]!=event["cumulative_cpu"] and event["exit"]==0
i=d.JOB/"I"
tr=d.load(i/"trained.json")
assert d.load(i/"receipt.json")["status"]=="complete"
assert tr['ok'] and tr['passed'] and tr['native_exact_BF16_True'] and tr['native_exact_BF16_False']
assert tr['sample_label_digest']=='81351292e437838bc3cdbc76b61685334d4617a1b686a55525f318f7e2f83389'
assert tr['checkpoint_sha256']==d.HASHES["bridge-ema.pth"]
updates=[json.loads(line) for line in (i/"updates.jsonl").read_text().splitlines()]
assert [r['step'] for r in updates]==list(range(20,1401,20))
assert all(math.isfinite(v) for r in updates for v in r.values())
ck=torch.load(i/"bridge-ema.pth",map_location="cpu",weights_only=True)
assert ck['mother']==d.BIND[d.C3+"train/final100-ema.pth"]
assert tr['arm']==ck['arm']=='I' and tr['updates']==ck['updates']==1400
b=RegisterBridge()
b.load_state_dict(ck['module'],strict=True)
assert all(torch.isfinite(x).all() for x in b.parameters()) and torch.count_nonzero(b.out.weight)>0
print(json.dumps(dict(load_strict=True,finite=True,sha256=d.HASHES,mother=ck["mother"],updates=1400,records=len(updates),
        paired_digest=tr['sample_label_digest'],event=event,cpu_s=time.process_time()-c,wall_s=time.monotonic()-t),indent=2))
