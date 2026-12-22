"""Render closed IR replay aggregates. No inference, fitting, labels or raw candidate input."""
from pathlib import Path
import hashlib,json,math
base=Path(__file__).resolve().parent
ev=base/'evidence/out'
root=ev/'irH/pool'
def r(p):
    return json.loads(p.read_bytes())
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def fmt(v,dec=5):
    return f'{v:+.{dec}f}'
s=r(root/'summary.json')
d=r(root/'diagnostic.json')
seal=r(root/'before-labels.json')
old=r(ev/'execution.json')
now=r(ev/'ir-closeout.json')
pools=('P2E2','P13E2')
arms=('OI','OV','OM')
assert now['checkpoints']==old['checkpoints'] and len(now['checkpoints'])==40
unit=now['units']['af22-ir-pools']
assert unit['ExecMainStatus']=='0' and unit['Result']=='success'
assert s['seal']==sha(root/'before-labels.json') and not seal['labels_read'] and seal['append_weight']==2
assert len(seal['assets'])==9 and seal['export']==r(ev/'irH/sealed.json')
single=r(ev/'irH/single/diagnostic.json')
classes=['人','船','动物','椅','标牌','自行车','汽车','球','灯','垃圾桶','无人机','三轮车']
for a in arms:
    assert single['scores'][a]['pct']==s['scores']['single-'+a]['pct']
for p in pools:
    for pair,q in s['contrasts'][p].items():
        a,b=pair.split('-'); aa=s['scores'][p+'-'+a]; bb=s['scores'][p+'-'+b]
        assert math.isclose(aa['pct'][0]-bb['pct'][0],q['delta_pp'][0],abs_tol=1e-9)
        assert all(abs(v-w-x)<1e-9 for v,w,x in zip(aa['by_class_pct'],bb['by_class_pct'],q['per_class_pp']))
        for field in ['gained','lost']:
            assert q[field]==d['pools'][p][pair][field]
        assert all(x-y==z for x,y,z in zip(aa['hit'],bb['hit'],q['net']))
def row(xs):
    return '| '+' | '.join(str(x) for x in xs)+' |'
def metric(p,a,n=False):
    return s['scores'][p+'-'+a]['novel_pct' if n else 'pct'][0]
def delta(p,key,n=False):
    return s['contrasts'][p][key]['novel_pp' if n else 'delta_pp'][0]
pairs=['OI-OV','OI-OM','OI-F','OI-A']
print('# 红外提议正式双池：封存候选接续评估\n')
print('唯一主指标为官方 E05 的 **12 类 mAP50–95**。OI 使用真实红外提议，经 RGB 识别；OV 为等尺度 RGB 提议；OM 为反射位置的红外提议；F 是未追加提议的原始 Mask E5；A 是未追加此 Mask 流的成熟研究池。相对 A 包含基础 Mask 流的贡献，不能算作红外的独立收益。\n')
print(row(['读出','H600 单模 %','P2E2 %','P13E2 %','145 新景 P2E2 %','145 新景 P13E2 %']));print(row(['---']*6))
for a in ['A','F','OV','OM','OI']:
    print(row([a,'—' if a=='A' else f'{metric("single",a):.5f}',*[f'{metric(p,a):.5f}' for p in pools],*[f'{metric(p,a,True):.5f}' for p in pools]]))
print('\n'+row(['配对（pp）','P2E2','P13E2','145 新景 P2E2','145 新景 P13E2']));print(row(['---']*5))
for pair in pairs:
    print(row([pair,*[fmt(delta(p,pair)) for p in pools],*[fmt(delta(p,pair,True)) for p in pools]]))
print('\n## 已兑现的新增 / 损失 TP，不是原始框数量\n')
for p in pools:
    print('\n'+p+'\n');print(row(['对照']+[f'{v:.2f}' for v in d['thresholds']]));print(row(['---']*11))
    for pair in pairs:
        q=d['pools'][p][pair]
        print(row([pair,*[f'{a}/{b}' for a,b in zip(q['gained'],q['lost'])]]))
print('\n## 逐类 mAP50–95 增量（pp），顺序 P2E2 / P13E2\n')
print(row(['类别']+pairs));print(row(['---']*5))
for i,c in enumerate(classes):
    print(row([c,*[' / '.join(fmt(s['contrasts'][p][key]['per_class_pp'][i],3) for p in pools) for key in pairs]]))
print('\n## 验读与边界\n')
print('CPU 6、共享回放锁、Fusion CPU，复用全部 600 图原生盲候选和既有单模 NPZ。三臂独立固定 ×2，基线、旧流、评分及候选容量不变。复核了 9 个盲输出的封存清单、单模原值、两池 E05 差值、逐类差与同 GT 的新增/损失；六组正式合成均已落盘。40 个历史轮末断点散列与交接时逐项相同。没有重复训练、候选推理或单模评分，未启 GPU、未触碰测试集及生产母体。')
print(f"\n原单元：{unit['ExecMainStartTimestamp']} 至 {unit['ExecMainExitTimestamp']}，CPU {int(unit['CPUUsageNSec'])/1e9:.2f} 秒，峰值主存 {int(unit['MemoryPeak'])/2**30:.2f} GiB，退出码 0。")
print('\n[封存清单](evidence/out/irH/pool/before-labels.json) · [正式 E05](evidence/out/irH/pool/summary.json) · [逐目标匹配汇总](evidence/out/irH/pool/diagnostic.json) · [本次系统回执](evidence/out/ir-closeout.json)。原始 NPZ、逐图数据和日志继续保存在天选。')
