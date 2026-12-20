"""Attach sealed line-level YOLO retention diagnostic to both authorized deliverables."""
import csv,hashlib,json,shutil,statistics,sys
from pathlib import Path
H=Path(__file__).resolve().parent
WS,EV0,Research=map(lambda s:Path(s).resolve(),sys.argv[1:4])
ev=WS/'docs/evidence/yolo26m-p2-special-20261220'
rp=WS/'docs/MMD_YOLO26m_P2_special_20261220.md'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
z=json.loads((EV0/'complete.json').read_text())
assert z['outcome']=='COMPLETE_YOLO_RETENTION_AND_OBSERVABLE_WINNER_LINEAGE'
assert z['authorized']=='Sentinel_b9208ca60c8881918c8694c8d7b2c38c' and z['policy_tested'] is False
assert z['exact_diagnostic_source_sha256']==sha(H/'retention_diag_readonly.py')
assert z['follow_parent_sha']==sha(ev/'follow-complete.json')
assert z['first_S0_parent_sha']==sha(ev/'mature-complete.json') and z['native_parent_sha']==sha(ev/'native-complete.json')
for n,h in z['artifacts'].items():assert sha(EV0/n)==h
with (EV0/'native_small_below_rank100.csv').open(newline='') as f:nr=list(csv.DictReader(f))
with (EV0/'mature_winner_changes_iou075.csv').open(newline='') as f:sr=list(csv.DictReader(f))
with (EV0/'native_small_match_competition.csv').open(newline='') as f:nc=list(csv.DictReader(f))
assert len(nr)==101
style=lambda s:s.replace('p2_e40','P2 E40').replace('stock_e40','普通 E40') if s in ('p2_e40','stock_e40') else s
a,b=z['native']['p2_e40'],z['native']['stock_e40']
doc=['## 候选保留诊断：从 native 排名到成熟 S0 的已观察损益','',
f"范围固定为 E40、IoU .75，letterbox 1024 等效边长 <32 的 1,365 个 GT（**不是**尺寸 AP 所用原图像素面积小箱）。P2 原生 Top300 覆盖 {a['raw_small_coverage']}、普通 m {b['raw_small_coverage']}；每图按原 E05 的全类别、稳定分数序取 Top100，分别丢 {a['geometry_coverage_lost_count']}、{b['geometry_coverage_lost_count']} 个之前有同类合法定位的 GT，覆盖变成 {a['top100_small_coverage']}/{b['top100_small_coverage']}。就是 +17 − (70 − 31) = −22，不是几何突然变差。更严格的正式一对一赢家剩 {a['official_top100_matched_small']}/{b['official_top100_matched_small']}；另 {a['retained_top100_geometry_but_greedy_competition_small_GT']}/{b['retained_top100_geometry_but_greedy_competition_small_GT']} 个本来仍可几何覆盖，却由其它 GT 实际占用合格候选。",
'',
'| E40 臂 | Top300→Top100 失去的 GT | 首个同类合格 native rank 最小 / 中位 / 最大 | rank100 分数减首个合格分数的中位 | 与 rank100 同分的 GT |',
'|---|---:|---|---:|---:|']
for k,v in z['native'].items():
 doc+= [f"| {style(k)} | {v['geometry_coverage_lost_count']} | {v['rank_min']} / {v['rank_median']:.1f} / {v['rank_max']} | {v['score_gap_median']:.6f} | {v['near_ties_count']} |"]
doc+=['','这 101 条逐GT账本同时记录原生全局 rank、正确类分数、rank100 截断分数、前 100 的同类未达 IoU/异类数量。Top100 内贪心竞争一栏逐行核对真实 claimant GT，不把所有未命中归于截断。','',
      '| 池 | 方案 | A 漏后新赢 | A 原赢后失去 | 失去且末 S0 已无同类 IoU≥.75 框 | 失去但同类合格框被别的 GT 占 | 被丢 A winner 的 Top100 分数序中位 |','|---|---|---:|---:|---:|---:|---:|']
for cell,v in z['s0_winner_change'].items():
 p,k=cell.split('/')
 lost=v['lost'];new=v['new'];nov=sum(new.values());num=sum(lost.values());none=lost.get('no_qualifying_final_S0__internal_first_loss_unobserved',0)
 q=[int(d['a_score_rank']) for d in sr if d['pool']==p and d['role']==k and d['event']=='lost']
 need= num==len(q)
 assert need
 med=f'{statistics.median(q):.1f}' if q else '—'
 doc += [f"| {p} | {style(k)} | {nov} | {num} | {none} | {num-none} | {med} |"]
doc+=['','每个成熟 S0 的新中／丢失 GT 都有原 A 与 treatment 的真实存储序号、官方 score rank、score 和 IoU；若末 S0 仍有足够 IoU 的同类框，记录被 E05 配到的具体 GT。若末 S0 已无此类框，只能定位到“至迟在末 S0 消失”，无法凭现有封存把初失归给 WBF 几何、RealCredit、NMS 或末端 Top100 中任一步，也无法直接验证 SAM/Agree20/HS。没有选/跑新保留策略、没有将覆盖当成 AP、没有续训/生产/上榜。','']
Research.mkdir(parents=True,exist_ok=True)
rfiles={'native_small_below_rank100.csv':EV0/'native_small_below_rank100.csv','native_small_match_competition.csv':EV0/'native_small_match_competition.csv','mature_winner_changes_iou075.csv':EV0/'mature_winner_changes_iou075.csv','retention-complete.json':EV0/'complete.json','retention_diag_readonly.py':H/'retention_diag_readonly.py','add_retention.py':H/'add_retention.py'}
derivation={}
for name,source in rfiles.items():
 (Research/name).write_bytes(source.read_bytes())
 dst=ev/name
 if name.endswith('.csv'):
  with source.open(newline='') as fs,dst.open('w',newline='') as fd:
   rr=csv.DictReader(fs); fields=['image_key' if k=='stem' else k for k in rr.fieldnames]
   wr=csv.DictWriter(fd,fieldnames=fields,lineterminator=chr(10));wr.writeheader()
   for row in rr:
    image=row.pop('stem')
    row['image_key']=hashlib.sha256(('mmd/yolo/h600/retention/v1/'+image).encode()).hexdigest()[:20]
    wr.writerow(row)
  derivation[name]={'original_sealed_sha256':sha(source),'published_pseudonymized_sha256':sha(dst)}
 else:dst.write_bytes(source.read_bytes())
(ev/'retention-derivation.json').write_text(json.dumps({'image_key':'first 20 hex SHA-256 of UTF-8 mmd/yolo/h600/retention/v1/ + original image stem','records':derivation},sort_keys=True,indent=2)+chr(10))
fdoc=chr(10).join(doc).rstrip()+chr(10)
(Research/'retention-section.md').write_text(fdoc)
follow=json.loads((ev/'follow-complete.json').read_text())
intro=['# YOLO 候选保留证据与正式接续','',
       '范围为现成 H600 与成熟 A 的 S0，不是 #250（61.9）或其他生产母体，也不涉及 Test1000；无新增 GPU、无保留策略试跑，未改变旧资产或授权生产。','',
       '| 池 | 真替换 P2 E40 / 普通 E40 vs A (pp) | 联合 E40 / E20 vs A (pp) |','|---|---|---|']
for p0,x in follow['official'].items():
 m=x['measured'];pp=lambda k:f"{m[k]['vs_A']['pp']:+.5f}"
 intro.append(f"| {p0} | {pp('replace_p2_e40')} / {pp('replace_stock_e40')} | {pp('joint_e40')} / {pp('joint_e20')} |")
intro+=['',f"正式同槽/联合 SHA-256：{z['follow_parent_sha']}；本保留诊断 SHA-256：{sha(EV0/'complete.json')}。CSV 保留原 benchmark stem/图内真值索引以供授权研究关联。GitHub 专项只在已授权私有分支发布衍生表。",'']
(Research/'YOLO_RETENTION.md').write_text(chr(10).join(intro)+chr(10)+fdoc)

p=rp.read_text().split('## 候选保留诊断：')[0].rstrip()
links=chr(10).join(f'- [{n}](evidence/yolo26m-p2-special-20261220/{n})' for n in [*rfiles,'retention-derivation.json'])
rp.write_text(p+chr(10)*2+fdoc+chr(10)+'GitHub 逐GT衍生表使用与原图名分离的 image_key；原封存 SHA、衍生 SHA 及确定性转换格式见下。'+chr(10)*2+links+chr(10))
manifest=ev/'manifest.json';m=json.loads(manifest.read_text())
m['retention_complete_sha256']=sha(EV0/'complete.json')
m['artifacts_sha256']={p.name:sha(p) for p in sorted(ev.iterdir()) if p.name!='manifest.json'}
manifest.write_text(json.dumps(m,ensure_ascii=False,indent=2)+chr(10))
