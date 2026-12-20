"""Add fixed same-slot and equal-prior-budget follow-up to the archived YOLO dossier."""
import csv,hashlib,json,sys
from pathlib import Path
from statistics import mean
H=Path(__file__).resolve().parent
D=Path(sys.argv[1]).resolve()
F=Path(sys.argv[2]).resolve()
ev=D/'docs/evidence/yolo26m-p2-special-20261220'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
r=lambda p:json.loads(p.read_text())
def archive_file(n):
 p=F/n
 return p if p.is_file() else F/('follow-'+n)
base=r(ev/'mature-complete.json');native=r(ev/'native-scores.json')['scores']
follow=r(archive_file('complete.json'));pre=r(archive_file('pre-label-seal.json'))
assert follow['outcome']=='COMPLETE_YOLO_TRUE_SAME_SLOT_AND_EQUAL_WEIGHT_JOINT_H600_DUAL'
assert follow['authority']=='Sentinel_fa91f1151b6c81918d1e26f51a873676'
assert follow['previous_complete_sha256']==sha(ev/'mature-complete.json')
assert follow['exact_prelabel_sha256']==sha(archive_file('pre-label-seal.json'))
assert follow['A_reused_prior_exact_bitwise_sha256']==sha(ev/'mature-A-bit-parity.json')
assert pre['labels_read'] is False and pre['old_preregistered_slot']=='F1/r0_1024' and len(pre['outputs'])==8
assert follow['existing_score_banks_recomputed'] is False and follow['gpu_seconds']==0 and follow['training'] is False
assert follow['test1000'] is False and follow['production'] is False and follow['submission'] is False
modes=('replace_p2_e40','replace_stock_e40','joint_e40','joint_e20')
epochs=('e20','e40')
sup={'replace_p2_e40':'E40 P2 同槽换 R0','replace_stock_e40':'E40 普通 m 同槽换 R0','joint_e40':'E40 P2×1 + 普通 m×1','joint_e20':'E20 P2×1 + 普通 m×1'}
iout=[f'{i/100:.2f}' for i in range(50,100,5)]
def csvout(n,col,rows):
 with (ev/n).open('w',newline='') as f:
  w=csv.writer(f,lineterminator=chr(10));w.writerow(col);w.writerows(rows)
def sg(x):return f'{x:+.4f}'
def ci(x):return '['+', '.join(map(sg,x))+']'
def comp(m):return sg(m['pp'])+' '+ci(m['ci95_pp'])
rows=[];counts=[];newjoint=[];class_rows=[];sizes=[];repl_overlap=[]
for p,z in follow['official'].items():
 assert abs(base['official'][p]['A']['mAP']-z['A']['mAP'])<1e-10
 for k in modes:
  v=z['measured'][k];a=v['vs_A'];s0=pre['new_recipes'][f'{p}-{k}-noGT.json.gz']
  rows.append([p,k,'A',*[v[k0] for k0 in ('mAP','AP50','AP75','AP90','AP95')],a['pp'],*a['ci95_pp'],s0['streams'],s0['pool_weight'],s0['replaced_slot'],s0['rows']])
  for j,t in enumerate(iout):
   counts.append([p,k,'A',t,a['gained'][j],a['lost'][j],a['gained'][j]-a['lost'][j],a['by_iou_pp'][j]])
  if k.startswith('replace_'):
   q=v['vs_corresponding_single_append']
   rows.append([p,k,k.removeprefix('replace_')+'_single_append',*[None]*5,q['pp'],*q['ci95_pp'],None,None,None,None])
   for j,t in enumerate(iout):
    counts.append([p,k,k.removeprefix('replace_')+'_single_append',t,q['gained'][j],q['lost'][j],q['gained'][j]-q['lost'][j],q['by_iou_pp'][j]])
  for cl,x in z['class_ap'][k].items():
   class_rows.append([p,k,cl,mean(x),*x])
  for area,q in z['size_ap'][k].items():
   for cl,x in [('all_valid_classes',q),*q['classes'].items()]:
    v1=100*x['mAP50-95'] if x and x['mAP50-95'] is not None else None
    rs=[100*x['by_iou'][i] for i in iout] if x and x['by_iou'] else [None]*10
    sizes.append([p,k,area,cl,x['gt'] if x else 0,q['macro_n_classes'],v1,*rs])
 for ep in epochs:
  j0=z['joint_vs_archived_singles'][ep]
  for ref in ('vs_p2_single_plus2','vs_stock_single_plus2'):
   q=j0[ref]
   rows.append([p,'joint_'+ep,ref,*[None]*5,q['pp'],*q['ci95_pp'],None,None,None,None])
   for j,t in enumerate(iout):
    counts.append([p,'joint_'+ep,ref,t,q['gained'][j],q['lost'][j],q['gained'][j]-q['lost'][j],q['by_iou_pp'][j]])
  for j,t in enumerate(iout):
   newjoint.append([p,ep,t,*[j0[k][j] for k in ('joint_new_neither_single','single_new_missing_from_joint','new_joint_and_either_single')]])
 q=z['direct_replacement_p2_minus_stock'];rows.append([p,'replace_p2_e40','replace_stock_e40',*[None]*5,q['pp'],*q['ci95_pp'],None,None,None,None])
 for area,masks in z['new_gt_replace_overlap'].items():
  for j,t in enumerate(iout):repl_overlap.append([p,area,t,*[masks[x][j] for x in ('A_missing','new_p2','new_stock','new_both','new_only_p2','new_only_stock','lost_p2','lost_stock')]])
csvout('follow-paired.csv',['pool','arm','comparison','mAP_pct','AP50_pct','AP75_pct','AP90_pct','AP95_pct','delta_pp','CI95_low_pp','CI95_high_pp','streams','total_weight','replaced_slot','prediction_rows'],rows)
csvout('follow-new-loss.csv',['pool','arm','comparison','IoU','new_GT_winners','lost_GT_winners','net_GT_winners','AP_delta_pp'],counts)
csvout('follow-joint-gt-overlap.csv',['pool','epoch','IoU','joint_new_neither_single','single_new_missing_from_joint','new_joint_and_either_single'],newjoint)
csvout('follow-replacement-gt-overlap.csv',['pool','subset','IoU','A_missing','new_p2','new_stock','new_both','new_only_p2','new_only_stock','lost_p2','lost_stock'],repl_overlap)
csvout('follow-class-ap.csv',['pool','arm','class','mAP50-95_pct',*[f'AP{x}_pct' for x in iout]],class_rows)
csvout('follow-size-ap-original-area.csv',['pool','arm','size_bin','class','gt_support','macro_valid_classes','mAP50-95_pct',*[f'AP{x}_pct' for x in iout]],sizes)
path=D/'docs/MMD_YOLO26m_P2_special_20261220.md'
prior=path.read_text().split('## 第 2 版：')[0].rstrip()
prior=prior.replace('**第 1 版：单模及固定追加已核验；专项未结案、不续训。** 同槽替换与等总权联合已获准只用现成候选做 CPU 补评，尚未出分。本报告会在原专项文档更新，不等其他路线。','**两阶段已核验：原生、固定追加、固定同槽及等总权联合。** 专项保持开放，未续训、未上生产；新增对照见第 2 版，当前结论仅适用于同一 H600 固定协议。')
prior=prior.replace('截至本版未出联合分。已预注册的 CPU 对照为：','第 1 版的单流 ledger 本身不包含联合分；第 2 版另列正式 CPU 对照：')
out=['','## 第 2 版：真同槽替换与等总权联合','',
     '只从原封的四个候选银行读入。替换单臂：只换真实 F1/r0_1024（旧 RGB YOLO11s 1024、原图），按原 index 6 和 7/22 权重替；保留原 27 流总权 46.5/42.5，并不把替换伪装成加权追加。R6/R7 的 RealCredit 特征输入不动。联合：不删任何 A 流，P2×1＋普通 m×1，新增权仍为 2（29 流），直接和同 epoch 的单流权 2（28 流）及 A 比。由于流数和成员分布不同，等总权不等于 WBF 聚类等价，不能把两单流差值相加称为联合。先完成两池全部六个 E40 组合，再评 E20 joint。','',
     '| 池 | 组合 | S0 mAP50–95 % | AP50/75/90/95 % | vs 原 A pp [95% CI] |','|---|---|---:|---|---|']
for p,z in follow['official'].items():
 for k in modes:
  a=z['measured'][k]
  out.append(f"| {p} | {sup[k]} | {a['mAP']:.4f} | "+'/'.join(f"{a[i]:.4f}" for i in ('AP50','AP75','AP90','AP95'))+f" | {comp(a['vs_A'])} |")
out+=['','| 池 | 固定比较 | mAP 差 pp [95% CI] |','|---|---|---|']
for p,z in follow['official'].items():
 out.append(f"| {p} | E40 同槽 P2 − 同槽普通 m | {comp(z['direct_replacement_p2_minus_stock'])} |")
 for ep,j in z['joint_vs_archived_singles'].items():
  for k,s0 in [('vs_p2_single_plus2','P2×2'),('vs_stock_single_plus2','普通 m×2')]:
   out.append(f"| {p} | {ep.upper()} 两路联合 − {s0} | {comp(j[k])} |")
out+=['','判断：同槽用低原权重，并未把追加的风险简单变成稳定收益；最接近持平的普通 m E40 仍是 P13 +0.0110、P2 −0.0268 pp。等总权联合 E40 在两池都输给普通 E40 单流×2，E20 联合也在两池低于两个对应的单流×2。P13 E40 联合比 P2 单流仅高 +0.0075 pp，但仍低于 A、也低于普通单流，不能称联合增益。这不是对所有未来双路配方的否定，只说明这次预注册同权方案没有部署依据。']
out+=['','| 模型 | 原生 E20 → E40（mAP %；差 pp） | P13 固定追加变化 pp | P2 固定追加变化 pp |','|---|---|---:|---:|']
for arm in ('p2','stock'):
 p=100*native[arm+'_e20']['mAP50-95'];z=100*native[arm+'_e40']['mAP50-95']
 vals={k:base['official'][k][arm+'_e40']['mAP']-base['official'][k][arm+'_e20']['mAP'] for k in base['official']}
 out.append(f"| {arm} | {p:.4f} → {z:.4f} ({sg(z-p)}) | {sg(vals['P13E2'])} | {sg(vals['P2E2'])} |")
out+=['','训练到 E40 明显提高两路原生 AP，但没有同步提高两成熟池：P2 的追加点估计在两池均更差，普通 m 在成熟池的变化又明显小过原生增长。这里比较的是两个已封训练终点，不是续训许可。','',
      '### 正式新赢家和遗失旧赢家','',
      '| 池 | 组合 | .75 新 / 丢 | .90 新 / 丢 |','|---|---|---:|---:|']
for p,z in follow['official'].items():
 for k in modes:
  v=z['measured'][k]['vs_A']
  out.append(f"| {p} | {sup[k]} | {v['gained'][5]} / {v['lost'][5]} | {v['gained'][8]} / {v['lost'][8]} |")
out+=['','下面只统计原 A 漏检 GT。只在联合的新 winner，不是仅几何候选；“单路曾新、联合不赢”表明联合没保住部分单路赢家；现存封存未定位内部哪一步改框、降序或抑制。','',
      '| 池 | E40 IoU | 联合独有 | 联合与任一单路共同新 | 任一单路曾新但联合未赢 |','|---|---:|---:|---:|---:|']
for p,z in follow['official'].items():
 j=z['joint_vs_archived_singles']['e40']
 for i in (5,8,9):
  out.append(f"| {p} | {iout[i]} | {j['joint_new_neither_single'][i]} | {j['new_joint_and_either_single'][i]} | {j['single_new_missing_from_joint'][i]} |")
r0=follow['resources'];out+=['',f"执行资源：CPU {r0['cpu_s']/60:.2f} 核分钟、活跃墙钟 {r0['wall_s']/60:.2f} 分钟、最大 RSS {r0['peak_rss_bytes']/2**30:.2f} GiB、0 GPU。旧 A 与固定追加复用原真实封存，不重评。",""]
for k,h in follow['paired_assets'].items():
 p=archive_file(k);assert sha(p)==h,(k,h)
 (ev/('follow-'+k)).write_bytes(p.read_bytes())
for target,src in {'follow-complete.json':archive_file('complete.json'),'follow-pre-label-seal.json':archive_file('pre-label-seal.json'),'follow_s0_v2.py':H/'follow_s0_v2.py','extend_follow.py':H/'extend_follow.py'}.items():
 (ev/target).write_bytes(src.read_bytes())
out+=['### 追加证据','']
for n,word in [('follow-paired.csv','正式点值与配对区间'),('follow-new-loss.csv','各阈值新赢、丢失和 AP 变化'),('follow-joint-gt-overlap.csv','联合有效赢家交集'),('follow-replacement-gt-overlap.csv','真同槽正式赢家互补'),('follow-class-ap.csv','逐类 AP'),('follow-size-ap-original-area.csv','尺寸箱 AP'),('follow-complete.json','机器回执'),('follow-pre-label-seal.json','预标签封存'),('follow_s0_v2.py','评分源码')]:
 out.append(f'- [{word}](evidence/yolo26m-p2-special-20261220/{n})')
path.write_text(prior+chr(10)+chr(10).join(out).rstrip()+chr(10))
mf=ev/'manifest.json';orig=r(mf)
orig['follow_complete_sha256']=sha(archive_file('complete.json'))
orig['artifacts_sha256']={p.name:sha(p) for p in sorted(ev.iterdir()) if p.name!='manifest.json'}
mf.write_text(json.dumps(orig,ensure_ascii=False,indent=2)+chr(10))
