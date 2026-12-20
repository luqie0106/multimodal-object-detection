"""Build the private repo YOLO-only analysis from sealed JSON/NPZ; stdlib only."""
import ast,csv,hashlib,json,math,struct,sys,zipfile
from collections import Counter
from pathlib import Path
from statistics import mean
H=Path(__file__).resolve().parent; D=Path(sys.argv[1]).resolve(); M=H/'mature'
packaged=(H/'native-scores.json').is_file()
def nfile(n):
 if packaged:return H/('native-'+n if n!='measure.py' else 'native_measure.py')
 return H/('yolo-section.md' if n=='section.md' else n)
def mfile(n):
 if packaged:return H/('mature-'+n if n.endswith('.json') else n)
 return M/n
EV=D/'docs/evidence/yolo26m-p2-special-20261220';EV.mkdir(parents=True,exist_ok=True)
native=json.loads(nfile('scores.json').read_text()); ncomp=json.loads(nfile('complete.json').read_text()); mat=json.loads(mfile('complete.json').read_text())
assert ncomp['outcome']=='COMPLETE_FOUR_ARM_NATIVE_H600_E05_WITH_COVERAGE_AND_GREEDY_MATCH'
assert mat['outcome']=='COMPLETE_YOLO_P2_STOCK_E20_E40_MATURE_A_S0_H600_DUAL'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(nfile('scores.json'))==ncomp['scores_sha256'] and sha(nfile('gt-mask.npz'))==ncomp['gt_mask_sha256']
assert sha(mfile('A-bit-parity.json'))==mat['A_bit_parity_sha256'] and sha(mfile('pre-label-seal.json'))==mat['pre_label_sha256']
assert mat['A_parent_sha256']=='719d331f232ac22b805c1290af2a6a532950c284b6f0871683655c30adc848eb'
def npy(z,n):
 f=z.open(n+'.npy');assert f.read(6)==bytes([147])+b'NUMPY'
 v,_=f.read(2);ll=struct.unpack('<H' if v==1 else '<I',f.read(2 if v==1 else 4))[0]
 h=ast.literal_eval(f.read(ll).decode('latin-1'));assert not h['fortran_order']
 dt=h['descr']; data=f.read();nn=math.prod(h['shape'])
 if dt[1]=='U':
  width=int(dt[2:])*4
  a=[data[j:j+width].decode('utf-32-le' if dt[0]=='<' else 'utf-32-be').rstrip(chr(0)) for j in range(0,len(data),width)]
 elif dt in ('|b1','|u1'):a=list(data)
 else:
  char={'i1':'b','i2':'h','i4':'i','i8':'q','u2':'H','u4':'I','u8':'Q','f4':'f','f8':'d'}[dt[1:]]
  a=list(struct.unpack(('>' if dt[0]=='>' else '<')+str(nn)+char,data))
 assert len(a)==nn
 return h['shape'],a
tags=('p2_e20','stock_e20','p2_e40','stock_e40');iou=[f'{j/100:.2f}' for j in range(50,100,5)]
with zipfile.ZipFile(nfile('gt-mask.npz')) as z:
 _,info=npy(z,'stems');_,idx=npy(z,'gt_index');_,sizes=npy(z,'small_letterbox_equiv_1024')
 assert len(info)==len(idx)==len(sizes)==4028
 fidx={(s,i):j for j,(s,i) in enumerate(zip(info,idx))};counts=Counter(info)
 assert len(fidx)==4028 and len(counts)==600
 native_masks={}
 for k in tags:
  for metric in ('proposal','top100','matched'):
   shape,nm=npy(z,k+'_'+metric);assert shape==(4028,10);native_masks[k,metric]=nm
ledger={}
for p in ('P13E2','P2E2'):
 p_stems=None
 for arm in ('A',*tags):
  f=mfile(p+'-'+arm+'.npz');assert sha(f)==mat['paired_assets'][f.name]
  with zipfile.ZipFile(f) as z:
   _,st=npy(z,'stems');ws,wh=npy(z,'winners')
   assert ws==(4028,10) and len(set(st))==600
  if p_stems is not None:assert st==p_stems
  p_stems=st
  mapped=[fidx[s,i] for s in st for i in range(counts[s])];assert len(set(mapped))==4028
  hit=[0]*40280
  for i,j in enumerate(mapped):hit[j*10:j*10+10]=[v>=0 for v in wh[i*10:i*10+10]]
  ledger[p,arm]=hit
def csvout(name,columns,rows):
 with (EV/name).open('w',newline='') as f:
  w=csv.writer(f,lineterminator=chr(10));w.writerow(columns);w.writerows(rows)
rows=[]
for p,d in mat['official'].items():
 for arm in ('A',*tags):
  m=d[arm];v=m.get('vs_A',{})
  rows.append([p,arm,*[m[k] for k in ('mAP','AP50','AP75','AP90','AP95')],v.get('pp'),*(v.get('ci95_pp') or ('',''))])
 for ep,v in d['paired_p2_vs_stock'].items(): rows.append([p,'p2_minus_stock_'+ep,*([None]*5),v['pp'],*v['ci95_pp']])
csvout('mature-s0-official.csv',['pool','arm','mAP_pct','AP50_pct','AP75_pct','AP90_pct','AP95_pct','paired_delta_pp','CI95_low_pp','CI95_high_pp'],rows)
rows=[]
for stage,src in [('native',{k:native['scores'][k]['per_class'] for k in tags}),*((p,mat['official'][p]['class_AP_each_IoU']) for p in mat['official'])]:
 for arm,ss in src.items():
  for name,v in ss.items():
   a=[100*v['by_iou'][i] for i in iou] if stage=='native' else v;assert len(a)==10
   rows.append([stage,arm,name,mean(a),*a])
csvout('class-ap.csv',['stage','arm','class','AP50-95_pct',*[f'AP{x}_pct' for x in iou]],rows)
rows=[]
for p,src in [('native',mat['native_size_ap']),*((p,mat['official'][p]['size_AP']) for p in mat['official'])]:
 for k,s in src.items():
  for size,v in s.items():
   for cl,a in [('all_valid_classes',v),*v['classes'].items()]:
    scores=[100*a['by_iou'][i] for i in iou] if a and a['by_iou'] else [None]*10
    rows.append([p,k,size,cl,a['gt'] if a else 0,v['macro_n_classes'],100*a['mAP50-95'] if a and a['mAP50-95'] is not None else None,*scores])
csvout('size-ap-original-area.csv',['stage','arm','original_pixel_area_bin','class','GT','macro_valid_classes','mAP50-95_pct',*[f'AP{x}_pct' for x in iou]],rows)
rows=[];props={}
for p in ('P13E2','P2E2'):
 base=ledger[p,'A']
 for k in tags:
  yh=ledger[p,k];pp=native_masks[k,'proposal'];tp=native_masks[k,'top100'];nm=native_masks[k,'matched']
  for j,t in enumerate(iou):
   for name,sel in [('all',range(4028)),('letterbox_eq_side_lt32',[i for i,f in enumerate(sizes) if f])]:
    u=[i*10+j for i in sel if not base[i*10+j]];allx=[i*10+j for i in sel]
    cell=[len(u),sum(pp[i] for i in u),sum(tp[i] for i in u),sum(nm[i] for i in u),sum(yh[i] for i in u),sum(base[i] and not yh[i] for i in allx),sum(yh[i] and pp[i] for i in u),sum(yh[i] and tp[i] for i in u),sum(yh[i] and nm[i] for i in u)]
    props[p,k,t,name]=cell;rows.append([p,k,t,name,*cell])
csvout('propagation.csv',['pool','arm','IoU','subgroup','parent_A_miss_gt','native_proposal_hits_A_miss_gt','native_top100_covers_A_miss_gt','native_top100_greedy_matches_A_miss_gt','new_S0_winner_vs_A_gt','lost_S0_winner_vs_A_gt','new_S0_gt_and_native_proposal','new_S0_gt_and_native_top100','new_S0_gt_and_native_greedy'],rows)
rows=[]
for p,o in mat['official'].items():
 for ep,v in o['unique_new_gt'].items():
  for subset,st in v.items():
   for j,t in enumerate(iou):rows.append([p,ep,subset,t,*[st[k][j] for k in ('A_missing','new_p2','new_stock','new_both','new_only_p2','new_only_stock','lost_p2','lost_stock')]])
csvout('mature-winner-overlap.csv',['pool','epoch','subset','IoU','A_missing','new_p2','new_stock','new_both','new_only_p2','new_only_stock','lost_p2','lost_stock'],rows)
def signed(x):return f'{x:+.4f}'
def ci(x):return '['+', '.join(signed(z) for z in x)+']'
def area_rows(stage,entries):
 for k,v in entries.items():
  z=[v[a] for a in ('small','medium','large')]
  yield '| '+' | '.join([stage,k,*[f"{100*a['mAP50-95']:.4f} ({a['gt']}/{a['macro_n_classes']})" for a in z]])+' |'
ev='evidence/yolo26m-p2-special-20261220'
md=['# YOLO26m-P2 专项：原生检测差异与成熟 S0 传递','',
    '**第 1 版：单模及固定追加已核验；专项未结案、不续训。** 同槽替换与等总权联合已获准只用现成候选做 CPU 补评，尚未出分。本报告会在原专项文档更新，不等其他路线。','',
    '**本阶段结论。** 普通 YOLO26m 单模在 E20、E40 都领先。P2 有独占候选；在 E40、IoU .75 的 letterbox 小目标中，原始几何覆盖优势在 Top100 后反转。成熟双池四个固定独立追加没有一个两池同时为正：普通 E40 只有 P2 池点值微正且 CI 跨零，P2 E40 两池都降。若只留一个单模对照，留普通 E40；固定追加证据暂不支持直接升为生产。','']
native_section=nfile('section.md').read_text().split('**可复核证据**')[0]
native_section=native_section.replace('### YOLO26m-P2 × 普通 YOLO26m（#238/#239）','## 原生检测配对（#238/#239）')
native_section=native_section.replace('最大正/负三类','最大/最小三类')
native_section=native_section.replace('未做成熟双池插槽或 WBF/SAM/Agree20/HS 消融；跨家族 A 漏点的独占只支持靶点层面互补，不代表 AP、不得加总做榜分预测。','本节只验证单模；成熟双池 S0 的独立评估见下。不以几何覆盖代替 AP。')
md += [native_section]
md += ['','架构并非只多一个输出。[固定 P2 YAML](../ultralytics/cfg/models/26/yolo26-p2.yaml) 在顶下行 P3（#16）后上采样并接入 backbone P2（#2），产生 stride-4 #19；#19 再经 stride-2 下采样沿 #22/#25/#28 回流到 P3/P4/P5，Detect 同时消费四档。普通 [YOLO26 YAML](../ultralytics/cfg/models/26/yolo26.yaml) 只有 P3/P4/P5 输出；两臂的 P3–P5 neck 路径也实质不同。本次原生候选没有保留 per-stride lineage，不能把 small AP 或候选覆盖差归因成某个 stride-4 头的贡献。两份 YAML 文件 SHA-256 与正式 E20/E40 导出回执一致。','']
md += ['','[R10 的历史 YOLO26s](MMD_R10_YOLO26_audit.md) 不是本实验的 m/P2（R10 是 150 轮、旧 one-to-many 导出，不能据此断言 s/m 尺度优劣）：相对 F1 与 RT 原始候选并集，在 IoU .75/.90 分别有 80/106 个 source-exclusive GT，但按固定归一化预算追加至 R9B enhanced w4 仅 +0.0127 pp，AP90 反而 -0.7318 pp。先核单路候选、再核正式池新增赢家、最后看合成 AP；不能用历史这组数当作本轮训练对照或重复相加。']
md += ['','E40 的 1,365 个 letterbox 等效边长 <32 GT，IoU .75 时 P2 原生覆盖 664 vs 普通 647；Top100 变为 594 vs 616，一对一真实匹配 590 vs 614。原生截断与排序合在一起已逆转几何优势，不能归因到尚未运行的融合或生产后端。单模 E40 的 12 类里 P2 只在 ball、bicycle 胜；tricycle、boat 差距最负，不能用总体小目标标签掩盖类间差异。','',
'## 成熟双池固定追加：A 的原始 S0','',
'A 使用原 25 个基本检测槽加 L6/B10，原 C3 槽置为 H2-X E10 原生 id+hflip、.001 后同类 NMS70、槽位权重 4。P13/P2 各 27 流合计权重 46.5/42.5。A 两池 1,200 图先逐框位级重放成功，P13 为 59,998 行、P2 为 60,000 行，接近/达到 600×100 上限，才推进四个追加臂。追加统一加一流、权重2（28 流、总权重 48.5/44.5），保留 YOLO 原生 E2E Top300 与 .001，不加新 NMS/TTA/校准。E05 固定 H600、12 类、每图 Top100；CI 来自同场景 600 次配对重采样，不是训练重复或预测榜分。','',
'| 池 | 配方 | mAP50–95 % | AP50/75/90/95 % | vs A pp（95% CI） |','|---|---|---:|---|---|']
for p,d in mat['official'].items():
 for k in ('A',*tags):
  z=d[k];q=z.get('vs_A');v=f"{signed(q['pp'])} {ci(q['ci95_pp'])}" if q else '基线'
  md.append(f"| {p} | {k} | {z['mAP']:.4f} | "+'/'.join(f"{z[s]:.4f}" for s in ('AP50','AP75','AP90','AP95'))+f" | {v} |")
 for ep,q in d['paired_p2_vs_stock'].items():md.append(f"| {p} | P2 − stock {ep} | — | — | {signed(q['pp'])} {ci(q['ci95_pp'])} |")
md += ['','两臂相对差并不随单模强弱机械传递。E20 P2 单模落后 3.2230 pp，成熟同权 P2 却相对普通 m 的点差为 +0.0351/+0.0328 pp（P13/P2），但两个 E20 臂在两池均输给原 A；这不构成 P2 效果。E40 普通 m 的追加也只有 P2 池 +0.0356 pp，区间跨零；P2 E40 的 P13 负差区间完全在零下；E40 两臂直接差 P2−普通在 P2 池的 95% CI 为 [−0.3145,−0.0043] pp。不能靠离线微弱正点或单模差异直接决定生产。']
res=mat.get('resources',{})
if {'cpu_s','wall_s','peak_rss_bytes'}<=res.keys():
 md += ['',f"本次成熟回放实测 CPU {res['cpu_s']/60:.2f} 核分钟、主动墙钟 {res['wall_s']/60:.2f} 分钟、最大 RSS {res['peak_rss_bytes']/2**30:.2f} GiB；GPU 0。等待上游锁的时间未算入活跃回放。"]
md += ['','## S0 命中传播与 E40 合用的证据范围','',
'先从每池 A 的正式一对一 winner 取漏检 GT，再按同类、同图、同 IoU 量原生候选与追加 S0 新胜出。原生 Top100 只是单模/传播诊断，不是 S0 入流过滤：追加仍用封存的 Top300。原 S0 固定 WBF .75，保留原 C4/Best 补充与池入口，冻结 RealCredit 的 TransferExpanded 档；分数重排用 sqrt(原分×效用)，再 NMS .90、每图 Top100。最后一列是 GT 层面的交集，不能当成逐框因果归属：WBF 内部聚类、RealCredit 重新打分和 S0 内部 Top100 没有分别另开消融/缓存，不把总传播差异归因其中任何一层。','',
'| 池 | E40 臂 | IoU | A 漏 GT | native Top300 覆盖 | native Top100 覆盖 | S0 新 / 失 | S0 新且原生可盖 |','|---|---|---:|---:|---:|---:|---:|---:|']
for p in ('P13E2','P2E2'):
 for k in ('p2_e40','stock_e40'):
  for t in ('0.50','0.75','0.90','0.95'):
   d=props[p,k,t,'all'];md.append(f'| {p} | {k} | {t} | {d[0]} | {d[1]} | {d[2]} | {d[4]} / {d[5]} | {d[6]} |')
md+=['','| 池 | E40 两臂新增 winner 重叠（IoU .75） | P2 独占 | 普通独占 | 共同 |','|---|---|---:|---:|---:|']
for p,d in mat['official'].items():
 z=d['unique_new_gt']['e40']['all'];j=5;md.append(f"| {p} | A 原来未命中 | {z['new_only_p2'][j]} | {z['new_only_stock'][j]} | {z['new_both'][j]} |")
md+=['',
'P2 E40 在 IoU .75 两池都新胜 10 个，却各失 13 个原 A winner；到 .90，P13 是新 14／失 31，P2 是新 14／失 23。普通 E40 在 P2 池 .90 则新 20／失 19。独占不等于净收益。独占与交集只描述两臂**分别**追加时曾胜出的 GT，不是联合结果；合用会一起改变聚类、权重归一化、排序及候选名额，不能相加 AP，也不能拼两路各自最好的 IoU 档。截至本版未出联合分。已预注册的 CPU 对照为：E40 两臂分别替换同一旧 F1/r0_1024（RGB YOLO11s 原图 1024，权重 7/22），不改变 27 流与其余权重；以及原 A 不删流，P2＋普通各追加 1，总新增权 2，与已测同 epoch 单流权 2 比较，先 E40，再用同入口核 E20。替换、单流追加、联合分开计。','',
'## 大小分层和逐类 AP','',
'尺寸 AP 是诊断：按原图像素面积 w×h×W×H 分小于 32²、32² 到小于 96²、大于等于 96²，采用 [COCO 官方面积阈值](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py)，区间端点按本报告互斥处理，不使用 COCO evaluator。上面的覆盖诊断使用 letterbox 等效尺度，这里不能混读。先执行不按尺寸分割的每图 Top100。同类先配本箱尚未占用的 GT；只配到同类外箱 GT 时忽略（每个外箱 GT 至多一次）；未匹配检测仅在本箱才是 FP。同类并列保持正式顺序。仍用 E05 严格 AP101，箱内没有 GT 的类别为 NA，不入该箱宏平均；全体正式 E05 保持固定 12 类。下表括号内是 GT 数 / 有效类别数。','',
'| 阶段 | 配方 | 小 AP % (n/k) | 中 AP % (n/k) | 大 AP % (n/k) |','|---|---|---:|---:|---:|']
md+=list(area_rows('native',mat['native_size_ap']))
for p,d in mat['official'].items():md+=list(area_rows(p,d['size_AP']))
md+=['','原画幅小面积箱有 459 个 GT。E40 原生小箱 P2 20.9452% vs 普通 22.1738%；在成熟 S0，两个 E40 臂的两池该箱 AP 都低于 A。该 AP 结论与原生 Top300 在另一 letterbox 小目标定义下有几何覆盖增益不矛盾。','',
'## 未实测的生产环节','',
'实测链路到原生 E2E 导出、原版 E05、A 母体逐框重放及成熟 S0 完整合成。没有新测试图推理、Test1000、SAM、Agree20、HS、生产 TXT8、验包提交或榜分。61.8 的生产母本也不是这里的 A，离线结论不能外推成线上增量。','',
'## 复核资料','',
f'- [单模四档]({ev}/yolo-standalone.csv)、[训练及模型/候选 SHA]({ev}/yolo-training-evidence.csv)、[逐类 × IoU AP]({ev}/class-ap.csv)、[分箱详细]({ev}/size-ap-original-area.csv)。',
f'- [成熟配对 AP 与场景 CI]({ev}/mature-s0-official.csv)、[原生覆盖到 S0 winner 的阈值表]({ev}/propagation.csv)、[S0 新命中交集和独占]({ev}/mature-winner-overlap.csv)、[原生全阈值覆盖]({ev}/yolo-paired-coverage.csv)。',
f'- [机器回执与证据 SHA]({ev}/manifest.json)、[成熟评分源码]({ev}/mature_s0.py)、[原生评分源码]({ev}/native_measure.py)。','']
(D/'docs/MMD_YOLO26m_P2_special_20261220.md').write_text(chr(10).join(md).rstrip()+chr(10))
files={
 'native_measure.py':nfile('measure.py'),'native-section.md':nfile('section.md'),'mature_s0.py':H/'mature_s0.py','build_special.py':H/'build_special.py',
 'native-complete.json':nfile('complete.json'),'native-pre-label-seal.json':nfile('pre-label-seal.json'),'native-scores.json':nfile('scores.json'),
 'native-gt-mask.npz':nfile('gt-mask.npz'),
 'mature-complete.json':mfile('complete.json'),'mature-A-bit-parity.json':mfile('A-bit-parity.json'),'mature-pre-label-seal.json':mfile('pre-label-seal.json'),
 **{k:H/k for k in ('yolo-standalone.csv','yolo-training-evidence.csv','yolo-paired-coverage.csv')},
 **{k:mfile(k) for k in mat['paired_assets']}}
for k,p in files.items():
 if k.endswith('.csv'):(EV/k).write_text(p.read_text())
 else:(EV/k).write_bytes(p.read_bytes())
protocol={'scope':'standalone YOLO; original E05 and mature A S0; no production/Test1000','artifacts_sha256':{p.name:sha(p) for p in sorted(EV.iterdir()) if p.name!='manifest.json'},'mature_A_parent_sha256':mat['A_parent_sha256'],'native_complete_sha256':sha(nfile('complete.json')),'mature_complete_sha256':sha(mfile('complete.json'))}
(EV/'manifest.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2)+chr(10))
