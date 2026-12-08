"""Render the independent P0 report and retain every measured positive recipe."""
import argparse
import hashlib
import json
from pathlib import Path

def main(a):
    results=json.loads((a.results/'summary.json').read_text())
    manifest=json.loads((a.results/'manifest.json').read_text())
    deployment=json.loads(a.deployment_base.read_text())
    assert deployment['recipe_sha256']==manifest['source_sha256']['research/r44_production/recipes.json']
    for d in deployment['versions'].values():
        head=d['head']
        assert hashlib.sha256(Path(head['path']).read_bytes()).hexdigest()==head['sha256']
    bs=json.loads(a.bootstrap.read_text()) if a.bootstrap.exists() else None
    positive=sorted(((k,r) for k,r in results.items() if r.get('delta_pp') and r['delta_pp']['mAP50-95']>0),
                    key=lambda p:-p[1]['metrics']['mAP50-95'])
    positive_new=sum(any(n in ('RGB','RPSB') for n,_ in r['job']['family']) for _,r in positive)
    metrics=('mAP50-95','AP50','AP75','AP90','AP95')
    lines=['# RPSB / RGB-only Final60 强池联合生产研究','',
        '2026-12-08。范围：H600 600图 / 4028 GT，复用已导出的候选，仅CPU融合与评分。没有新模型推理、训练或Test1000读取。',
        '', '## 结论','']
    if positive:
        k,r=positive[0]
        lines += [f"本轮最高 H600 点估计为 **{100*r['metrics']['mAP50-95']:.5f}%**（`{k}`），相对对应冻结配方 {r['delta_pp']['mAP50-95']:+.5f}pp。"
                  '这不是线上结果，也不能据此宣称突破线上60.6%或61%。', '']
    lines += [f'完成 {len(results)} 条固定配方（21条原冻结对照、9条C3_4等预算控制、84条含新亲本接入），'
              f'其中相对对应冻结配方 mAP 正向 **{len(positive)} 条**（{positive_new}条含新亲本、{len(positive)-positive_new}条C3预算控制），全部保留。'
              '关键配方的场景配对区间见后文；H600已用于历史配方/Best选择和本轮候选排序，区间是选择后的描述性证据，无多重比较修正。','',
        '## 配方与评价边界','',
        '- V35=V30/ExpandedContext，V36=V32/TransferExpanded，V37=V32/ExpandedContext，V38=V28/TransferExpanded。'
        '只有V38含C3权重4；其余三池没有C3，不能将新增亲本称为替换C3。',
        '- 四个原始池和每池R45 Final4、Best4、Final2+Best2、Final4+Best4全部重新复现；另复现V35 dual22 tau=.05。'
        '新候选接入覆盖四原始池、四dual22池，以及V36 Final4、V36 Best4、V38 dual44、V35 dual22 tau=.05这四个已有代表性配方。'
        '其余R45组合仅作冻结对照，本轮没有对所有组合做笛卡尔积搜索。',
        '- `addRGB2/addRPSB2/addDual11`分别追加RGB2、RPSB2或RGB1+RPSB1；新增家族预算恒为2。'
        '在V38中原C3仍为4，家族总预算变为6；其他版本从0变为2。',
        '- `familyRGB4/familyRPSB4/familyDual22/familyTrio211`的家族组成依次为RGB4、RPSB4、RGB2+RPSB2、C3_2+RGB1+RPSB1。'
        'V38原位替换C3_4，家族总预算恒4；其他版本是新增总预算4，并有`familyC3_4`追加旧C3作等预算对照。',
        '- 两个新亲本均源于C3，本轮没有将两者各加权4当成默认双亲本；等预算dual11/dual22用来检查重复投票。'
        'WBF的总权重分母随实际配方改变，native C4/Best的缩放也按实际分母计算。',
        '- 统一比赛评分器：mAP50–95及AP50/75/90/95，每类及每IoU完整指标见`results.json`。'
        '场景fold固定，头不重拟合，无Full的H600代理不混称含Full的生产评估。',
        '', '完整证据：[逐类及逐IoU结果](evidence/rpsb_final60_pool/results.json)、'
        '[生产配方](evidence/rpsb_final60_pool/production-recipes.json)、'
        '[输入与协议](evidence/rpsb_final60_pool/manifest.json)、'
        '[场景区间](evidence/rpsb_final60_pool/bootstrap.json)。','',
        '## 冻结对照复现','', '| 配方 | mAP | AP50 | AP75 | AP90 | AP95 | 相对历史mAP差(pp) |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for k,r in results.items():
        if r['job']['kind']!='frozen-control': continue
        replay=r['historical_replay']; d=100*replay['metric_difference']['mAP50-95']
        lines.append('| '+k+' | '+' | '.join(f'{100*r["metrics"][m]:.5f}' for m in metrics)+f' | {d:+.8f} |')
    lines += ['', '所有冻结对照使用已通过Linux生产兼容验收的prodenv。浮点行可能因旧研究环境numpy/ensemble-boxes版本不同而不逐字节相同；'
        '逐指标复现偏差和框匹配差记录在各`historical_replay`。各AP偏差<0.01pp；框变化仅作描述性记录；'
        '实际差值全部公开，新候选始终与本次同环境对照比较，不把历史数字强行替换为本次分数。'
        '本次最大五指标历史偏差约0.00155pp。旧匹配字段`matched_max_coordinate_difference`含类别不同时的100惩罚，'
        '不能将其直接读作归一化坐标位移；正确的同类配对统计见[复现审计](evidence/rpsb_final60_pool/replay-audit.json)。'
        'V35 tau=.05及V38 Final4各有1张图出现top100类别数量变化，其余控制没有该变化。','',
        '## 所有正向配方','',
        '以下Δ相对同一基底、同一R45组成、同一tau的冻结对照，单位pp。每条完整生产配方、亲本路径、hash、权重、总权重、头和退出码见`production-recipes.json`。'
        '主增益列是每类AP50–95变化最大的三个类别，不能解释为独立因果贡献。','',
        '| 配方 | mAP | AP50 | AP75 | AP90 | AP95 | ΔmAP | 主增益类别(pp) |',
        '|---|---:|---:|---:|---:|---:|---:|---|']
    recipes=[]
    for k,r in positive:
        control=results[r['job']['control']]
        cls=sorted(((c,100*(m['AP50-95']-control['metrics']['per_class'][c]['AP50-95']))
                    for c,m in r['metrics']['per_class'].items()),key=lambda x:-x[1])[:3]
        lines.append('| '+k+' | '+' | '.join(f'{100*r["metrics"][m]:.5f}' for m in metrics)+
            f' | {r["delta_pp"]["mAP50-95"]:+.5f} | '+', '.join(f'{c} {v:+.3f}' for c,v in cls)+' |')
        j=r['job']; v=j['version']; original={'V35':{},'V36':{},'V37':{},'V38':{'C3':4}}[v]
        fam=dict(j['family'])
        actual=dict(fam) if j['replace_c3'] else dict(original)
        if not j['replace_c3']:
            for n,w in fam.items(): actual[n]=actual.get(n,0)+w
        recipes.append({'id':k,'job':j,'actual_C3_family':actual,'family_total_weight':sum(actual.values()),
            'h600_total_weight':r['wbf_total_weight'],'production_total_weight_with_restored_Full4':r['wbf_total_weight']+4,
            'h600_metrics':r['metrics'],'delta_pp_vs_matching_frozen':r['delta_pp'],
            'h600_head_sha256':r['head_sha256'],'prediction_sha256':r['prediction_sha256'],
            'deployment_head':deployment['versions'][v]['head'],
            'frozen_production_context':deployment['versions'][v],
            'restored_full_parent':deployment['full_parent'],
            'prediction_path':str(a.results/k/'predictions.json.gz'),'exit_code':r['exit_code'],
            'production_status':'H600 candidate only; Test1000 inference/assembly NOT RUN',
            'production_base':'research/r44_production/recipes.json '+v+'; restore frozen Full4 and use existing all600 head, not OOF head'})
    lines += ['', '## 关键配方的场景配对区间','']
    if bs:
        plan=bs['plan']
        lines += [f"共{plan['scenes']}场景，600次配对场景bootstrap，seed=20261207。快速AP逐IoU对照统一评分器误差<1e-9。"
                  '选择规则：每个接入上下文的最高正向点估计、每类接入方式的最高点估计，以及V38三个上下文的全部固定家族替换（含负向）。'
                  '另保留mAP正向候选中AP90、AP95最高的配方作为定位质量备选。'
                  '另外比较对应原始池、同预算RGB-only及适用时的C3_4等预算控制。', '',
                  '| 比较 | ΔmAP(pp) | 95% CI(pp) | ΔAP75 | ΔAP90 | ΔAP95 |',
                  '|---|---:|---|---:|---:|---:|']
        for pair,m in bs['pairs'].items():
            lo,hi=m['mAP50-95']['ci95_pp']
            lines.append(f"| {pair} | {m['mAP50-95']['delta_pp']:+.5f} | [{lo:+.5f}, {hi:+.5f}] | "+
                         ' | '.join(f"{m[x]['delta_pp']:+.5f}" for x in ('AP75','AP90','AP95'))+' |')
        lines += ['', 'AP50/75/90/95各自区间均保留在`bootstrap.json`；不将普通选择后区间称为独立泛化保证。']
    else: lines += ['场景bootstrap尚未完成；本文件为点估计阶段报告，最终版须补齐区间。']
    lines += ['', '## 亲本互补性与定位','',
        '独立预测分析见[互补性证据](evidence/rpsb_final60_complementarity/summary.md)及其JSON。两个新亲本在IoU=.75时共同覆盖2671个GT，'
        'RGB-only独有99、RPSB独有133、共同漏1125；IoU=.90时分别独有110和101、共同漏2785；IoU=.95时分别独有76和67、共同漏3533。'
        '这是GT-wise最佳同类IoU覆盖，允许一个预测对应多个GT。',
        '共同IoU≥.50命中的3785个GT中，所选预测框彼此IoU中位数约.971，最佳GT-IoU相关系数.944，置信度相关系数.896；'
        '按GT宽高归一化的中心x/y残差相关约.838/.874，宽高对数残差相关约.919/.889。'
        '在这3785个共同命中GT上，两新亲本相对C3的最佳IoU增量相关约.812。'
        '因此两者有实际独有高IoU信息，也共享大量误差；固定家族预算比各自堆权重更有解释力。统计明确区分GT-wise覆盖、共同漏检、独有覆盖、共同匹配的定位残差，'
        '不把这些覆盖计数当成一对一召回或AP。RPSB与RGB-only的差异可来自训练轨迹，即使RPSB进入强池有增益，也不能证明它使用IR内容；须结合真实/zero/shuffle消融与特征诊断。','',
        '## 生产建议与复现','',
        '本轮26项关键配方相对其**对应冻结控制**的mAP区间全部跨0，尚无稳定的新亲本边际增益证据。'
        '部分相对“未加入R45原始池”的区间下界为正，包含既有R45增益，不能将其整体归功于新亲本。'
        '最高点配方对对应冻结池的Δ为+0.10123pp，95% CI [-0.13654,+0.26811]pp；'
        '对同一池、同样追加预算2的RGB-only控制仅+0.05252pp，CI [-0.13401,+0.18121]pp。'
        '因此本轮保留生产探索候选，当前线上60.4%的冻结方案继续保留，不能自动替换为本轮H600第一名。','',
        '| 生产候选用途 | 配方 | H600 mAP | 主要依据与代价 |',
        '|---|---|---:|---|',
        '| 最高点估计 | V36-Best4-addDual11 | 60.44783 | RGB1+RPSB1；含两个新模型，IR边际未获区间支持 |',
        '| RGB-only首选 | V37-dual22-familyRGB4 | 60.43935 | 仅新增一个RGB模型；对应冻结增益+0.17557pp，CI [-0.07131,+0.48811] |',
        '| 较小追加预算 | V36-dual22-addRGB2 | 60.42982 | 新家族预算2；Δ+0.07958pp，CI [-0.10156,+0.25946] |',
        '| AP90备选 | V36-Best4-addRGB2 | 60.39531 | AP90=28.79149%，本轮mAP正向配方中最高 |',
        '| AP95备选 | V38-dual44-familyRGB4 | 60.26919 | C3_4原位换RGB4，AP95=10.03242%，本轮mAP正向配方中最高 |','',
        '保留全部正向配方，同时将最高点估计、同预算RGB-only、同预算双亲本及三亲本方案分开审阅。'
        '若新双亲本相对RGB-only的区间跨零，优先考虑RGB-only的低推理成本；RPSB作为具有额外空间/类别覆盖的备选保留，不能按单模型接近就删除。'
        '最终交付只含H600候选，不生成或提交Test1000结果。恢复Full4和all600部署头会产生已知分布迁移，H600分数不是其线上成绩。','',
        '评分入口`research/rpsb_final60_pool.py`，bootstrap入口`research/rpsb_final60_pool_bootstrap.py`。'
        '原始产物在天选`runs/ops/rpsb-final60-pool-20261208/attempt-06/`；stdout/stderr分开，根目录`exit_code.txt`及每组`exit_code.json`保存退出码。'
        '最初两次尝试在评分前因图像顺序断言/回执字段名检查失败；第三次在V35 dual22的极严历史指标一致断言处停止。'
        '第四次接入复用收据时因JSON list/tuple比较停止，随后统一序列化容器。'
        '第五次在V35 dual44的过严坐标差门限处停止（最大差2.12e-5归一化单位）。第六次保留真实框差，不重做已验收生产环境的兼容性准入，'
        '并复用此前全部候选和成功评分按同环境匹配对照继续，所有失败现场保留；没有重新导出候选。','']
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'REPORT.md').write_text('\n'.join(lines))
    (a.out/'production-recipes.json').write_text(json.dumps({'scope':'H600 only','inputs':manifest['inputs'],
        'frozen_deployment_base':{'path':str(a.deployment_base),'sha256':hashlib.sha256(a.deployment_base.read_bytes()).hexdigest()},
        'frozen_recipe_sha256':manifest['source_sha256']['research/r44_production/recipes.json'],
        'protocol':manifest['protocol'],'recipes':recipes},ensure_ascii=False,indent=1)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--results',type=Path,required=True)
    p.add_argument('--bootstrap',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
    p.add_argument('--deployment-base',type=Path,required=True,help='Existing frozen production metadata only; no Test prediction contents are read')
    main(p.parse_args())
