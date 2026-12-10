"""Verify saved scores and emit the compact delivery; no numerical search."""
import argparse,json,sys
from pathlib import Path

def main(a):
    root=a.root.resolve();sys.path.insert(0,str(root))
    import r15_score as P
    from research.rpsb_final60_pool import sha,write,CTX
    from research.r45 import evaluate as Ev
    results=P.read(a.results/'summary.json');plan=P.read(a.results/'plan.json')
    assert P.read(a.results/'complete.json')['exit_code']==0
    stability=P.read(a.results.parent/'stability/result.json')
    recipe,_=Ev.frozen_assets(root);spec=P.read(root/'mmd_r38_r39_v16.json');records,_=Ev.source_records(root,spec)
    old=root/'runs/ops/rpsb-final60-pool-20261208/attempt-06/results/manifest.json';oldm=P.read(old)
    assert sha(old)==plan['old_manifest_sha256']
    deployment=P.read(a.deployment)
    for v,d in deployment['versions'].items():Ev.checked(root,d['head'])
    for k,r in results.items():assert r['exit_code']==0 and sha(a.results/k/'predictions.json.gz')==r['prediction_sha256']
    choices=[]
    for pair in stability['pairs']:
        name=pair.split(' vs ')[0];r=results[name]
        if r['delta_pp']['mAP50-95']>0:choices.append((name,r))
    choices.sort(key=lambda x:-x[1]['metrics']['mAP50-95'])
    recipes=[]
    for name,r in choices:
        j=r['job'];v=j['version'];ctx,method=CTX[v];cfg=recipe['contexts'][ctx]
        streams=[{'name':x['name'],'weight':float(x['weight']),'source':x} for x in records]
        for n,w in cfg['additions'].items():
            if n=='C3' and j['replace_c3']:
                streams.extend({'name':n,'weight':w,'source':oldm['inputs'].get(n,{'sha256':plan['ecdet_raw_sha256']})} for n,w in j['family'])
            else:streams.append({'name':n,'weight':float(w),'source':oldm['inputs'][n]})
        streams.extend({'name':n,'weight':w,'source':oldm['inputs'][n]} for n,w in j['r45'])
        if not j['replace_c3']:
            streams.extend({'name':n,'weight':w,'source':oldm['inputs'].get(n,{'path':'runs/research/ecdet_x_migration_20261209/formal-final-20261209a/final_export/final_ema_h600_raw_top300.json','sha256':plan['ecdet_raw_sha256']})} for n,w in j['family'])
        assert abs(sum(s['weight'] for s in streams)-r['wbf_total_weight'])<1e-9
        recipes.append({'id':name,'job':j,'h600_stream_order':streams,'h600_total_weight':r['wbf_total_weight'],
            'metrics':r['metrics'],'delta_pp':r['delta_pp'],'stability':stability['pairs'][name+' vs '+j['baseline']],
            'h600_head_sha256':r['head_sha256'],'deployment_head':deployment['versions'][v]['head'],
            'restored_full_parent':deployment['full_parent'],'production_total_weight':r['wbf_total_weight']+4,
            'production_rule':'restore original Full4 in original base slot, then append frozen context members and declared additions in recorded order; use frozen all600 deployment head',
            'ecdet_input':'existing raw Top300 -> confidence>=.001 -> class-aware NMS70, no Top100 cap before WBF',
            'wbf':{'iou':.75,'tau':j['tau'],'conf_type':'avg'},'final_postprocess':'existing make_pool/rerank_pool, quality NMS90, Top100',
            'prediction_sha256':r['prediction_sha256'],'production_status':'H600 candidate only; Test1000 inference and submission NOT RUN'})
    a.out.mkdir(parents=True,exist_ok=True)
    write(a.out/'results.json',results);write(a.out/'plan.json',plan);write(a.out/'stability.json',stability)
    write(a.out/'production-recipes.json',{'recipes':recipes,'deployment_source_sha256':sha(a.deployment),'h600_source_manifest':oldm,
        'scope':'H600 no-Full proxies only; no weights fitted and no Test1000 reads; descriptive post-selection intervals'})
    online={'P2':'V38-dual22-control','P3':'V36-Final4-control','P4':'V36-Best4-control','P13':'V38-dual44-control','P23':'V35-tau05-control'}
    lines=['# ECDet-X 冻结强池融合结案（2026-12-10）','','本轮仅使用现有H600候选，在天选进行CPU融合和评分。无训练、新推理、Test1000读取、提交或质量头重拟合。',
        '',f"完成{len(plan['screen_baselines'])}个上下文的同权重ECDet2筛查；再按预声明规则细化前两条正向路线，全部结果{len(results)}组（含复用对照）。",'',
        '## 当前决策','']
    if choices:
        name,r=choices[0];ci=stability['pairs'][name+' vs '+r['job']['baseline']]['mAP50-95']['ci95_pp']
        lines += [f"最高交付候选 `{name}`：H600 {100*r['metrics']['mAP50-95']:.6f}%，相对匹配冻结池 {r['delta_pp']['mAP50-95']:+.6f}pp，选择后场景配对95%区间 [{ci[0]:+.6f}, {ci[1]:+.6f}]pp。",'']
    else:lines+=['全部合理筛查未获得正向信号，不扩大搜索；ECDet暂不进入生产池。','']
    lines += ['当前线上60.4%对应五条已经生产的冻结配方，而非唯一V36。下表逐一覆盖其无Full H600合法代理；生产包含Full4和all600头，本轮代理排除Full、使用冻结OOF头。线上60.4%仅用于识别既有配方，不用于本轮参数筛选。','',
        '| 线上配方 | H600代理 | 基线mAP % | +ECDet2 mAP % | Δpp |','|---|---|---:|---:|---:|']
    for p,b in online.items():
        r=results[b+'-ECDet2'];lines.append(f"| {p} | {b} | {100*results[b]['metrics']['mAP50-95']:.6f} | {100*r['metrics']['mAP50-95']:.6f} | {r['delta_pp']['mAP50-95']:+.6f} |")
    lines+=['','## 同权重筛查与有限细化','','Δ均相对同一上下文、同一环境的匹配冻结对照，单位pp。各AP列为绝对百分数；AP差值保存在机器结果中。','','| 配方 | 基线mAP | mAP | ΔmAP | AP75 | ΔAP75 | AP90 | ΔAP90 | AP95 | ΔAP95 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k,r in results.items():
        if r['delta_pp'] is None:continue
        m=r['metrics'];d=r['delta_pp'];b=results[r['job']['baseline']]['metrics']
        vals=[f'{100*b["mAP50-95"]:.5f}',f'{100*m["mAP50-95"]:.5f}',f'{d["mAP50-95"]:+.5f}']
        for metric in ('AP75','AP90','AP95'):vals += [f'{100*m[metric]:.5f}',f'{d[metric]:+.5f}']
        lines.append('| '+k+' | '+' | '.join(vals)+' |')
    lines+=['','## 稳定性与候选','','600次配对场景bootstrap，seed=20261207；同场景整体重采样。每个预测的快速AP均逐IoU与统一评分器核对<1e-9。H600已用于历史Best、配方选择和本轮排序，区间为选择后的描述性区间，未做多重比较修正。','','| 候选 | ΔmAP pp | 95%区间 pp | 五fold各自ΔmAP pp |','|---|---:|---|---|']
    for pair,s in stability['pairs'].items():
        m=s['mAP50-95'];lo,hi=m['ci95_pp'];lines.append(f"| {pair} | {m['delta_pp']:+.5f} | [{lo:+.5f}, {hi:+.5f}] | "+', '.join(f'{v:+.4f}' for v in s['fold_delta_mAP_pp'])+' |')
    lines+=['','可供后续生产验证的少量候选见[完整配方](evidence/ecdet_fusion_20261210/production-recipes.json)。记录实际成员顺序、权重、来源SHA、OOF及部署头、Full恢复规则；本次未生成生产预测。权重1/2/4邻域、NMS100对照及等预算替换均保留，不用单一峰值掩盖邻域退化。',
        '','## 复用、协议和证据边界','','先读并复用 `work/r45-joint-production` 的22组联合研究、30条冻结配方，以及已完成的Final60联合评估。15条基线由既有完整预测及SHA复用，每条对照在相同执行函数中精确重放固定8图；没有重算旧研究矩阵。',
        '','ECDet接入仅改变候选成员：raw Top300经既有confidence .001和类内NMS70后进入WBF（不先截Top100）；其他流、WBF IoU .75、avg置信度、已有tau、native C4/Best预算缩放、固定OOF质量头、质量NMS90和最终Top100全部保留。小型NMS100对照只改变ECDet候选截断。历史输入中的退化框仍由既有WBF处理并记录warning，未清洗或修改冻结资产。',
        '','H600代理及Best存在历史选择偏差，恢复Full和all600头后有分布变化。本轮H600提升不能等同线上提升；本轮不据此自动替换线上生产池。训练结案见[独立报告](MMD_ECDet_X_closeout_20261210.md)。',
        '','## 复现与资产','','天选工作目录：`/home/luqie/projects/mmd`；本轮资产：`runs/ops/ecdet-closeout-fusion-20261210/`。完整结果和候选gzip只留天选；Git保存脚本、配置、指标和SHA回执。','',
        '```bash','cd /home/luqie/projects/mmd',
        'runs/ops/r45-production-20261207/prodenv/bin/python -B runs/ops/ecdet-closeout-fusion-20261210/source/run.py --root "$PWD" --out "$PWD/runs/ops/ecdet-closeout-fusion-20261210/results" --workers 2',
        'runs/ops/r45-production-20261207/prodenv/bin/python -B runs/ops/ecdet-closeout-fusion-20261210/source/stability.py --root "$PWD" --results "$PWD/runs/ops/ecdet-closeout-fusion-20261210/results"','```','',
        '上述命令支持复用已完成结果并校验SHA；不需重新运行已完成计算。源文件hash、执行环境和筛查门槛见[计划](evidence/ecdet_fusion_20261210/plan.json)，完整绝对成绩和边际差见[结果](evidence/ecdet_fusion_20261210/results.json)，区间见[稳定性回执](evidence/ecdet_fusion_20261210/stability.json)。']
    (a.out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    write(a.out/'receipt.json',{'exit_code':0,'groups':len(results),'candidates':len(recipes),'source_sha256':{str(p):sha(p) for p in (a.results/'plan.json',a.results/'summary.json',a.results/'complete.json',a.results.parent/'stability/result.json')},'scope':'CPU H600 only; no new inference or training; no Test1000 reads'})
    print([(n,100*r['metrics']['mAP50-95'],r['delta_pp']['mAP50-95']) for n,r in choices])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--results',type=Path,required=True);p.add_argument('--deployment',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
