"""CPU-only deterministic closeout from completed Corners receipts; tx only."""
from __future__ import annotations
import argparse
import hashlib
import json
import shutil
import socket
import sys
from pathlib import Path


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1<<20), b''): h.update(block)
    return h.hexdigest()


def main(root, templates):
    assert sys.platform=='linux' and socket.gethostname()=='luqie-TX-linux'
    marker=root/'launcher-logs/phase2.exit_code.txt'
    assert marker.read_text().strip()=='0', 'Paired chain did not exit successfully'
    state=json.loads((root/'status.json').read_text())
    assert state['status']=='completed' and state['exit_code']==0
    import summarize
    summarize.main(root)
    x=json.loads((root/'summary.json').read_text())
    result=root/'delivery'
    result.mkdir(exist_ok=True)
    docs=result/'docs'; docs.mkdir(exist_ok=True)
    evidence=docs/'evidence/ir_corners_20261209'
    shutil.copytree(templates/'evidence',evidence,dirs_exist_ok=True)
    for arm in ('ir','rgb'):
        dst=evidence/'corners'/arm; dst.mkdir(parents=True,exist_ok=True)
        for source in (root/f'corners3000-{arm}/score').glob('*.json'): shutil.copy2(source,dst/source.name)
        shutil.copy2(root/f'corners3000-{arm}/train/complete.json',dst/'train_complete.json')
        shutil.copytree(root/f'corners3000-{arm}/archive',dst/'archive',dirs_exist_ok=True)
    for filename in ('summary.json','phase2_outcomes.json','phase2_decision.json','status.json'):
        shutil.copy2(root/filename,evidence/'corners'/filename)
    lines=['两臂均完成 3000 optimizer/EMA updates，四模式与三种分解均已评分、归档，控制器 exit=0。母体匹配身份和所有 Off 候选在两臂／三种分解间完全一致，除内容来源外训练配置一致。','',
      '| 预测分解 | 模式 | mAP50–95 | AP75 | AP90 | AP95 |','|---|---|---:|---:|---:|---:|']
    def metric(arm,family,mode):
        label=f'qcorner-{arm}'+('' if family=='full' else '-'+family)
        return x['scores'][f'{arm}/{family}']['metrics'][label+'_'+mode+'/nms70']
    for family,description in [('full','完整预测'),('score_only','固定框只换分数'),('box_only','固定分数只换框')]:
        for arm,mode,label in [('ir','off','Off'),('ir','real','IR Real'),('ir','zero_keepmask','IR Zero'),('ir','shuffle_keepmask','IR Shuffle'),('rgb','real','RGB Real')]:
            m=metric(arm,family,mode)
            lines.append('| '+description+' | '+label+' | '+' | '.join(f'{100*m[k]:.5f}%' for k in ('mAP50-95','AP75','AP90','AP95'))+' |')
    lines += ['', '| 分解及对照：IR Real 减 | mAP Δ / 95% CI | AP75 Δ / 95% CI | AP90 Δ / 95% CI | AP95 Δ / 95% CI |','|---|---:|---:|---:|---:|']
    pairs={}
    for family,description in [('full','完整'),('score_only','只换分数'),('box_only','只换框')]:
        irtag='qcorner-ir'+('' if family=='full' else '-'+family)
        rgbtag='qcorner-rgb'+('' if family=='full' else '-'+family)
        for control in ('off','zero_keepmask','shuffle_keepmask','rgb'):
            if control=='rgb':
                raw=x['scores']['rgb/'+family]['pairs'][rgbtag+'_real-ir_real/nms70']
                row={k:{'delta_pp':-v['delta_pp'],'ci95_pp':[-v['ci95_pp'][1],-v['ci95_pp'][0]]} for k,v in raw.items()}
            else: row=x['scores']['ir/'+family]['pairs'][irtag+'_real-'+irtag+'_'+control+'/nms70']
            pairs[family+'/'+control]=row
            cells=[f"{row[k]['delta_pp']:+.4f} [{row[k]['ci95_pp'][0]:+.4f}, {row[k]['ci95_pp'][1]:+.4f}]" for k in ('mAP50-95','AP75','AP90','AP95')]
            lines.append('| '+description+' / '+control+' | '+' | '.join(cells)+' |')
    lines += ['','以上单位均为百分点；AP 区间沿用固定 600 次 scene bootstrap，是本次机制筛选的描述性区间。','',
              '| 四边误差（1024 输入像素） | 左 | 上 | 右 | 下 |','|---|---:|---:|---:|---:|']
    for arm,mode,label in [('ir','off','Off MAE'),('ir','real','IR Real MAE'),('ir','zero_keepmask','IR Zero MAE'),('ir','shuffle_keepmask','IR Shuffle MAE'),('rgb','real','RGB Real MAE')]:
        vals=x['arms'][arm]['modes'][mode]['mean_abs_error_ltrb_px1024']
        lines.append('| '+label+' | '+' | '.join(f'{v:.5f}' for v in vals)+' |')
    for arm in ('ir','rgb'):
        vals=x['arms'][arm]['modes']['real']['delta_rms_ltrb_px1024']
        lines.append('| '+arm.upper()+' Real 残差 RMS | '+' | '.join(f'{v:.5f}' for v in vals)+' |')
    lines += ['','| IR Real 减对照的四边 MAE / 95% CI（越低越好） | 左 | 上 | 右 | 下 |','|---|---:|---:|---:|---:|']
    for name,row in x['contrasts'].items():
        cells=[f'{v:+.5f} [{ci[0]:+.5f}, {ci[1]:+.5f}]' for v,ci in zip(row['mean_abs_edge_error_delta_ltrb_px1024'],row['ci95_ltrb_px1024'])]
        lines.append('| '+name+' | '+' | '.join(cells)+' |')
    passes=all(pairs['box_only/'+control]['mAP50-95']['delta_pp']>0 and any(pairs['box_only/'+control][k]['delta_pp']>0 for k in ('AP90','AP95')) for control in ('off','zero_keepmask','shuffle_keepmask','rgb'))
    if not passes:
        conclusion='当前 Corners 配方没有在 Off、负控制和同容量 RGB 全部对照上建立一致的高 IoU 定位增量，因此不晋级长训或生产融合。只换框分解和固定匹配四边统计共同用于解释，不能因某个 AP 阈值单独改善就宣布有效。'
    else:
        conclusion='只换框的点估计通过全部指定对照，但仍需结合所列区间和母体见过验证标签的限制审查；本执行合同没有自动批准长训或生产替换。'
    lines += ['',conclusion,'','P1 主要分类拟合未收敛且原 ROI 坐标协议存在偏移，不能把当前结果视为 IR 表征不足的充分证据。本轮不自动启动顶部 LoRA；P2 仍因原 P1 增量门未通过而不执行。']
    report=(templates/'report.md').read_text()
    report=report.replace('待 IR／RGB 两臂及三种分解评分全部结束后填入。','\n'.join(lines))
    report=report.replace('正式报告在所有结果核验后归档至个人 `origin/main` 的 `docs/`。','正式报告及小回执由独立收尾任务归档并推送至个人 `origin/main` 的 `docs/`；推送结果以交接文档所列 publisher receipt 为准。')
    report_path=docs/'MMD_IR_semantic_and_corners_20261209.md'; report_path.write_text(report)
    decision={'corners_consistent_point_increment':passes,'corners_conclusion':conclusion,'p2':'not_run_preregistered_p1_gate_false','lora':'not_run_insufficient_clean_representation_evidence','no_new_training_started':True}
    (evidence/'final_decision.json').write_text(json.dumps(decision,indent=2,ensure_ascii=False)+'\n')
    handoff=(templates/'handoff.md').read_text().replace('<!-- AUTO_STATUS -->','两臂 Corners、P1 和旧 Sidecar 诊断均已完成；tx 收尾校验通过。'+conclusion)
    (docs/'MMD_EXECUTION_HANDOFF_20261209.md').write_text(handoff)
    files={str(p.relative_to(result)):digest(p) for p in sorted(docs.rglob('*')) if p.is_file()}
    (result/'complete.json').write_text(json.dumps({'status':'completed','exit_code':0,'files':files,'decision':decision,'report':str(report_path),'script_sha256':digest(Path(__file__))},indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({'status':'completed','report':str(report_path),'files':len(files)}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--templates',type=Path,required=True)
    a=p.parse_args();main(a.root,a.templates)
