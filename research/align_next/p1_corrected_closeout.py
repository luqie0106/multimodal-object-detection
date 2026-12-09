"""Archive the corrected probe and render its report after successful fitting."""
import hashlib,json,shutil,sys,time
from pathlib import Path
from collections import Counter
out=Path(sys.argv[1]);marker=out/'logs/chain.exit_code.txt'
while not marker.exists():
    import subprocess
    active=subprocess.run(['systemctl','--user','is-active','--quiet','mmd-query-ir-p1-corrected-20261209.service']).returncode==0
    if not active:
        time.sleep(5)
        if not marker.exists():raise RuntimeError('Corrected probe stopped without an exit receipt')
    time.sleep(10)
assert marker.read_text().strip()=='0'
x=json.loads((out/'results.json').read_text());complete=json.loads((out/'complete.json').read_text())
assert complete['exit_code']==0 and complete['results_sha256']==hashlib.sha256((out/'results.json').read_bytes()).hexdigest()
lines=['## 修正后的完整结果','', '| 条件 | 目标/背景 AUC | 1.0× 宏准确率 | 1.0× Macro F1 | 1.25× 宏准确率 | 1.5× 宏准确率 |','|---|---:|---:|---:|---:|---:|']
for name,label in [('rgb','RGB'),('ir','IR'),('rgb_real','RGB+IR Real'),('rgb_shuffle','RGB+IR Shuffle'),('rgb_zero','RGB+IR Zero'),('rgb_capacity_control','同容量 RGB ROI+global')]:
    vals=[x['fold_metrics']['object_vs_background']['metrics'][name]['roc_auc']]
    vals += [x['fold_metrics']['gt_classification_roi_1.0x']['metrics'][name][k] for k in ('macro_accuracy','macro_f1')]
    vals += [x['fold_metrics'][f'gt_classification_roi_{f}x']['metrics'][name]['macro_accuracy'] for f in ('1.25','1.5')]
    lines.append('| '+label+' | '+' | '.join(f'{100*v:.4f}%' for v in vals)+' |')
lines += ['','| 主任务：RGB+IR Real 减 | 分类宏准确率 Δ / 95% CI（pp） | 二分类 AUC Δ / 95% CI（pp） |','|---|---:|---:|']
for name,label in [('rgb','RGB'),('rgb_shuffle','Shuffle'),('rgb_zero','Zero'),('rgb_capacity_control','同容量 RGB')]:
    vals=[]
    for block,metric in [(x['contrasts']['gt_classification_roi_1.0x']['all_objects'],'macro_accuracy'),(x['contrasts']['object_vs_background'],'roc_auc')]:
        v=block['rgb_real_minus_'+name][metric];vals.append(f"{100*v['delta']:+.4f} [{100*v['ci95'][0]:+.4f}, {100*v['ci95'][1]:+.4f}]")
    lines.append('| '+label+' | '+' | '.join(vals)+' |')
f=x['fit_convergence'];d=x['decisions']
lines += ['',f"共 {f['fit_count']} 个固定折拟合，未收敛 {f['non_converged_count']} 个；主要分类／二分类收敛门分别为 {f['primary_class_fits_converged']}／{f['primary_binary_fits_converged']}。",f"预注册 P1 signal={d['p1_probe_signal']}，P2 increment gate={d['p2_increment_candidate']}。CI 跨零不作等价解释。"]
if d['p2_increment_candidate']:
    conclusion='修正后的冻结表示通过原条件增量门，值得审查向候选／检测任务迁移；这不自动证明需要更新 IR 表征，也不自动准入 LoRA 或生产训练。'
else:
    conclusion='修正版本仍未通过原条件增量门。结合完整 Corners 无收益，本次不自动启动 IR 顶部适配；若拟合全收敛，结论仅约束该冻结表示与线性读出。'
lines += ['',conclusion,'',f"本次修正 GPU 秒数为 {x['resources']['gpu_seconds_including_model_load_export_and_release']:.3f}，与旧 P1 累计 617 秒分开保留。CPU 拟合与统计耗时 {x['resources']['cpu_fit_and_bootstrap_seconds']:.3f} 秒。",'', '完整逐折模型、OOF 和特征仍保留 tx 新目录；小回执含全部指标、分层与收敛证据。']
delivery=out/'delivery';docs=delivery/'docs';evidence=docs/'evidence/p1_corrected_20261209';evidence.mkdir(parents=True,exist_ok=True)
for name in ('results.json','complete.json','admission.json','correction_protocol.json','feature_receipt.json'):
    shutil.copy2(out/name,evidence/name)
report=(out/'delivery-templates/report.md').read_text()+'\n\n'+'\n'.join(lines)+'\n'
(docs/'MMD_P1_confound_correction_20261209.md').write_text(report)
handoff=(out/'delivery-templates/handoff.md').read_text()+f'\n\n修正探针已完整结束，exit=0。{conclusion}\n详细数据见 `MMD_P1_confound_correction_20261209.md`。修正代码及结果目录不可覆盖。\n'
(docs/'MMD_EXECUTION_HANDOFF_20261209.md').write_text(handoff)
files={str(p.relative_to(delivery)):hashlib.sha256(p.read_bytes()).hexdigest() for p in docs.rglob('*') if p.is_file()}
(delivery/'complete.json').write_text(json.dumps({'status':'completed','exit_code':0,'files':files,'decision':conclusion},indent=2,ensure_ascii=False)+'\n')
print(json.dumps({'status':'completed','decision':conclusion},ensure_ascii=False))
