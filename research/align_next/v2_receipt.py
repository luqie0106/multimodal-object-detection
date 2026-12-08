"""Read and summarize existing v2 receipts on tx; no inference or re-scoring."""
import json
from pathlib import Path

root = Path('/home/luqie/projects/mmd')
base = root / 'runs/ops/rpsb-v2-20261208'
out = root / 'runs/research/align-handoff-20261208'
rows = []
for arm in ['C0', 'B0', 'B1', 'B2', 'B3', 'B4', 'B5', 'X1']:
    score = json.loads((base / arm / 'score/score.json').read_text())
    complete = json.loads((base / arm / 'train/complete.json').read_text())
    row = dict(arm=arm, exit_code=complete['exit_code'], updates=complete['updates'],
               variant=complete['variant'], archived=(base / arm / 'archive/archived.json').exists(),
               nms70={mode: 100 * score['metrics'][f'{arm}_{mode}/nms70']['mAP50-95']
                      for mode in ['real', 'off', 'zero_keepmask', 'shuffle_keepmask']
                      if f'{arm}_{mode}/nms70' in score['metrics']},
               pairs={k: v['mAP50-95'] for k, v in score['pairs'].items()
                      if k.endswith('/nms70')},
               hashes=score['bank_sha256'])
    rows.append(row)
doc = dict(scope='Existing H600 diagnostic receipts, no new scoring; AP in percent, differences in pp',
           status=json.loads((base / 'status.json').read_text()),
           combination=json.loads((base / 'state.json').read_text())['combination'], arms=rows)
(out / 'v2_final_receipt.json').write_text(json.dumps(doc, indent=2))
lines = ['# RPSB-v2 final receipts', '', 'Read from completed tx artifacts, without rerunning experiments. H600 NMS=0.7 mAP50–95 (%); diagnostic only.', '',
         '| Arm | Real | Off | Zero | Shuffle | exit / updates / archive |',
         '|---|---:|---:|---:|---:|---|']
for r in rows:
    m = r['nms70']
    vals = [f'{m[k]:.4f}' if k in m else '—' for k in ['real', 'off', 'zero_keepmask', 'shuffle_keepmask']]
    lines.append('| ' + r['arm'] + ' | ' + ' | '.join(vals) + f" | {r['exit_code']} / {r['updates']} / {r['archived']} |")
lines += ['', 'X1 actually ran `X-floor-softsign-softmax` (B3 gate + B4 offset), not the uniform-sampling component. B5 and X1 both completed training, export, scoring and archive. Pipeline exit 0 at 17:53:39 +0800.', '',
          'Within-arm real-versus-off/zero/shuffle confidence intervals and all original candidate hashes are retained in `v2_final_receipt.json`. Point-based component selection is historical; it does not establish a causal IR gain or formal long-training admission.']
(out / 'v2_final_receipt.md').write_text('\n'.join(lines) + '\n')
print('\n'.join(lines))
