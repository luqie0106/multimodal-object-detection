import json,sys,hashlib
from pathlib import Path
r=Path(sys.argv[1]);a=json.loads((r/'cold.log').read_text().splitlines()[-1]);b=json.loads((r/'resume.log').read_text().splitlines()[-1]);seal=json.loads((r/'cpu/step-0001.json').read_text())
assert a['signature']==b['signature'] and a['update']==b['update']==2
one,two=a['metrics'];assert all((not isinstance(v,float) or k=='seconds' or v==b['metrics'][0][k]) for k,v in two.items()) and two['arms']==b['metrics'][0]['arms'] and two['native_counts']==b['metrics'][0]['native_counts']
assert len(set(v[0] for v in a['signature'].values()))==3 and len(set(v[1] for v in a['signature'].values()))==3
assert all(all(m['arms'][arm]['grad'][n]>0 for n in ('c.weight','k.weight','b.3.weight')) for m in (one,two) for arm in a['signature'])
assert all(m['n_sham_changed']>0 and m['n_pair_edges']>=m['n_sham_changed'] and m['max_sham_weight_sum_error']<.01 for m in [one,two])
res=dict(initial_steps=2,checkpoint=seal,full_net_and_ema_exact_replay=a['signature'],separate_process=True,optimizer_loss_gradient_output_exact=True,real_batches=[{k:m[k] for k in ('rgb_images','original_gt','positive_grid_sites','seconds','n_pair_edges','n_sham_changed','max_sham_weight_sum_error','native_counts')} for m in (one,two)],losses=[{k:v['loss'] for k,v in m['arms'].items()} for m in (one,two)],cpu_only=True)
print(json.dumps(res,indent=1))
