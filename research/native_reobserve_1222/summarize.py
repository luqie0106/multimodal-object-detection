"""Render only the public scored aggregate; no access to labels/private rows."""
import json,sys
from pathlib import Path
v=json.load(open(sys.argv[1]));z=v['cohorts'];print({k:v[k]for k in ['n_gt','requests','requests_hires','request_classes','exact_ZK','exact_R29','distinct_physical_forwards']})
for a in 'FTDS':
 q=v['ranked'][a];print(a,round(q['official']['mAP50-95']*100,5),q['rows'],q['images_with_rows'],[(t,z[t][a]['actual']['n'],z[t][a]['hit_on_anyold_missing']['n'],z[t][a]['hit_also_missing_in_whole_donor']['n'],z[t][a]['T_gained']['n'],z[t][a]['T_lost']['n']) for t in ('0.5','0.75','0.85','0.9','0.95')])
for t in z:print(t,z[t]['n_anyold_missing'], z[t]['old_missing_in_requested_cls_cell'],z[t]['T_not_FSD_and_missing_all_old_and_full_donor'])
