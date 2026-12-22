"""Public aggregate summary; no native candidates or GT."""
import sys,json
q=json.load(open(sys.argv[1]))
for k in ('n_initial_rows','n_scored_common_valid','native_invalid_counts','no_matched_S','n_gt'):print(k,q.get(k))
for k,a in q['official'].items():print(k,'mAP%',100*a['mAP50-95'])
for t,x in q['by_iou'].items():
 print(t,x['eligible']['n'],[(k,d['matched']['n'],d['old_absent_match']['n'],d['T_strict_gain_vs']['n'],d['T_strict_loss_vs']['n'],d['T_gain_vs']['n'],d['gain_vs_T']['n'])for k,d in x['arms'].items()],x['T_strict_not_O_or_S'])
