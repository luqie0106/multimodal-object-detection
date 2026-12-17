from pathlib import Path
import sys,hashlib
p=Path(sys.argv[1])/'research/heterogeneous_kd/train.py'
old=p.read_bytes()
assert hashlib.sha256(old).hexdigest()=='4834657077cc9b14b1ae38dfc586b1143261cce26d3ee56133397a09adcc2ffc'
s=old.decode()
def replace(a,b):
 global s
 assert s.count(a)==1,(a,s.count(a))
 s=s.replace(a,b)
replace('                updates = []','                updates = []\n                early_kd = []')
replace('(batch_index % args.gradient_audit_every == 0 or args.mode == "admission")))','(batch_index % args.gradient_audit_every == 0 or args.mode == "admission"\n                                                  or (batch_index < 32 and batch_index % 8 == 0))))')
replace('                    global_update += 1\n                    if args.max_gpu_seconds','''                    global_update += 1
                    if batch_index < 32:
                        probes = [step_report[k]["kd_norm"] for k in
                                  ("box_head_gradient_pair", "score_head_gradient_pair") if step_report.get(k)]
                        if probes:
                            early_kd.append({"batch": batch_index+1, "norms": probes})
                    if args.mode == "train" and batch_index == 31:
                        early = {"teacher": SCHEDULES[args.schedule][epoch], "updates": 32,
                                 "global_update": global_update, "probes": early_kd,
                                 "matched": detail_counts["matched"], "geometry": detail_counts["geometry"],
                                 "responses": detail_counts["responses"],
                                 "passed": any(n > 0 for x in early_kd for n in x["norms"])}
                        write_json(run_dir / f"stage-{epoch+1}-kd32.json", early)
                        if not early["passed"]:
                            raise RuntimeError("first32 actual weighted KD gradient is zero on both sampled native heads")
                    if args.max_gpu_seconds''')
compile(s,str(p),'exec')
p.write_text(s)
