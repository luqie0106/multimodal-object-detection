"""Generate exact and auditable, isolated MTPD restore sources from SHA-pinned originals."""
import argparse
import ast
import hashlib
import json
from pathlib import Path

TRAIN_OLD='6b4dcc0e8d7c57cf8e03eba6fdd608020da2d8e63e49a64736c565d7fa6a2be9'
POOL_OLD='b6b80ddfb9e629f442cc7533cb5747323ae140f4c907b6a07fe09ca857f2785a'
OLD_LAST='91a1061799b22d4c36eaf16cdbf70acba4478d37420e63a883cc8042b6250ea7'
OLD_ID='6bdf1823cdf7c3299939fa5f36c8201d538890403e6ff8ce0e8008a5c1edbf04'
ORDER='4ae233da8035a38cc42fd20a3ad2b3c5762f03b60f400fd598ac9edee4eb0da2'
ROOT=Path.cwd()
REL='research/heterogeneous_kd/train.py'

def hashb(b):return hashlib.sha256(b).hexdigest()
def changed(text,old,new):
    if text.count(old)!=1:raise ValueError('unexpected source match count: '+repr(old))
    return text.replace(old,new)

def prepare_train(text):
    text=changed(text, 'def run(args) -> dict:\n', f'''def validate_ee_boundary(args, run_dir):
    permit = Path(os.environ["MMD_MTPD_EE_PERMIT"]).resolve(strict=True)
    if sha(permit) != os.environ["MMD_MTPD_EE_PERMIT_SHA"]:
        raise ValueError("Recovery permit SHA mismatch")
    p = json.loads(permit.read_text())
    root = args.root.resolve(strict=True)
    hsrc = root / "runs/research/mtpd-native-20261217a/source"
    hrun = root / "runs/research/mtpd-native-20261217a-recovery/formal/EE"
    if (args.mode, args.arm, args.schedule, args.epochs, args.seed, args.device, args.max_batches_per_epoch,
            args.stop_after_epoch, args.verify_gradient_rejection, args.skip_export) != (
                "train", "kd", "EE", 2, 20261209, "cuda", None, None, False, True):
        raise ValueError("Only exact EE epoch boundary is authorized")
    if (p["old_source_sha256"], p["old_checkpoint_sha256"], p["old_identity_sha256"],
            p["epoch_start"], p["global_update"]) != ("{TRAIN_OLD}","{OLD_LAST}","{OLD_ID}",1,700):
        raise ValueError("Recovery provenance differs from the only approved boundary")
    if (sha(hsrc / "{REL}") != p["old_source_sha256"] or
            sha(Path(__file__)) != p["new_source_sha256"] or
            sha(hrun / "identity.json") != p["old_identity_sha256"] or
            (run_dir / "last.pth").resolve(strict=True) != (hrun / "last.pth").resolve(strict=True) or
            sha(run_dir / "last.pth") != p["old_checkpoint_sha256"]):
        raise ValueError("Historical checkpoint / original or executing source SHA mismatch")
    old = json.loads((hrun / "identity.json").read_text())
    if (old["source"]["code_checkout"] != str(hsrc) or
            old["source"]["sources"]["{REL}"] != p["old_source_sha256"] or
            old["teacher_schedule"] != ["ECDet","ECDet"] or
            old["data"]["image_order_sha256"] != "{ORDER}"):
        raise ValueError("Unexpected historical data or source identity")
    return p,old


def ee_identity_pair(saved, current, pair):
    from copy import deepcopy
    p, historical = pair
    canonical=lambda doc:json.dumps(doc,sort_keys=True,separators=(",",":"),allow_nan=False)
    if canonical(saved) != canonical(historical):
        raise ValueError("Checkpoint identity differs from frozen historical receipt")
    expected = deepcopy(historical)
    expected["source"]["code_checkout"] = str(CODE_ROOT)
    expected["source"]["sources"]["{REL}"] = p["new_source_sha256"]
    if canonical(current) != canonical(expected):
        raise ValueError("Recovery changes more than the two explicitly approved source fields")


def run(args) -> dict:
''')
    text=changed(text, '    if args.resume or args.arm != "kd" or args.stop_after_epoch or args.verify_gradient_rejection:\n',
                            '    pair = validate_ee_boundary(args, run_dir) if args.resume else None\n'
                            '    if not args.resume or args.arm != "kd" or args.stop_after_epoch or args.verify_gradient_rejection:\n')
    text=changed(text, '''            if state.get("identity") != identity:
                raise ValueError("Resume identity differs from source/config/student/cache/arm")
''','''            ee_identity_pair(state.get("identity"), identity, pair)
            if (state.get("next_epoch"), state.get("global_update"), state.get("ema_updates")) != (1, 700, 700):
                raise ValueError("Not the only permitted checkpoint cursor")
''')
    text=changed(text, '''                       "rng_restored_at_pre_forward_boundary": True, "checkpoint_sha256": sha(run_dir / "last.pth")})
''','''                       "rng_restored_at_pre_forward_boundary": True, "checkpoint_sha256": sha(run_dir / "last.pth"),
                       "frozen_execution": pair[0], "peer_initial_digest": initial_digest,
                       "saved_identity": pair[1], "current_identity": identity,
                       "actual_teacher_schedule": identity["teacher_schedule"], "data": identity["data"]})
''')
    text=changed(text, '''    if peak > int(6.5 * 2**30) or mem["MemAvailable:"] < 6 * 1024 * 1024 or avg10 > 1.0:
        raise RuntimeError(f"training resource stop: reserved_peak={peak}, available_kib={mem['MemAvailable:']}, PSI={avg10}")
''','''    if peak > int(6.5 * 2**30):
        raise RuntimeError(f"CUDA reserved peak exceeds original 6.5 GiB: {peak}")
    if mem["MemAvailable:"] >= 6 * 1024 * 1024 and avg10 <= 1.0:
        return
    if "MMD_MTPD_EE_PERMIT" not in os.environ:
        raise RuntimeError(f"training resource stop: reserved_peak={peak}, available_kib={mem['MemAvailable:']}, PSI={avg10}")
    start = time.monotonic()
    print(json.dumps(dict(event="EE_HOLD", available_kib=mem["MemAvailable:"], psi_some_avg10=avg10)), flush=True)
    while time.monotonic()-start < 16:
        if mem["MemAvailable:"] < 2 * 1024 * 1024:
            break
        time.sleep(0.5)
        mem = {row.split()[0]: int(row.split()[1]) for row in Path("/proc/meminfo").read_text().splitlines()
               if row.startswith("MemAvailable:")}
        row = next(line for line in Path("/proc/pressure/memory").read_text().splitlines() if line.startswith("some "))
        avg10 = float(next(t.split("=")[1] for t in row.split() if t.startswith("avg10=")))
        if mem["MemAvailable:"] >= 6 * 1024 * 1024 and avg10 <= 1.0:
            print(json.dumps(dict(event="EE_RESUME_HOST_STABLE", elapsed=time.monotonic()-start,
                                 available_kib=mem["MemAvailable:"], psi_some_avg10=avg10)), flush=True)
            return
    raise RuntimeError(f"EE sustained/emergency host guard: available_kib={mem['MemAvailable:']}, PSI={avg10}")
''')
    return text

def prepare_pool(text):
    text=changed(text, "def main(a):\n", """_MOTHER = {}
def main(a):
""")
    text=changed(text, '''        mother=dict(C.predict((s,copy.deepcopy(job))) for s in stems);mother_m=E.metrics(truth,mother)
''','''        # Same process, same bound inputs; the mother's pure prediction never references Replacement.
        # A complete live mother run appears once for each pool key; record its identity on every arm.
        import importlib.metadata
        iddoc=dict(fixed_pool_input_source_sha256=a.original_pool_sha, live_pool_source_sha256=sha(__file__),
                    backend_source_sha256=oldm['source_sha256'], old_manifest_sha256=sha(old/'manifest.json'),
                    scorer_files=[sha(E.__file__),sha(root/'e05_competition_eval.py')], actual_predict_source=sha(C.__file__),
                    spec_sha=sha(root/'mmd_r38_r39_v16.json'), baseline_sha=sha(baseline_path),
                    image_order=hashlib.sha256("\\n".join(stems).encode()).hexdigest(), job=copy.deepcopy(job), name=name,
                    truth=spec['truth'],dims=spec['dimensions'],folds=spec['folds'],
                    manifest=spec['manifest'], streams=records,native=oldm['inputs'],
                    heads=[r['sha256'] for r in spec['heads']], parent_ecdet_sha256=sha(ep),
                    python=sys.version,env={m:importlib.metadata.version(m) for m in ('numpy','joblib','scikit-learn','ensemble-boxes')})
        mother_sha=hashlib.sha256(json.dumps(iddoc,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        if name not in _MOTHER:
            mother=dict(C.predict((s,copy.deepcopy(job))) for s in stems)
            mother_m=E.metrics(truth,mother)
            from e05_competition_eval import score_competition
            eid=hashlib.sha256()
            for s in stems:
                eid.update(json.dumps([s,[(b.category,*b.xywh,b.confidence) for b in mother[s]]],
                                      separators=(',',':'),allow_nan=False).encode())
            _MOTHER[name]=(mother_sha,mother_m,eid.hexdigest())
            del mother
        else:
            if _MOTHER[name][0]!=mother_sha:
                raise ValueError('Mother inputs drifted during common process')
        _,mother_m,mother_prediction_sha=_MOTHER[name]
''')
    text=changed(text, '''             'prediction_sha256':sha(a.out/f'{name}.json.gz'),'baseline_sha256':rec['prediction_sha256'],'seconds':time.monotonic()-t,
''','''             'prediction_sha256':sha(a.out/f'{name}.json.gz'),'baseline_sha256':rec['prediction_sha256'],'seconds':time.monotonic()-t,
             'live_mother_identity_sha256':mother_sha,'live_mother_complete_identity':iddoc,
             'live_mother_original_order_prediction_sha256':mother_prediction_sha,
''')
    # Retain original full scoring entry; runner calls main on three frozen arms in the same process.
    return text

def write(path,text):
    ast.parse(text)
    with path.open('x') as f:f.write(text)
    return hashb(path.read_bytes())

def main():
    p=argparse.ArgumentParser();p.add_argument('--original',type=Path,required=True)
    p.add_argument('--isolated',type=Path,required=True);p.add_argument('--permit',type=Path,required=True)
    a=p.parse_args()
    o=a.original/'research/heterogeneous_kd';n=a.isolated/'research/heterogeneous_kd'
    if o.resolve(strict=True)==n.resolve(strict=True):raise ValueError('historical path may not change')
    t=(o/'train.py').read_bytes();q=(o/'fixed_pool.py').read_bytes()
    if hashb(t)!=TRAIN_OLD or hashb(q)!=POOL_OLD:raise ValueError('frozen old bytes differ')
    for path in (n/'train.py',n/'fixed_pool.py',a.permit):
        if path.exists():raise FileExistsError(path)
    tnew=write(n/'train.py',prepare_train(t.decode()))
    qnew=write(n/'fixed_pool.py',prepare_pool(q.decode()))
    out=dict(old_source_sha256=TRAIN_OLD,new_source_sha256=tnew,old_pool_sha256=POOL_OLD,new_pool_sha256=qnew,
             old_checkpoint_sha256=OLD_LAST,old_identity_sha256=OLD_ID,epoch_start=1,global_update=700)
    with a.permit.open('x') as f:json.dump(out,f,sort_keys=True,indent=2);f.write('\n')
    print(json.dumps(out,sort_keys=True))

if __name__=='__main__':main()
