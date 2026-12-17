"""Derive a new progressive recipe from the pinned native December trainer."""
from pathlib import Path
import hashlib,sys
p=Path(sys.argv[1])/'research/heterogeneous_kd'
def patch(f, expected, replacements):
 f=p/f;b=f.read_bytes();assert hashlib.sha256(b).hexdigest()==expected,f
 s=b.decode()
 for a,v in replacements:
  assert s.count(a)==1,(f,a,s.count(a))
  s=s.replace(a,v)
 compile(s,str(f),'exec')
 f.write_text(s)
patch('response.py','7e39deadb032a996cbe5fad31322cc49578c32b7dbd995bd027fe0a68835db4a',[
 ('def build_targets(gt_boxes, gt_labels, teachers, *, min_iou=.5, consensus_iou=.7):','''def build_targets(gt_boxes, gt_labels, teachers, *, min_iou=.5, consensus_iou=.7, progressive=False):
    if progressive and len(teachers) != 1:
        raise ValueError("MTPD accepts precisely one teacher per update")'''),
 ('if len(members) < 2:', 'if len(members) < (1 if progressive else 2):'),
 ('target = boxes.mean(0)','target = members[0][0] if progressive else boxes.mean(0)'),
 ('probs = torch.stack([m[1] for m in members]).mean(0)','probs = members[0][1] if progressive else torch.stack([m[1] for m in members]).mean(0)'),
 ])
patch('train.py','4c0021693b0f0ef5c389ab9ea7290f959293ac4017691de65f1740393c7ec44f',[
 ('SCHEMA = "mmd-heterogeneous-kd-formal-train-v1"','''SCHEMA = "mmd-mtpd-sequential-native-v1"
SCHEDULES = {"CE": ("C4","ECDet"), "EC": ("ECDet","C4"), "EE": ("ECDet","ECDet")}
MANIFESTS = {"C4": "8393077b51b5c0b9ed10068b858ec0e554c2f1292c01ce750041e301a47628a7",
             "ECDet": "44a0acbf455bf03ac815994e9768461733b4ce12bd9c0f6e88f4ba3355b7f3e7"}
PROVENANCE_RECEIPT = "e937ff2ab016480ff766159004995899ef2a15f09855cc00a86c2d5ee6b0bfb1"'''),
 ('teachers = build_targets(gt, labels, rows)','teachers = build_targets(gt, labels, rows, progressive=True)'),
 ('if args.epochs != 3:\n            raise ValueError("the frozen first screen is exactly 3 epochs; longer training needs a new contract")','if args.epochs != 2 or not args.skip_export:\n            raise ValueError("MTPD requires two full 700-step stages; use a separate export process")'),
 ('root = args.root.resolve(strict=True)\n    run_dir = args.run.resolve()','''root = args.root.resolve(strict=True)
    run_dir = args.run.resolve()
    if args.resume or args.arm != "kd" or args.stop_after_epoch or args.verify_gradient_rejection:
        raise ValueError("Fresh paired MTPD entry only; teacher switch is in-process, no resume or optimizer restart")
    if args.epochs != 2:
        raise ValueError("Use the complete two-stage route")'''),
 ('''            if args.mode == "train" or args.coverage_receipt:
                cache_receipt_gate(args.coverage_receipt, caches, cache_manifest_paths, N.TRAIN_JSON_SHA)
                coverage_receipt_sha = sha(args.coverage_receipt)''','''            assert {cache.teacher_id: sha(path) for cache,path in zip(caches,cache_manifest_paths)} == MANIFESTS
            assert args.coverage_receipt is not None and sha(args.coverage_receipt) == PROVENANCE_RECEIPT
            original = json.loads(args.coverage_receipt.read_text())
            assert original["coverage_passed"] and original["dataset_sha256"] == N.TRAIN_JSON_SHA
            assert original["cache_manifest_sha256"] == MANIFESTS
            coverage_receipt_sha = sha(args.coverage_receipt)
            # Historical pass binds data, not the new single-teacher coverage rule.
            active_cache = {cache.teacher_id: cache for cache in caches}'''),
 ('"annotation_sha256": sha(N.TRAIN_JSON), "class_order": CLASSES,','"annotation_sha256": sha(N.TRAIN_JSON), "class_order": CLASSES, "teacher_schedule": SCHEDULES[args.schedule],'),
 ('''        if args.mode == "train" and args.arm == "kd":
            if not args.control_run or not args.control_pool_receipt:
                raise ValueError("KD formal screen requires completed ordinary control and both fixed-pool receipts")
            control_binding = verify_ordinary_control(args.control_run, args.control_pool_receipt, control_identity)''','''        # Comparability is bound prospectively across CE/EC/EE by seed, order, common state and dose.
        # Legacy ordinary had 2100 updates and is reference only; it is not an exact 1400-step control.'''),
 ('"optimizer": optinfo,\n                                                  "stop_conditions"','"optimizer": optinfo, "initial_state_digest": initial_digest,\n                                                  "stop_conditions"'),
 ('(batch_index * 2) % len(names), caches)','(batch_index * 2) % len(names), [active_cache[SCHEDULES[args.schedule][epoch]]])'),
 ('"matched": 0, "eligible": 0, "geometry": 0, "responses": 0','"matched": 0, "eligible": 0, "geometry": 0, "responses": 0'),
 ('"global_update": global_update, "ema_updates": int(ema.updates),\n                           "seconds": elapsed_epoch','"global_update": global_update, "ema_updates": int(ema.updates),\n                           "teacher": SCHEDULES[args.schedule][epoch-1], "seconds": elapsed_epoch'),
 ('if args.mode == "train" and args.arm == "kd" and epoch == 1:', 'if args.mode == "train" and args.arm == "kd":'),
 ('last_sha = atomic_torch_save(torch, ckpt, run_dir / "last.pth")','last_sha = atomic_torch_save(torch, ckpt, run_dir / "last.pth") if args.device == "cuda" else None'),
 ('        if True:\n            final =','        if args.device == "cuda":\n            final ='),
 ('parser.add_argument("--epochs", type=int, default=3)','parser.add_argument("--schedule", choices=tuple(SCHEDULES), required=True)\n    parser.add_argument("--epochs", type=int, default=2)'),
 ])
