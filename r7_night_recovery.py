"""CPU verification and cached joint diagnostics for the R7 Night recovery."""
import argparse
import json
from pathlib import Path


def verify_r1(checkpoint, source_job):
    from r7_f2_runtime import completed_checkpoint
    checkpoint_hash, marker_hash = completed_checkpoint(checkpoint)
    if checkpoint.parent.parent.name != f"mmd-r7-r1-full-{source_job.name.removeprefix('job-')}-r1-train":
        raise ValueError('Source job and R1 checkpoint run differ')
    for path in (source_job / 'r1-full/exit_code.txt', source_job / 'r1-full/train-attempt-1/exit_code.txt'):
        if int(path.read_text().strip()) != 0:
            raise ValueError(f'R1 workload did not succeed: {path}')
    import torch
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if saved['epoch'] != 149 or saved['optimizer_updates'] != 19091:
        raise ValueError('R1-full final epoch/update counters differ from the completed run')
    tensors = list(saved['ema'].state_dict().values())
    tensors += [v for state in saved['optimizer']['state'].values() for v in state.values() if torch.is_tensor(v)]
    for value in tensors:
        if not torch.isfinite(value).all().item():
            raise ValueError('Nonfinite R1 EMA/optimizer state')
        if value.is_floating_point() and value.dtype != torch.float32:
            raise ValueError(f'R1 EMA/optimizer is not FP32: {value.dtype}')
    return {'checkpoint_sha256': checkpoint_hash, 'completion_sha256': marker_hash,
            'epoch': saved['epoch'], 'optimizer_updates': saved['optimizer_updates'],
            'ema_updates': saved['updates'], 'bytes': checkpoint.stat().st_size,
            'ema_optimizer_floating_dtype': 'float32', 'finite': True}


def joint_score(checkpoint, source_job, cache_root, rt_output, output):
    from e05_competition_eval import CLASSES, read_labels, score_competition, write_json
    from r4b_collect_candidates import digest, inputs
    from r7_f2_recipe import registration
    from r7_f2_runtime import completed_checkpoint, load_new_members, ordered_member_inputs
    from r5a_f1_replacement import frozen_state, historical_inputs
    from r7_11m_complement import load_rows, SLOT
    from postproc_eval import fuse, submit
    checkpoint_hash, _ = completed_checkpoint(checkpoint)
    dataset = Path('datasets/Train2000')
    images, image_hash = inputs('holdout', dataset)
    stems = [image.stem for image in images]
    plan = registration()
    _, new = load_new_members(checkpoint, checkpoint_hash, 'holdout', cache_root, images, image_hash, plan)
    _, channels, _, report = frozen_state()
    old, _ = historical_inputs(images, channels, report)
    identity = json.loads((rt_output / 'report.json').read_bytes())
    candidate = rt_output / 'candidates.json.gz'
    if (identity.get('protocol') != 'r7-rtdetr-candidates-v1' or identity.get('scope') != 'holdout'
            or identity.get('preview') is not False or identity.get('images') != 600
            or identity.get('image_stems') != stems or identity.get('classes') != list(CLASSES)
            or identity.get('candidate_sha256') != digest(candidate)):
        raise ValueError('RT-DETR candidate provenance differs from full H600')
    rt = load_rows(candidate, stems)
    prior_path = source_job / 'f2-h600-diagnostic/h600_diagnostic_only.json'
    prior = json.loads(prior_path.read_bytes())
    if prior['checkpoint_sha256'] != checkpoint_hash or prior['image_list_sha256'] != image_hash:
        raise ValueError('Prior F2 diagnostic differs from recovery inputs')
    truth = {s: read_labels(dataset / 'labels' / f'{s}.txt')[0] for s in stems}
    results = {}
    for name, variant in plan['variants'].items():
        specs = variant['members']
        slots = [i for i, row in enumerate(specs) if row['channel'] == SLOT]
        if len(slots) != 1:
            raise ValueError('Expected exactly one frozen r0_1024 slot')
        predictions = {}
        for stem in stems:
            rows, weights = ordered_member_inputs(specs, stem, new, old)
            rows[slots[0]] = rt[stem]
            predictions[stem] = submit(fuse(rows, .75, weights), 0)
        results[f'{name}+RTDETR-replace-{SLOT}'] = score_competition(truth, predictions)
    if output.exists():
        raise FileExistsError(output)
    write_json(output, {'scope': 'H600 diagnostic only; R1-full trained on these images',
                        'prior_diagnostic': prior, 'prior_diagnostic_sha256': digest(prior_path),
                        'rtdetr_provenance': identity, 'replacement_slot': SLOT, 'variants': results})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('verify-r1', 'joint-score'))
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--source-job', type=Path, required=True)
    parser.add_argument('--new-cache-root', type=Path)
    parser.add_argument('--rtdetr-output', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.action == 'verify-r1':
        print(json.dumps(verify_r1(args.checkpoint, args.source_job), indent=2))
    else:
        if not all((args.new_cache_root, args.rtdetr_output, args.output)):
            parser.error('joint-score requires both cache paths and output')
        joint_score(args.checkpoint, args.source_job, args.new_cache_root, args.rtdetr_output, args.output)


if __name__ == '__main__':
    main()
