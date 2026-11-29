"""Verify the completed R12 Final EMA candidate cache before reuse."""
import argparse
import json
from pathlib import Path
from r4b_collect_candidates import digest, HOLDOUT_HASH
from e05_competition_eval import CLASSES, validation_images
from r11_candidate_eval import _validate_candidate_dir, _read_rows


def verify(folder):
    manifest=Path('.e02-split/multimodal_val_30.txt')
    if digest(manifest) != HOLDOUT_HASH: raise ValueError('H600 manifest differs')
    stems=[p.stem for p in validation_images(manifest, Path('datasets/Train2000'))]
    cache,report_path,report=_validate_candidate_dir(folder,stems,'rf')
    expected='ba464af687a5f6738c31817462f98e9d407ac4db3390b416a22be0232d313896'
    inference=report['inference']
    if (report['checkpoint_sha256'] != expected or report['final_checkpoint_sha256'] != expected
        or report['identity']['run'] != 'mmd-r12-rf-M-1024-b2-a8-20261127-221714-train'
        or report['training_images'] != 1400 or report['classes'] != list(CLASSES)
        or inference['weights'] != 'final EMA' or inference['threshold'] != 0.0
        or inference['max_rows'] != 300 or inference['nms'] is not False):
        raise ValueError('RF Final EMA provenance differs')
    rows=_read_rows(cache,stems)
    if any(len(v)>300 for v in rows.values()): raise ValueError('RF candidate limit exceeded')
    result={'images':len(rows),'rows':sum(map(len,rows.values())),
            'candidate_sha256':digest(cache),'report_sha256':digest(report_path),'checkpoint_sha256':expected}
    print(json.dumps(result));return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('candidate_dir',type=Path);verify(p.parse_args().candidate_dir)
