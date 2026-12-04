"""Complete small execution-source receipt; independently check split and clocks."""
import json
import math
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.r43.receive import BASE, ROOT, KEY, HOST, sha, write


def main():
    report = json.loads((BASE / 'endpoint/report.json').read_text())
    identity = report['identity']
    records = []
    sources = {name: (f'/root/autodl-tmp/mmd-r39-c4/{name}', digest)
               for name, digest in identity['source_sha256'].items()}
    remote_decoder = '/root/autodl-tmp/r39-assets/DEIM/engine/deim/dfine_decoder.py'
    p = subprocess.run(['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=20',
                        '-i', str(KEY), '-p', '23509', HOST, 'sha256sum ' + remote_decoder],
                       capture_output=True, text=True, check=True)
    sources['upstream_dfine_decoder.py'] = (remote_decoder, p.stdout.split()[0])
    for name, (remote, digest) in sources.items():
        dst = BASE / 'source' / name
        if not dst.exists():
            part = dst.with_name(dst.name + '.part')
            batch = BASE / 'source-sftp.txt'
            batch.write_text(f'get -a "{remote}" "{part.as_posix()}"\n', encoding='utf-8')
            subprocess.run(['sftp', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=20', '-i', str(KEY),
                            '-P', '23509', '-b', str(batch), HOST], check=True)
            assert sha(part) == digest, name
            part.replace(dst)
        assert sha(dst) == digest, name
        records.append(dict(name=name, sha256=digest, bytes=dst.stat().st_size))
    decoder = (BASE / 'source/upstream_dfine_decoder.py').read_text()
    assert 'anchors = torch.where(valid_mask, anchors, torch.inf)' in decoder
    train, val = identity['data']['train']['stems'], identity['data']['val']['stems']
    assert len(train) == len(set(train)) == 1400
    assert len(val) == len(set(val)) == 600 and not set(train) & set(val)
    assert set(val) == set(report['image_stems'])
    epochs = [json.loads(s) for s in (BASE / 'train/epochs.jsonl').read_text().splitlines() if s.strip()]
    previous = 0
    for i, row in enumerate(epochs, 1):
        assert row['epoch'] == i and row['optimizer_boundaries_total'] == i*88
        assert row['ema_updates'] == row['optimizer_steps_max'] > previous
        assert row['amp_skipped_boundaries_total'] == i*88-row['ema_updates']
        assert all(math.isfinite(v) for v in row['train'].values())
        previous = row['ema_updates']
    write(BASE / 'source-audit.json', dict(files=records, train_unique=1400, val_unique=600,
        split_intersection=0, split_scope='Identity stem lists independently checked; source image bytes not re-read',
        epoch_rows=len(epochs), final_ema=previous, final_boundaries=8800, amp_skips=8800-previous,
        finite_all_training_metrics=True, native_anchor_mask_source_verified=True,
        source_archive_sha256=identity['source_archive_sha256'],
        source_archive_scope='Pinned identity only; source archive not transferred', exit_code=0))
    print('Execution sources, split identities, all epoch clocks and native anchor-mask source verified')


if __name__ == '__main__':
    main()
