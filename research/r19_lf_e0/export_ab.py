"""Offline F_A cache fill. Requires separate approval; no H600 images or new training."""
import hashlib
import json
from pathlib import Path
import sys
import time

BASE = Path(__file__).resolve().parent
FA = Path.cwd() / 'runs/research/c3r-20261214a'
WEIGHTS = '4d6a247891b5fdbb8d9916d27ef0c31b3bbe1e0b75b3602d25ef62cd5f495748'
SPLIT = 'd17a87e550f0bef689b9fba5b6e3b46882f6c820addfdc6b75f66f314036f2d3'
READER = 'e0fe08342f8d003f829467f6de753d593bf4025f4209834af81711a621822f68'


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    if sys.argv[1:] != ['approved-fa-ab-export'] or not __debug__:
        raise SystemExit('Not authorized by default. Separate GPU approval required.')
    assert sha(FA/'src/quality.py') == READER and sha(FA/'split.json') == SPLIT
    receipt = json.loads((FA/'fa/run_receipt.json').read_text())
    assert receipt['attempts'][-1]['final_checkpoint_sha256'] == WEIGHTS
    sys.path.insert(0, str(FA/'src'))
    import quality as q
    fd, _ = q.acquire_gpu_lock()
    started = time.monotonic()
    out = BASE/'inputs'
    out.mkdir()
    q.torch.set_num_threads(2)
    reader = q.Reader(False)  # validates the checkpoint hash, epoch and EMA update count
    info = dict(weights=WEIGHTS, split=SPLIT, reader=READER, raw={})
    for part in ('B', 'A'):
        rows = {}
        for image, meta, _ in q.loader(part):
            assert len(image) == 1 and meta[0] not in rows
            raw = reader.read(image, meta, [], flip=False)[2]['rows']
            assert len(raw) <= 300
            rows[meta[0]] = raw.tolist()  # before NMS; never use the C-3R Top100 indices
        assert len(rows) == 700
        path = out/f'{part}.json'
        path.write_text(json.dumps({'rows': rows}, allow_nan=False, separators=(',', ':')))
        info['raw'][part] = dict(sha=sha(path), images=len(rows), rows=sum(map(len, rows.values())))
    info.update(seconds=time.monotonic()-started, peak_reserved_mib=q.torch.cuda.max_memory_reserved()/2**20)
    (out/'receipt.json').write_text(json.dumps(info, indent=2)+'\n')
    print(info)


if __name__ == '__main__':
    main()
