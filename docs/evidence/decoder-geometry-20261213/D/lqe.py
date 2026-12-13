"""Reconstruct only the final LQE additive scalar from C4 Final100 EMA. CPU, not a model forward."""
from pathlib import Path
import json
import numpy as np
import torch
from torch.nn.functional import linear, relu

def recover(data, output):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    receipt = json.loads((data/'gpu_receipt.json').read_text())
    ema = torch.load(receipt['checkpoint'], mmap=True, map_location='cpu', weights_only=False)['ema']['module']
    key = 'decoder.decoder.lqe_layers.5.reg_conf.layers.'
    params = {k[len(key):]: v.clone() for k, v in ema.items() if k.startswith(key)}
    print('up/reg_scale:', float(ema['decoder.up'].item()), int(ema['decoder.reg_scale'].item()))
    del ema
    def fc(x, n):
        return linear(x, params[str(n)+'.weight'], params[str(n)+'.bias'])
    out = {}
    # Pinned C4 DEIM engine/deim/dfine_decoder.py:29-40,271-285 (activation=relu).
    with np.load(data/'capture.npz') as z:
        for r in json.loads((data/'sample.json').read_text()):
            s = r['stem']
            p = torch.from_numpy(z[s+'_corners']).softmax(-1).topk(4, -1).values
            x = torch.cat((p, p.mean(-1,keepdim=True)), -1).flatten(1)
            out[s] = fc(relu(fc(x, 0)), 1).squeeze(-1).numpy()
    assert not torch.cuda.is_initialized()
    np.savez(output, **out)
    print('LQE:', len(out), np.stack(list(out.values())).shape, 'cuda=False')

if __name__ == '__main__':
    import sys
    recover(Path(sys.argv[1]), Path(sys.argv[2]))
