"""Task-local seam on the exact guarded ECDet criterion, after FP32 promotion."""
import inspect
import textwrap
from types import MethodType
import torch
import torch.nn.functional as F

NORMAL_KEYS = ("loss_mal", "loss_mal_aux_", "loss_mal_pre", "loss_mal_enc_")


def is_normal_term(key):
    return (key in (NORMAL_KEYS[0], NORMAL_KEYS[2]) or
            key.startswith((NORMAL_KEYS[1], NORMAL_KEYS[3])))


def inject(method, needle, addition):
    fn = method.__func__
    src = textwrap.dedent(inspect.getsource(fn))
    assert src.count(needle) == 1, fn.__name__
    ctx = {}
    exec(compile(src.replace(needle, addition+needle, 1),
                 inspect.getsourcefile(fn)+":p-hard-seam", "exec"), fn.__globals__, ctx)
    return MethodType(ctx[fn.__name__], method.__self__)


class HardMAL:
    def __init__(self, criterion):
        assert type(criterion).__name__ == 'ECCriterion'
        assert criterion.num_classes == 12 and criterion.gamma == 1.5
        assert criterion.weight_dict['loss_mal'] == 1
        assert criterion.losses == ['mal', 'boxes', 'local']
        self.criterion = criterion
        self.on = True
        self.cert = False
        self.scope = {}
        self.seen = set()
        self.stash = {}
        criterion._ph = self
        criterion.forward = inject(
            criterion.forward,
            "    outputs_without_aux = {k: v for k, v in outputs.items() if 'aux' not in k}\n",
            "    self._ph.bind(outputs)\n")
        criterion.loss_labels_mal = inject(
            criterion.loss_labels_mal,
            "    loss = F.binary_cross_entropy_with_logits(src_logits, target_score, weight=weight, reduction='none')\n",
            "    target_score = self._ph.target(outputs, src_logits, target, target_score, weight, indices, num_boxes)\n")

    def bind(self, x):
        assert not self.scope and not self.seen and not self.stash
        assert x['enc_meta']['class_agnostic'] is False
        bins = [
            ('main', True, x), ('pre', True, x['pre_outputs']),
            ('dn_pre', False, x['dn_pre_outputs']),
            *[(f'aux{i}', True, v) for i,v in enumerate(x['aux_outputs'])],
            *[(f'enc{i}', True, v) for i,v in enumerate(x['enc_aux_outputs'])],
            *[(f'dn{i}', False, v) for i,v in enumerate(x['dn_outputs'])],
        ]
        assert len(x['aux_outputs']) == 3 and len(x['enc_aux_outputs']) == 1 and len(x['dn_outputs'])>0
        for name, ordinary, d in bins:
            assert id(d) not in self.scope
            log = d['pred_logits']
            assert log.dtype == torch.float32 and log.ndim == 3 and log.shape[0] == 2 and log.shape[-1] == 12
            assert not ordinary or log.shape[1] == 300
            self.scope[id(d)] = (d, name, ordinary)

    def target(self, d, log, target, soft, weight, indices, denom):
        keep, name, ordinary = self.scope[id(d)]
        assert keep is d and name not in self.seen
        self.seen.add(name)
        label = target.to(dtype=soft.dtype) if self.on and ordinary else soft
        if self.cert:
            self.stash[name] = (ordinary, log, target, soft, label, weight, indices, denom)
        return label

    def apply(self, out, targets, meta):
        try:
            terms = self.criterion(out,targets,**meta)
            assert self.scope and self.seen == {x[1] for x in self.scope.values()}
            return terms, self.stash
        finally:
            self.scope = {}
            self.seen = set()
            self.stash = {}

    def step(self, out, targets, meta, parameters, first):
        if not first:
            return self.apply(out,targets,meta)[0], None
        assert out['pred_logits'].dtype == torch.bfloat16
        self.cert = True
        state = (torch.get_rng_state(), torch.cuda.get_rng_state())
        try:
            self.on = False
            with torch.no_grad():
                old, traces0 = self.apply(out,targets,meta)
            self.on = True
            new, traces1 = self.apply(out,targets,meta)
            assert torch.equal(torch.get_rng_state(),state[0]) and torch.equal(torch.cuda.get_rng_state(),state[1])
            assert old.keys() == new.keys() and traces0.keys() == traces1.keys()
            for k in old:
                assert is_normal_term(k) or torch.equal(old[k],new[k]), k
            effects = []
            report = {}
            for name, z1 in traces1.items():
                o1, log1, t1, s1, y1, w1, ix1, d1 = z1
                o0, log0, t0, s0, y0, w0, ix0, d0 = traces0[name]
                assert o0 == o1 and d0 == d1 and d1>=1 and len(ix0)==len(ix1)==len(targets)
                assert all(torch.equal(q0,q1) for q0,q1 in zip((log0,t0,s0,w0,y0),(log1,t1,s1,w1,s1)))
                mask = torch.zeros_like(t1,dtype=torch.bool)
                for b,((i0,j0),(i1,j1)) in enumerate(zip(ix0,ix1)):
                    assert torch.equal(i0,i1) and torch.equal(j0,j1), name
                    mask[b,i1.to(mask.device),targets[b]['labels'][j1.to(mask.device)]] = True
                assert torch.equal(mask,t1.bool())
                if o1:
                    assert torch.equal(y1,t1.to(y1.dtype))
                    assert torch.equal(w1[mask],torch.ones_like(w1[mask]))
                else:
                    assert torch.equal(y1,s1)
                assert bool(torch.isfinite(log1).all() and torch.isfinite(w1).all() and torch.isfinite(s1).all())
                x = log1.detach().clone().requires_grad_(True)
                v0 = F.binary_cross_entropy_with_logits(x,s0,weight=w0,reduction='none')
                v1 = F.binary_cross_entropy_with_logits(x,y1,weight=w1,reduction='none')
                assert torch.equal(v0[~mask],v1[~mask])
                g0 = torch.autograd.grad(v0.sum()/d0,x)[0]
                g1 = torch.autograd.grad(v1.sum()/d1,x)[0]
                assert torch.equal(g0[~mask],g1[~mask])
                assert torch.allclose(g1-g0,(s1-y1)*w1/d1,atol=2e-7,rtol=2e-5)
                if o1:
                    effects.append(((s1-y1).detach()*w1.detach()*log1).sum()/d1)
                report[name] = dict(ordinary=o1,matched=int(mask.sum()),
                                    targets_changed=int((s1!=y1).sum()),
                                    sign_changes=int(((g0>0)&(g1<0)).sum()),
                                    denominator=d1)
            assert sum(q['targets_changed'] for q in report.values()) > 0
            d = torch.autograd.grad(sum(effects), tuple(parameters),retain_graph=True,allow_unused=True)
            assert all(g is None or bool(torch.isfinite(g).all()) for g in d)
            norm = sum(float(g.detach().float().square().sum()) for g in d if g is not None)**.5
            assert norm > 0
            return new,dict(route='actual criterion after FP32 promotion',
                            native_and_treatment_same_forward=True,
                            grad_delta_encoder_l2=norm,per_branch=report)
        finally:
            self.cert = False
            self.on = True
