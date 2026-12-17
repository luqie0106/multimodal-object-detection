"""Train-only addition, using the Dense A700 operator and native ECDet-X solver."""
from copy import deepcopy
from dense_head import auxiliary, create

def attach(solver, torch):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(46)
        head=create(torch).to(solver.device)
    solver.model.add_module('dense_aux',head)
    solver.ema.module.add_module('dense_aux',deepcopy(head).eval().requires_grad_(False))
    for name, p in head.named_parameters():
        idx=5 if name.endswith('.bias') or name.startswith('2.') else 4
        group=solver.optimizer.param_groups[idx]
        assert group['weight_decay']==(0. if idx==5 else .000125) and group['lr']==.0005
        group['params'].append(p)
    params=[id(p) for group in solver.optimizer.param_groups for p in group['params']]
    assert len(set(params))==len(params) and set(params)=={id(p) for p in solver.model.parameters() if p.requires_grad}
    features=None
    def capture(module, args, output):
        nonlocal features
        if module.training:
            features=tuple(output)
    def extend(module,args,kwargs,losses):
        nonlocal features
        if not module.training:
            return
        if features is None:
            raise RuntimeError('Missing trainable encoder features')
        loss,counts=auxiliary(torch,head,features,args[1])
        if solver.ema.updates==0:
            gradients=torch.autograd.grad(loss,(*features,head[-1].weight),retain_graph=True)
            norms=[float(g.float().norm()) for g in gradients]
            if not (0<sum(norms[:3])<float('inf') and 0<norms[-1]<float('inf')):
                raise RuntimeError(f'Dense gradient failure {norms}')
            print('Dense1400 first gradients',norms,dict(counts),flush=True)
        features=None
        return {**losses,'loss_dense_aux':loss}
    solver.model.encoder.register_forward_hook(capture)
    solver.criterion.register_forward_hook(extend,with_kwargs=True)

def native_ema(solver):
    return {k:v for k,v in solver.ema.module.state_dict().items() if not k.startswith('dense_aux.')}
