"""Generate limited v5 wrappers from the checked v4 copies, no edits to v4."""
import hashlib,pathlib,re,sys
S=pathlib.Path(sys.argv[1]) # extracted source files
def sh(p):return hashlib.sha256(p.read_bytes()).hexdigest()
BASE={'fit.py':'', 'ops_bridge.py':'', 'freeze.py':'', 'probe.py':'','test_frozen_cpu.py':''}
D=pathlib.Path(__file__).resolve().parent
def read(n):return (S/n).read_text()
def write(n,s):(D/n).write_text(s)
# All classification/geometry/nav data and original config unchanged.
s=read('fit.py')
a=s.index('    losses={}\n',s.index('def loss_parts'))
b=s.index('    return sum(losses.values()),losses',a)
s=s[:a]+'''    losses={}
    pending=[]
    for k,val in raw.items():
        if 'loss' not in k:continue
        vs=val if isinstance(val,list) else [val]
        if not all(t.dtype==torch.float32 for t in vs):
            raise FloatingPointError(('non-FP32 CoDINO head loss',k,[str(t.dtype) for t in vs]))
        pending.extend((k,t.isfinite().all()) for t in vs)
        losses[k]=sum(t.mean() for t in vs)
    finite=torch.stack([t for _,t in pending])
    if not bool(finite.all()):
        bad=[k for (k,_),v in zip(pending,finite.detach().cpu().tolist()) if not v]
        raise FloatingPointError(('non-finite CoDINO head loss',bad))
'''+s[b:]
write('fit.py',s)
s=read('freeze.py')
a=s.index('    out={}\n',s.index('def group_grad'))
b=s.index('\ndef install_precision_checks',a)
s=s[:a]+'''    out={}
    pending=[]
    for component,prefix in TRAIN_PATHS.items():
        pp=[(n,p) for n,p in params.items() if n.startswith(prefix) and p.grad is not None]
        assert pp, ('no gradient path',component)
        sq=torch.stack([p.grad.detach().norm().square() for _,p in pp])
        pending.append((component,pp,torch.stack((sq.sum().sqrt().double(),
                        sq.argmax().double(),sq.isfinite().all().double()))))
    # Keep all original assertions, collect seven small rows in one transfer.
    rows=torch.stack([p[2] for p in pending]).detach().cpu().tolist()
    for (component,pp,_),(norm,rank,finite) in zip(pending,rows):
        assert finite and norm>0., ('invalid or zero gradient group',component)
        out[component]=dict(count=len(pp),norm=norm,witness_param=pp[int(rank)][0])
    return out
'''+s[b:]
write('freeze.py',s)
s=read('ops_bridge.py')
s=s.replace("CALLS=Counter()", """CALLS=Counter()
def route_a_apply(value, shapes, starts, locations, weights, step):
    from fused_msda import apply
    CALLS['msda']+=1
    return apply(value, shapes, starts, locations, weights, step)
""",1)
write('ops_bridge.py',s)
# Preserve same optimizer and proof gates. Replace per-group 0D indexing and
# CPU equality checks with gather + a single boolean transfer after update.
s=read('probe.py')
s=s.replace('before[label]=(p,a,p.detach().reshape(-1)[a].clone())',
            'before[label]=(p,a.reshape(1),p.detach().reshape(-1).gather(0,a.reshape(1)))')
s=s.replace('assert all(not torch.equal(old,p.detach().reshape(-1)[i]) for p,i,old in before.values())',
            'assert bool(torch.stack([p.detach().reshape(-1).gather(0,i).ne(old).all() for p,i,old in before.values()]).all())')
# A run-authority wrapper is deliberately not reused. The GPU proof entry is
# published for review only until a new approved sealed plan exists.
a=s.index("if __name__=='__main__':")
s=s[:a]+"""if __name__=='__main__':
    raise SystemExit('Route A CPU engineering only. No runtime release or GPU authorization.')
"""
s=s.replace('from release import gpu_authorization\n','')
s=s.replace("profile='frozen_swin_fp32_storage_bf16_amp_gpu_fused_only'","profile='frozen_swin_fp32_storage_bf16_amp_native_fused_msda'")
s=s.replace("    fit.save(out/'probe.json',proof)","""    from fused_msda import COUNTS
    assert COUNTS['fused_forward']>0 and COUNTS['fused_backward']>0
    assert not COUNTS['cpu_reference']
    proof['msda_native_dispatch']=dict(COUNTS)
    fit.save(out/'probe.json',proof)""")
# Prevent direct run() from a copied old v4 queue release. Only a separately
# reviewed future release wrapper may replace this CPU-only execution guard.
s=s.replace("def run(out):","def run(out):\n    raise RuntimeError('GPU route intentionally locked pending separate owner approval')\n\ndef prepared_gpu_probe(out):")
write('probe-prepared.py',s)
s=read('test_frozen_cpu.py')
s=s.replace("    from ops_bridge import CALLS","""    from ops_bridge import CALLS
    import fused_msda
    import inspect
    probe_source=Path(inspect.getsourcefile(type(m.query_head.transformer))).resolve()
    assert probe_source.is_relative_to(fit.HERE/'mmdetection')
    assert fused_msda.COUNTS['cpu_reference']==CALLS['msda']>0
    assert fused_msda.COUNTS['layout_hits']>0 and fused_msda.COUNTS['layout_new']>0
    assert not fused_msda.COUNTS['fused_forward'] and not fused_msda.COUNTS['fused_backward']""")
s=s.replace("/'frozen-cpu.json'","/'route-a-real-cpu.json'")
s=s.replace("operators=dict(CALLS),","operators=dict(CALLS),msda_route=dict(fused_msda.COUNTS),model_overlay_actual=str(probe_source.relative_to(fit.HERE)),")
write('test_real_cpu.py',s)
