"""Read deployed dispatch files from MMD root; execute loggers in isolation on CPU with synthetic fields."""
import ast, datetime, hashlib, json, pathlib, tempfile, time, types, resource
from pathlib import Path
start=time.monotonic()
d=json.load(open('runs/ops/training-queue/state.json'))
tasks=list(enumerate(d['tasks'],1))[87:]
def probe(source):
 a=ast.parse(source)
 ev=next(n for n in ast.walk(a) if isinstance(n,ast.FunctionDef) and n.name=='event')
 phase=next(n for n in ast.walk(a) if isinstance(n,ast.Assign) and ast.unparse(n.targets[0])=='phase' and isinstance(n.value,ast.Call) and ast.unparse(n.value.func)=='dict')
 call=next(n for n in ast.walk(a) if isinstance(n,ast.Call) and ast.unparse(n.func)=='event' and ast.literal_eval(n.args[0])=='stage_terminal')
 lines=[]
 env=dict(time=time,json=json,start=time.monotonic(),t=time.monotonic(),cpu=lambda:10,c=8,child=type('child',(),dict(returncode=0)),name='test',print=lambda s,**kw: lines.append(json.loads(s)))
 exec(compile(ast.Module([ev,phase,ast.copy_location(ast.Expr(call),call)],type_ignores=[]),'probe','exec'),env)
 assert lines[0]['cpu']==10 and lines[0]['stage_cpu']==2 and env['phase']['cpu']==2 and lines[0]['exit']==0
 return lines[0]

results={}
for i,t in tasks[1:11]:
 p=pathlib.Path('runs/research')/t['spec']['id']; files=list(p.glob('*.py'))+list(p.glob('src/**/*.py'))+list(p.glob('source/**/*.py'))
 if i==92:files+=list(pathlib.Path('runs/ops/queue-audit-v3-20261217a').glob('*.py'))
 entry=results[t['spec']['id']]=dict(status=t['status'],sha256={},expansions=[],tests=[])
 for f in sorted(files):
  if f.name.startswith('._'):continue
  a=ast.parse(f.read_text())

  compile(a,str(f),'exec')
  entry['sha256'][str(f.relative_to('runs'))]=hashlib.sha256(f.read_bytes()).hexdigest()
  for n in ast.walk(a):
   if isinstance(n,ast.Call) and any(not k.arg for k in n.keywords):
    entry['expansions'].append([f.name,n.lineno,ast.unparse(n.func)])
   if isinstance(n,ast.FunctionDef) and n.name=='event' and n.args.kwarg:
    assert i in (90,96,97,98)
    if i in (90,96):
     old=Path('runs/ops/logger-repair-20261217a')/t['spec']['id']/f.name
     try:probe(old.read_text())
     except TypeError as e:assert "keyword argument 'cpu'" in str(e)
     else:raise AssertionError('no prior error')
     entry['tests'].append(dict(original='reproduced cpu conflict',deployed=probe(f.read_text())))
    with tempfile.TemporaryDirectory() as tmp:
     env=dict(time=time,datetime=datetime,json=json,JOB=Path(tmp),J=Path(tmp),M=time.monotonic,NOW=time.monotonic,start=start,usage=lambda:10,cpu=lambda:10,print=lambda s,**kw:json.loads(s))
     bodies=[z for z in ast.walk(a) if isinstance(z,ast.FunctionDef) and z.name=='record']+[n]
     exec(compile(ast.Module(bodies,type_ignores=[]),'test','exec'),env)
     for call in ast.walk(a):
      if not isinstance(call,ast.Call) or ast.unparse(call.func)!='event':continue
      label=ast.literal_eval(call.args[0])
      payload={k.arg:0 for k in call.keywords if k.arg}
      if any(not k.arg for k in call.keywords):
       if label=='terminal':
        node=next(z.value for z in ast.walk(a) if isinstance(z,ast.Assign) and ast.unparse(z.targets[0])=='result' and isinstance(z.value,ast.Call) and ast.unparse(z.value.func)=='dict')
       elif label=='reuse':
        node=next(z.args[0] for z in ast.walk(a) if isinstance(z,ast.Call) and ast.unparse(z.func)=='phases.append' and isinstance(z.args[0],ast.Call))
       elif label=='phase':
        node=next(z.value for z in ast.walk(a) if isinstance(z,ast.Assign) and ast.unparse(z.targets[0])=='p' and isinstance(z.value,ast.Call) and ast.unparse(z.value.func)=='dict')
       else:raise AssertionError(label)
       assert all(k.arg and k.arg not in payload for k in node.keywords)
       payload.update({k.arg:1 for k in node.keywords})
      env['event'](label,**payload)
      entry['tests'].append(dict(label=label,keys=sorted(payload)))
     for log in Path(tmp).glob('*.jsonl'):
      for line in log.read_text().splitlines():json.loads(line)
 assert entry['sha256']
r=resource.getrusage(resource.RUSAGE_SELF)
print(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),tasks=results,scope='isolated logger sweep only',cpu_s=r.ru_utime+r.ru_stime,wall_s=time.monotonic()-start,gpu=0),indent=2))

