"""Stream the scoped pinned CPU script to TX; never writes source there."""
import base64, hashlib,sys
from pathlib import Path
rec=Path.home()/'Documents/mmd/research-handoff/round7-native-recall-20261220'
src={
 'census':(rec/'census.py','7753ac8924205a20d71432c2e2bd658ed22cf90c64a6caa2d379b5788dec40bc'),
 'anchor':(rec/'anchor_coverage_real.py','854c5570862b0e52f857a316e8d3a3b9baeb22949effa055588115c532cac692'),
 'extra':(Path(__file__).with_name('engine_probe.py'),None)}
code={}
for key,(p,h) in src.items():
    b=p.read_bytes()
    if h and hashlib.sha256(b).hexdigest()!=h:raise RuntimeError('old source hash')
    code[key]=base64.b64encode(b).decode()
print('import base64,types,sys,hashlib')
print('blob='+repr(code))
print('''def load(k):
    raw=base64.b64decode(blob[k])
    m=types.ModuleType(k)
    sys.modules[k]=m
    exec(compile(raw,'<frozen-'+k+'>','exec'),m.__dict__)
    return m
c=load('census')
x=load('extra')
x.run(base64.b64decode(blob['anchor']).decode(),c,'c3227fb13ee4575396aac8c23dac9261a90105859eb1cfdc96bf3b99ffffaaa0')
''')
