"""Process-local CPU wheels only; Fusion, R5 and system library directories are never written. /tmp is executable tmpfs; assets stay on the research disk."""
import zipfile,json,sys,tarfile,hashlib,os
from pathlib import Path
from acquire import D,P,get,meta,digest,S
V=Path('/tmp/mmd-visdrone-cpu-v1');V.mkdir(exist_ok=True)
assert (V.stat().st_uid==os.getuid())
extras=[meta('decorator','5.1.1',lambda n:n.endswith('.whl')),meta('exceptiongroup','1.3.0',lambda n:n.endswith('.whl')),meta('numpy','1.26.4',lambda n:'cp310-cp310-manylinux_2_17_x86_64' in n),meta('protobuf','4.25.8',lambda n:'cp37-abi3' in n and 'manylinux2014_x86_64' in n),meta('httpx','0.27.2',lambda n:n.endswith('.whl')),meta('httpcore','1.0.9',lambda n:n.endswith('.whl')),meta('anyio','4.10.0',lambda n:n.endswith('.whl')),meta('sniffio','1.3.1',lambda n:n.endswith('.whl')),meta('h11','0.16.0',lambda n:n.endswith('.whl')),meta('idna','3.10',lambda n:n.endswith('.whl')),meta('certifi','2025.8.3',lambda n:n.endswith('.whl'))]
identity=dict(get(z) for z in extras)
for n,j in list(identity.items())+[(p.name,dict(sha256=h)) for pattern,h in [('paddlepaddle-*.whl','47cb89d1417ebb01fc2ff55e752a603777878d922e5f9566198ffb4839ed89ec'),('astor-*.whl','070a54e890cefb5b3739d19f30f5a5ec840ffc9c50ffa7d23cc9fc1a38ebbfc5'),('opt_einsum-*.whl','2455e59e3947d3c275477df7f5205b30635e266fe6dc300e3d9f9646bfcea147')] for p in [next(P.glob(pattern))]]:
 z=P/n;assert digest(z)==j['sha256']
 with zipfile.ZipFile(z) as r:
  assert all('..' not in Path(i).parts and not Path(i).is_absolute() for i in r.namelist())
  r.extractall(V)
(D/'extra-vendor.json').write_text(json.dumps(identity,indent=2))
print('ready',V)
