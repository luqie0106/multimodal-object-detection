"""Immutable scope and input pins for independent historical follow-ups."""
import hashlib,json,os
from pathlib import Path
R=Path.home()/'projects/mmd'
D=Path(__file__).resolve().parent
C4='c4-e25-e50-history-20261218a'
R47='r47-off8-clean1400-20261218a'
A='Sentinel_9ebaa5b415c0819195703a5d05da11b8'
G=1<<30
BASE=R/'runs/research/clean1400-base-s0-20261218a'
TRAIN=R/'runs/archive/autodl-teammate/r39-runs/c4-rgb1024'
IN=R/'runs/incoming/r43-c4'
FX=R/'runs/ops/frozen-inference-20261211/source'
FZ=R/'runs/ops/r43-production'
ENV=R/'.r45-envs/ltdetr/bin/python'
AD=R/'runs/ops/recovery-memory-v1-20261218a'
GUARD=R/'runs/ops/cpu-sidecar-guard-20261217a'
LOCK=R/'runs/ops/mmd-next-stage-20261209.gpu.lock'
Q=R/'runs/ops/training-queue/state.json'
SHARED=R/'runs/research/astra-codino-prep-20261217a/v5-fused-msda'
PINS={
 '100':'ce9127da2f044c1d6c0602391f1267d1abe604c5b0be99f141c9cb838175d12c',
 '25':'b3180293074dd50cfe651a2680fe4c92afa4aa44bec86e609f8b1f61fa99c3a7',
 '50':'fb7c49e4026a2b8ada30416da4ee4511321e7698e8399c4a8f586f96c9c2e4d2',
 'bank':'875e5e7a9f569e150c9606fedb6a87e922781157d28b7b8150b2d7eb4d183e08',
 'bank_report':'6d0599f16ddc1a95f0f59c646e426eab3a6748c3345255e71c83b959d55077e5',
 'epochs':'2f8235847c88b71f8cdb46d93842fb8c0b43f2731c3d3fec9a93a2efbb3347a4',
 'final':'61cb8affd0c725f0c92709ea7ee0a9ff426eacfdc4dd7f1e89f22f35c4d4e447',
 'provenance':'8022f7f2e08b32dc1881a0af5d07071f9f9269235057070c3e4370f3051f4451',
 'config':'326e0cb7df6681793b999a47211ff915eb7a5a757f491bbc13a8f2e8040eb11d',
 'source_manifest':'073b254455c2257a7fc01489ee2ab0286fb8083fe2079eea317592a606a53851',
 'adapter':'490f80128930a65bc0b89a7b741234e627fdaf780f9b096b3f625343e43564e4',
 'flip_policy':'a7ecf64e483336223dbf014f3c863b560d236eea13817a3d388a0eabf0f2e58e',
 'native':'007175240c0d2949bc8a9450002f6ced6f0a960212ead71a886bd04b06a746d7',
 'h600':'0c57974a0a4e56f102a8da8deffcb10e99875bccddc73449291139133ade304d',
 'ema_history':'7f404c1a07181a37d2f3af66c11b10841097a2ef39c09ee03419b2b50fdfacac',
 'actual':'ded3c9b23c8eb56913469cbf39656a8c1c31b5f8d168d3b0675580655ce68f79',
 'off8':'db57a8222910348164a4e0bad92bfb0f0ffa1e6123e680b48897ad8d2311c62b',
}
B0={'s0_core.py':'e4cad41c0173b6600d9b1c3c8cf51deb0083a96f3bec3112eca3e31218f3839e',
 'score_s0_base.py':'be34b09626f42e71cbbd5d7dc28d120785bd42688a1f07c35c5ac770087f260a',
 'stream_inventory.json':'07dfbe9ef0a476b1d7786506e0f5bb4f31b65500389252465a70ec883215dc0e',
 'output/inputs.json':'9c10e0ea7699f2c5bc76975b482f20ece1e699ed5b787cbce188882e51055ea4',
 'output/Clean1400-25.json.gz':'3bfd21efa61a6d4390dda8ea13728ae3dc9da0aed6a4266fd6398fbba34ba2b4',
 'output/base-scores.json':'bb7456f8bfd32a500710731c81a16036c3386470fe87067523fc77cadf75aa27',
 'output/complete.json':'941bcae2df11cd7602d6d7bafe8cfe27e044a3f67316e39b9c8f43adba16c2b8'}
CHRON={25:2190,50:4389,100:8786}
LIMITS={'gpu_s':300,'cpu_s':960,'wall_s':1200,'ram':8*G,'vram':int(4.5*G),'disk':int(.30*G),'swap':0,
 'r47_cpu_s':480,'r47_wall_s':720,'r47_ram':int(4.5*G),'r47_disk':int(.35*G),'cpu_preseal_reserve':20}
def rd(p):return json.loads(Path(p).read_bytes())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(2<<20),b''):h.update(b)
 return h.hexdigest()
def check(p,k):
 if sha(p)!=PINS.get(k,k):raise ValueError('identity: '+str(p))
def emit(p,d):
 p=Path(p)
 with p.with_suffix(p.suffix+'.pending').open('x') as f:
  json.dump(d,f,sort_keys=True,allow_nan=False,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
 os.link(p.with_suffix(p.suffix+'.pending'),p);p.with_suffix(p.suffix+'.pending').unlink()
