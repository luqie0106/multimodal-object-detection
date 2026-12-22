from blind import *
assert sha(D/'blind.py')=='1e6de5d1d4864edaac067d0fc8f7eb1ca1f6adbde2353a6cb6eda00100894384' and 'AttributeError' in (D/'cpu96.log').read_text()
ro=pin(P/'roster-B.json','36515acca760c77da9de745e4f0177920c7e3022f6c0980480b70a70742e51f0');base=load(D/'seal-4.json');ns=[Path(v['file']).stem for v in ro]
have={q.name for q in (D/'shards').glob('*.gz')};assert have=={n+'.json.gz' for n in ns[:69]}
old=pin(R/'runs/research/z-roi-b700-20261216a/windows.json','6151413003bdd12b29b7d47504985eb985f061c09f4fe856472f9264e9890b29')['frames'];assert old[ns[69]] is None
raw={}
for n in ns[:69]:
 p=D/'shards'/(n+'.json.gz');z=load(p);assert z['name']==n and set(z['arms'])==set('FTDS') and all(len(v)==len(z['requests']) for v in z['arms'].values());raw[p.name]=sha(p)
 if p.name in base['raw']:assert raw[p.name]==base['raw'][p.name]
save(D/'seal-partial-69.json',dict(src=base['src'],raw=raw,cause='null old Z-ROI window metadata; failed before any forward for 70th frame',error_sha=sha(D/'cpu96.log')))
