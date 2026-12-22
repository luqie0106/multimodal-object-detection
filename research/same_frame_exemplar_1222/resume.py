from blind import *
seal=load(D/'seal-32.json')
assert sha(Path(__file__).with_name('blind.py'))==seal['code']=='5d9f75aa6171aebf7619c021cac3c08a5cad616ab80d9ac66c6e6c99e785ae69'
assert sha(P/'freeze.py')=='492fe4a9fb9532d0a733a188ce7f2ff878917659c0f08b4f40aed6b612908788'
assert {s:sha(P/f'roster-{s}.json') for s in 'AB'}==seal['rosters']=={'A':'4030a5c2ffed04268fd828adc3ccd846c0396c826013f61b0eeecb2866ceb096','B':'36515acca760c77da9de745e4f0177920c7e3022f6c0980480b70a70742e51f0'}
# Fresh or existing sealed B96 are immutably attributed; partial second stage may not silently be trusted.
ro=load(P/'roster-B.json')
z=load(D/'seal-96.json') if (D/'seal-96.json').exists() else seal
assert z['code']==seal['code'] and z['rosters']==seal['rosters'] and set(z['shas'])=={s['file'] for s in ro[:z['count']]}
allfiles={q.stem:q for q in (D/'blind').glob('*.json')}
assert set(allfiles)=={Path(v).stem for v in z['shas']}
for n,v in z['shas'].items():assert sha(allfiles[Path(n).stem])==v
if z is seal:
 sys.argv=[sys.argv[0],'96'];main()
