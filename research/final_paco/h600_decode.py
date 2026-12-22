"""CPU-only: reuse immutable A96 coefficients and exactly the earlier B decoder on blind H600."""
import assemble as A
from native import *
from h600_gpu import names,H
import inspect
z=load(H/'native-seal.json');assert not z['labels_read'] and len(z['rows'])==600 and load(H/'gpu-complete.json')['native_sha']==sha(H/'native-seal.json') and z['fit']==sha(D/'fit.json')
def blind(_):
 for im in names():
  p=H/'native'/(Path(im).stem+'.json.gz');assert sha(p)==z['rows'][im];yield im,(None,load(p))
s=inspect.getsource(A.predict);i=s.index(' for name,');j=s.index(' save(D/',i);core=s[:j].replace("read('B').items()","blind('H')")+' return out,dict(stats)\n'
g=dict(vars(A),blind=blind);exec(compile(core,'A96-frozen-pair-decoder','exec'),g);bank,stat=g['predict'](load(D/'fit.json')['pair_types'])
out={}
for a in ('F','T','S','O'):
 rows={Path(k).stem:[[c,(x+X)/2,(y+Y)/2,X-x,Y-y,v] for c,v,x,y,X,Y in ix[a]] for k,ix in bank.items()}
 assert all(len(r)<=100 for r in rows.values()) and len(rows)==600
 p=H/(a+'.json.gz');save(p,rows);out[a]={'sha256':sha(p),'rows':sum(map(len,rows.values())),'nonempty':sum(map(bool,rows.values()))}
save(H/'sealed.json',{'labels_read':False,'images':600,'arms':out,'native':sha(H/'native-seal.json'),'fit':sha(D/'fit.json'),'decoder_source':sha(D/'assemble.py'),'stats':stat});print('H600 decoded blind',out,flush=True)
