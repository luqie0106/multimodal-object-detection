from h600_gpu import *
z=load(H/'native-seal.json');assert len(z['rows'])==600 and not z['GT_or_old_used'] and load(H/'gpu-complete.json')['native_sha']==sha(H/'native-seal.json')
data={k:{} for k in 'FTS'};stats={}
for fn in names():
 s=Path(fn).stem;p=H/'native'/(s+'.json.gz');assert sha(p)==z['rows'][fn];rows=load(p);assert set(rows)==set(data) and len({len(q) for q in rows.values()})==1
 for a in data:data[a][s]=[[c,(x+X)/2,(y+Y)/2,X-x,Y-y,v] for c,v,x,y,X,Y in rows[a]]
for a,banks in data.items():
 p=H/(a+'.json.gz');save(p,banks);stats[a]={'sha256':sha(p),'rows':sum(map(len,banks.values())),'nonempty':sum(map(bool,banks.values()))}
save(H/'sealed.json',{'images':600,'labels_read':False,'arms':stats,'source':sha(H/'native-seal.json')})
