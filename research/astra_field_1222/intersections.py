"""Do independent new single-model wins coincide with mature changes on that GT?
No claim that a native prediction caused an ensemble match."""
from common import np,torch,OUT,write,E,resources,time
from box_score import ground,read,S,baseline
from measure import ROOT,count,TH
from audit import load_ledger,coverage
from origin_audit import one
def main():
    tic=time.monotonic()
    ba,stems,g,w,n,novel=ground(np,E)
    rows=load_ledger(stems,g)
    tri=np.array([v['c']=='tricycle' for v in rows])[:,None]
    novel=np.array([v['s'] in novel for v in rows])[:,None]
    old=OUT/'regions/pool'
    folder=ROOT/'out/conditionalH'
    parent=read(OUT/'regions')[1]['F']
    banks=read(folder)[1]
    jf=ROOT/'out/partsH'
    jbank=read(jf)[1]['J']
    jnative=np.concatenate([coverage(g[s],jbank[s])[:,:,1]>0 for s in stems if g[s]])
    new={k:[] for k in banks}
    for s in stems:
        if not g[s]:continue
        z=torch.load(folder/'pre'/(s+'.pt'),weights_only=True)
        b=torch.load(ROOT/'out/H/pre'/(s+'.pt'),weights_only=True)['F']
        for k in new:new[k].append(one(g[s],z[k],b,banks[k][s],parent[s])['no_old_decode'])
    def hit(f):
        a=np.load(f)
        assert a['stems'].tolist()==list(stems)
        return a['winners']>=0
    new={k:np.concatenate(v) for k,v in new.items()}
    result={}
    tri_hits=[]
    for p in S.P:
        a=baseline(np,stems,p+'-A')['winners']>=0
        f=hit(old/(p+'-F.npz'))
        j=hit(jf/'pool'/(p+'-J.npz'))
        t=j&~f&tri
        tri_hits.append(t)
        result[p]=dict(j_new_tri=count(t),j_new_tri_same_native=count(t&jnative))
        for k,mask in new.items():
            h=hit(folder/'pool'/(p+'-'+k+'.npz'))
            result[p][k]=dict(new_single_geometry=count(mask),also_pool_gain_vs_F=count(mask&h&~f),
                also_pool_loss_vs_F=count(mask&~h&f),also_pool_gain_vs_A=count(mask&h&~a),
                already_pool_F=count(mask&f),also_novel_gain_vs_F=count(mask&novel&h&~f))
    result['both_j_new_tri']=count(tri_hits[0]&tri_hits[1])
    result['resources']=resources(tic)
    write(ROOT/'out/intersections.json',result)
    print('COMPLETE',result)
if __name__=='__main__':main()
