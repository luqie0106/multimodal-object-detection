"""Frozen R20 D1 -> D2 -> D3; fixed-pool replay is separately clocked."""
import resource
from fit import *

def predict_all(domain,arm,cache,frozen=None):
    if arm in ('W0','W0-med','O-edge','O-hull'):
        z,bad=baseline(domain.multi,arm)
        return z,None,dict(count=len(z),fallback=bad,fallback_fraction=bad/len(z))
    z=np.full((len(domain.multi),4),np.nan)
    seeds=np.full((3,len(domain.multi),4),np.nan)
    parts=[]
    for j in (range(5) if frozen is None else [None]):
        keep=[i for i,r in enumerate(domain.multi) if j is None or domain.fold[r.stem]==j]
        rows=[domain.multi[i] for i in keep]
        if j is not None:
            train=[r for r in domain.train if domain.fold[r.stem]!=j]
            assert not {domain.groups[r.stem] for r in train}&{domain.groups[r.stem] for r in rows}
            if arm=='LC50':
                scene=sorted({v for s,v in domain.groups.items() if domain.fold[s]!=j})
                np.random.default_rng(20261220+j).shuffle(scene)
                good=set(scene[:len(scene)//2])
                train=[r for r in train if domain.groups[r.stem] in good]
            net=learners(train,arm,f'B{j}',cache)
        else:net=frozen
        out,v,part=predict(rows,*net)
        z[keep]=out;seeds[:,keep]=v;parts.append(part)
    assert np.isfinite(z).all() and np.isfinite(seeds).all()
    bad=sum(r['fallback'] for r in parts)
    info=dict(count=len(z),fallback=bad,fallback_fraction=bad/len(z),
        mean_kl=sum(r['kl_sum'] for r in parts)/len(z),mass_error=max(r['mass_error'] for r in parts))
    for name in ('learnt','baseline','delta'):
        n,d=np.sum([r[name] for r in parts],axis=0)
        info[name+'_pair_concordance']=n/d if d else None
    return z,seeds,info

def contrast(rows,a,b,alpha=.05):
    pts=np.array(rows[a]['ap'])-rows[b]['ap']
    draws=rows[a]['draws']-rows[b]['draws']
    return dict(delta_pp=pts.tolist(),ci=np.quantile(draws,[alpha/2,1-alpha/2],0).T.tolist(),
                conf=1-alpha,se=np.std(draws,axis=0,ddof=1).tolist(),
                strata_delta={k:(np.array(v)-rows[b]['strata'][k]).tolist() for k,v in rows[a]['strata'].items()})

def evaluate(domain,name,rows,arm,cache,frozen=None):
    path=RESULT/f'{name}_{arm}.json'; raw=RESULT/f'{name}_{arm}.npz'
    if path.exists() and raw.exists():
        rows[arm]=dict(read(path),draws=np.load(raw)['draws']);return
    t=time.monotonic();p=time.process_time()
    z,seeds,info=predict_all(domain,arm,cache,frozen)
    pred=domain.ref if arm=='W0' else domain.predictions(z)
    rec,dist=scores(domain,pred)
    rec.update(geometry=geometry_stats(domain.rows,pred),diagnostic=info)
    if seeds is not None:
        rec['individual_seed_ap']=[point(domain.gt,domain.predictions(y)).tolist() for y in seeds]
    np.savez_compressed(raw,coords=z,draws=dist)
    rec.update(wall_s=time.monotonic()-t,cpu_s=time.process_time()-p,cache_sha=sha(raw))
    write(path,rec);rows[arm]=dict(rec,draws=dist)
    print(name,arm,rec['ap'],rec['wall_s'],flush=True)

def compact(rows):
    return {k:{f:v for f,v in r.items() if f!='draws'} for k,r in rows.items()}

def analysis(domain,name,arms,cache,frozen=None):
    rows={}
    for arm in arms:evaluate(domain,name,rows,arm,cache,frozen)
    vs={arm:contrast(rows,arm,'W0',.05/3 if name=='D1' and arm in ('W1','W3','W4') else .05)
           for arm in arms if arm!='W0'}
    upper=vs['O-hull']['delta_pp'][0]
    out=dict(data=domain.info,arms=compact(rows),vs_W0=vs,
             capture={k:r['delta_pp'][0]/upper if upper else None for k,r in vs.items()})
    return out,rows

def gate_a(rows):
    diff={k:(r['ap'][0]-rows['W0']['ap'][0]) for k,r in rows.items()}
    checks={};qualified=[]
    for arm in ('W1','W3','W4'):
        c=contrast(rows,arm,'W0',.05/3)
        d=c['delta_pp'];lo,hi=c['ci'][0]
        flags=dict(gain=d[0]>=.10,lower=lo>0,strict=d[-1]+d[-2]>0,safety=d[1]>=-.10,
                   permutation=diff['PERM']<.5*d[0])
        if all(flags.values()):qualified.append(arm)
        interpretation=('passed' if all(flags.values()) else
          'negative' if hi<0 else 'too_small' if hi<.1 else 'underpowered' if lo<=0 and hi>=.50 and c['se'][0]>.25 else
          'inconclusive' if lo<=0 else 'failed_point_or_secondary')
        checks[arm]=dict(flags=flags,interpretation=interpretation)
    dyn=[k for k in ('W3','W4') if k in qualified and diff[k]>max(diff['W1'],diff['W0-med'])]
    relation=contrast(rows,'W4','W3');increment=relation['ci'][0][0]>0
    winner=(dyn[0] if len(dyn)==1 else ('W4' if increment else 'W3') if dyn else 'W1' if 'W1' in qualified else None)
    return dict(checks=checks,winner=winner,qualified=qualified,H1=dyn,H2=winner=='W1',relation_increment=increment,
                W4_W3=relation,W3_W2=contrast(rows,'W3','W2'),median_se_gt_quarter=contrast(rows,'W0-med','W0')['se'][0]>.25)

def run():
    RESULT.mkdir(exist_ok=True)
    cache=read(RESULT/'train.json') if (RESULT/'train.json').exists() else {}
    for m in ('D','R'):
        p=DIR/m
        assert not read(p/'single.json')['review'] or (p/'review-cleared.json').exists()
    out=dict(metrics_pct=METRICS,protocol=sha(SRC/'FREEZE.md'),code={f.name:sha(f) for f in SRC.glob('*.py')},
             historical_H600_reuse=True,production=False)
    def save(stage):
        out.update(status=stage,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,process_cpu=time.process_time())
        write(RESULT/'lgf.json',out);print('STATUS',stage,flush=True)
    b=Domain('B'); write(RESULT/'Bfolds.json',b.fold)
    a,rows=analysis(b,'D1',['W0','W0-med','W1','W2','W3','W4','PERM','O-edge','O-hull'],cache)
    out['D1']=a;gate=a['gate']=gate_a(rows)
    winner=gate['winner']
    if not winner:
        lc=False
        if a['vs_W0']['W3']['delta_pp'][0]>0:
            evaluate(b,'D1',rows,'LC50',cache)
            a['arms']=compact(rows)
            a['vs_W0']['LC50']=contrast(rows,'LC50','W0')
            gate['learning_curve']=contrast(rows,'W3','LC50')
            lc=gate['learning_curve']['delta_pp'][0]>=.05
        gate['tier2_research_flag_only']=lc or any(r['interpretation']=='underpowered' for r in gate['checks'].values())
        save('stop_G-A');return
    save('G-A_passed')
    model=learners(b.train,winner,'B_all',cache)
    for stage in ('D2','D3'):
        h=Domain('H',transfer=stage=='D3')
        result,vals=analysis(h,stage,['W0','W0-med',winner,'O-edge','O-hull'],cache,model)
        out[stage]=result;main=result['vs_W0'][winner];delta=main['delta_pp']
        flags=dict(gain=delta[0]>=(.1 if stage=='D2' else .05),lower=main['ci'][0][0]>0,safety=delta[1]>=-.1)
        if stage=='D2':flags.update(new=main['strata_delta']['new'][0]>=0)
        else:result['transfer_ratio']=delta[0]/out['D2']['vs_W0'][winner]['delta_pp'][0]
        result['gate']=flags
        if not all(flags.values()):
            save('stop_G-B' if stage=='D2' else 'stop_G-C');return
        save('G-B_passed' if stage=='D2' else 'G-C_passed')
    # D4 is a separate, clocked invocation; no learned strong-pool supervision.
if __name__=='__main__':run()

