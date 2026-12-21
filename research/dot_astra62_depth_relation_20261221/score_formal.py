"""Frozen P0 ×2 mature paired replay, reusing E5 F and exact parent scores."""
import collections,ctypes,fcntl,gzip,hashlib,json,math,os,resource,select,sys,time
from pathlib import Path
from formal import ID,R,BASE,P0,F_SHA,G_SHA,ARMS,need,rd,gz,sha,Q,SRC,Mask_E5,UPC,P0_TERM,PY
P0_SCORE=P0/'formal/score-recovery-1797851478629734975'
SCORE_SHA='b18f92d5024af88bd2dfc0eac91a239f718b562960b33abc3647558c60dea4b9'
HELPER_SHA='484d8afd8a1dc975c54e0b7d635603615c8ef27848e4cfb2cbeb57708ea10278'
GEOM=X=R/'runs/research'
def ticket(wait):
    f=BASE/'formal/export/complete.json'
    lib=ctypes.CDLL(None,use_errno=True)
    fd=lib.inotify_init1(os.O_NONBLOCK|os.O_CLOEXEC)
    need(fd>=0 and lib.inotify_add_watch(fd,os.fsencode(Q.parent),0x80)>=0,'real R5 atomic commit watcher')
    try:
        while True:
            v=[q for q in rd(Q)['tasks'] if q['spec']['id']==ID]
            need(len(v)==1,'one formal registered depth experiment')
            x=v[0];r=x.get('formal_terminal') or {}
            if x['status']=='done':
                need(x.get('task_outcome')=='COMPLETED' and not x.get('pid') and x['release_proof']['safe'] and
                     x['release_proof']['kernel_gpu_lock']['safe'] and r['kind']=='fresh' and r['path']==str(f) and r['sha256']==sha(f),'real resource release and formal seal')
                return f
            need(x['status'] in ('queued','running') and wait,'no completed depth H600: '+x['status'])
            if select.select([fd],[],[],1800)[0]:
                while True:
                    try:os.read(fd,65536)
                    except BlockingIOError:break
    finally:os.close(fd)
def run(inf):
    need(Path.cwd()==R and Path(sys.executable)==PY and os.getenv('CUDA_VISIBLE_DEVICES')=='' and 'torch' not in sys.modules,'pure canonical CPU only')
    # Score containment and previous E5 F assets are independently pinned.
    need(sha(P0/'score_p0.py')==HELPER_SHA and sha(P0_SCORE/'complete.json')==SCORE_SHA,'archived stable scorer/F proof')
    q=rd(inf); f0=rd(P0_SCORE/'complete.json')
    need(q['outcome']=='DEPTH_CST_H600_COMPLETE' and q['images']==600 and q['labels_read'] is False and q['test1000'] is False and q['reused_F']==F_SHA and q['reused_F_geometry']==G_SHA and q['frozen_E5']==Mask_E5() and q['frozen_protocol']==UPC and q['native_nms']==.7 and set(q['candidates'])==set(ARMS) and q['no_depth_F_exact']>0 and min(q['triggered_feature_images'].values())>0,'sealed intervention and F')
    need(f0['export_sha256']==P0_TERM and f0['prelabel_sha256']==sha(P0_SCORE/'before-labels.json'),'exact archived F reused')
    import importlib.util
    sp=importlib.util.spec_from_file_location('frozen_depth_replay',P0/'score_p0.py');P=importlib.util.module_from_spec(sp);sys.modules[sp.name]=P;sp.loader.exec_module(P)
    o=BASE/'score'
    if o.exists():need(not (o/'complete.json').exists(),'preserve sealed score');o=BASE/('score-recovery-'+str(time.time_ns()))
    o.mkdir(mode=0o700);(o/'numba-cache').mkdir();os.environ['NUMBA_CACHE_DIR']=str(o/'numba-cache')
    gpu=BASE/'formal/export'; orig=P0/'formal/export'; need(sha(orig/'geometry.json.gz')==G_SHA and sha(orig/'F.json.gz')==F_SHA,'old F input hashes')
    raw={a:gz(P.pin(gpu/(a+'.json.gz'),q['candidates'][a])) for a in ARMS}
    for a,v in raw.items():
        need(len(v)==600 and all(len(q)<=300 and all(len(r)==6 and type(r[0]) is int and 0<=r[0]<12 and all(math.isfinite(x) for x in r) and min(r[1:5])>0 and max(r[1:5])<=1 and .001<=r[5]<=1 for r in q) for q in v.values()),'valid frozen native seats')
    clk=time.monotonic(); opened=False
    def audit(event,args):
        if event in ('subprocess.Popen','os.system','os.posix_spawn','socket.connect'):raise PermissionError('no extra process')
        if not opened and event=='open' and isinstance(args[0],(str,bytes,os.PathLike)) and Path(os.fsdecode(args[0])).name in {'truth.json.gz','gt.json','labels.json'}:raise PermissionError('seal before labels')
    sys.addaudithook(audit)
    def beat():
        need('torch' not in sys.modules,'pure scoring no GPU')
        u=resource.getrusage(resource.RUSAGE_SELF)
        return dict(cpu_s=u.ru_utime+u.ru_stime,wall_s=time.monotonic()-clk,rss_mib=u.ru_maxrss/1024)
    np,E,O,stems,aa,streams,l,b,idx,h2,sealed,seal=P.replay(raw,beat,o,sha(inf))
    opened=True
    e0=X/'e4-independent-set-20261219a-r2/source/e4_assets.py';b0=X/'astra-fusion-round3-b1-20261219a-source/b1.py'
    EA=P.mod(P.pin(e0,'4cef65d4c5d34270ddc2af7c3b1251e5fff5ec7bd0b4f004d265f78fb9f035ff'),'depth_ea')
    BA=P.mod(P.pin(b0,'d637feab87546d53d85e8675ef9c1684f1afbe21e1695292d8cc03eada335c4f'),'depth_ba')
    spec,canon=EA.canonical();need(list(canon)==list(stems),'exact official roster')
    group,novel=EA.subgroup_inputs(spec,stems);gt=BA.truth_from_spec(EA,spec,stems,E);w,n=BA.get_weights(E,np,group,stems,novel,gt)
    need(len(stems)==600 and len(novel)==145 and sum(map(len,gt.values()))==4028,'exact scene/GT axes')
    scens=np.array([str(group[s][0]) for s in stems for _ in gt[s]])
    classes=np.array([r.category for s in stems for r in gt[s]])
    nov=np.array([s in novel for s in stems for _ in gt[s]])
    hashes={}
    def old(k):
        f=k+'.npz'
        with np.load(P.pin(P0_SCORE/f,f0['arrays'][f]),allow_pickle=False) as r:
            need(r['stems'].tolist()==list(stems) and r['winners'].shape==(4028,10),'archived F/A identities')
            return {k:r[k] for k in ('ap','winners','per_class')}
    def assess(k):
        y=BA.assess(E,np,gt,gz(sealed(k)),stems,w,n,beat,official=True); f=o/(k+'.npz')
        with f.open('xb') as fp:np.savez_compressed(fp,stems=stems,**{k:y[k] for k in ('ap','winners','per_class')});fp.flush();os.fsync(fp.fileno())
        hashes[f.name]=sha(f);return y
    def row(y):
        return dict(mAP_pct=float(y['ap'][0,0]),ap_by_iou_pct=y['ap'][0,1:11].tolist(),new145_pct=y['ap'][606,:11].tolist(),
                    per_class_pct=dict(zip(E.CLASSES,y['per_class'].mean(1).tolist())))
    contrasts=[('A','C'),('A','S'),('A','T'),('A','F'),('F','T'),('S','T'),('C','T')]
    def measure(a,b):
        p=P.paired(np,a,b);ng=(b['winners']>=0)&(a['winners']<0);nl=(b['winners']<0)&(a['winners']>=0)
        p['new145_delta_pp']=(b['ap'][606,:11]-a['ap'][606,:11]).tolist()
        p['class_delta_pp']=dict(zip(E.CLASSES,(b['per_class']-a['per_class']).mean(1).tolist()))
        p['new145_actual_newTP']=ng[nov].sum(0).tolist();p['new145_actual_lostTP']=nl[nov].sum(0).tolist()
        p['new_scenes']=[len(set(scens[ng[:,j]])) for j in range(10)];p['lost_scenes']=[len(set(scens[nl[:,j]])) for j in range(10)]
        p['new_by_cls']={k:ng[classes==j].sum(0).tolist() for j,k in enumerate(E.CLASSES)}
        p['lost_by_cls']={k:nl[classes==j].sum(0).tolist() for j,k in enumerate(E.CLASSES)}
        return p
    def get(res):
        return dict(arms={k:row(v) for k,v in res.items()}, contrasts={y+'-'+x:measure(res[x],res[y]) for x,y in contrasts if x in res and y in res})
    singles={'F':old('single-F'),**{a:assess('single-'+a) for a in ARMS}}
    pools={};paired={}
    sf=O.E.unpack(gz(orig/'F.json.gz'))
    for p in P.P:
        active={'A':old(p+'-A'),'F':old(p+'-F'),**{a:assess(p+'-'+a) for a in ARMS}}
        O.switch(p);r=get(active);r['candidate_transfer']={}
        def cached(s):
            z=[v[s] for _,v,_ in O.streams]+[l[s],b[s]];z[idx]=h2[s]
            return [q for v in z for q in v]
        final=O.E.unpack(aa[p])
        for a,v in active.items():
            if a=='A':continue
            x,k=P.compare(np,E,stems,gt,cached,final,sf if a=='F' else streams[a],active['A'],v)
            r['candidate_transfer'][a]={i:j for i,j in x.items() if i not in ('ref_pct','paired_scene_ci95_pp','append_pct','delta_pp','gained','lost','class_delta_pp')}
        pools[p]=r;paired[p]={k:v['winners']>=0 for k,v in active.items()}
    rs={}
    a1,a2=[paired[k] for k in P.P]
    for x,y in contrasts:
        rs[y+'-'+x]=dict(new_both=((a1[y]&~a1[x])&(a2[y]&~a2[x])).sum(0).tolist(),lost_both=((a1[x]&~a1[y])&(a2[x]&~a2[y])).sum(0).tolist())
    oldgeom=gz(orig/'geometry.json.gz');geo=gz(P.pin(gpu/'geometry.json.gz',q['geometry_sha']))
    need(set(oldgeom)==set(geo)==set(stems),'native RPN proposal axes')
    axis=np.array(E.IOU_THRESHOLDS)
    def hit(target,rows):
        x=np.asarray([a.xyxy for a in target]).reshape(-1,4);y=np.asarray(rows).reshape(-1,4)
        if len(y)==0:return np.zeros((len(x),len(axis)),bool)
        i=np.maximum(0,np.minimum(x[:,None,2:],y[None,:,2:])-np.maximum(x[:,None,:2],y[None,:,:2])).prod(2)
        u=(x[:,2:]-x[:,:2]).prod(1)[:,None]+(y[:,2:]-y[:,:2]).prod(1)[None,:]-i
        return np.divide(i,u,out=np.zeros_like(i),where=u>0).max(1)[:,None]>=axis
    mask={}
    for a in ('F',*ARMS):mask[a]=np.concatenate([hit(gt[s],(oldgeom if a=='F' else geo)[s][a]) for s in stems])
    gm={}
    for tag,sel in [('all',np.ones(4028,dtype=bool)),('new145',nov)]:
        gm[tag]=dict(covered={a:m[sel].sum(0).tolist() for a,m in mask.items()},contrasts={y+'-'+x:dict(gained=(mask[y]&~mask[x])[sel].sum(0).tolist(),lost=(mask[x]&~mask[y])[sel].sum(0).tolist()) for x,y in contrasts if x in mask})
    gm['retained_native_RPN_box_counts']={a:sum(len((oldgeom if a=='F' else geo)[s][a]) for s in stems) for a in mask}
    gm['proposal_geometry_changed_images_vs_F']={a:sum(geo[s][a]!=oldgeom[s]['F'] for s in stems) for a in ARMS}
    P.emit(o/'complete.json',dict(outcome='DEPTH_CST_FORMAL_DUAL_SCORED',frozen_protocol=UPC,F_reused=True,archived_F_score_sha=SCORE_SHA,
          export_sha=sha(inf),prelabel_sha=seal,arrays=hashes,thresholds=E.IOU_THRESHOLDS,single=get(singles),pools=pools,
          dual_same_gt=rs,native_RPN_geometry=gm,resources=beat(),gpu=False,test1000=False))
if __name__=='__main__':
    need(sys.argv[1:] in (['wait'],['formal']),'only formal CPU entry')
    inf=ticket(sys.argv[1]=='wait')
    with (R/'runs/ops/cpu-sidecar-guard-20261217a/replay-heavy.lock').open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_EX);run(inf)
