"""Frozen E1--E3 selection, no labels, no extra credit or WBF."""
from collections import defaultdict, Counter
import numpy as np
TS=np.arange(50,100,5)/100.
ARMS=('A','O','C','G','P')
POOLS=('P2E2','P13E2')
ENDPTS=('ORDINARY','CONTEXT')

def rows(a):
    return np.asarray(a,dtype=np.float64).reshape(-1,6)

def ious(q,p):
    a,b=rows(q),rows(p)
    qlo=a[:,1:3]-a[:,3:5]/2; qhi=a[:,1:3]+a[:,3:5]/2
    plo=b[:,1:3]-b[:,3:5]/2; phi=b[:,1:3]+b[:,3:5]/2
    inter=np.maximum(0,np.minimum(qhi[:,None,:],phi)-np.maximum(qlo[:,None,:],plo)).prod(axis=2)
    den=(a[:,3]*a[:,4])[:,None]+b[:,3]*b[:,4]-inter
    x=np.divide(inter,den,out=np.zeros_like(inter),where=den>0)
    return np.where(a[:,0,None]==b[:,0],x,0.)

def endpoints(A,d,cutoff,valid,box,stats,tag):
    eligible=[]
    for src,b,n,kind,pos,where in d['BYPASS']:
        if (pos is None or pos[2]<=cutoff or pos[4]):continue
        assert n==1 and len(src)==1 and not pos[5] and kind=='new_source_only'
        j=src[0]
        assert (0<=j<len(d['native']) and d['native'][j][0]==b[0] and where=='scored')
        stats[f'{tag}/suppressed_valid_at_credit']+=1
        if valid(box(b)):eligible.append((j,b,float(pos[2])))
    candidates=rows([b for _,b,_ in eligible])
    M=ious(candidates,A)
    out={}
    for (j,b,s),r in zip(eligible,M,strict=True):
        if not len(A) or r.max()<=.90:
            stats[f'{tag}/no_anchor_above_90']+=1
            continue
        if r.max()>=.98:
            stats[f'{tag}/near_duplicate_ge_98']+=1
            continue
        i=int(r.argmax()) # First A position wins exact tie.
        if i not in out or (s,-j)>(out[i][2],-out[i][0]):
            out[i]=(j,b,s)
    stats[f'{tag}/anchors_with_one_candidate']+=len(out)
    return out

def witnesses(A,bank):
    bank=rows(bank)
    if not len(A) or not len(bank):return {}
    M=ious(bank,A)
    pos=M.argmax(axis=1);mx=M[np.arange(len(bank)),pos]
    ans={}
    for j,i in enumerate(pos):
        if mx[j]<.75:continue
        if i not in ans or bank[j,5]>ans[i][5]:
            ans[i]=bank[j] # Original row sequence resolves ties.
    return ans

def make_menu(z,rf,lt,box,valid,submit,cutoff,stats):
    A=z['ORDINARY']['prediction']; A0=[box(q) for q in A]
    assert submit(A0,0)==A0 and len(A0)<=100
    O,C=(endpoints(A,z[k],cutoff,valid,box,stats,k) for k in ENDPTS)
    stats['ORDINARY/anchors_without_CONTEXT']+=len(set(O)-set(C))
    stats['CONTEXT/anchors_without_ORDINARY']+=len(set(C)-set(O))
    elig={}
    for j in sorted(set(O)&set(C)):
        if O[j][1][1:5]==C[j][1][1:5]:
            stats['shared_anchors_identical_coords']+=1;continue
        p=.03*A[j][5]
        o=[*O[j][1][:5],p];c=[*C[j][1][:5],p]
        assert o[0]==c[0]==A[j][0] and valid(box(o)) and valid(box(c))
        elig[j]=(o,c,O[j][0],C[j][0])
    stats['eligible_menu_positions']+=len(elig)
    if not elig:return {'A':A,'order':[('A',q) for q in range(len(A))],'menus':{}}
    ins={j:box(v[0]) for j,v in elig.items()}
    identity={id(q):('A',j) for j,q in enumerate(A0)}|{id(q):('H',j) for j,q in ins.items()}
    order=[identity[id(q)] for q in submit(A0+list(ins.values()),0)]
    stats['displaced_A_seats']+=len(A)-sum(k=='A' for k,_ in order)
    n=sum(q[0]=='H' for q in order)
    stats['sat_menu_positions']+=n
    if not n:return {'A':A,'order':order,'menus':{}}
    R=witnesses(A,rf);L=witnesses(A,lt)
    prefix=[];menus={}
    for k,j in order:
        if k=='A':
            prefix.append(A[j]);continue
        o,c,oi,ci=elig[j]
        wb=[w[j] for w in (R,L) if j in w]
        stats[f'positions_with_{len(wb)}_witnesses']+=1
        if wb:
            seen=ious(wb,prefix).max(axis=1,initial=0.)
            sims=ious(wb,[o,c])
            gain=((seen[:,None,None]<TS) & (TS<=sims[:,:,None])).sum(axis=(0,2))
            g0,g1=map(int,gain)
        else:g0=g1=0
        g=int(g1>g0)
        stats['gain_ties']+=int(g1==g0)
        stats['G_CONTEXT_positions']+=g
        menus[j]=dict(o=o,c=c,oi=oi,ci=ci,g=g,p=g)
        prefix.append(c if g else o)
    return {'A':A,'order':order,'menus':menus}

def permute(frames,stats):
    group=defaultdict(list)
    for stem,f in frames.items():
        a=f['A']
        for j,m in f['menus'].items():
            group[(a[j][0],min(9,j*10//len(a)))].append((stem,j,m))
    for v in group.values():
        v.sort(key=lambda x:(x[0],x[1]))
        g=[x[2]['g'] for x in v]
        for x,p in zip(v,g[-1:]+g[:-1],strict=True):
            m=x[2];m['p']=p;stats['P_positions_flipped']+=int(m['p']!=m['g'])
    assert sum(m['g'] for v in group.values() for _,_,m in v)==sum(
        m['p'] for v in group.values() for _,_,m in v)

def outputs(f,box,submit):
    a=f['A'];order=f['order'];z={'A':a}
    for arm in ARMS[1:]:
        b=[]
        for role,j in order:
            if role=='A':b.append(a[j]);continue
            m=f['menus'][j]
            choice=0 if arm=='O' else 1 if arm=='C' else m[arm.lower()]
            b.append(m['c'] if choice else m['o'])
        assert submit([box(q) for q in b],0)==[box(q) for q in b] and len(b)==len(order)
        z[arm]=b
    # Exact no-label seat, class, score and count invariance across the four additions.
    sig=lambda ar:[(x[0],x[5]) for x in ar]
    assert all(sig(z[k])==sig(z['O']) for k in ARMS[1:])
    return z
