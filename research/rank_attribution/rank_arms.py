"""Frozen 427da40 §4A: fixed identities and score-only cross/local/shuffle."""
from collections import Counter,defaultdict
from dataclasses import replace
import math
import struct


def require(ok, message):
    if not ok:raise ValueError(message)


def key(b):
    require(type(b.category) is int and 0<=b.category<12 and len(b.xywh)==4
            and all(map(math.isfinite,b.xywh)) and math.isfinite(b.confidence)
            and 0<=b.confidence<=1,'nonfinite/untrusted final row')
    return b.category,struct.pack('!4d',*b.xywh)


def lookup(rows):
    d={key(r):i for i,r in enumerate(rows)}
    require(len(d)==len(rows),'exact duplicate final geometry: row identity unavailable')
    return d


def order(ids, scores):
    return tuple(sorted(ids,key=lambda j:-scores[j]))


def deciles(xs):
    s=sorted(xs);n=len(s)-1
    def q(i):
        a,b=divmod(i*n,10)
        return s[a]+(s[min(n,a+1)]-s[a])*(b/10)
    return tuple(q(i) for i in range(1,10))


def construct(ref,full,stems):
    """Return R-order rows with only scores replaced; FULL archival order stays separate."""
    require(tuple(ref)==tuple(full)==tuple(stems),'archive image order differs')
    groups=defaultdict(list); buckets=defaultdict(list); stats=Counter()
    qref={};data={a:{} for a in ('CROSS','LOCAL','SHUFFLE')}
    for s in stems:
        rr,ff=ref[s],full[s]; old=lookup(rr); new=lookup(ff)
        require(0<=len(rr)<=100 and set(old)==set(new),'A-raw original geometry/seat identity not exact')
        r=[b.confidence for b in rr]; f=[ff[new[key(b)]].confidence for b in rr]
        qref[s]=r; parts=defaultdict(list)
        for j,b in enumerate(rr):parts[b.category].append(j)
        ref_global=tuple(range(len(rr)))
        require(order(ref_global,r)==ref_global,'archival S0 row order not stable score descending')
        require(tuple(old[key(b)] for b in ff)==order(ref_global,f),
                'A-raw original stable score-order linkage differs; not safe to infer an identity')
        cross=list(r);local=list(r)
        for k,ids in sorted(parts.items()):
            rseq=order(ids,r);aseq=order(ids,f)
            sr=tuple(r[j] for j in rseq); sa=tuple(f[j] for j in aseq)
            for j,v in zip(rseq,sa,strict=True):cross[j]=v
            for j,v in zip(aseq,sr,strict=True):local[j]=v
            groups[k].append((s,rseq,sr,sa))
            rho=order(ids,local)
            stats['image_class_groups']+=1;stats['rows']+=len(ids)
            stats['full_order_changed_groups']+=rseq!=aseq;stats['local_order_changed_groups']+=rseq!=rho
            stats['local_effective_changed_rank_positions']+=sum(a!=b for a,b in zip(rseq,rho))
            stats['local_rank_constrained_by_ties_groups']+=rho!=aseq
            stats['cross_changed_score_rows']+=sum(r[j]!=cross[j] for j in ids)
            stats['local_changed_score_rows']+=sum(r[j]!=local[j] for j in ids)
            require(order(ids,cross)==rseq,'CROSS should preserve exact same-image/class order')
            require(tuple(sorted((local[j] for j in ids),reverse=True))==sr,'LOCAL changed old score multiset')
        for a,p in [('CROSS',cross),('LOCAL',local),('SHUFFLE',cross.copy())]:data[a][s]=p
    for c,gs in groups.items():
        cuts=deciles([g[2][0] for g in gs])
        for g in gs:
            buckets[c,len(g[1]),sum(g[2][0]>=v for v in cuts)].append(g)
    stats['shuffle_buckets']=len(buckets)
    for batch in buckets.values():
        batch.sort(key=lambda x:x[0]);stats['shuffle_singleton_groups']+=len(batch)==1
        sources=batch[1:]+batch[:1]
        for (stem,ix,ra,vec),(to,_,_,other) in zip(batch,sources,strict=True):
            stats['shuffle_donor_moved_groups']+=stem!=to
            stats['shuffle_donor_moved_rows']+=len(ix)*(stem!=to)
            stats['shuffle_effectively_changed_groups']+=vec!=other
            stats['shuffle_effectively_changed_rows']+=sum(a!=b for a,b in zip(vec,other))
            for j,c in zip(ix,other,strict=True):data['SHUFFLE'][stem][j]=c
            require(order(sorted(ix),data['SHUFFLE'][stem])==ix,'shuffle changed local identity order')
    result={a:{s:[replace(b,confidence=v) for b,v in zip(ref[s],p,strict=True)] for s,p in pool.items()} for a,pool in data.items()}
    for a,pool in result.items():
        require(all([key(b) for b in pool[s]]==[key(b) for b in ref[s]] for s in stems),'fixed primary seat changed')
    return result,stats


def support(ref,new,stems):
    """Final-value sets only. Never assert membership, provenance or cross-arm scores."""
    a={s:lookup(ref[s]) for s in stems};b={s:lookup(new[s]) for s in stems}
    common={s:a[s].keys() & b[s].keys() for s in stems}
    c=Counter()
    for s in stems:
        keys=common[s]; c.update(old_total=len(a[s]),new_total=len(b[s]),shared=len(keys),
          old_exclusive=len(a[s])-len(keys),new_exclusive=len(b[s])-len(keys),
          shared_score_changed=sum(ref[s][a[s][k]].confidence!=new[s][b[s][k]].confidence for k in keys),
          shared_ordinal_changed=sum(a[s][k]!=b[s][k] for k in keys),changed_geometry_images=int(set(a[s])!=set(b[s])))
    return common,c
