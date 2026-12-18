"""Tiny descriptive analysis of shipment metadata; fractions in pp, not underlying platform scores."""
import csv
import json
import math
import html
import statistics
from collections import defaultdict
from itertools import combinations
from decimal import Decimal
from pathlib import Path

D=Decimal
HERE=Path(__file__).resolve().parent
def read(n): return list(csv.DictReader((HERE/n).open()))
P={r['package']:r for r in read('submissions.csv')}
M=read('measurements.csv')
Q=[]; groups=defaultdict(list)
for a in M:
    p=P[a['package']]
    if p['status']!='scored' or not p['display_pct'] or not a['local_delta_pp']:
        continue
    x=D(a['local_delta_pp']); y=D(p['display_pct'])-D(p['parent_display_pct'])
    key=a['series']
    row=(x,y,p['online_parent'],a['package'],p['type'],a['fidelity'])
    Q.append((a,row))
    groups[key].append(row)

def rank(seq):
    r=[0.0]*len(seq)
    s=sorted(enumerate(seq),key=lambda q:q[1]); a=0
    while a<len(s):
        b=a+1
        while b<len(s) and s[b][1]==s[a][1]: b+=1
        for k,_ in s[a:b]: r[k]=(1+a+b)/2
        a=b
    return r

def rho(x,y):
    if len(x)<2 or len(set(x))<2 or len(set(y))<2: return None
    return statistics.correlation(list(map(float,x)),list(map(float,y)))

def tau(x,y):
    agree=bad=xt=yt=0
    for k,l in combinations(range(len(x)),2):
        dx=x[k]-x[l]; dy=y[k]-y[l]
        if dx*dy>0: agree+=1
        elif dx*dy<0: bad+=1
        elif dx==0 and dy!=0: xt+=1
        elif dx!=0 and dy==0: yt+=1
    den=(agree+bad+xt)*(agree+bad+yt)
    return (agree-bad)/math.sqrt(den) if den else None

def sign(x): return int(x>0)-int(x<0)

def calc(rows):
    n=len(rows)
    x=[r[0] for r in rows]; y=[r[1] for r in rows]
    known=[(a,b) for a,b in zip(x,y) if a and b]
    match=sum(sign(a)==sign(b) for a,b in known)
    unresolved=sum(bool(a) and not b for a,b in zip(x,y))
    positive=[b for a,b in zip(x,y) if a>0]
    wins=sum(b>0 for b in positive)
    ties=sum(b==0 for b in positive)
    losses=sum(b<0 for b in positive)
    # Identifiable rank agreement, for deltas not x-level scores. Different parents
    # have independent +/-0.10pp conservative errors, hence separation >0.20.
    # Same verified parent cancels; monotone quantization orders differing displays.
    certain_agree=certain_bad=ambiguous=0
    for aa,bb in combinations(rows,2):
        dx=aa[0]-bb[0];dy=aa[1]-bb[1]
        if not dx: continue
        amp=D(0) if aa[2]==bb[2] else D('.2')
        if abs(dy)>amp:
            if dx*dy>0: certain_agree+=1
            else: certain_bad+=1
        else: ambiguous+=1
    return dict(n=n, pearson=rho(x,y),spearman=rho(rank(x),rank(y)),kendall_tau_b=tau(x,y),
                online_win=sum(a>0 for a in y),online_tie=sum(a==0 for a in y),online_loss=sum(a<0 for a in y),
                directional_match=match,directional_identified=len(known),
                directional_nonzero_local=sum(bool(v) for v in x),directional_unresolved=unresolved,
                positive_n=len(positive),positive_wins=wins,positive_ties=ties,positive_losses=losses,
                pair_order_certain_agree=certain_agree,pair_order_certain_disagree=certain_bad,pair_order_unresolved=ambiguous)

for domain in ('P2E2','P13E2'):
    base='H600 IRX S0 '+domain
    if base in groups: groups[base+' incl. final score-only stage sensitivity']=groups[base]+groups['H600 IRX S0 score_only '+domain]
groups['Current exact 26-stream full RealHS holdout']=[]
s={"coverage":{"packages":len(P),"with_confirmed_display":sum(bool(r['display_pct']) for r in P.values()),
               "paired_packages":len({r[3] for _,r in Q}),"matched_pairs":len(Q),
               "exact_current_full_RealHS_pairs":0,
               "notes":"Descriptive only; same package appears in distinct source/pool series, never summed for inference."},
   "strata":{k:calc(v) for k,v in sorted(groups.items())},
   "within_strata_by_intervention":{},
   "sensitivity_leave_one_type_out":{}}
for k,v in sorted(groups.items()):
    types=sorted({r[4] for r in v})
    if len(types)>1:
        s["within_strata_by_intervention"][k]={t:calc([r for r in v if r[4]==t]) for t in types}
        if len(v)>=5:
            s["sensitivity_leave_one_type_out"][k]={t:calc([r for r in v if r[4]!=t]) for t in types}
(HERE/'statistics.json').write_text(json.dumps(s,indent=2)+'\n')
def f(x): return '—' if x is None else f'{x:+.3f}'
lines=['|Series|n|Pearson|Spearman|Kendall τb|Direction, identified|Positive-local → online W/T/L|',
       '|---|---:|---:|---:|---:|---:|---:|']
for k,a in s['strata'].items():
    lines.append(f"|{k}|{a['n']}|{f(a['pearson'])}|{f(a['spearman'])}|{f(a['kendall_tau_b'])}|{a['directional_match']}/{a['directional_identified']}|{a['positive_wins']}/{a['positive_ties']}/{a['positive_losses']} (n={a['positive_n']})|")
(HERE/'TABLE.md').write_text('\n'.join(lines)+'\n')
print(s['coverage'])
print('\n'.join(lines))

# Self-contained scatter chart, faceted to avoid pooling across scoring contracts.
facets=['H600 historical R45','H600 backend 2026-12-13 P13E2','H600 IRX S0 P2E2','H600 IRX S0 P13E2']
W=1040; H=660
q=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
   '<rect width="100%" height="100%" fill="#fbfcff"/>',
   '<text x="32" y="34" font-family="system-ui" font-size="22" font-weight="650" fill="#17233b">Offline increment does not consistently predict the submitted increment</text>',
   '<text x="32" y="57" font-family="system-ui" font-size="13" fill="#40506d">Each point uses its own submitted parent. Vertical whiskers: conservative ±0.10 pp from displayed-score precision.</text>']
colors={'loss':'#a4465b','tie':'#496391','gain':'#317d72'}
for i,name in enumerate(facets):
    rr=groups[name]; lx=78+(i%2)*505; ty=111+(i//2)*268; wt=404; ht=167
    xx=[float(r[0]) for r in rr]; yy=[float(r[1]) for r in rr]
    xp=min(0,min(xx))-.04; xq=max(0,max(xx))+.04; yp=min(0,min(yy))-.125; yq=max(0,max(yy))+.125
    def X(x): return lx+(x-xp)/(xq-xp)*wt
    def Y(y): return ty+ht-(y-yp)/(yq-yp)*ht
    q.append(f'<text x="{lx}" y="{ty-17}" font-family="system-ui" font-size="15" font-weight="600" fill="#17233b">{html.escape(name)} (n={len(rr)})</text>')
    q.append(f'<rect x="{lx}" y="{ty}" width="{wt}" height="{ht}" fill="#fff" stroke="#c7d0df"/>')
    for k in (xp,0.,xq):
        q.append(f'<text x="{X(k):.1f}" y="{ty+ht+17}" font-family="system-ui" font-size="11" text-anchor="middle" fill="#40506d">{k:+.2f}</text>')
    for k in (yp,0.,yq):
        q.append(f'<text x="{lx-8}" y="{Y(k)+4:.1f}" font-family="system-ui" font-size="11" text-anchor="end" fill="#40506d">{k:+.2f}</text>')
    q.append(f'<path d="M {X(0):.1f} {ty} V {ty+ht} M {lx} {Y(0):.1f} H {lx+wt}" stroke="#b0b7c5" stroke-dasharray="4 4"/>')
    for x,y,anchor,id,typ,fid in rr:
        z,w=float(x),float(y); c=colors['gain' if y>0 else 'loss' if y<0 else 'tie']
        q.append(f'<path d="M {X(z):.1f} {Y(w-.1):.1f} V {Y(w+.1):.1f}" stroke="{c}" opacity=".45"/>')
        q.append(f'<circle cx="{X(z):.1f}" cy="{Y(w):.1f}" r="4.2" fill="{c}" stroke="#fff" stroke-width=".6"><title>{html.escape(id)}: local {z:+.3f}, displayed {w:+.1f} pp; {html.escape(anchor)}</title></circle>')
    q.append(f'<text x="{lx+wt/2:.1f}" y="{ty+ht+36}" font-family="system-ui" font-size="12" text-anchor="middle" fill="#40506d">Offline Δ mAP (pp)</text>')
q.append('<text x="25" y="318" transform="rotate(-90 25 318)" font-family="system-ui" font-size="12" text-anchor="middle" fill="#40506d">Displayed online Δ mAP (pp)</text>')
q.append('<text x="32" y="631" font-family="system-ui" font-size="12" fill="#40506d">Rose: displayed loss · Blue: unresolved display tie · Teal: displayed gain · These are different validation-stage proxies, not exact 26-stream RealHS holdouts.</text>')
q.append('</svg>')
(HERE/'transfer.svg').write_text('\n'.join(q)+'\n')
