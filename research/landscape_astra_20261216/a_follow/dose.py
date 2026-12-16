"""Only the frozen ordinary positive MAL BCE multipliers; no extra RNG."""
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
import inspect
import json
from pathlib import Path
import random
import textwrap
from types import MethodType
import a0_contract as a0

A0_COMMIT='f82f08e69e1df4c714e2e0acc89badd8df7fef3c'
A0_FILE=Path('runs/research/landscape-a0-20261216a-parser/a0.result.json')
A0_SHA='25bf8ef5d9a2c19e27e150341ed1c3c0e6e0a0814afc6840ef6f8dfd525b45d8'


def schedule(arm):
    a,c=json.loads(a0.read(a0.A)),json.loads(a0.read(a0.C))
    raw=A0_FILE.read_bytes()
    assert sha256(raw).hexdigest()==A0_SHA
    proof=json.loads(raw)
    assert proof['decision']=='PASS_A0_ONLY_PROPOSAL_ELIGIBLE'
    assert proof['eligibility']=={'effective':5093}
    assert proof['assets_sha256']==a0.SOURCES
    im={i['id']:i for i in a['images']}
    stems={k:Path(v['file_name']).stem for k,v in im.items()}
    groups=a0.extract_only_a_groups(a0.read(a0.R4),set(stems.values()))
    byimg={k:[] for k in im}
    cats={k['id']:k['name'] for k in a['categories']}
    sizes={}
    for ann in a['annotations']:
        aid,iid,ci=[ann[k] for k in ('id','image_id','category_id')]
        x=im[iid]
        assert a0.effective(ann,x['width'],x['height'])=='effective'
        bx,by,bw,bh=ann['bbox']
        area=bw*bh
        j=0 if area<32**2 else 1 if area<96**2 else 2
        byimg[iid].append((aid,ci,j))
        l,t=max(0,a0.f32(bx)),max(0,a0.f32(by))
        rr,bb=min(x['width'],a0.f32(a0.f32(bx)+a0.f32(bw))),min(x['height'],a0.f32(a0.f32(by)+a0.f32(bh)))
        sizes[aid]=((l+rr)/(2*x['width']),(t+bb)/(2*x['height']),(rr-l)/x['width'],(bb-t)/x['height'])
    strata=defaultdict(list); group={iid:groups[s] for iid,s in stems.items()}
    for ep,order in zip(a0.EPOCHS,c['order']):
        for i in range(0,len(order),2):
            rows=[(iid,v) for iid in order[i:i+2] for v in byimg[iid]]
            w=Fraction(1,max(1,len(rows)))
            for iid,(aid,ci,j) in rows:
                if cats[ci] in a0.CLS:
                    strata[cats[ci],ep,j].append((aid,w,group[iid]))
    rng=random.Random(a0.SEED)
    weights={}; changes={}
    for cla in a0.CLS:
        rec=proof['summary'][cla]
        g=rec['top_group']; p=Fraction(rec['exact_top_share'])
        d=min(p/2,1-p); hi=1+d/(1-p); lo=1-d/p
        assert (float(lo),float(hi))==(proof['sham_precheck'][cla]['top_scalar'],proof['sham_precheck'][cla]['rest_scalar'])
        assert p>=Fraction(35,100)
        agg, mass, topmass=Fraction(),Fraction(),Fraction()
        for ep in a0.EPOCHS:
            for j in range(3):
                original=strata[cla,ep,j]
                tot=a0.mass(original)
                m=a0.mass([e for e in original if e[2]==g])
                remaining=m
                seq=original.copy()
                if arm=='P':
                    rng.shuffle(seq)
                postmass=Fraction()
                for aid,w,gi in seq:
                    v=(w if gi==g else Fraction()) if arm=='T' else min(w,remaining)
                    remaining-=v
                    agg+=abs(v-(w if gi==g else 0))
                    val=hi+(lo-hi)*v/w
                    assert Fraction(1,2)<=val<=2 and (ep,aid) not in weights
                    weights[ep,aid]=val
                    postmass+=w*val
                assert remaining==0 and postmass==m*lo+(tot-m)*hi
                mass+=tot
                topmass+=m
        assert topmass/mass==p and mass==topmass*lo+(mass-topmass)*hi
        f=agg/mass
        assert f==(0 if arm=='T' else Fraction(proof['sham_precheck'][cla]['exact_fraction']))
        changes[cla]=dict(main_weight=str(lo),other_weight=str(hi),placebo_fraction=str(f),
                          nominal_total=str(mass),nominal_main=str(topmass))
    return c['order'],c['sample_payload_sha256'],byimg,sizes,weights,changes


class Dose:
    def __init__(self,criterion,arm,torch,job):
        self.t=torch
        self.order,self.payload_sha,self.byimg,self.sizes,self.weights,self.proof=schedule(arm)
        self.proof.update(arm=arm,A0_SHA=A0_SHA)
        self.step=0; self.changed_any=False; self.seen=Counter(); self.layers=Counter()
        self.log=[]; self.nominal_target_weight_sums=Counter()
        assert 'mal' in criterion.losses and criterion.num_classes==12
        source=textwrap.dedent(inspect.getsource(criterion.loss_labels_mal))
        tail='    loss = loss.mean(1).sum() * src_logits.shape[1] / num_boxes'
        assert source.count(tail)==1
        code=source.replace(tail,'    loss = __dose.adjust(loss, idx, target_classes_o, targets, indices, num_boxes, outputs, weight)\n'+tail)
        fnspace={}
        ctx=dict(criterion.loss_labels_mal.__func__.__globals__,__dose=self)
        exec(compile(code,'<native exact positive MAL BCE seam>','exec'),ctx,fnspace)
        criterion.loss_labels_mal=MethodType(fnspace['loss_labels_mal'],criterion)

    def bind(self,ep,i,targets):
        assert self.step==(ep-48)*350+i and len(targets)==2
        ids=[int(x['image_id'].item()) for x in targets]
        assert ids==self.order[ep-48][2*i:2*i+2], 'actual loader order differs from original C'
        f=self.t
        buf=[]
        for iid,target in zip(ids,targets):
            exp=self.byimg[iid]
            assert target['labels'].tolist()==[ci for _,ci,_ in exp]
            original=f.tensor([self.sizes[aid] for aid,_,_ in exp],dtype=f.float32).reshape(-1,4)
            flipped=original.clone();flipped[:,0]=1-flipped[:,0]
            b=target['boxes'].as_subclass(f.Tensor)
            assert (f.allclose(b,original,rtol=0,atol=5e-7) or f.allclose(b,flipped,rtol=0,atol=5e-7)), 'source GT rows or weak transform diverged'
            vec=[float(self.weights.get((ep,aid),1)) for aid,_,_ in exp]
            for aid,ci,_ in exp:
                if (ep,aid) in self.weights:
                    self.nominal_target_weight_sums[str(ci)]+=self.weights[ep,aid]/max(1,sum(len(self.byimg[k]) for k in ids))
            buf.append(vec)
        self.coef=buf
        self.act={}; self.used=set()

    def call(self,out,targets,func):
        self.targets=targets
        self.tensors=[self.t.tensor(a,dtype=self.t.float32,device=out['pred_logits'].device) for a in self.coef]
        self.act={id(out):'main',id(out['pre_outputs']):'pre'}
        for k,v in enumerate(out['aux_outputs']): self.act[id(v)]=f'aux{k}'
        if not out['enc_meta']['class_agnostic']:
            for k,v in enumerate(out['enc_aux_outputs']):
                assert v['pred_logits'].shape[-1]==12
                self.act[id(v)]=f'enc{k}'
        forbid=[*out['dn_outputs'],out['dn_pre_outputs']]
        assert len(self.act)==2+len(out['aux_outputs'])+(0 if out['enc_meta']['class_agnostic'] else len(out['enc_aux_outputs']))
        assert all(id(x) not in self.act for x in forbid)
        try:
            r=func()
            assert self.used==set(self.act)
            self.step+=1
            return r
        finally:
            self.act={}
            self.tensors=None
            self.targets=None

    def adjust(self,loss,idx,classes,targets,indices,num_boxes,outputs,original_weight):
        key=id(outputs)
        if key not in self.act:
            self.seen['excluded_native_mal_calls']+=1
            return loss
        assert key not in self.used and targets is self.targets
        self.used.add(key)
        scope=self.act[key]
        self.layers[scope]+=1
        counts=[len(t['labels']) for t in targets]
        assert num_boxes==max(1,sum(counts))
        # Cardinality is exact one-to-one. Index uniqueness is certified in the first 32.
        assert all(len(ai)==len(gi)==n for (ai,gi),n in zip(indices,counts))
        if self.step<32:
            assert all(len(ai.unique())==n and self.t.equal(gi.sort().values,self.t.arange(n,device=gi.device)) for (ai,gi),n in zip(indices,counts))
        factor=self.t.cat([x[gi] for x,(_,gi) in zip(self.tensors,indices)]).to(loss.dtype)
        pos=idx[0],idx[1],classes
        v=loss[pos]
        if self.step<32:
            assert self.t.equal(original_weight[pos],self.t.ones_like(v))
            if bool((factor!=1).any()):
                assert bool(((v*factor)!=v).any())
                self.changed_any=True
                if len(self.log)<4:
                    self.log.append(dict(step=self.step,scope=scope,weighted=int((factor!=1).sum()),positive=len(v),
                                         denominator=num_boxes,native_positive_sum=float(v.detach().sum()),
                                         treated_positive_sum=float((v*factor).detach().sum())))
        out=loss.clone()
        out[pos]=v*factor
        return out

    def receipt(self):
        assert self.step==700
        assert all(x==700 for x in self.layers.values())
        cats={v['name']:str(v['id']) for v in json.loads(a0.read(a0.A))['categories']}
        assert all(self.nominal_target_weight_sums[cats[k]]==Fraction(self.proof[k]['nominal_total']) for k in a0.CLS)
        return dict(steps=self.step,arms=self.proof,scopes=self.layers,excluded=self.seen,
                    nominal_target_sums={k:str(v) for k,v in self.nominal_target_weight_sums.items()},
                    first_changed_batches=self.log,shared_rng_unchanged_by_hook=True)
