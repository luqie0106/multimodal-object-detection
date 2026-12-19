import random
import unittest
from functools import lru_cache
import numpy as np
from mechanism import Box, PrefixMatching, decode, harmonic

class Exact(unittest.TestCase):
    def test_sparse_weighted_augment_is_exhaustive_exact(self):
        r=random.Random(20261219)
        for _ in range(110):
            rows=r.randrange(1,10);cols=r.randrange(1,9)
            e=tuple(tuple(j for j in range(cols) if r.random()<r.uniform(.02,.95)) for i in range(rows))
            weights,den=harmonic(cols)
            M=PrefixMatching(e,weights)
            fixed=[]
            last=0
            for i in r.sample(range(rows),rows):
                def oracle(ids):
                    @lru_cache(None)
                    def brute(k,used):
                        if k==len(ids):return 0
                        return max([brute(k+1,used),*(weights[x]+brute(k+1,used|1<<x)
                            for x in e[ids[k]] if not used&(1<<x))])
                    return brute(0,0)
                expected=oracle(fixed+[i])
                pro=M.probe(i)
                self.assertEqual(pro[0],expected-last)
                M.add(i,pro);fixed.append(i);last=expected
                self.assertEqual(sum(weights[j] for j in M.right),last)
    def test_exact_ordinal_and_stable_no_witness_fallback(self):
        ref=[Box(0,(.12,.12,.12,.12),.5),Box(3,(.5,.5,.1,.1),.003)]
        e=[Box(0,(.12,.12,.12,.12),.8),Box(0,(.14,.16,.12,.12),.71),
           Box(0,(.9,.9,.1,.1),.12),Box(1,(.5,.8,.1,.1),.011)]
        out,s,a=decode(ref,e,(np.empty((0,6)),np.empty((0,6))))
        self.assertEqual(out['Append'],out['Set'])
        self.assertEqual(out['Append'],out['Singleton'])
        self.assertEqual(s['new_slots'],2);self.assertEqual(s['excluded_near_ref'],1)
        self.assertEqual(s['eligible_external'],2)
        self.assertNotIn(3,a['Set'].values())
    def test_prefix_chooses_unexplained_but_singleton_prefers_old(self):
        a=Box(0,(.2,.2,.1,.1), .7)
        dup=Box(0,(.202,.202,.1,.1),.8)
        b=Box(0,(.8,.8,.1,.1),.35)
        filler=[Box(1,(.4,.4,.05,.05),.2)]*98+[Box(2,(.6,.4,.05,.05),.019)]
        ref=[a,*filler]
        rf=np.asarray([[0,*a.xywh,.9],[0,*b.xywh,.8]])
        lt=np.empty((0,6))
        out,s,key=decode(ref,[dup,b],(rf,lt))
        point=next(iter(key['Set']))
        self.assertEqual(key['Set'][point],1)
        self.assertEqual(key['Singleton'][point],0)
        self.assertEqual(out['Set'][point].confidence,out['Append'][point].confidence)
        self.assertEqual(s['REF_displaced'],1)
