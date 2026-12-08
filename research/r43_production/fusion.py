"""Six predetermined production mechanisms; no labels, fitting, or selection."""
from r9_cpu.d2_rt_duplicates_lib import nms
from postproc_eval import fuse
from r38_r39_credit import credited


def predict_c4(per, weights, native, case, head):
    pp=list(per);ww=list(weights)
    assert len(pp)==20 and len(ww)==20
    r6,r7=pp[16],pp[17]
    if case['replace_x']:
        pp[18]=nms(native['C4'],case['c4_nms'])
        assert ww[18]==4
    for name,weight in case['additions'].items():
        pp.append(nms(native[name],case['c4_nms'] if name=='C4' else .7));ww.append(weight)
    assert len(pp)==case['streams'] and abs(sum(ww)-case['total_weight'])<1e-10
    return credited(fuse(pp,.75,ww),r6,r7,head)
