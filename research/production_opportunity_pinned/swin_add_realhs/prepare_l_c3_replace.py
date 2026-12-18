"""Stage one deferred L-C3 replacement from the actual verified L appendix source."""
from pathlib import Path
import hashlib,json,shutil,sys

OLD_NATIVE='05fe1282f899ca591a7ce87478b4c6fdb4579d5eaa0726240315408f54cbe746'
OLD_TERMINAL='dab2de0085007ae52f865da2d7b60814820f15b8abe31e193304742d786cd5e2'
OLD_SOURCE='ab382e93653e5f4deade863be69feeb88cd1422b'
OLD_APPROVAL='Sentinel_086d9a776c8c8191a4ccb3ee63636717'
NEW_APPROVAL='Sentinel_193a776f98a88191aea83b412bf0053b'
DESIGN='2d34dc1855689ac27e963c736595b0f738d6775b'
TASK='swin-l-e6-replace-c3-realhs-20261218a'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def edit(s,a,b):assert s.count(a)==1,a;return s.replace(a,b)


def materialize(old,d,source):
    assert len(source)==40 and d.parent.name==TASK
    o=json.loads((old/'ready.json').read_text())
    assert o['source']==OLD_SOURCE
    for n,h in o['files'].items():assert sha(old/n)==h,n
    d.mkdir(parents=True,mode=0o700)
    for n in ('anchor-plan.json','inputs.json','sam-contracts.json'):shutil.copyfile(old/n,d/n)
    s=(old/'sealed.py').read_text()
    start=s.index('RETRY='); end=s.index('LEFT=json.loads',start)
    s=s[:start]+f'''RETRY=False
IDS={{'L':FIRST['L']+'-after-sidecar'}}
ARM='LC3'; ID='{TASK}'; ARMS=('L',)
APPROVAL='{NEW_APPROVAL}'; DESIGN='{DESIGN}'
'''+s[end:]
    # Compatibility names imported by the runner; no cross-job compute budget borrowed.
    start=s.index("CAP={'L':");end=s.index("RF_OLD=",start)
    s=s[:start]+'''FIRST_SHA={}; DEBIT={}
LIM=dict(gpu_total_s=600,cpu_s=1680,wall_s=1800,disk=int(.30*G),det_gpu_s=0,
         sam_gpu_s=600,memory=9*G,reserved=int(4.6*G))
GROUP=LIM.copy()
'''+s[end:]
    start=s.index("    if ARM!=a:");end=s.index('    check(paths[1]',start)
    s=s[:start]+f'''    assert a=='L'
    parent=read(check(n/'complete.json','{OLD_TERMINAL}'))
    assert parent['arm']=='L' and parent['approval']=='{OLD_APPROVAL}' and parent['outcome']=='COMPLETE'
    assert parent['source']=='{OLD_SOURCE}' and r['prediction_sha']=='{OLD_NATIVE}'
    z=parent['assets']
    assert (z['native/report.json'],z['native/native-source.jsonl.gz'],z['native/candidates.json.gz'])==(rp,r['raw_sha'],r['prediction_sha'])
'''+s[end:]
    (d/'sealed.py').write_text(s)
    s=(old/'run.py').read_text()
    start=s.index('    tally=');end=s.index('\n\ndef dispatch():',start)
    s=s[:start]+'''    proof=read(RUN/'manual-submissions.json')
    assert proof['scope']=='B AND LB separately submitted by owner before LC3 enqueue'
    for arm,id in [('B','swin-b-e10-add2-realhs-20261218a-after-sidecar'),
                   ('LB','swin-lb-add2-realhs-20261218a-after-sidecar')]:
        p=proof[arm]
        assert p['owner_submitted'] is True and p['message_id'].startswith('Sentinel_')
        j,t=lookup[id]
        assert j<our and t['status']=='done'
        c=read(ROOT/'runs/production'/id/'complete.json')
        assert c['outcome']=='COMPLETE' and c['package']['zip_sha256']==p['zip_sha256']
    return {'manual_confirmation_sha':sha(RUN/'manual-submissions.json')}, {k:0 for k in GROUP}
'''+s[end:]
    s=edit(s,"if ARM=='LB':\n            for a in ARMS:bank(a)","assert ARM=='LC3'\n        bank('L')")
    start=s.index("        if ARM in ('L','B'):")
    end=s.index("        child('fusion'",start)
    s=s[:start]+s[end:] # impossible to invoke any detector phase in this runner
    (d/'run.py').write_text(s)
    f=(old/'fusion.py').read_text()
    start=f.index(' native_shas={};dose=[];admitted={}')
    end=f.index(" P._S['jobs'][ARM]",start)
    f=f[:start]+''' path,release,digest=bank('L')
 raw=load_bank(path,release['prediction_sha'],stems)
 # The inherited P.predict applies exactly one class NMS70 to named C3 in its
 # unchanged original position, then WBF. No clipping or NMS outside it.
 P._S['native']['C3']={s:[b for b in raw[s] if b.confidence>=.001] for s in stems}
 del raw
 assert case['additions']['C3']==4 and ww[20]==4 and sum(ww)==46.5
 admitted={'L_after_fixed_floor_before_nms':sum(map(len,P._S['native']['C3'].values()))}
 native_shas={'L':dict(report_sha=digest,bank_sha=release['prediction_sha'])}
 adds=[*job['r45'],['IRX-real',2]]
'''+f[end:]
    f=edit(f,"reference_slots=26,source_count=26+len(ARMS),source_weights=ww+[2]*len(ARMS),total_weight=46.5+2*len(ARMS),",
            "reference_slots=26,source_count=26,source_weights=ww,total_weight=46.5,")
    f=edit(f,"changed_s0_images=changes,new_sources=list(ARMS),slot_weight=2,",
            "changed_s0_images=changes,replaced_slot='C3',slot_index=20,slot_weight=4,new_source='L',")
    (d/'fusion.py').write_text(f)
    g=(old/'geometry.py').read_text()
    g=edit(g,'''{"L":(), "B":("L",), "LB":("L","B")}[ARM]''','''{"LC3":("L",)}[ARM]''')
    g=edit(g,'old["approval"]==APPROVAL',f'old["approval"]=="{OLD_APPROVAL}"')
    (d/'geometry.py').write_text(g)
    for k in d.glob('*.py'):compile(k.read_text(),str(k),'exec')
    (d/'ready.json').write_text(json.dumps(dict(source=source,files={k.name:sha(k) for k in sorted(d.iterdir())}),indent=2)+'\n')


if __name__=='__main__':materialize(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
