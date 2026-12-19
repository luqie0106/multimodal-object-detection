"""Independent fake resource boundary and real filesystem fallback checks."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from live_guard import BNEW,INFRA,LID,G,reserve_tail,view
from stop_post import publish


def deny(f):
    try:f()
    except ValueError:return
    raise ValueError('unattributed/unsafe resource or state was admitted')


def main():
    l='mmd-'+LID+'-e10-a0-607324d6c4a5.service'
    b='mmd-b-e20-roll-20261219-fit.service'
    def inventory(unit):
        return {unit:['a'*32,'/cgroup','42','0']}
    observed=lambda *_:dict(cap=8*G,resident=5*G)
    group=lambda _:'/cgroup'
    owner=(LID,True,'k',0)
    for u,id_ in ((l,LID),(b,BNEW)):
        held,items=reserve_tail((id_,True,'k',0),inventory(u),{},[['GPU-one',42]],True,observed,group)
        assert held==3*G and items[u]['resident']==5*G
    args=(observed,group)
    deny(lambda:reserve_tail(owner,{},set(),[],True,*args))
    deny(lambda:reserve_tail(owner,inventory(b),set(),[],True,*args))
    deny(lambda:reserve_tail(owner,inventory(l),set(),[['GPU-one',42]],False,*args))
    deny(lambda:reserve_tail(owner,inventory(l),set(),[['GPU-one',42]],True,observed,lambda _:'/alien'))
    deny(lambda:reserve_tail((None,False,None,None),{},set(),[],True,*args))
    assert reserve_tail((None,False,None,None),{},set(),[],False,*args)==(0,{})
    deny(lambda:view(dict(tasks=[dict(status='queued',spec={'id':BNEW})],paused=False)))
    r={'status':'running','spec':{'id':LID,'gpu':True},'pid':42,'stage':0,'run_token':'k'}
    assert view(dict(tasks=[r],paused=False,release_fence=dict(id=LID,token='k',pgid=42)))==owner
    deny(lambda:view(dict(tasks=[r],paused=False,release_fence=dict(id=LID,token='stale',pgid=42))))

    with TemporaryDirectory() as tmp:
        p=Path(tmp);(p/'claimed').write_text('a')
        (p/'deployment.json').write_text(json.dumps({'source':'x','approval':'y'}))
        (p/'result').mkdir();(p/'result/complete.json').write_text('{"outcome":"SCORED"}')
        env=dict(INVOCATION_ID='a',SERVICE_RESULT='timeout',EXIT_CODE='killed',EXIT_STATUS='KILL')
        deny(lambda:publish(p,dict(env,INVOCATION_ID='b'),p))
        assert publish(p,env,p)
        f=p/'terminal.json';first=f.read_bytes();q=json.loads(first)
        assert q['outcome']=='RESOURCE_STOP' and q['exit_code']==70 and q['result_sha256'] is None
        assert q['unverified_fragment_sha256'] and q['accounting_complete'] is False and q['requires_external_release_proof']
        assert not publish(p,dict(env,SERVICE_RESULT='success'),p) and f.read_bytes()==first
    print('PASS: real L/B identity, cgroup accounting, unknown/launch/drain deny; fallback never promotes complete-looking fragment')


if __name__=='__main__':main()
