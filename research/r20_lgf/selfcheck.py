"""Entirely synthetic: exercise controls and CPU gate plumbing, no detector inference."""
import tempfile
import run
import fit
from clusters import np,Path,Box,box_at,trace,match

def synthetic():
    d=type('D',(),{})()
    d.stems=[str(i) for i in range(100)]
    d.groups={s:s for s in d.stems};d.fold={s:int(s)%5 for s in d.stems}
    d.gt={};d.ref={};d.rows=[]
    rng=np.random.default_rng(7)
    for i,s in enumerate(d.stems):
        g=(.2,.2,.4,.45)
        d.gt[s]=[box_at(Box(i%4,(),1.),g)]
        bs=[[box_at(Box(i%4,(),.5+.25*f/3),np.array(g)+rng.normal(.003-.001*f,.002,size=4))] for f in range(2+i%2)]
        refs,m,e=trace(bs,[2,4,4][:len(bs)])
        d.ref[s]=refs;d.rows.extend(match(s,refs,m,d.gt[s],False))
    d.multi=d.train=d.rows;d.info={'synthetic':True}
    d.predictions=lambda z:run.Domain.predictions(d,z)
    d.masks={'new':np.ones(100,dtype=int)};d.draws=rng.multinomial(100,[.01]*100,5)
    return d

if __name__=='__main__':
    d=synthetic()
    with tempfile.TemporaryDirectory() as tmp:
        run.RESULT=fit.RESULT=Path(tmp)
        original=fit.fit
        fit.fit=lambda t,a,s:original(t,a,s,epochs=5)
        out,rows=run.analysis(d,'D1',['W0','W0-med','W1','W2','W3','W4','PERM','O-edge','O-hull'],{})
        assert not run.gate_a(rows)['winner']
        print('synthetic 5 folds + 5 epochs; pipeline passed')
        m=fit.learners(d.train,'W3','B_all',{})
        run.analysis(d,'D2',['W0','W3','O-hull'],{},m)
        print('synthetic full-refit passed')

