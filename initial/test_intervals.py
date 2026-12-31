"""Regression tests of the interval inversion and constant-brake identities."""
import numpy as np
from contact_windows import windows,line_example
from feasible import feasible

def run():
    rng=np.random.default_rng(807)
    ts=np.linspace(0,.075,751)
    count=0
    for j in range(200):
        v=rng.uniform(.01,.095,6)
        x=rng.uniform(.0001,.003)
        K,C,b,lam=rng.uniform([900,0,.2,0],[3400,45,1.,25])
        if j%3==0:lam=0.
        limit=rng.uniform(4.,18.)
        p=(x,v,.015,K,C,b,lam)
        ok,req=feasible(*p,limit,.001,.003)
        y=line_example(x,v[0],np.diff(v)/.015,.015,K,C,b,lam,ts)
        mask=np.zeros(len(ts),bool)
        for l,r in ok:mask |= (ts>=l-1e-12)&(ts<=r+1e-12)
        assert not np.any((mask!=(y<=limit))&(np.abs(y-limit)>1e-7))
        for l,r in req:
            assert l>=0 and l<=r
            assert any(l+.001>=a-1e-12 and r+.003<=z+1e-12 for a,z in ok)
        w,_,_=windows(x,v[None,:],K,C,b,lam,.015)
        for i,val in enumerate(w[0]):
            assert max(y[i*150:(i+1)*150+1])<=val+1e-8
        count+=len(ts)
    print(count,'switch times checked on 200 independent paths.')
if __name__=='__main__':run()
