"""Turn exact per-piece extrema into connected admissible switching/request intervals.
All times in seconds. Analytic peak law from contact_windows, numerical crossings.
"""
import numpy as np
from scipy.optimize import brentq
from contact_windows import windows, part

def feasible(x0,speeds,h,K,C,b,lam,limit,dmin=0.,dmax=0.):
    """One measured/assumed pre-brake velocity path, a single fixed brake model.
    Outputs actual switching intervals and causal request intervals for delay
    in [dmin,dmax]. The threshold is inclusive, intervals are closed.
    Requires exact forward, piecewise-linear pre-brake speeds. No hardware use.
    """
    v=np.asarray(speeds,float)
    if v.ndim!=1 or len(v)<2 or np.min(v)<=0 or not (0<=dmin<=dmax):
        raise ValueError('Need a forward speed vector and nonnegative ordered delays.')
    _,Y,_=windows(x0,v[None,:],K,C,b,lam,h)
    x=np.array([x0],float)
    p=K*x+C*v[0]
    intervals=[]
    for j in range(len(v)-1):
        a=(v[j+1]-v[j])/h
        def evaluate(s):
            if s==0: return Y[0,j]-limit
            if s==h: return Y[0,j+1]-limit
            return part(x,v[j],a,s,K,C,b,lam,p)[-1][0]-limit
        cuts=[0.,h]
        if lam*a!=0:
            switch=-(a+b+lam*v[j])/(lam*a)
            if 0<switch<h: cuts.insert(1,switch)
        for lo,hi in zip(cuts,cuts[1:]):
            below_lo=evaluate(lo)<=0
            below_hi=evaluate(hi)<=0
            if not (below_lo or below_hi): continue
            if below_lo!=below_hi:
                root=brentq(evaluate,lo,hi,xtol=1e-14)
                if below_lo: hi=root
                else: lo=root
            left=j*h+lo
            right=(j+1)*h if hi==h else j*h+hi
            if intervals and left<=intervals[-1][1]:
                intervals[-1]=(intervals[-1][0],max(intervals[-1][1],right))
            else:
                intervals.append((left,right))
        x,_,p,_=part(x,v[j],a,h,K,C,b,lam,p)
    requests=[(max(0.,l-dmin),r-dmax) for l,r in intervals if max(0.,l-dmin)<=r-dmax]
    return intervals,requests

if __name__=='__main__':
    a,r=feasible(.001,[.06,.01],.05,2000.,4.,.2,20.,6.2,.001,.006)
    np.testing.assert_allclose(np.array(a)*1000,[[0,4.84250524647],[36.0462784441,50]],atol=1e-7)
    np.testing.assert_allclose(np.array(r)*1000,[[35.0462784441,44]],atol=1e-7)
    print('Allowed brake onset (ms)',np.array(a)*1000)
    print('Allowed request (ms)',np.array(r)*1000)
    z=(.0015,[.04,.06,.02],.020,2000.,4.,.5,0.)
    a,r=feasible(*z,9.)
    np.testing.assert_allclose(np.array(a)*1000,[[0,10.32560647],[30.86016371,40]],atol=1e-7)
    assert feasible(*z,100.)[0]==[(0.,.04)]
    assert feasible(*z,1.)[0]==[]
    assert feasible(*z,9.,0.,.011)[1]==[]
    print('All checks passed.')
