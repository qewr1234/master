"""Post hoc continuous-radius design. Evaluate on discrete switches for paired f in {.25,.375,.50}."""
import numpy as np,csv
from confirm import phi
from dense_check import read,write

def design(a,b,L,R,k):
    # All quantities in grid units. Clip the possible stationary points to the interval.
    L=np.clip(L,a,b);R=np.clip(R,a,b)
    r=np.minimum.reduce([(R-L)/(2*k),(R-a)/(2*k+1),(b-L)/(2*k+1),(b-a)/(2*k+2)])
    lo=np.maximum(L,a+r);hi=np.minimum(R,b-r)
    assert np.all(np.abs(hi-lo-2*k*r)<1e-9)
    return lo[:,None]+(np.arange(k)*2+1.)*r[:,None],r

def test():
    rows=[];cases=[]
    arms=['iid','middle','shift']
    data={k:read(k) for k in arms}
    meta={int(r['case']):float(r['power']) for r in csv.DictReader(open('out/iid.csv'))}
    d=50.
    for case in range(120):
        F=np.stack([data[t]['peak350',case] for t in arms])
        n=F.shape[1]
        p=meta[case]
        l,r=np.triu_indices(n)
        # Candidate range in units of the 2 ms grid.
        L=n-1-p*phi(.50)/2;R=n-1-p*phi(.25)/2
        true=np.stack([np.maximum.accumulate(np.where(np.tri(n).T.astype(bool),Y[None,:],-np.inf),axis=1)[l,r] for Y in F])
        ends=np.maximum(F[:,l],F[:,r])
        def miss(X):
            rounded=np.rint(np.clip(X,l[:,None],r[:,None])).astype(int)
            diff=true-np.maximum(ends,F[:,rounded].max(axis=2))
            return diff.max(1)
        for k in range(1,6):
            loc,radii=design(l,r,L,R,k)
            method=dict(cover=loc,uniform=l[:,None]+(r-l)[:,None]*np.arange(1,k+1)/(k+1),
                       faces=np.broadcast_to(np.linspace(L,R,k) if k>1 else [(L+R)/2],loc.shape))
            for key,X in method.items():
                m=miss(X)
                cases.append(dict(case=case,k=k,method=key,nominal=m[0],middle=m[1],shift=m[2],joint=max(m)))
    for k in range(1,6):
        for key in method:
            zz=[r for r in cases if r['method']==key and r['k']==k]
            v=lambda name:np.array([r[name] for r in zz])
            z=v('joint')
            row=dict(k=k,method=key,mean=z.mean(),worst=z.max(),gt01=sum(z>.1),nominal_mean=v('nominal').mean(),
                     middle_mean=v('middle').mean(),shift_mean=v('shift').mean())
            rows.append(row);print(k,key,'%.6f %.6f %d'%(z.mean(),z.max(),row['gt01']))
    write('cover_cases',cases);write('cover_summary',rows)
def verify_proxy():
    rng=np.random.default_rng(9031)
    count=0;maxslack=-1e9
    for k in range(1,6):
        t=rng.uniform(.03,.09,5000)
        p=rng.uniform(1,2,5000)
        v=rng.uniform(.012,.055,5000)
        f=rng.uniform(.25,.5,5000)
        a=rng.random(len(t))*t;b=a+rng.random(len(t))*(t-a)
        ph=np.array([phi(x)/1000 for x in f])
        L=t-p*phi(.50)/1000;R=t-p*phi(.25)/1000
        X,r=design(a,b,L,R,k)
        ts=np.clip(t-p*ph,a,b)
        z=lambda x:v*t/(p+1)*(1-(1-x/t)**(p+1))+ph*v*(1-x/t)**p
        best=np.maximum(z(a),z(b))
        for x in X.T:best=np.maximum(best,z(x))
        maxslack=max(maxslack,max(z(ts)-best-v*r*r/(2*t)))
        count+=len(t)
    print('Command regret tests, max excess (m)',count,maxslack)
    assert maxslack<1e-12
if __name__=='__main__':test();verify_proxy()
