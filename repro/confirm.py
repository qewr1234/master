"""Pathwise grid score and split conformal check. See confirm_plan.md."""
import numpy as np, csv
from dense_check import write
from collections import defaultdict
def phi(f):
    # D A(u) + ell A'(u), D=50 ms and ell=100f ms.
    d,a=50.,100*f
    roots=np.roots([.5*d,-1.5*d+1.5*a,-3*a,d])
    u=np.r_[0.,1.,roots.real[(np.abs(roots.imag)<1e-9)&(roots.real>=0)&(roots.real<=1)]]
    return max(d*(u-.5*u**3+.125*u**4)+a*(1-1.5*u**2+.5*u**3))
def scores(name,f,n):
    data=defaultdict(list)
    for r in csv.DictReader(open('out/'+name+'.csv')):
        if r['mode']=='peak350':data[int(r['case'])].append(r)
    assert len(data)==n
    out=[]
    for i in range(n):
        rr=data[i]
        Y=np.array([float(r['peak_N']) for r in rr])
        T=round(1000*float(rr[0]['T']));p=float(rr[0]['power'])
        assert len(Y)==T//2+1 and [int(r['switch_ms']) for r in rr]==list(range(0,T+1,2))
        l,r=np.triu_indices(len(Y))
        # max on each interval, including singleton windows
        top=np.maximum.accumulate(np.where(np.tri(len(Y)).T.astype(bool),Y[None,:],-np.inf),axis=1)[l,r]
        assert np.max(top)==max(Y)
        ends=top-np.maximum(Y[l],Y[r])
        mid=np.rint((l+r)/2).astype(int)
        ind=np.clip(int(np.rint((T-p*phi(f))/2)),l,r)
        hybrid=np.where(((r-l)*2<=12)|(ind==l)|(ind==r),mid,ind)
        value=lambda j:np.minimum(ends,top-Y[j]).max()
        out.append(dict(data=name,f_used=f,case=i,windows=len(l),ends=ends.max(),mid=value(mid),curve=value(ind),hybrid=value(hybrid)))
    return out
def main():
    cal=scores('cal',.25,99)
    test=scores('iid',.25,120)
    shifted=scores('shift',.25,120)
    informed=scores('shift',.50,120)
    stat=lambda s,k:np.array([r[k] for r in s])
    ids=np.random.default_rng(903).integers(120,size=(5000,120))
    rows=[]
    for a in [test,shifted,informed]:
        for k in ['ends','mid','curve','hybrid']:
            q=sorted(stat(cal,k))[94]
            z=stat(a,k)
            d=stat(a,'mid')-z
            lo,hi=np.percentile(d[ids].mean(1),[2.5,97.5])
            row=dict(data=a[0]['data'],f_used=a[0]['f_used'],method=k,q=q,n=len(z),coverage=int(sum(z<=q)),
                mean=z.mean(),max=z.max(),n01=sum(z>.1),benefit=d.mean(),lo=lo,hi=hi,windows=sum(stat(a,'windows')))
            rows.append(row)
            print(row['data'],row['f_used'],k,' '.join(f'{j}={row[j]:.5g}' for j in ['q','coverage','mean','max','n01','benefit','lo','hi']))
    write('confirm_scores',cal+test+shifted+informed)
    write('confirm_summary',rows)
if __name__=='__main__':main()
