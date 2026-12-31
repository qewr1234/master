"""Secondary comparisons. 'best fixed' is an optimistic post hoc lower bound on mean loss
of any single common third sample at a given switch grid. 'shape' uses the known reference law."""
import numpy as np,csv
rows=[]
for tag,f,mod in [('spline1',0,'spline'),('spline_ff',1,'spline'),('transient_partial',.25,'peak350')]:
    data=[r for r in csv.DictReader(open('out/'+tag+'.csv')) if r['mode']==mod]
    get=lambda k:np.array([float(r[k]) for r in data]).reshape(-1,31)
    D=get('D')[:,0]*1000;Y=get('peak_N');B=Y.max(1);n=len(Y)
    diff=B[:,None]-np.maximum(np.maximum(Y[:,0],Y[:,-1])[:,None],Y)
    def phi(f):
        # extremize polynomial via all stationary points, including endpoints
        ph=[]
        for d in D:
            a=100*f
            roots=np.roots([.5*d,-1.5*d+1.5*a,-3*a,d])
            u=np.r_[0,1,roots.real[(np.abs(roots.imag)<1e-9)&(roots.real>=0)&(roots.real<=1)]]
            ph.append(max(d*(u-.5*u**3+.125*u**4)+a*(1-1.5*u**2+.5*u**3)))
        return np.array(ph)
    def loss(ff,scale=1.):
        idx=np.rint(np.clip((60-scale*phi(ff))/2,0,30)).astype(int)
        return diff[np.arange(n),idx]
    def narrow(d):
        return (np.lib.stride_tricks.sliding_window_view(Y,d+1,axis=1).max(2)-np.maximum(Y[:,:-d],Y[:,d:])).max(axis=1)
    ci=np.random.default_rng(202).integers(n,size=(5000,n))
    d=diff[:,15]-loss(f)
    lo,hi=np.percentile(d[ci].mean(1),[2.5,97.5])
    v=dict(file=tag,n=n,ends=diff[:,0].mean(),mid=diff[:,15].mean(),best_constant=diff.mean(0).min(),
           best_ms=2*diff.mean(0).argmin(),shape=loss(f).mean(),shape_max=loss(f).max(),
           shape_minus20=loss(f,.8).mean(),shape_plus20=loss(f,1.2).mean(),lo_vs_mid=lo,hi_vs_mid=hi,
           narrow6max=max(narrow(3)),n12=sum(narrow(6)>.1),n6=sum(narrow(3)>.1),max12=max(narrow(6)))
    print(tag,' '.join(f'{k}={z:.6g}' for k,z in v.items() if k!='file'));rows.append(v)
with open('out/sensitivity.csv','w') as fp:
    w=csv.DictWriter(fp,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
