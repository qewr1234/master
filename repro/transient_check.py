"""Does the long-window result mostly reflect the steady endpoint?"""
import csv
import numpy as np
out=[]
for file,ff in [('transient',0),('transient_partial',.25)]:
    data=list(csv.DictReader(open('out/'+file+'.csv')))
    def arr(mode,k='peak_N',data=data):
        return np.array([float(x[k]) for x in data if x['mode']==mode]).reshape(-1,31)
    if not ff:
        np.testing.assert_allclose(arr('peak350'),arr('spline',data=list(csv.DictReader(open('out/spline1.csv')))),atol=1e-8)
    D=arr('peak350','D')[:,0]*1000
    u=np.linspace(0,1,501)
    phi=(D[:,None]*(u-.5*u**3+.125*u**4)+100*ff*(1-1.5*u**2+.5*u**3)).max(1)
    def miss(y,x):
        i=np.rint(np.clip(x/2,0,30)).astype(int)
        return y.max(1)-np.maximum(np.maximum(y[:,0],y[:,-1]),y[np.arange(len(y)),i])
    for tag in ['peak60','peak100','peak150','peak200','peak350','late']:
        Y=arr(tag)
        ef=miss(Y,0.)
        cand=miss(Y,60-phi)
        err=Y.max(1)-arr('late').max(1)
        row=dict(file=file,mode=tag,n=len(Y),count01=sum(ef>.1),gap=ef.mean(),
             mid=miss(Y,30.).mean(),terminal=miss(Y,60-5*D/8).mean(),shape=cand.mean(),shape_max=cand.max(),
             gt01_above_late=sum(err>.1),mean_diff_late=err.mean(),max_diff_late=err.max())
        print(file,tag,' '.join(f'{k}={v:.4g}' for k,v in row.items() if k not in ('file','mode')))
        out.append(row)
with open('out/transient_summary.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
