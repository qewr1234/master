import csv,numpy as np
data=list(csv.DictReader(open('out/fixed.csv')))
assert len(set(r['case'] for r in data))==80
u=np.linspace(0,1,501)
roots=np.roots([25,-75+37.5,-75,50])
u=np.r_[0,1,roots.real[(np.abs(roots.imag)<1e-9)&(roots.real>=0)&(roots.real<=1)]]
phi=max(50*(u-.5*u**3+.125*u**4)+25*(1-1.5*u**2+.5*u**3))
print('phi',phi)
cases=[];rows=[]
for mode in ['peak60','peak350']:
    ref=[]
    start=len(cases)
    for i in range(80):
        r=[x for x in data if x['case']==str(i) and x['mode']==mode]
        Y=np.array([float(x['peak_N']) for x in r])
        T=round(float(r[0]['T'])*1000);p=float(r[0]['power'])
        assert len(Y)==T//2+1 and float(r[0]['D'])==.05
        loss=Y.max()-np.maximum(Y,max(Y[0],Y[-1]))
        def miss(t):return loss[np.rint(np.clip(t,0,T)/2).astype(int)]
        ref.append(miss(np.arange(1001)*T/1000))
        def narrow(d):
            return (np.lib.stride_tricks.sliding_window_view(Y,d+1).max(1)-np.maximum(Y[:-d],Y[d:])).max()
        cases.append(dict(mode=mode,case=i,T=T,p=p,phi=phi,ends=loss[0],mid=miss(T/2),terminal=miss(T-p*31.25),
             shape=miss(T-p*phi),minus20=miss(T-p*.8*phi),plus20=miss(T-p*1.2*phi),max6=narrow(3),max12=narrow(6)))
    means=np.mean(ref,axis=0);k=np.argmin(means)
    val=lambda m:np.array([z[m] for z in cases[start:]])
    d=val('mid')-val('shape')
    ids=np.random.default_rng(8200).integers(80,size=(5000,80))
    lo,hi=np.percentile(d[ids].mean(1),[2.5,97.5])
    row=dict(mode=mode,**{m:val(m).mean() for m in ['ends','mid','terminal','shape','minus20','plus20']},best_frac=k/1000,
        best_fixed=means[k],max_shape=max(val('shape')),n01=sum(val('ends')>.1),n01shape=sum(val('shape')>.1),
        n6=sum(val('max6')>.1),max6=max(val('max6')),n12=sum(val('max12')>.1),lo_vs_mid=lo,hi_vs_mid=hi)
    print(mode,' '.join(f'{k}={v:.5g}' for k,v in row.items() if k!='mode'))
    rows.append(row)
for name,items in [('cases',cases),('summary',rows)]:
    with open('out/fixed_'+name+'.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=items[0]);w.writeheader();w.writerows(items)
