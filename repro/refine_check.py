from pathlib import Path
import csv,numpy as np
a,b=[list(csv.DictReader(open('out/'+f+'.csv'))) for f in ['fixed','fixed_half']]
assert len(a)==len(b)
tab=list(csv.DictReader(open('out/fixed_cases.csv')))
rows=[]
for mode in ['peak60','peak350']:
    data=[[r for r in p if r['mode']==mode] for p in (a,b)]
    diff=[];loss=[];off=[]
    for r in tab:
        if r['mode']!=mode:continue
        i=r['case'];T=float(r['T']);p=float(r['p']);phi=float(r['phi'])
        Y=np.array([[float(x['peak_N']) for x in z if x['case']==i] for z in data])
        diff.append(abs(Y[0]-Y[1]).max())
        d=Y.max(1)[:,None]-np.maximum(Y,np.maximum(Y[:,0],Y[:,-1])[:,None])
        idx=int(np.rint(np.clip(T-p*phi,0,T)/2))
        off.append(d[0,np.rint(np.clip(T-np.arange(0,90.1,.1),0,T)/2).astype(int)])
        loss.append([d[0,idx],d[1,idx],d[1,0],d[1,int(np.rint(T/4))]])
        if mode=='peak350' and i=='32':print(T,p,idx,Y[0,::3],Y[0,-1])
    c,d,e,g=np.array(loss).T
    avg=np.mean(off,axis=0)
    row=dict(mode=mode,peak_max_abs_delta=max(diff),peak_median_max_abs_delta=np.median(diff),coarse=c.mean(),fine=d.mean(),fine_max=max(d),
         fine_end=e.mean(),fine_mid=g.mean(),fine_end_gt01=sum(e>.1),fine_shape_gt01=sum(d>.1),best_offset_ms=avg.argmin()/10,offset_mean=avg.min())
    rows.append(row);print(mode,' '.join(f'{k}={v:.6g}' for k,v in row.items() if k!='mode'))
with open('out/refine_check.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
