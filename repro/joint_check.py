"""Summarize alternatives, always conditional on the same nominal trajectory before switching."""
from collections import defaultdict
from dense_check import write
import csv,numpy as np
base=np.array([float(x['peak_N']) for x in csv.DictReader(open('out/fixed.csv')) if x['mode']=='peak350'])
allcases=[];summary=[]
for ff in [0,25]:
    rows=list(csv.DictReader(open(f'out/joint{ff}.csv')))
    if ff==25:
        np.testing.assert_allclose([float(r['peak_N']) for r in rows if r['mode']=='spline'],base,rtol=0,atol=1e-7)
    cases=defaultdict(list)
    for r in rows:cases[r['mode'],int(r['case'])].append(r)
    for mode in dict.fromkeys(x['mode'] for x in rows):
        current=[]
        for i in range(80):
            rr=cases[mode,i]
            Y=np.array([float(r['peak_N']) for r in rr]);L=np.array([float(r['late_N']) for r in rr])
            T=round(1000*float(rr[0]['T']));p=float(rr[0]['power'])
            phi=39.66158208380681 if ff else 31.25
            ind=int(np.rint(np.clip((T-p*phi)/2,0,T/2)))
            n=len(Y)
            assert n==T//2+1
            loss=Y.max()-np.maximum(Y,max(Y[0],Y[-1]))
            row=dict(ff=ff,mode=mode,case=i,top=Y.max(),ends=loss[0],mid=loss[int(np.rint(T/4))],spline_candidate=loss[ind],
                lowcontact=(L<.1).mean(),late_min=min(L),late_max=max(L),late_mean=L.mean(),late_zero=L[0],
                mean_peak=Y.mean(),init_peak=Y[0])
            current.append(row)
        a=lambda k:np.array([r[k] for r in current])
        v=dict(ff=ff,mode=mode,**{k:a(k).mean() for k in list(row)[3:]},n_loss01=int(sum(a('ends')>.1)),
              n_lowcontact=int(sum(a('late_min')<.1)),n_initial_low=int(sum(a('late_zero')<.1)))
        print(ff,mode,' '.join(f'{k}={v[k]:.4g}' for k in ['top','ends','mid','spline_candidate','lowcontact','late_mean','n_loss01','n_lowcontact','n_initial_low']))
        allcases.extend(current);summary.append(v)
write('joint_cases',allcases);write('joint_summary',summary)
