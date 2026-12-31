"""Compare the quintic boundary-condition solution with the derived polynomial and the MJ runs."""
import numpy as np
from pathlib import Path
import csv
from scipy.interpolate import BPoly
H=BPoly.from_derivatives([0.,2.],[[0,1,0],[0,-1,0]])
Z=BPoly.from_derivatives([0.,1.],[[0,1,0],[H(1.),H(1.,1),H(1.,2)]])
u=np.linspace(0,1,501)
A=u-.5*u**3+.125*u**4;B=1-1.5*u**2+.5*u**3
for curve in [H,Z]:
    assert np.max(abs(curve(u)-A))<1e-12 and np.max(abs(curve(u,1)-B))<1e-12
rows=[]
for file,p,ff in [('spline1',1,0),('spline2',2,0),('spline_ff',1,1)]:
    for mode in ['spline','spline_cap']:
        r=[r for r in csv.DictReader(open('out/'+file+'.csv')) if r['mode']==mode]
        read=lambda name: np.array([float(a[name]) for a in r]).reshape(-1,31)
        Y=read('peak_N');D=read('D')[:,0]*1000
        assert (read('switch_ms')==np.arange(0,61,2)).all()
        ef=Y.max(1)-np.maximum(Y[:,0],Y[:,-1])
        def miss(x):
            id=np.rint(np.clip(x/2,0,30)).astype(int)
            return np.minimum(ef,Y.max(1)-Y[np.arange(len(Y)),id])
        # phi is the maximum of D*A + ell*B. For ff=0 it is exactly 5D/8.
        phi=(D[:,None]*A+ff*100*B).max(1)
        cand=miss(60-p*phi)
        def narrow(d):
            return (np.lib.stride_tricks.sliding_window_view(Y,d+1,axis=1).max(2)-np.maximum(Y[:,:-d],Y[:,d:])).max(axis=1)
        row=dict(file=file,mode=mode,n=len(Y),count01=sum(ef>.1),count05=sum(ef>.5),
                 mean=ef.mean(),med=np.median(ef),worst=ef.max(),max6=narrow(3).max(),n12=sum(narrow(6)>.1),
                 mid=miss(30.).mean(),linear=miss(60-p*D/2).mean(),shape_mean=cand.mean(),shape_max=cand.max())
        print(file,mode,' '.join(f'{k}={v:.5g}' for k,v in row.items() if k not in ('file','mode')))
        rows.append(row)
with open('out/spline_summary.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
