"""Compare 0.5ms switch grid against nested 2ms. Widths are hypothetical, not driver measurements."""
import numpy as np,csv
from collections import defaultdict
from pathlib import Path

def read(name):
    y=defaultdict(list)
    for r in csv.DictReader(open('out/'+name+'.csv')):
        y[r['mode'],int(r['case'])].append(float(r['peak_N']))
    return {k:np.asarray(v) for k,v in y.items()}

def write(name,rows):
    with open('out/'+name+'.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def check(b):
    suffix='_half' if b else ''
    g=read('dense'+suffix);old=read('fixed'+suffix)
    meta=[r for r in csv.DictReader(open('out/fixed_cases.csv')) if r['mode']=='peak350']
    assert len(meta)==80 and len(g)==160
    stats=[];cases=[]
    for mode in ('peak350','peak60'):
        nested=max(abs(g[mode,i][::4]-old[mode,i]).max() for i in range(80))
        assert nested<1e-7,nested
        print(suffix,mode,'nested',nested)
        for width in [2,4,6,8,12,16,24,30,'all']:
            errors=[]
            for i,m in enumerate(meta):
                Y=g[mode,i]
                T=int(m['T'])
                assert len(Y)==2*T+1 and int(m['case'])==i
                k=2*(T if width=='all' else width)
                L=np.arange(len(Y)-k);R=L+k
                top=np.lib.stride_tricks.sliding_window_view(Y,k+1).max(1)
                end=top-np.maximum(Y[L],Y[R])
                mid=L+k//2
                t=np.clip(int(np.rint(2*(T-float(m['p'])*float(m['phi'])))),L,R)
                alt=np.where((t==L)|(t==R),mid,t)
                loss=lambda j:np.minimum(end,top-Y[j])
                methods=dict(ends=end,mid=loss(mid),curve=loss(t),fallback=loss(alt))
                a=dict(dt=.25 if b else .5,mode=mode,width=width,case=i,windows=len(L))
                for name,v in methods.items():
                    a[name]=v.max();a[name+'_avg']=v.mean()
                a['grid_gain']=Y.max()-old[mode,i].max()
                errors.append(a);cases.append(a)
            z=dict(dt=errors[0]['dt'],mode=mode,width=width,windows=sum(r['windows'] for r in errors),
                max_grid_gain=max(e['grid_gain'] for e in errors))
            for name in methods:
                val=np.array([e[name] for e in errors])
                z[name+'_max']=val.max();z[name+'_mean_worst']=val.mean()
                z[name+'_n01']=sum(val>.1);z[name+'_mean']=np.mean([e[name+'_avg'] for e in errors])
            if mode=='peak350' or width=='all':
                print(width,' '.join(f'{z[k]:.6g}' for k in ('ends_max','ends_n01','mid_n01','curve_n01','fallback_n01','ends_mean','mid_mean','curve_mean','fallback_mean','fallback_max')))
            stats.append(z)
    return cases,stats

if __name__=='__main__':
    allrows=[check(k) for k in [False,True]]
    write('dense_cases',allrows[0][0]+allrows[1][0])
    write('dense_summary',allrows[0][1]+allrows[1][1])
