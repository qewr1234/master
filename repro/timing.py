"""Compare only the switch grid. Maximum of three sampled Y values vs all 31."""
from pathlib import Path
import numpy as np, csv
def stats(path,ff,p):
    z=list(csv.DictReader(open('out/'+path+'.csv')))
    assert len(z)==sum(1 for r in z if r["mode"]=='fixed_duration')*len(set(r['mode'] for r in z))
    rs=[]
    for name in dict.fromkeys(r["mode"] for r in z):
        part=[r for r in z if r["mode"]==name]
        Y=np.array([float(r["peak_N"]) for r in part]).reshape(-1,31)
        D=np.array([float(r["D"]) for r in part]).reshape(-1,31)[:,0]*1000.
        N=len(D)
        assert np.isfinite(Y).all()
        top=Y.max(1)
        ends=Y[:,[0,-1]].max(1)
        phi=ff*100+np.maximum(0,D-ff*100)**2/(2*D)
        cand=np.clip(np.rint((60-p*phi)/2).astype(int),0,30)
        plain=np.clip(np.rint((60-p*D/2)/2).astype(int),0,30)
        def gap(ind):
            return top-np.maximum(ends,Y[np.arange(N),ind])
        diff=top-ends
        def narrow(h):
            whole=np.lib.stride_tricks.sliding_window_view(Y,h+1,axis=1).max(2)
            return (whole-np.maximum(Y[:,:-h],Y[:,h:])).max(axis=1)
        row=dict(file=path,mode=name,N=N,mean_top=top.mean(),interior01=(diff>.1).sum(),interior05=(diff>.5).sum(),
             mean_miss=diff.mean(),median_miss=np.median(diff),max_miss=diff.max(),max6=narrow(3).max(),
             n6=(narrow(3)>.1).sum(),n12=(narrow(6)>.1).sum(),max12=narrow(6).max(),
             mid3_mean=gap(15).mean(),mid3_max=gap(15).max(),
             plain3_mean=gap(plain).mean(),candidate3_mean=gap(cand).mean(),candidate3_max=gap(cand).max())
        rs.append(row)
        if name=='fixed_duration':
            print(path, ' '.join(f'{k}={v:.5f}' for k,v in row.items() if k not in ['file','mode']))
        elif path.startswith('valid'):print(path,name,top.mean(),diff.mean(),diff.max())
    return rs
if __name__=='__main__':
    configs={'position':(0,1),'onset':(1,1),'onset_friction':(1,1),'position_half':(0,1),'halfdt':(1,1),
             'validation':(0,2),'validation_ff':(.25,2)}
    rows=[r for k,v in configs.items() for r in stats(k,*v)]
    with open('out/timing_summary.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
