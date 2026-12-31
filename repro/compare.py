"""Paired, equal-episode bootstrap on the separate policy test set, including the fourth task."""
import json, csv, numpy as np
from pathlib import Path
def rows(t):
    data=list(csv.DictReader((Path('out')/(t+'_ablation.csv')).open()))
    n=len(data)
    ids=np.random.default_rng(1234).integers(n,size=(5000,n))
    score=lambda k:np.array([float(a[k]) for a in data])
    new=score('residual_increments')
    out=[]
    for k in ['residual','hold','direct','direct_cmd','residual_cmd','direct_error','direct_increments','residual_error']:
        baseline=score(k);diff=baseline-new
        lo,hi=np.quantile(diff[ids].mean(1),[.025,.975])
        out.append(dict(task=t,n=n,baseline=k,base=baseline.mean(),new=new.mean(),
                   gain_pct=100*diff.mean()/baseline.mean(),diff=diff.mean(),lo=lo,hi=hi,
                   wins=int((diff>0).sum())))
    return out
if __name__=='__main__':
    res=[]
    for t in ['cria','insert__insert_plug_2','press__press_switch1','insert__insert_plug_3']:
        v=rows(t);print(t,v[0]);res+=v
    with open('out/comparison.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=res[0]);w.writeheader();w.writerows(res)
