from covering import design,phi
from dense_check import read,write
import numpy as np,csv
def main():
    d=read('continuous')
    info={int(r['case']):r for r in csv.DictReader(open('out/continuous.csv'))}
    cases=[];results=[]
    for i in range(160):
        y=d['peak350',i]
        p=float(info[i]['power']);f=float(info[i]['f']);n=len(y)
        l,r=np.triu_indices(n)
        L=n-1-p*phi(.5)/2;R=n-1-p*phi(.25)/2
        top=np.maximum.accumulate(np.where(np.tri(n).T.astype(bool),y[None,:],-np.inf),axis=1)[l,r]
        z=np.maximum(y[l],y[r])
        def gap(X):
            x=np.rint(np.clip(X,l[:,None],r[:,None])).astype(int)
            return np.max(top-np.maximum(z,y[x].max(1)))
        for k in range(1,6):
            X,radius=design(l,r,L,R,k)
            ext=np.linspace(L,R,k) if k>1 else np.array([(L+R)/2])
            un=l[:,None]+(r-l)[:,None]*np.arange(1,k+1)/(k+1)
            cases.append(dict(case=i,k=k,uniform=gap(un),faces=gap(ext),cover=gap(X),
                              known1=gap(np.array([n-1-p*phi(f)/2]))))
    idx=np.random.default_rng(115).integers(160,size=(5000,160))
    for k in range(1,6):
        rows=[x for x in cases if x['k']==k]
        score=lambda m:np.array([r[m] for r in rows])
        for m in ('uniform','faces','cover','known1'):
            z=score(m);b=z-score('cover')
            lo,hi=np.percentile(b[idx].mean(1),[2.5,97.5])
            results.append(dict(k=k,method=m,mean=z.mean(),maximum=z.max(),n01=sum(z>.1),
                versus_cover=b.mean(),lower=lo,upper=hi))
            if m!='known1' or k==1:print(k,m,'%.5g %.5g %d, diff %.5g [%.5g %.5g]'%(z.mean(),z.max(),sum(z>.1),b.mean(),lo,hi))
    write('continuous_cases',cases);write('continuous_summary',results)
if __name__=='__main__':main()
