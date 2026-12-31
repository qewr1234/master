"""Offline scoring and smallest set of interior samples for every subinterval.
The oracle uses the entire set of simulated curves. It is not an online method.
"""
import numpy as np,csv,itertools
from collections import defaultdict
from dense_check import write,read
from confirm import phi

def worst(curves,anchors=()):
    """Worst gap over all windows and curves by prefix and suffix minima."""
    F=np.atleast_2d(curves)
    cuts=[0]+sorted(set(int(a) for a in anchors if 0<a<F.shape[1]-1))+[F.shape[1]-1]
    loss=0.
    for a,b in zip(cuts,cuts[1:]):
        v=F[:,a:b+1]
        left=np.minimum.accumulate(v,axis=1)
        right=np.minimum.accumulate(v[:,::-1],axis=1)[:,::-1]
        loss=max(loss,np.max(v-np.maximum(left,right)))
    return float(loss)

def minimal(curves,eps):
    """Greedy hitting of open bad subintervals using their rightmost interior point."""
    F=np.atleast_2d(np.asarray(curves,dtype=float))
    low=F[:,0].copy();peak=np.full(len(F),-np.inf)
    anchors=[]
    for j in range(1,F.shape[1]):
        y=F[:,j]
        if np.any(peak-y>eps):
            anchors.append(j-1)
            low=F[:,j-1].copy();peak.fill(-np.inf)
        peak=np.where(y-low>eps,np.maximum(peak,y),peak)
        low=np.minimum(low,y)
    return anchors

def brute(curves,anchors):
    n=len(curves[0]);w=0
    for line in curves:
        for i in range(n):
            for j in range(i+2,n):
                chosen=[line[i],line[j]]+[line[k] for k in anchors if i<k<j]
                w=max(w,max(line[i:j+1])-max(chosen))
    return w

def self_test():
    checks=0;scans=0
    # All ternary vectors of length 6 and pairs of such vectors of length 4.
    for n,m in [(6,1),(4,2)]:
        for t in itertools.product(range(3),repeat=n*m):
            data=[t[i*n:i*n+n] for i in range(m)]
            lengths=[999,999]
            for k in range(n-1):
                for z in itertools.combinations(range(1,n-1),k):
                    w=brute(data,z)
                    assert worst(data,z)==w
                    scans+=1
                    for level in range(2):
                        if w<=level:lengths[level]=min(lengths[level],k)
            for level in range(2):
                anchors=minimal(data,level)
                assert len(anchors)==lengths[level] and brute(data,anchors)<=level
                checks+=1
    print('exact comparisons',scans,'minimum anchor tests',checks)

def verify():
    traces={t:read(t) for t in ['cal','iid','shift']}
    entries=list(csv.DictReader(open('out/confirm_scores.csv')))
    meta={}
    for task in traces:
        for r in csv.DictReader(open('out/'+task+'.csv')):
            if r['mode']=='peak350':meta[task,int(r['case'])]=float(r['power'])
    for r in entries:
        t,i,f=r['data'],int(r['case']),float(r['f_used'])
        y=traces[t]['peak350',i]
        j=int(np.rint(len(y)-1-meta[t,i]*phi(f)/2))
        assert abs(worst(y,[j])-float(r['curve']))<1e-9 and abs(worst(y)-float(r['ends']))<1e-9
    print('incidence checks for two scores',len(entries))
    records=[]
    for t in ['iid','shift','both']:
        for eps in [.01,.03,.1]:
            counts=[];regrets=[];sharp=[]
            for i in range(120):
                group=['iid','shift'] if t=='both' else [t]
                F=np.stack([traces[s]['peak350',i] for s in group])
                an=minimal(F,eps)
                assert worst(F,an)<=eps+1e-10
                counts.append(len(an))
                # Minimum worst loss for one fixed interior anchor, after seeing the entire curve.
                oracle=min(worst(F,[j]) for j in range(1,F.shape[1]-1))
                assert (oracle<=eps)==(len(an)<=1)
                sharp.append(oracle)
                cand=[int(np.rint(F.shape[1]-1-meta[s,i]*phi(f)/2)) for s,f in [('iid',.25),('shift',.5)] if s in group]
                regrets.append(worst(F,cand))
            z=np.array(counts)
            row=dict(set=t,eps=eps,n=120,zero=sum(z==0),one=sum(z==1),many=sum(z>1),max_k=max(z),oracle1_mean=np.mean(sharp),
                     formula_miss=sum(np.array(regrets)>eps),formula_mean=np.mean(regrets))
            records.append(row)
            print(t,eps,' '.join(f'{k}={v:.5g}' for k,v in row.items() if k not in ['set','eps','n']))
    write('anchors',records)
if __name__=='__main__':self_test();verify()
