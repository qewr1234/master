"""Retrospective shared anchors across paired profiles; an intermediate profile was separately simulated."""
from anchors import worst,minimal
from dense_check import read,write
from confirm import phi
import csv,numpy as np
def local_thirds(F):
    n=F.shape[1]
    l,r=np.triu_indices(n)
    x=np.rint((2*l+r)/3).astype(int);y=np.rint((l+2*r)/3).astype(int)
    v=0.
    for Y in F:
        true=np.maximum.accumulate(np.where(np.tri(n).T.astype(bool),Y[None,:],-np.inf),axis=1)[l,r]
        v=max(v,max(true-np.maximum.reduce([Y[i] for i in [l,x,y,r]])))
    return v
def run():
    arms=['iid','middle','shift']
    data={k:read(k) for k in arms}
    records=[];summaries=[]
    meta={}
    for task in arms:
        for r in csv.DictReader(open('out/'+task+'.csv')):
            if r['mode']!='peak350':continue
            tup=tuple(float(r[k]) for k in ['power','T','tc','pre_N','v0','D'])
            i=int(r['case'])
            if i in meta:assert meta[i]==tup
            meta[i]=tup
    for tags in [['iid','shift'],['middle'],arms]:
        group='+'.join(tags)
        for case in range(120):
            F=np.stack([data[t]['peak350',case] for t in tags]);n=F.shape[1]
            pick=lambda f:int(np.clip(np.rint(n-1-meta[case][0]*phi(f)/2),0,n-1))
            q=[pick(.25),pick(.50)]
            a=minimal(F,.1)
            assert worst(F,a)<=.1
            rec=dict(group=group,case=case,anchor_count=len(a),
                     ends=worst(F),single25=worst(F,[pick(.25)]),single375=worst(F,[pick(.375)]),
                     thirds=worst(F,np.rint(np.array([1,2])*(n-1)/3)),
                     local_thirds=local_thirds(F),two=worst(F,q),three=worst(F,q+[pick(.375)]))
            records.append(rec)
        g=records[-120:]
        nn=np.array([r['anchor_count'] for r in g])
        print(group,'counts',np.bincount(nn))
        for name in list(rec)[3:]:
            v=np.array([r[name] for r in g])
            row=dict(group=group,method=name,mean=v.mean(),max=v.max(),gt01=sum(v>.1),
                     zero=sum(nn==0),one=sum(nn==1),two=sum(nn==2),more=sum(nn>2))
            print(name,'%.5f %.5f %d'%(v.mean(),v.max(),row['gt01']))
            summaries.append(row)
    write('multi_cases',records);write('multi_summary',summaries)
if __name__=='__main__':run()
