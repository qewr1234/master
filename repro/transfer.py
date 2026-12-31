"""Out-of-source evaluation on distinct episodes. No future commands used."""
from real_check import *
def transfer(task,out):
    ds=[prep(p) for p in sorted(Path(task).glob('*.parquet'))]
    assert len(ds)==150
    used=[x for x in ds if x['anchors']>0]
    src=np.array([v['source'] for v in used]);idx=np.repeat(np.arange(len(used)),[o['anchors'] for o in used])
    w=1/np.bincount(idx)[idx];weight=w/w.mean()
    rows=[];report=[]
    for p,h in enumerate((3,6)):
        y=np.concatenate([o['y'][p] for o in used]);pred=np.empty((len(y),2))
        for name in ('base','history'):
            X=np.concatenate([o[name] for o in used])
            for test in (0,1):
                te=src[idx]==test;tr=~te
                model=HistGradientBoostingRegressor(max_iter=100,learning_rate=.08,
                    max_leaf_nodes=15,min_samples_leaf=35,l2_regularization=1.,early_stopping=False,
                    loss='absolute_error',random_state=22)
                model.fit(X[tr],y[tr],sample_weight=weight[tr])
                pred[te,int(name=='history')]=model.predict(X[te])
        e=summarize(y,pred,idx)
        for i,ex in enumerate(used):
            rows.append(dict(task=task,steps=h,test_source=src[i],episode=ex['ep'],no_cmd=e[i,0],with_cmd=e[i,1]))
        for g in (0,1):
            sub=e[src==g]; diff=sub[:,0]-sub[:,1]
            point=sub.mean(0)
            ids=np.random.default_rng(722).integers(len(sub),size=(5000,len(sub)))
            lo,hi=np.quantile(diff[ids].mean(1),[.025,.975])
            report.append(dict(task=task,steps=h,test_source=g,n=len(sub),no_cmd=point[0],with_cmd=point[1],pct=100*diff.mean()/point[0],lo=lo,hi=hi))
            print(task,h,g,len(sub),point,100*diff.mean()/point[0],lo,hi,flush=True)
    write(out/(task+'_transfer.csv'),rows);write(out/(task+'_transfer_summary.csv'),report)
if __name__=='__main__':
    import sys
    with threadpool_limits(limits=1):
        for task in sys.argv[1:]:transfer(task,Path('out'))
