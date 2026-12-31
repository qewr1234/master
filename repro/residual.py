"""Exploratory robustness check at 200 ms, human training, policy recordings as test."""
from real_check import *
def study(task):
    ds=[prep(f) for f in sorted(Path(task).glob('*.parquet'))];assert len(ds)==150
    used=[x for x in ds if x['anchors']>0]
    src=np.array([v['source'] for v in used]); idx=np.repeat(np.arange(len(used)),[o['anchors'] for o in used])
    tr=src[idx]==0;te=~tr
    w=1/np.bincount(idx)[idx];weight=w/w.mean()
    y=np.concatenate([o['y'][1] for o in used]);base=np.concatenate([o['base'] for o in used])
    F=base[:,0]; names=['hold','direct','direct_cmd','residual','residual_cmd']
    pred=[F[te]]
    for resid in (False,True):
        for name in ('base','history'):
            X=np.concatenate([o[name] for o in used])
            model=HistGradientBoostingRegressor(max_iter=100,learning_rate=.08,max_leaf_nodes=15,
                     min_samples_leaf=35,l2_regularization=1.,early_stopping=False,loss='absolute_error',random_state=22)
            response=y-F if resid else y
            model.fit(X[tr],response[tr],sample_weight=weight[tr])
            pred.append(model.predict(X[te])+(F[te] if resid else 0.))
    e=summarize(y[te],np.stack(pred,axis=1),idx[te])
    d=e[:,4]-e[:,3]
    ids=np.random.default_rng(753).integers(len(d),size=(5000,len(d)))
    details=[dict(task=task,episode=used[i]['ep'],**dict(zip(names,err))) for i,err in zip(np.flatnonzero(src==1),e)]
    write(Path('out')/(task+'_residual.csv'),details)
    print(task,e.mean(0),'with-minus-without residual',np.percentile(d[ids].mean(1),[2.5,97.5]))
if __name__=='__main__':
    import sys
    with threadpool_limits(limits=1):
        for task in sys.argv[1:]:study(task)
