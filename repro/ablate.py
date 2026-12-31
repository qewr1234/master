"""Post hoc 200 ms ablation, training on human and testing on pi05_joint only.
Run after residual.py. Same evaluation set reused. Exploratory, not confirmatory."""
from real_check import *
def study(task):
    ds=[prep(f) for f in sorted(Path(task).glob('*.parquet'))];assert len(ds)==150
    used=[x for x in ds if x['anchors']>0]
    src=np.array([v['source'] for v in used]); idx=np.repeat(np.arange(len(used)),[o['anchors'] for o in used])
    tr=src[idx]==0;te=~tr
    w=1/np.bincount(idx)[idx];weight=w/w.mean()
    y=np.concatenate([o['y'][1] for o in used]);base=np.concatenate([o['base'] for o in used])
    history=np.concatenate([o['history'] for o in used])
    n=base.shape[1]
    assert history.shape[1]==n+13
    pred=[]; names=[]
    for resid in (False,True):
        for name,X in [('error',history[:,:n+4]),('increments',np.c_[base,history[:,n+4:]])]:
            model=HistGradientBoostingRegressor(max_iter=100,learning_rate=.08,max_leaf_nodes=15,
                     min_samples_leaf=35,l2_regularization=1.,early_stopping=False,loss='absolute_error',random_state=22)
            response=y-base[:,0] if resid else y
            model.fit(X[tr],response[tr],sample_weight=weight[tr])
            pred.append(model.predict(X[te])+(base[te,0] if resid else 0.))
            names.append(('residual_' if resid else 'direct_')+name)
    e=summarize(y[te],np.stack(pred,axis=1),idx[te])
    a=list(csv.DictReader(open('out/'+task+'_residual.csv')))
    for i,r in enumerate(a):
        assert int(r['episode'])==used[np.flatnonzero(src==1)[i]]['ep']
        r.update(dict(zip(names,e[i])))
    write(Path('out')/(task+'_ablation.csv'),a)
    print(task,names,e.mean(axis=0),flush=True)
if __name__=='__main__':
    import sys
    with threadpool_limits(limits=1):
        for task in sys.argv[1:]:study(task)
