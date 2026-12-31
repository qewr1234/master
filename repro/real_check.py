"""CRIA scalar forecast audit. No inference about counterfactual braking from logs."""
from pathlib import Path
import argparse, json, csv
import numpy as np
import pyarrow.parquet as pq
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
S="observation.state."
def column(t,name):return np.stack(t[name].to_numpy(zero_copy_only=False))
def prep(filepath):
    d=pq.read_table(filepath, use_threads=False)
    n=len(d); time=d["timestamp"].to_numpy()
    assert np.all(np.diff(time)>0) and abs((time[-1]-time[0])/(n-1)-1/30)<1e-5
    assert len(np.unique(d["source_id"].to_numpy()))==1
    cmd=column(d,S+'ee_pose_cmd')[:,:3]
    pos=column(d,S+'ee_pose')[:,:3]
    A=column(d,'action')[:,:3]
    valid=d[S+'wrench_chunk_valid_len'].to_numpy()
    assert (valid>=0).all() and (valid<=4).all()
    def wr(key):
        arr=d[S+'wrench_'+key+'_chunk'].combine_chunks().flatten().flatten().to_numpy().reshape(n,4,6)
        assert np.isfinite(arr[np.arange(4)[None,:]<valid[:,None]]).all()
        return arr[:,:,:3].astype(float)
    raw=wr("raw")
    F=np.linalg.norm(raw,axis=-1)
    F[np.arange(4)[None,:]>=valid[:,None]]=-np.inf
    peak=F.max(axis=1)
    last=raw[np.arange(n),np.maximum(0,valid-1)]
    src=int(d['source_id'][0].as_py()); epi=int(d['episode_index'][0].as_py())
    label=d['interaction_label'].to_numpy()
    # Only anchors after labeled interaction onset. Use identical anchors for both horizons.
    i=np.arange(6,n-6)
    ok=(label[i]==1) & np.all(valid[i[:,None]+np.arange(-6,7)[None,:]]>0,axis=1)
    i=i[ok]
    # Decision after all samples of frame i have arrived. Index alignment is from the dataset.
    base=np.column_stack([peak[i], np.linalg.norm(last[i],axis=1), last[i],pos[i],
                *(x for l in [1,3,6] for x in (peak[i-l], last[i]-last[i-l],pos[i]-pos[i-l]))])
    history=np.column_stack([base,cmd[i]-pos[i],np.linalg.norm(cmd[i]-pos[i],axis=1),
                       *(cmd[i]-cmd[i-l] for l in [1,3,6])])
    y=[];future=[]
    for h in (3,6):
        y.append(np.max(peak[i[:,None]+np.arange(1,h+1)],axis=1))
        # Deliberate retrospective upper-information comparison, not causal.
        future.append(np.column_stack([history,cmd[i+h]-cmd[i],
                      cmd[i+(h+1)//2]-cmd[i],np.linalg.norm(cmd[i+h]-cmd[i],axis=1)]))
    return dict(ep=epi,source=src,n=n,anchors=len(i),action_diff=float(np.max(np.abs(A-cmd))),
       nvalid=int(valid.sum()),anchor=i,base=base,history=history,future=future,y=y)
def summarize(yy,pred,grp):
    diff=np.abs(pred-yy[:,None])
    return np.stack([diff[grp==i].mean(axis=0) for i in np.unique(grp)])
def write(path,rows):
    with open(path,'w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def audit(task,out):
    paths=sorted(Path(task).glob('*.parquet'))
    assert len(paths)==150, len(paths)
    ds=[prep(p) for p in paths]
    meta=[{k:o[k] for k in ('ep','source','n','anchors','action_diff','nvalid')} for o in ds]
    assert len(set(x['ep'] for x in ds))==150
    used=[x for x in ds if x['anchors']>0]
    src=np.array([v['source'] for v in used])
    idx=np.repeat(np.arange(len(used)),[o['anchors'] for o in used])
    print(task,len(used),len(idx),np.unique(src,return_counts=True),flush=True)
    folds=list(StratifiedKFold(5,shuffle=True,random_state=211).split(src,src))
    # weight episodes equally during training as well as test evaluation
    weight=1/np.bincount(idx)[idx]
    weight=weight/weight.mean()
    results=[];rows=[]
    for p,h in enumerate((3,6)):
        y=np.concatenate([o['y'][p] for o in used]); assert np.isfinite(y).all()
        X=np.concatenate([o['future'][p] for o in used])
        pred=np.empty((len(y),4));pred[:,0]=X[:,0]
        ncols=[used[0]['base'].shape[1],used[0]['history'].shape[1],X.shape[1]]
        assert np.isfinite(X).all()
        names=['hold_peak','history_no_cmd','history_with_cmd','future_cmd_offline']
        fold_id=np.full(len(src),-1)
        for k,(train,test) in enumerate(folds):
            fold_id[test]=k; tr=np.isin(idx,train); te=~tr
            for m,d in enumerate(ncols):
                reg=HistGradientBoostingRegressor(max_iter=100,learning_rate=.08,
                    max_leaf_nodes=15,min_samples_leaf=35,l2_regularization=1.,early_stopping=False,
                    loss="absolute_error",random_state=22)
                reg.fit(X[tr,:d],y[tr],sample_weight=weight[tr])
                pred[te,m+1]=reg.predict(X[te,:d])
        errors=summarize(y,pred,idx)
        for j,ex in enumerate(used):
            rows.append(dict(episode=ex["ep"],source=ex["source"],fold=fold_id[j],
                steps=h,n_anchor=ex['anchors'],**dict(zip(names,errors[j]))))
        for s in [-1,*np.unique(src)]:
            box=errors if s==-1 else errors[src==s]
            v=box.mean(axis=0)
            ids=np.random.default_rng(722).integers(len(box),size=(5000,len(box)))
            for (a,b) in [(1,2),(2,3)]:
                change=box[:,a]-box[:,b]
                lo,hi=np.quantile(change[ids].mean(axis=1),[.025,.975])
                results.append(dict(task=task,h_steps=h,source=int(s),episodes=len(box),
                   **dict(zip(names,v)),contrast=names[a]+' minus '+names[b],gain=float(change.mean()),
                   gain_pct=100*change.mean()/v[a],low=lo,high=hi))
        print(h,errors.mean(axis=0),flush=True)
    write(out/(task+'_folds.csv'),rows);write(out/(task+'_summary.csv'),results);write(out/(task+'_meta.csv'),meta)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tasks',nargs='+');p.add_argument('--out',type=Path,default=Path('out'))
    args=p.parse_args();args.out.mkdir(exist_ok=True,parents=True)
    with threadpool_limits(limits=1):
        for t in args.tasks:audit(t,args.out)
