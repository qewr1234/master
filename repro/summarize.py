from pathlib import Path
import numpy as np,csv, json,sys
out=Path(sys.argv[1]) if len(sys.argv)>1 else Path("out")
def read(name):
    z=list(csv.DictReader((out/(name+'.csv')).open()))
    return {k:np.array([r[k] for r in z],dtype=(str if k=="mode" else float)) for k in z[0]}
def active(key):return (out/(key+'.csv')).exists()
def arm_table(tag):
    x=read(tag);n=len(x['mode'])//8
    print(tag,n)
    for mode in ['independent','synchronous','common','lp']:
        ix=x['mode']==mode
        y={k:v[ix] for k,v in x.items()}
        print(mode,'peak mean, med, p95, excess, loss, travel mrad, finalerr, f0, slip mm, f0-adjusted, p95LPms',
           np.round([np.mean(y['peak_N']),*np.percentile(y['peak_N'],[50,95]),np.mean(y['excess_N']),100*np.mean(y['loss']),np.mean(y['travel_mrad']),
             np.mean(abs(y['end_N']-y['pre_N'])),np.mean(y['f0_N']),np.mean(y['slide_mm']),np.mean(y['peak_N']-y['f0_N']),np.percentile(y['lp_ms'],95)],3))
    ind=x['mode']=='independent';sy=x['mode']=='synchronous';lp=x['mode']=='lp'
    ids=np.random.default_rng(55).integers(n,size=(5000,n))
    for a,b,k in [(ind,sy,'peak_N'),(lp,sy,'peak_N'),(lp,sy,'travel_mrad')]:
        d=(x[k][a]-x[k][b]).reshape(-1,2).mean(1)
        print('difference',k,d.mean(),np.percentile(d[ids].mean(1),[2.5,97.5]))
    for idx in [ind,sy]:
        flip=np.abs(np.diff(x['peak_N'][idx].reshape(-1,2),axis=1).ravel())
        print('reversal med/max',np.median(flip),max(flip))
for tag in ('pad','friction','refine'):
    if active(tag):arm_table(tag)
if active('refine') and active('pad'):
    x,y=read('pad'),read('refine')
    for mo in ['independent','synchronous','common','lp']:
        z=y['mode']==mo
        diff=np.abs(x['peak_N'][:len(z)][z]-y['peak_N'][z])
        print('diff',mo,np.median(diff),np.max(diff))
def onset(tag):
    z=read(tag)
    print(tag,len(z['peak_N'])//124)
    for mode in ['fixed_duration','constant_decel','capped','freeze']:
        ix=z['mode']==mode
        f=z['peak_N'][ix].reshape(-1,31)
        D=z['D'][ix].reshape(-1,31)[:,0]
        star=np.round((60-500*D)/2).astype(int)
        end=np.max(f[:,[0,-1]],axis=1)
        mid=np.maximum(end,f[:,15]);pred=np.maximum(end,f[np.arange(len(D)),star])
        gap=f.max(axis=1)-end
        e6=np.maximum(0,np.lib.stride_tricks.sliding_window_view(f,4,axis=1).max(axis=-1)-np.maximum(f[:,:-3],f[:,3:])).max(axis=1)
        e12=np.maximum(0,np.lib.stride_tricks.sliding_window_view(f,7,axis=1).max(axis=-1)-np.maximum(f[:,:-6],f[:,6:])).max(axis=1)
        print(mode,'missing >0.1/0.5, median/mean/max, mean gap midpoint and predicted, mean Ymax, >.1 6,12, max6,12',
           np.round([np.sum(gap>.1),np.sum(gap>.5),np.median(gap),gap.mean(),gap.max(),(f.max(axis=1)-mid).mean(),(f.max(axis=1)-pred).mean(),f.max(1).mean(),np.sum(e6>.1),np.sum(e12>.1),e6.max(),e12.max()],5))
for tag in ('onset','position','halfdt','position_half','onset_friction'):
    if active(tag):onset(tag)
for a,b in [('onset','halfdt'),('position','position_half')]:
    if active(a) and active(b):
        x,y=read(a),read(b)
        mask=y['mode']=='fixed_duration'
        F=lambda a:a['peak_N'][:len(mask)][mask].reshape(-1,31)
        G=lambda a:F(a).max(axis=1)-F(a)[:,[0,-1]].max(axis=1)
        print('convergence',a,np.percentile(abs(F(x)-F(y)),[50,95,100]),np.percentile(abs(G(x)-G(y)),[50,95,100]))
for p in out.glob('*_meta.csv'):
    r=list(csv.DictReader(p.open()));print(p,len(r),sum(int(x['n']) for x in r),sum(int(x['anchors']) for x in r),max(float(x['action_diff']) for x in r))
