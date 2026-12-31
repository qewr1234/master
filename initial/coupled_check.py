"""Additional test of the position-domain ordering result with contact feedback.
Units: kg, m, s, N. No precomputed inputs required. Not a robot controller.
"""
from pathlib import Path
import csv, json, argparse
import numpy as np
from scipy.integrate import solve_ivp

def experiment(seed=732,n=120,out=Path('results')):
    rng=np.random.default_rng(seed); U=rng.uniform; T=.030
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    tries=0; rows=[]
    while len(rows)<n:
        tries+=1
        if tries>n*100: raise RuntimeError('too few forward-only trajectories')
        m=U(2,5); K=U(900,3500); C=U(2,25)
        x0=U(.0002,.0015); v0=U(.05,.1)
        b=U(.2,1.1); c=U(0,3); extra=U(1,5); d=(c+b+extra)/T
        star=(c+b)/d
        def F(y): return K*y[0]+C*y[1]
        def pre(t,y): return [y[1],c-d*t-F(y)/m]
        def post(t,y): return [y[1],-b-F(y)/m]
        def rest(t,y): return y[1]
        rest.terminal=True; rest.direction=-1.
        def prepeak(t,y): return K*y[1]+C*pre(t,y)[1]
        def postpeak(t,y): return K*y[1]+C*post(t,y)[1]
        opt={'rtol':2e-10,'atol':1e-12,'method':'DOP853'}
        q=solve_ivp(pre,(0,T),[x0,v0],events=(rest,prepeak),dense_output=True,max_step=T/12,**opt)
        assert q.success
        if q.t_events[0].size: continue
        def peak(t):
            z=q.sol(t)
            p=max(F([x0,v0]),F(z))
            for pt,py in zip(q.t_events[1],q.y_events[1]):
                if pt<=t: p=max(p,F(py))
            br=solve_ivp(post,(0,z[1]/b+.0001),z,events=(rest,postpeak),**opt)
            assert br.success and br.t_events[0].size
            return max([p,F(br.y[:,-1])]+[F(y) for y in br.y_events[1]])
        grid=np.linspace(0,T,101)
        y=np.array([peak(t) for t in grid])
        worst=peak(star); gap=worst-max(y[0],y[-1])
        dy=np.diff(y)
        errs=int(np.sum((dy<-1e-7)&(grid[1:]<=star))+np.sum((dy>1e-7)&(grid[:-1]>=star)))
        rows.append(dict(m=m,K=K,C=C,x0=x0,v0=v0,b=b,c=c,d=d,tstar_ms=1000*star,
                      Y0=y[0],YT=y[-1],Ystar=worst,gridmax=y.max(),gap_N=gap,
                      direction_errors=errs))
    results=dict(seed=seed,forward=n,drawn=tries,excluded=tries-n,grid=101,
          interior_gt_1e_6=int(sum(r['gap_N']>1e-6 for r in rows)),
          interior_gt_0_1=int(sum(r['gap_N']>.1 for r in rows)),
          max_gap_N=float(max(r['gap_N'] for r in rows)),
          dir_errors=sum(r['direction_errors'] for r in rows),
          max_grid_excess_N=float(max([0.]+[r['gridmax']-r['Ystar'] for r in rows])),
          max_star_minus_grid_N=float(max(r['Ystar']-r['gridmax'] for r in rows)))
    assert results['max_grid_excess_N']<1e-7 and results['dir_errors']==0
    with open(out/'coupled.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader();w.writerows(rows)
    (out/'coupled.json').write_text(json.dumps(results,indent=2)+'\n')
    print(results)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path('results'))
    args=p.parse_args()
    experiment(out=args.out)
