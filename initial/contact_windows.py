"""One-shot, single-normal contact study. Units m, s, N.
Usage: python contact_windows.py --out results
Python 3.10+, numpy, scipy. No external files or network calls.
Theorem conditions and limitations are in the accompanying Korean report.
This synthetic test is NOT robot safety software.
"""
from pathlib import Path
import argparse, csv, json, math
import numpy as np

def peak_brake(x, v, K, C, b, lam):
    """Peak after switching at (x,v); brake dv/dt=-(b+lam*v) until rest.
    Vectorized, nonnegative velocity; K,b>0, C,lam>=0.
    """
    x,v,K,C,b,lam=np.broadcast_arrays(*[np.asarray(a,float) for a in (x,v,K,C,b,lam)])
    den=K-C*lam
    w=np.minimum(v, np.divide(C*b,den,out=v.copy(),where=den>0))
    # Integrate speed/(b+lam*speed) from w to v. Series at lam ~ 0.
    d=v-w
    z=lam*d/(b+lam*w)
    phi=np.divide(z-np.log1p(z), z*z, out=np.zeros_like(v), where=z>1e-4)
    phi=np.where(z<=1e-4, 0.5-z/3+z*z/4-z**3/5, phi)
    distance=(w*d + d*d*(1-lam*w/(b+lam*w))*phi)/(b+lam*w)
    return K*(x+distance)+C*w

def part(x,v,a,h,K,C,b,lam,p):
    """Advance the nominal trajectory, prefix max and switched full peak."""
    xe=x+v*h+0.5*a*h*h
    ve=np.maximum(v+a*h,0.)
    # F along this part is quadratic. A possible interior max occurs for a<0.
    r=np.divide(-(K*v+C*a),K*a,out=np.zeros_like(x),where=a<0)
    r=np.clip(r,0,h)
    pr=K*(x+v*r+0.5*a*r*r)+C*(v+a*r)
    pe=np.maximum.reduce([p,pr,K*xe+C*ve])
    return xe,ve,pe,np.maximum(pe,peak_brake(xe,ve,K,C,b,lam))

def windows(x0,V,K,C,b,lam,h):
    """Vectorized exact maxima over each [j*h,(j+1)*h]. V is N x (J+1).
    Returns robust peaks W, boundary peaks Y and worst candidate times (s).
    Assumes linear interpolation of actual nonnegative pre-switch speeds.
    """
    V=np.asarray(V,dtype=float)
    assert V.ndim==2 and V.shape[1]>1 and h>0 and np.isfinite(V).all() and V.min()>=0
    n,m=V.shape
    x,K,C,b,lam=[np.broadcast_to(np.asarray(u,float),(n,)) for u in (x0,K,C,b,lam)]
    assert all(np.isfinite(u).all() for u in (x,K,C,b,lam))
    assert (x>=0).all() and (K>0).all() and (C>=0).all() and (b>0).all() and (lam>=0).all()
    P=K*x+C*V[:,0]
    Y=np.empty((n,m)); W=np.empty((n,m-1)); T=np.empty_like(W)
    Y[:,0]=peak_brake(x,V[:,0],K,C,b,lam)
    for j in range(m-1):
        v=V[:,j]; a=(V[:,j+1]-v)/h
        # g = a+b+lam*v, an interior maximum can only be at a + to - crossing.
        t=np.divide(-(a+b+lam*v),lam*a,out=np.zeros(n),where=(lam*a)<0)
        t=np.clip(t,0,h)
        yc=part(x,v,a,t,K,C,b,lam,P)[-1]
        x,_,P,Y[:,j+1]=part(x,v,a,h,K,C,b,lam,P)
        cand=np.stack([Y[:,j],yc,Y[:,j+1]])
        idx=cand.argmax(axis=0)
        W[:,j]=cand.max(axis=0)
        T[:,j]=j*h+np.where(idx==0,0,np.where(idx==1,t,h))
    return W,Y,T

def line_example(x,v,a,h,K,C,b,lam,t):
    vv=[v]
    for acc in a: vv.append(vv[-1]+acc*h)
    xn=np.r_[x, x+np.cumsum((np.array(vv[:-1])+vv[1:])*(h/2))]
    t=np.atleast_1d(t)
    j=np.minimum((t/h).astype(int),len(a)-1)
    p=np.full_like(t,K*x+C*v,dtype=float)
    for i,acc in enumerate(a):
        dt=np.clip(t-i*h,0,h)
        p=np.where(t>=i*h,part(np.full(len(t),xn[i]),vv[i],np.full(len(t),acc),dt,K,C,b,lam,p)[2],p)
    tloc=t-j*h
    vt=np.array(vv)[j]+np.array(a)[j]*tloc
    xt=xn[j]+np.array(vv)[j]*tloc+np.array(a)[j]*tloc*tloc/2
    return np.maximum(p,peak_brake(xt,vt,K,C,b,lam))

def write_csv(path, rows):
    with open(path,'w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader();w.writerows(rows)

def examples(out):
    from scipy.optimize import brentq
    ca=(.0015,.04,[1.,-2.],.02,2000.,4.,.5,0.)
    cb=(.001,.06,[-1.],.05,2000.,4.,.2,20.)
    results={}
    rows=[]
    for key,case,L in [('two_segments',ca,9.),('one_segment',cb,6.2)]:
        fun=lambda t:float(line_example(*case,t)[0])
        stop=case[3]*len(case[2])
        roots=[brentq(lambda t:fun(t)-L,l,r) for l,r in [(0,.02),(.02,stop)]]
        ts=np.linspace(0,stop,501)
        yy=line_example(*case,ts)
        for t,y in zip(ts,yy):
            rows.append(dict(case=key,t_ms=1000*t,peak_N=y,limit_N=L))
        results[key]=dict(peaks_N=[fun(t) for t in (0,.02,stop)],roots_ms=(1000*np.array(roots)).tolist())
        assert fun(0)<L<fun(.02) and fun(stop)<L
    np.testing.assert_allclose(results['two_segments']['peaks_N'],[6.202,12.202,7.402],atol=1e-10)
    alt=line_example(.0015,.04,[-1.],.02,2000.,4.,.5,0.,.02)[0]
    np.testing.assert_allclose(alt,5.002)
    results['matched_N']=[float(alt),results['two_segments']['peaks_N'][1]]
    write_csv(out/'curves.csv',rows)
    return results

def independent_ode(x0,v0,a,h,K,C,b,lam,t):
    """Independent numerical reference. Integrate states and detect all dF/dt=0
    within each smooth phase using scipy's adaptive DOP853; include boundaries.
    Does not use peak_brake/part/windows or their analytic extremum times.
    """
    from scipy.integrate import solve_ivp
    z=np.array([x0,v0]); peak=K*x0+C*v0
    for j in range(len(a)+1):
        braking=j==len(a)
        dur=(z[1]/b+1e-7) if braking else min(h,max(0.,t-j*h))
        if dur<1e-13: continue
        def rhs(s,y): return [y[1],-b-lam*y[1] if braking else a[j]]
        def apex(s,y): return K*y[1]+C*rhs(s,y)[1]
        def rest(s,y): return y[1]
        rest.terminal=True;rest.direction=-1.
        sol=solve_ivp(rhs,(0,dur),z,method='DOP853',rtol=1e-11,atol=1e-13,
                      events=[apex,rest] if braking else [apex])
        assert sol.success
        if braking: assert sol.t_events[1].size
        z=sol.y[:,-1]
        peak=max(peak,K*z[0]+C*z[1])
        for point in sol.y_events[0]: peak=max(peak,K*point[0]+C*point[1])
    return float(peak)

def mechanics(rng):
    # Draw varied queue speeds. Include C=0, lam=0, K<=C*lam and almost-zero lam.
    n=400; m=5; h=.018
    U=rng.uniform
    x=U(.0001,.003,n); V=U(.002,.1,(n,m+1))
    K=U(500,5000,n); C=U(0,70,n); b=U(.1,1.8,n); lam=U(.5,40,n)
    C[::7]=0; lam[::4]=0; lam[1::11]=1e-8
    W,Y,T=windows(x,V,K,C,b,lam,h)
    j=rng.integers(0,m,n)
    # Compare random switch times and predicted worst times with ODE integration.
    err=[]
    for i in range(n):
        a=np.diff(V[i])/h
        case=(x[i],V[i,0],a,h,K[i],C[i],b[i],lam[i])
        t=U(0,m*h)
        for tt,y in [(t,line_example(*case,t)[0]),(T[i,j[i]],W[i,j[i]])]:
            err.append(abs(y-independent_ode(*case,tt)))
    assert max(err)<1e-7
    # Direct constant-brake identity, stopped position, and flat g=0.
    ref=K*x+C*V[:,0]+K/(2*b)*np.maximum(V[:,0]-C*b/K,0)**2
    np.testing.assert_allclose(peak_brake(x,V[:,0],K,C,b,0),ref,atol=1e-10,rtol=1e-11)
    assert np.isclose(peak_brake(.001,0.,1000.,8.,1.,1.),1.)
    W0,Y0,_=windows(.001,[[.05,.04,.03]],2000,4,.5,0,.02)
    np.testing.assert_allclose(Y0,Y0[0,0],atol=1e-11)
    return dict(n_ode=len(err),max_abs_N=max(err),median_abs_N=float(np.median(err)),
                count_K_le_C_lam=int(np.sum(K<=C*lam)))

def interval_check(rng):
    # Independent dense search of switching times, sampling the whole interval.
    # For a one-piece nominal speed the prefix maximum is evaluated separately.
    n=20000; h=.05; U=rng.uniform
    x=U(.0001,.003,n); v=U(.04,.11,n)
    v1=U(.001,.09,n); a=(v1-v)/h
    K=U(700,4500,n); C=U(0,60,n); b=U(.08,1.0,n); lam=U(0,32,n)
    W,Y,T=windows(x,np.c_[v,v1],K,C,b,lam,h)
    endpoint=Y.max(1); w=W[:,0]
    # 1001 candidate times for each episode
    dense=np.full(n,-np.inf); decreases=0
    for i in range(1001):
        t=h*(i/1000.)
        u=np.divide(-(K*v+C*a),K*a,out=np.zeros(n),where=a<0)
        tau=np.clip(u,0,t)
        nominal=lambda s:K*(x+v*s+.5*a*s*s)+C*(v+a*s)
        p=np.maximum.reduce([nominal(0),nominal(tau),nominal(t)])
        yt=np.maximum(p,peak_brake(x+v*t+.5*a*t*t,v+a*t,K,C,b,lam))
        if i>0:
            sign0=a+b+lam*(v+a*(t-h/1000)); sign1=a+b+lam*(v+a*t)
            decreases+=int(np.sum(((sign0>=0)&(sign1>=0)&(yt<prev-1e-9))|
                                  ((sign0<=0)&(sign1<=0)&(yt>prev+1e-9))))
        prev=yt;dense=np.maximum(dense,yt)
    assert min(w-dense)>-1e-8 and max(w-dense)<1e-4 and decreases==0
    # Independent random consistency check of the velocity-envelope order.
    up=np.c_[v,v1]+U(0,.012,(n,2))
    Wup=windows(x,up,K,C,b*.85,lam*.85,h)[0][:,0]
    assert min(Wup-w)>-1e-8
    return dict(n=n,grid=1001,max_exact_minus_grid_N=float(max(w-dense)),
                max_grid_excess_N=float(max(0.,max(dense-w))),direction_errors=decreases,
                interior_gt_endpoints_1e_6=int(np.sum(w>endpoint+1e-6)),
                interior_gt_endpoints_0_1=int(np.sum(w>endpoint+.1)),
                max_interior_gap_N=float(max(w-endpoint)),
                missed_at_9N=int(np.sum((endpoint<=9)&(w>9))),pass_endpoints_9N=int(np.sum(endpoint<=9)),
                upper_order_violations=int(np.sum(Wup<w-1e-8)))

# Synthetic dynamics pilot. Only pre-brake traces are used to train/calibrate.
H=.010; J=8; LIMIT=9.; ALPHA=.05

def rollout(v,g,u):
    trace=[v]
    for target in u.T: trace.append(trace[-1]+g*(target-trace[-1]))
    return np.stack(trace,axis=1)

def sample(rng,n):
    U=rng.uniform
    x=U(.0003,.0025,n); v=U(.015,.075,n)
    K=U(1000,3200,n); C=U(2,40,n)
    b=U(.22,1.,n); lam=U(0,18,n)
    g=U(.16,.48,n)
    targets=U(.004,.092,(n,J//2)).repeat(2,axis=1)
    return x,rollout(v,g,targets),targets,K,C,b,lam

def order_q(scores):
    r=math.ceil((len(scores)+1)*(1-ALPHA))
    if r>len(scores): return math.inf
    return float(np.partition(scores,r-1)[r-1])

def predict(v,u,g):
    return rollout(v,g,u)

def summarise(tag,V,upper,W,Wu):
    gt=W<=LIMIT; ok=Wu<=LIMIT
    n=len(V)
    j=np.where(ok,np.arange(J),-1).max(axis=1)
    approved=j>=0; ii=np.arange(n)
    wrong=approved & ~gt[ii,np.maximum(0,j)]
    any_bad=np.any(ok&~gt,axis=1)
    return dict(method=tag,n=n,band_pct=100*np.mean(np.all(upper>=V-1e-12,axis=1)),
                coverage_all_bins_pct=100*np.mean(np.all(Wu>=W-1e-9,axis=1)),
                accepted_pct=100*approved.mean(),accepted=int(approved.sum()),
                any_bad=int(any_bad.sum()),wrong=int(wrong.sum()),
                wrong_all_pct=100*wrong.mean(),wrong_given_accepted_pct=100*wrong.sum()/max(1,approved.sum()),
                feasible_bins_retained_pct=100*(ok & gt).sum()/gt.sum(),
                mean_peak_MAE_N=np.abs(Wu-W).mean(),
                # Minimum waiting time j*h among approved intervals; no interval counts 0.
                valid_wait_ms=float(np.where(approved&~wrong,j*H*1000.,0).mean()))

def learning(rng,out=None):
    _,tr,ut,*_=sample(rng,3000)
    # Ordinary least squares on one-step speed increments; no test fitting.
    d=ut-tr[:,:-1]
    gain=float((d*np.diff(tr,axis=1)).sum()/(d*d).sum())
    _,cv,uc,*_=sample(rng,1999)
    x,V,u,K,C,b,lam=sample(rng,10000)
    W,Y,_=windows(x,V,K,C,b,lam,H)
    rows=[]; qs={}
    for name,g in [('hold',0.),('midpoint',.32),('learned',gain)]:
        chat=predict(cv[:,0],uc,g)
        vhat=predict(V[:,0],u,g)
        resid=cv-chat
        q=order_q(resid.max(axis=1)); qs[name]=q
        point=np.maximum(0.,np.array([order_q(r) for r in resid.T]))
        for label,add in [('raw',np.zeros(J+1)),('point',point),('path',np.r_[0,np.full(J,q)])]:
            upper=vhat+add
            Wu=windows(x,upper,K,C,b,lam,H)[0]
            rows.append(summarise(name+'_'+label,V,upper,W,Wu))
            hit=np.all(upper>=V-1e-12,axis=1)
            assert np.all(Wu[hit]>=W[hit]-1e-8)
            if name=='learned' and label=='path':
                # Structural shift: actual braking is weaker than assumed.
                Ws=windows(x,V,K,C,b*.55,lam*.55,H)[0]
                rows.append(summarise('weaker_brake',V,upper,Ws,Wu))
                Wmin=windows(x,upper,K,C,b*.55,lam*.55,H)[0]
                rows.append(summarise('weaker_known_lower',V,upper,Ws,Wmin))
                rows.append(summarise('nominal_pessimistic',V,upper,W,Wmin))
                if out is not None: np.savez_compressed(out/'pilot_test.npz',x=x,speed=V,commands=u,K=K,C=C,
                                    b=b,lam=lam,upper=upper,peak=W,peak_bound=Wu,
                                    weaker_peak=Ws,boundary_peak=Y)
    rows.append(summarise('oracle',V,V,W,W))
    if out is not None: write_csv(out/'pilot.csv',rows)
    return dict(gain=gain,calibration_n=len(cv),rank=math.ceil((len(cv)+1)*(1-ALPHA)),
                q_m_per_s=qs,alpha=ALPHA,rows=rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path('results'))
    p.add_argument('--seed',type=int,default=501)
    p.add_argument('--repeats',type=int,default=20,
                   help='independent extra runs for the synthetic model; 0 disables')
    args=p.parse_args()
    out=args.out;out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(args.seed)
    results={'seed':args.seed,'examples':examples(out),'ode':mechanics(rng),
             'interval':interval_check(rng),'pilot':learning(rng,out)}
    if args.repeats:
        rep=[]
        for seed in range(args.seed+1,args.seed+1+args.repeats):
            run=learning(np.random.default_rng(seed))
            for row in run['rows']:
                rep.append(dict(seed=seed,fit=run['gain'],**row))
        write_csv(out/'repeated.csv',rep)
        stats={}
        for tag in dict.fromkeys(r['method'] for r in rep):
            rr=[r for r in rep if r['method']==tag]
            stats[tag]={}
            for k in ('band_pct','coverage_all_bins_pct','accepted_pct','wrong_all_pct',
                      'feasible_bins_retained_pct','mean_peak_MAE_N','valid_wait_ms'):
                a=np.array([r[k] for r in rr])
                stats[tag][k]=[float(np.mean(a)),float(np.std(a,ddof=1 if len(a)>1 else 0))]
        results['repeats']=args.repeats
        results['mean_sd']=stats
    text=json.dumps(results,indent=2,allow_nan=False)
    (out/'results.json').write_text(text+'\n',encoding='utf8')
    print(text)
if __name__=='__main__': main()
