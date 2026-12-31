"""Conditional upper envelope for a scalar position input, fixed-time peak, bounded linear response.
This synthetic test does not fit the robot or establish bounds for hardware.
"""
import numpy as np, csv
from pathlib import Path
from scipy.signal import fftconvolve

def envelope(a,b,c):
    """Endpoint peaks a,b; c = L*M*(right-left)**2/2. Add 2*epsilon if nonlinear residual is bounded by epsilon."""
    if c<=0: return max(a,b)
    return max(a,b)+max(0.,c-abs(a-b))**2/(4*c)

def adaptive(x,y,L_M,atol=.1,seed=None,oracle=True):
    n=len(x)
    S=[0,n-1]
    if seed is not None and 0<seed<n-1:S.insert(1,seed)
    while True:
        best=max(y[i] for i in S)
        cand=[]
        for i,j in zip(S,S[1:]):
            c=L_M*(x[j]-x[i])**2/2
            ub=envelope(y[i],y[j],c)
            if oracle:assert np.max(y[i:j+1]) <= ub+1e-9
            if ub-best > atol: cand.append((ub,i,j))
        if not cand: return len(S),max(y)-best
        _,i,j=max(cand)
        assert j-i>1
        S.append((i+j)//2); S.sort()

def simulate(n=128):
    rng=np.random.default_rng(4501)
    T=.060
    grid=np.linspace(0,T,257)
    tau=grid[:,None]
    t=np.arange(601)[None,:]*.0005
    records=[]
    for case in range(n):
        D=T*rng.uniform(.4,1.5)
        v0=rng.uniform(.012,.055)
        p=(1,2)[case%2]
        v=v0*(1-tau/T)**p
        u=np.minimum(tau,t)
        r=v0*T/(p+1)*(1-(1-u/T)**(p+1))
        s=np.clip(t-tau,0,D)
        r+=v*s*(1-s/(2*D))
        # Signed causal FIR with random oscillation and DC gain. L is a guaranteed l-infinity gain.
        gain=rng.uniform(1800,13000)
        omega=rng.uniform(60,330)
        zeta=rng.uniform(.16,.9)
        h=np.exp(-zeta*omega*t)*np.sin(omega*np.sqrt(1-zeta**2)*t)
        h*=gain/h.sum()
        L=np.abs(h).sum()
        F=fftconvolve(r,h,axes=1)[:,:t.size]+2
        Y=np.abs(F).max(1)
        M=v0*(p/T+p*(p-1)*D/(2*T*T)+1/D)
        missed=max(Y)-max(Y[0],Y[-1])
        slack=envelope(Y[0],Y[-1],L*M*T*T/2)-max(Y)
        # every aligned dyadic subinterval, not just intervals picked by the search
        count=0; min_slack=slack
        for k in range(8):
            step=2**(8-k)
            for i in range(0,256,step):
                j=i+step
                val=envelope(Y[i],Y[j],L*M*(grid[j]-grid[i])**2/2)-max(Y[i:j+1])
                min_slack=min(val,min_slack)
                count+=1
        assert min_slack>=-1.e-9 and count==255
        cost,err=adaptive(grid,Y,L*M)
        idx=np.argmin(abs(grid-(T-p*D/2)))
        seeded,es=adaptive(grid,Y,L*M,seed=idx)
        # Uniform spacing sufficient for same tolerance via L*M*h^2/8.
        uniform=int(np.ceil(T*np.sqrt(L*M/(8*.1))))+1
        records.append(dict(case=case,p=p,D=D,v0=v0,omega=omega,zeta=zeta,gain=gain,L=L,M=M,
                       missed=missed,upper_slack=slack,intervals=count,min_slack=min_slack,
                       adaptive=cost,adaptive_error=err,analytic_seed=seeded,seed_error=es,uniform=uniform))
    with open('out/envelope.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    for k in ['missed','upper_slack','min_slack','adaptive','adaptive_error','analytic_seed','seed_error','uniform']:
        a=[r[k] for r in records]
        print(k,'min/median/mean/max',np.min(a),np.median(a),np.mean(a),np.max(a))
    # A discontinuity in reference velocity can make the miss linear in w.
    # Instantaneous freeze r_tau(t)=min(t,tau), affine observation 2r_tau(w/2)-r_tau(w).
    for w in (.01,.001,.0001):
        fn=lambda tau:2*min(w/2,tau)-min(w,tau)
        assert fn(0)==fn(w)==0 and fn(w/2)==w/2
if __name__=='__main__':
    Path('out').mkdir(exist_ok=True)
    simulate()
