"""Offline comparison of abstract alternative stop policies. No ROS, no hardware I/O."""
from arm import model,jac
import mujoco as mj
from mujoco import rollout
import numpy as np
import csv, argparse
from pathlib import Path

def generate(model0,d,rng,ff):
    m=model0; dt=m.opt.timestep
    home=np.array([0,-.46,0,-2.15,0,1.69,.74])
    q=home+rng.uniform(-.3,.3,7); kp=m.actuator_gainprm[:,0]; kd=-m.actuator_biasprm[:,2]
    pad=m.geom('pad');tc=rng.uniform(.006,.022);pad.solref[0]=tc;pad.friction[0]=rng.uniform(.08,.6)
    preload=rng.uniform(2,6)
    mj.mj_resetData(m,d); d.qpos[:]=q;d.ctrl[:]=q
    mj.mj_forward(m,d); pad.pos[2]=d.site_xpos[0,2]-.012
    d.geom_xpos[pad.id]=pad.pos
    d.ctrl[:]=q-jac(m,d)[2]*preload/kp
    mj.mj_step(m,d,nstep=round(.65/dt))
    assert .7*preload<d.sensordata[0]<1.2*preload
    qref=d.ctrl.copy(); J=jac(m,d)
    direction=np.linalg.lstsq(J,np.array([0.,0.,-1.,0.,0.,0.]),rcond=None)[0]
    s0=np.r_[0.,d.qpos,d.qvel]
    v0=rng.uniform(.012,.055); T=.002*rng.integers(15,46); D=.050;warm=.020;powr=rng.uniform(1,2)
    samples=np.arange(0,T+.0001,.002);tau=samples[:,None]
    tt=(np.arange(round(.37/dt))*dt-warm)[None,:]
    t=np.minimum(tau,np.maximum(tt,0.))
    x=v0*T/(powr+1)*(1-np.maximum(0.,1-t/T)**(powr+1))+.5*warm*v0
    v=v0*np.maximum(0.,1-t/T)**powr
    assert np.max(abs(direction*v0))<1.8
    start=round(warm/dt)
    # Nominal path preceding each change. State array starts one integration step after s0.
    idx=np.rint((warm+samples)/dt).astype(int)
    s=np.maximum(0,tt-tau)
    before=np.arange(tt.shape[1])[None,:]<idx[:,None]
    xr=np.where(tt<0,.5*v0*(tt+warm)**2/warm,x)
    vr=np.where(tt<0,v0*(tt+warm)/warm,v)
    ref=qref+(xr[:,:,None]+ff*vr[:,:,None]*(kd/kp))*direction
    grid=np.arange(len(samples))
    u=np.clip(s/D,0,1)
    px=x+v*D*(u-.5*u**3+.125*u**4)
    vx=v*(1-1.5*u**2+.5*u**3)
    spline=qref+(px[:,:,None]+ff*vx[:,:,None]*(kd/kp))*direction
    spline=np.where(before[:,:,None],ref,spline)
    workers=[mj.MjData(m),mj.MjData(m)]
    def sim(ctrl):
        assert np.all(ctrl>m.actuator_ctrlrange[:,0]) and np.all(ctrl<m.actuator_ctrlrange[:,1])
        states,sensors=rollout.rollout(m,workers,s0,ctrl,persistent_pool=True)
        assert np.isfinite(sensors).all() and np.min(states[:,-1,0])>.36
        return states, sensors[:,:,0]
    states,f=sim(spline)
    def reduce(y):
        return y[:,start:].max(1),y[:,-round(.020/dt):].mean(1)
    result={'spline':reduce(f)}
    # Joint position and velocity immediately before the first modified sample.
    X=states[grid,idx-1,1:8]
    V=states[grid,idx-1,8:15]
    qnom=qref+x[grid,idx,None]*direction
    vnom=v[grid,idx,None]*direction
    for name,Q,U in [('measured',X,V),('command',qnom,vnom)]:
        for method in ['hold','decel']:
            if method=='hold':
                target=Q[:,None,:]
            else:
                a=4.0
                h=np.minimum(s[:,:,None],abs(U[:,None,:])/a)
                ac=-a*np.sign(U[:,None,:])
                target=Q[:,None,:]+U[:,None,:]*h+.5*ac*h*h+ff*(kd/kp)*(U[:,None,:]+ac*h)
            ctrl=np.where(before[:,:,None],ref,target)
            st,g=sim(ctrl)
            assert np.max(abs(st[grid,idx-1]-states[grid,idx-1]))<1e-8
            assert np.max(abs(g[before]-f[before]))<1e-7
            result[name+'_'+method]=reduce(g)
    return samples,T,powr,result

def main(ff):
    m=model(.0005,3);d=mj.MjData(m);rng=np.random.default_rng(7741)
    rows=[]
    for k in range(80):
        tau,T,p,res=generate(m,d,rng,ff)
        for tag,(peak,late) in res.items():
            for a,y,z in zip(tau,peak,late):
                rows.append(dict(case=k,T=T,power=p,ff=ff,mode=tag,switch_ms=round(a*1000),peak_N=y,late_N=z))
        if k%10==0:print(k,flush=True)
    with open('out/joint'+str(round(ff*100))+'.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':
    import sys
    main(float(sys.argv[1]))
