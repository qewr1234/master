"""Switch-time stress test. Sphere presses on a plane with a 7-axis Panda PD reference.
The only difference within each branch set is when and how the reference is spliced.
The reference curve for nonzero duration is derived from the boundary conditions
in ROS 1 noetic-devel StopTrajectoryBuilder with a quintic spline segment.
The robot, servo, scheduling, and rollout are not ROS hardware or its execution stack.
"""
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
    branches={}
    for tag,dur in [('spline',np.full_like(tau,D))]:
        s=np.maximum(0,tt-tau)
        u=np.clip(s/np.maximum(dur,1e-12),0.,1.)
        pos=x+v*dur*(u-.5*u**3+.125*u**4)
        vel=v*(1-1.5*u**2+.5*u**3)
        assert np.all(vel>=-1e-12)
        pos=np.where(tt<0,.5*v0*(tt+warm)**2/warm,pos)
        vel=np.where(tt<0,v0*(tt+warm)/warm,vel)
        ctrl=qref+(pos[:,:,None]+ff*vel[:,:,None]*(kd/kp))*direction
        assert np.all(ctrl>m.actuator_ctrlrange[:,0]) and np.all(ctrl<m.actuator_ctrlrange[:,1])
        states,sensors=rollout.rollout(m,d,s0,ctrl)
        assert np.isfinite(sensors).all() and np.min(states[:,-1,0])>.36
        f=sensors[:,:,0]
        assert np.ptp(f[:,:start],axis=0).max()<1e-8
        if tag=='spline':
            for ms in (60,100,150,200,350):
                branches['peak'+str(ms)]=f[:,start:start+round(ms*.001/dt)].max(axis=1)
            branches['late']=f[:,-round(.02/dt):].mean(axis=1)
            branches['end']=f[:,-1]
        else:continue
    # Last switch is nominal. Clean up tiny numerical remnants at the final grid point.
    assert np.isfinite(f).all()
    return tc,preload,v0,D,samples,branches,T,powr

def main(args):
    m=model(args.dt,args.dim);d=mj.MjData(m);rng=np.random.default_rng(args.seed)
    rows=[]
    for k in range(args.n):
        tc,p,v0,D,samples,branches,T,powr=generate(m,d,rng,args.ff)
        for mode,Y in branches.items():
            for tau,y in zip(samples,Y):
                rows.append(dict(case=k,T=T,power=powr,mode=mode,tc=tc,pre_N=p,v0=v0,D=D,switch_ms=round(tau*1000),peak_N=y))
        if k%10==0:print(k,D,[(mode,round(y[0],2),round(y.max(),2),round(y[-1],2)) for mode,y in branches.items()],flush=True)
    with open(args.csv,'w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--n',type=int,default=80);p.add_argument('--dt',type=float,default=.0005)
    p.add_argument('--dim',type=int,default=3);p.add_argument('--seed',type=int,default=7741)
    p.add_argument('--csv',default='out/fixed.csv')
    p.add_argument('--ff',type=float,default=.25)
    main(p.parse_args())
