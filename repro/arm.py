"""Offline MuJoCo braking experiment with a modified Menagerie Panda, no hardware I/O."""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent/'deps'))
import numpy as np, csv, xml.etree.ElementTree as et
import mujoco as mj
from mujoco import rollout
from scipy.optimize import linprog
from time import perf_counter
import argparse

def model(dt,dim=1):
    tree=et.parse('panda.xml'); root=tree.getroot()
    for child in list(root):
        if child.tag not in ['compiler','option','worldbody','actuator','default']:root.remove(child)
    for node in root.iter('body'):
        node.set('gravcomp','1')
        for child in list(node):
            if child.tag=='geom' or (child.tag=='body' and 'finger' in child.get('name','')):node.remove(child)
    for node in root.findall('actuator/general'):
        if not node.get('joint'):root.find('actuator').remove(node)
    root.find('option').set('timestep',str(dt));root.find('option').set('cone','elliptic')
    hand=root.find(".//body[@name='hand']")
    et.SubElement(hand,'geom',name='tip',type='sphere',size='.012',pos='0 0 .104',friction='.05 .005 .0001',priority='0')
    et.SubElement(hand,'site',name='sensor',type='sphere',size='.017',pos='0 0 .104')
    et.SubElement(root.find('worldbody'),'geom',name='pad',pos='0 0 .001',type='plane',condim=str(dim),size='1 1 .01',priority='1',solref='.012 1',solimp='.9 .98 .001')
    sen=et.SubElement(root,'sensor')
    et.SubElement(sen,'touch',site='sensor')
    et.SubElement(sen,'framepos',objtype='site',objname='sensor')
    xml=et.tostring(root,encoding='unicode')
    m=mj.MjModel.from_xml_string(xml)
    assert m.nq==7 and m.nu==7
    return m

def jac(m,d):
    j=np.zeros((6,7))
    mj.mj_jacSite(m,d,j[:3],j[3:],0)
    return j

def traj(t,v,h):
    t=np.atleast_1d(t)[:,None]
    x=np.minimum(t/np.maximum(h,1e-13),1.)
    return v*h*(x-.5*x*x),v*(1-x)

def brk(v,a,t):
    h=np.abs(v)/a; H=h.max()
    u,du=traj(t,v,h);z,dz=traj(t,v,np.full_like(h,H))
    return u,du,z,dz

def extrema(v,a,n,x):
    # Exact extrema of the affine-in-mixing, piecewise quadratic normal displacement.
    ti=np.unique(np.r_[0,np.abs(v)/a]);u,du,z,dz=brk(v,a,ti)
    d=((1-x)*du+x*dz)@n;den=d[1:]-d[:-1]
    k=np.flatnonzero(d[:-1]*d[1:]<0)
    roots=ti[k]-d[k]*(ti[k+1]-ti[k])/den[k]
    tt=np.r_[ti,roots]; u,_,z,_=brk(v,a,tt)
    return tt,((1-x)*u+x*z)@n

def solve(v,a,n,eps=.0002):
    # Minimum sum of absolute terminal reference increments under a frozen
    # translational Jacobian. Add violated times for continuous-time feasibility.
    ti,fi=extrema(v,a,n,0.)
    uni=max(0.,1.-eps/max(1e-15,np.max(np.abs(fi))))
    t=np.unique(np.r_[0.,np.abs(v)/a])
    for j in range(40):
        u,_,z,_=brk(v,a,t)
        P=1000*(z-u)*n
        B=1000*(u@n)
        cost=1000*np.abs(z[-1]-u[-1])
        res=linprog(cost,A_ub=np.r_[P,-P],b_ub=np.r_[1000*eps-B,1000*eps+B],bounds=(0,1),method='highs')
        assert res.success,res.message
        mix=np.clip(res.x,0,1)
        tt,ff=extrema(v,a,n,mix)
        bad=tt[np.abs(ff)>eps+1e-9]
        if not len(bad):return uni,mix,j+1
        t=np.unique(np.r_[t,bad])
    raise ArithmeticError('no convergence')

def trial(m,d,rng,pair,dt):
    rand=rng.uniform
    # settle a force-biased PD reference at rest. All comparisons start from this position.
    home=np.array([0,-.46,0,-2.15,0,1.69,.74])
    kp=m.actuator_gainprm[:,0]; kd=-m.actuator_biasprm[:,2]
    Fset=rand(3.,9.); mu=rand(.08,.6); tc=rand(.006,.022)
    pad=m.geom('pad')
    pad.friction[0]=mu;pad.solref[0]=tc
    for idx in range(40):
        q=home+rand(-.30,.30,7)
        mj.mj_resetData(m,d);d.qpos[:]=q;d.ctrl[:]=q
        mj.mj_forward(m,d)
        pad.pos[2]=d.site_xpos[0,2]-.012
        d.geom_xpos[pad.id]=pad.pos
        J=jac(m,d);offset=-J[2]*Fset/kp
        d.ctrl[:]=q+offset
        mj.mj_step(m,d,nstep=round(.65/dt))
        if .8*Fset<d.sensordata[0]<1.2*Fset and np.max(np.abs(d.qvel))<.004:break
        if abs(d.sensordata[0]-Fset)>60:raise ValueError(d.sensordata)
    else: raise RuntimeError("initialization failed")
    p=d.qpos.copy();f=float(d.sensordata[0]);bias=d.ctrl.copy()-p
    J=jac(m,d)
    # Tangential speed with zero angular velocity via minimum norm differential IK.
    speed=rand(.035,.14);angle=rand(0,np.pi*2)
    vel=np.linalg.lstsq(J,np.r_[speed*np.cos(angle),speed*np.sin(angle),0.,0.,0.,0.],rcond=None)[0]
    vel=vel*min(1.,.64/max(abs(vel)));a=rand(2.5,7.5,7)
    assert abs(J[2]@vel)<1e-10
    out=[]
    for sign in [1,-1]:
        v=sign*vel; n=-J[2]; h=np.abs(v)/a
        t0=perf_counter();uni,mix,niter=solve(v,a,n);lp_ms=1000*(perf_counter()-t0)
        ts=np.arange(round(.5/dt))*dt
        assert h.max()<.27
        u,du,z,dz=brk(v,a,ts)
        mixs=dict(independent=0.,synchronous=1.,common=uni,lp=mix)
        refs=[];logs=[]
        for name,r in mixs.items():
            qref=(1-r)*u+r*z;vref=(1-r)*du+r*dz
            # Equivalent to joint PD tracking with velocity reference and a common preload.
            ctrl=p+bias+qref+kd/kp*vref
            assert np.all(ctrl>m.actuator_ctrlrange[:,0]) and np.all(ctrl<m.actuator_ctrlrange[:,1])
            refs.append(ctrl)
            _,dd=extrema(v,a,n,r)
            if name!='independent': assert max(abs(dd))<=.00020001
            logs.append(dict(pair=pair,sign=sign,mode=name,pre_N=f,tc=tc,friction=mu,
                    tangent_m_s=np.linalg.norm(J[:2]@v),normal_speed=n@v,hmax=h.max(),
                    ref_sum_rad=np.abs(qref[-1]).sum(),normal_ref_mm=1000*max(abs(dd)),
                    terminal_ref_mm=1000*(n@qref[-1]),iterations=niter,lp_ms=lp_ms))
        state=np.r_[0.,p,v]
        states,s=rollout.rollout(m,d,state,np.array(refs))
        assert np.isfinite(s).all() and np.min(states[:,-1,0])>.49
        for row,ss,st in zip(logs,s,states):
            w=ss[:,0];q=st[:,1:8];qd=st[:,8:]
            assert np.all(q>m.jnt_range[:,0]) and np.all(q<m.jnt_range[:,1])
            row.update(f0_N=w[0],peak_N=w.max(),min_N=w.min(),loss=int(w.min()<1e-6),
                    maxerr_N=max(abs(w-f)),excess_N=max(0.,w.max()-f),end_N=w[-1],
                    final_rad_s=max(abs(qd[-1])),actual_sum_rad=dt*np.abs(qd).sum(),
                    slide_mm=np.linalg.norm(ss[-1,1:3]-ss[0,1:3])*1e3,
                    change_z_mm=(ss[-1,3]-ss[0,3])*1000)
            row["travel_mrad"]=1000*row["actual_sum_rad"]
            out.append(row)
    return out

def main(N,dt,seed,path,dim):
    m=model(dt,dim);d=mj.MjData(m)
    rng=np.random.default_rng(seed); rows=[]
    for i in range(N):
        rows+=trial(m,d,rng,i,dt)
        if i%30==0:print(i,rows[-1],flush=True)
    with open(path,'w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--n',type=int,default=240);p.add_argument('--dt',type=float,default=.0005)
    p.add_argument('--seed',type=int,default=940);p.add_argument('--csv',default='out/arm.csv')
    p.add_argument('--dim',type=int,default=1);a=p.parse_args(); main(a.n,a.dt,a.seed,a.csv,a.dim)
