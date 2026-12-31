import numpy as np,csv
from fixed import model,mj,generate
from dense_check import write
def run():
    m=model(.0005,3);d=mj.MjData(m)
    rng=np.random.default_rng(36271);fs=np.random.default_rng(84912).uniform(.25,.50,160)
    out=[]
    for i,f in enumerate(fs):
        tc,p,v0,D,x,b,T,powr=generate(m,d,rng,f)
        for s,y in zip(x,b['peak350']):
            out.append(dict(case=i,T=T,power=powr,mode='peak350',f=f,switch_ms=round(s*1000),peak_N=y))
        if i%20==0:print(i,flush=True)
    write('continuous',out)
if __name__=='__main__':run()
