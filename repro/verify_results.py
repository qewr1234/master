"""Offline consistency tests. Re-evaluate the stored rollouts in a temporary directory."""
import os,sys,subprocess as sp,tempfile,shutil,hashlib,csv
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parent
ref=base/'reference'
for h in sorted(base.glob('*.sha256')):
    for row in h.read_text().splitlines():
        expected,path=row.split(None,1)
        assert hashlib.sha256((base/path).read_bytes()).hexdigest()==expected,path
    print('verified',h.name,flush=True)
def check(a,b):
    x,y=[list(csv.DictReader(p.open())) for p in (a,b)]
    assert len(x)==len(y)>0 and list(x[0])==list(y[0]),a
    for k in x[0]:
        u,v=[np.array([row[k] for row in z]) for z in [x,y]]
        if np.array_equal(u,v):continue
        try:
            np.testing.assert_allclose(u.astype(float),v.astype(float),rtol=1.e-7,atol=1.e-8)
        except Exception:raise ValueError((a.name,k))
with tempfile.TemporaryDirectory() as t:
    work=Path(t);out=work/'out';out.mkdir()
    scripts={
        'fixed_check':['fixed_summary','fixed_cases'],'refine_check':['refine_check'],'dense_check':['dense_summary'],
        'spline_check':['spline_summary'],'transient_check':['transient_summary'],'sensitivity':['sensitivity'],
        'timing':['timing_summary'],'joint_check':['joint_summary'],'confirm':['confirm_scores','confirm_summary'],
        'anchors':['anchors'],'multi':['multi_summary'],'covering':['cover_summary'],
        'continuous_check':['continuous_summary'],'compare':['comparison'],'check_numbers':[]}
    outputs={x for ids in scripts.values() for x in ids}
    for p in ref.glob('*.csv'):
        if p.stem not in outputs:shutil.copyfile(p,out/p.name)
    os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    for name,files in scripts.items():
        sp.run([sys.executable,str(base/(name+'.py'))],cwd=work,check=True,stdout=sp.DEVNULL)
        for key in files:check(out/(key+'.csv'),ref/(key+'.csv'))
        print(name,'OK',flush=True)
print('All offline reference checks passed.')
