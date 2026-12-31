from pathlib import Path
import numpy as np,csv
for name in ['cria','insert__insert_plug_2','press__press_switch1']:
    a=list(csv.DictReader(open('out/'+name+'_ablation.csv')))
    print(name,len(a))
    ids=np.random.default_rng(1234).integers(len(a),size=(5000,len(a)))
    method=lambda k:np.array([float(r[k]) for r in a])
    for k in list(a[0])[2:]:
        d=method('direct')-method(k)
        print(k,round(method(k).mean(),5),round(100*d.mean()/method('direct').mean(),2),np.round(np.quantile(d[ids].mean(1),[.025,.975]),4))
    m=list(csv.DictReader(open('out/'+name+'_meta.csv')))
    for g in [0,1]:
        b=[int(u['anchors']) for u in m if int(u['source'])==g]
        print(g, len(b),len([v for v in b if v>0]),sum(b))
    # Match independently fitted direct models in two scripts to check the evaluation split
    l=list(csv.DictReader(open('out/'+name+'_transfer.csv')))
    for k,kk in [('direct','no_cmd'),('direct_cmd','with_cmd')]:
        np.testing.assert_allclose(method(k),[float(t[kk]) for t in l if t['steps']=='6' and t['test_source']=='1'],atol=1e-9)
