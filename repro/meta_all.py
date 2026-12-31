from real_check import *
names=['cria','insert__insert_plug_2','press__press_switch1','insert__insert_plug_3']
ds=[prep(p) for p in sorted(Path(names[-1]).glob('*.parquet'))]
assert len(set(r['ep'] for r in ds))==len(ds)==150
write(Path('out')/(names[-1]+'_meta.csv'),[{k:o[k] for k in ('ep','source','n','anchors','action_diff','nvalid')} for o in ds])
rows=[]
for task in names:
    m=list(csv.DictReader(open('out/'+task+'_meta.csv')))
    for src in [0,1]:
        a=[r for r in m if int(r['source'])==src]
        b=[r for r in a if int(r['anchors'])>0]
        rows.append(dict(task=task,src=src,n=len(a),used=len(b),anchors=sum(int(r['anchors']) for r in b),frames=sum(int(r['n']) for r in a)))
write(Path('out/data_counts.csv'),rows)
print([sum(r[k] for r in rows) for k in ['n','used','anchors','frames']])
