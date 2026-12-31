import urllib.request as ur, concurrent.futures as cf, json, hashlib
from pathlib import Path
def audit(pair):
    task,folder=pair
    r='https://huggingface.co/datasets/Joringell/CRIA/resolve/main/'+task+'/meta/'
    details=json.loads(ur.urlopen(r+'info.json',timeout=35).read())
    eps=[json.loads(x) for x in ur.urlopen(r+'episodes.jsonl',timeout=35).read().splitlines()]
    assert all(d['source']==('human' if d['source_id']==0 else 'pi05_joint') for d in eps)
    assert details['total_episodes']==len(eps)==150 and details['fps']==30
    assert details['features']['observation.state.wrench_raw_chunk']['info']['channel_names'][:3]==['fx','fy','fz']
    return dict(name=task,folder=folder,sources='0 human / 1 pi05_joint',episodes=len(eps),fps=details['fps'],robot=details['robot_type'],frames=details['total_frames'])
with cf.ThreadPoolExecutor(3) as ex:
    data=list(ex.map(audit,[('insert/insert_typec','cria'),('insert/insert_plug_2','insert__insert_plug_2'),('press/press_switch1','press__press_switch1'),('insert/insert_plug_3','insert__insert_plug_3')]))
print(data)
Path('out/source_audit.json').write_text(json.dumps(data,indent=2)+'\n')
