"""Fetch original CRIA Parquet files only if not already present. Verify LFS digests."""
from pathlib import Path
import hashlib, json, concurrent.futures as cf, urllib.request as url, time
man=json.loads(Path("cria_manifest.json").read_text())
def get(row):
    local,p,sha=row
    dst=Path(local)
    if dst.exists():
        if hashlib.sha256(dst.read_bytes()).hexdigest()==sha:return
        raise IOError('unexpected local data, move aside manually: '+local)
    dst.parent.mkdir(exist_ok=True)
    for rev in [man['revision'],'main',man['revision']]:
        try:
            with url.urlopen('https://huggingface.co/datasets/Joringell/CRIA/resolve/'+rev+'/'+p,timeout=45) as r:
                data=r.read()
            if hashlib.sha256(data).hexdigest()!=sha:raise ValueError('content mismatch')
            dst.write_bytes(data);return
        except Exception as e:
            reason=str(e);time.sleep(1)
    raise IOError(local+' '+reason)
if __name__=='__main__':
    with cf.ThreadPoolExecutor(5) as pool:
        for i,x in enumerate(pool.map(get,man['files']),1):
            if i%50==0:print(i,'verified',flush=True)
