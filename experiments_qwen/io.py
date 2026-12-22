import hashlib
import json
import os
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load(path): return json.loads(Path(path).read_text())
def save(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    os.replace(temp,path)
def rows(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines()] if Path(path).exists() else []
def append(path,value):
    with Path(path).open('a') as f:
        f.write(json.dumps(value,ensure_ascii=False,allow_nan=False)+'\n'); f.flush(); os.fsync(f.fileno())
def seed(base,*parts):
    return int.from_bytes(hashlib.sha256(json.dumps([base,*parts]).encode()).digest()[:8],'little')

def prepare_data(cfg,dest):
    import urllib.request
    dest=Path(dest); dest.mkdir(parents=True,exist_ok=True)
    meta=load(dest/'sources.json') if (dest/'sources.json').exists() else {}
    all_rows=[]
    for domain,name in [('longform','2-1_longform_qa'),('finance','2-2_finance_qa')]:
        if domain not in meta:
            # Resolve a commit once, then fetch immutable source and template files.
            req=urllib.request.Request('https://api.github.com/repos/THU-KEG/WaterBench/commits/main',headers={'User-Agent':'estr2018-reproduction'})
            commit=json.load(urllib.request.urlopen(req))['sha']
            url=f'https://raw.githubusercontent.com/THU-KEG/WaterBench/{commit}/data/{name}.jsonl'
            try: content=urllib.request.urlopen(url).read()
            except Exception:
                url=f'https://raw.githubusercontent.com/THU-KEG/WaterBench/{commit}/data/WaterBench/{name}.jsonl'
                content=urllib.request.urlopen(url).read()
            (dest/f'{domain}.jsonl').write_bytes(content)
            template_url=f'https://raw.githubusercontent.com/THU-KEG/WaterBench/{commit}/config/dataset2prompt.json'
            templates=json.load(urllib.request.urlopen(template_url))
            template=templates.get(name,templates.get(name[4:]))
            if template is None: raise ValueError(f'Missing prompt template: {list(templates)}')
            meta[domain]=dict(commit=commit,url=url,sha256=digest(dest/f'{domain}.jsonl'),template=template)
            save(dest/'sources.json',meta)
        assert digest(dest/f'{domain}.jsonl')==meta[domain]['sha256']
        records=rows(dest/f'{domain}.jsonl')
        order=np.random.default_rng(seed(cfg['seed'],domain)).permutation(len(records))
        offset=0
        for split,n in cfg['split'].items():
            for index in order[offset:offset+n]:
                rec=records[int(index)]
                all_rows.append(dict(id=f'{domain}_{index}',domain=domain,split=split,
                                     source_index=int(index),prompt=meta[domain]['template'].format(**rec),
                                     references=rec.get('outputs',rec.get('answers',[]))))
            offset+=n
        if offset>len(records): raise ValueError('Dataset too small')
    if len({r['id'] for r in all_rows})!=len(all_rows): raise ValueError('Overlapping splits')
    save(dest/'splits.json',all_rows)
    return all_rows
