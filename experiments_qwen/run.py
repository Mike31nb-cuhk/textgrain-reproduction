"""python -m experiments_qwen.run {prepare,download,pilot,develop,generate,evaluate,all}"""
import argparse
import copy
import json
import platform
import subprocess
import time
from pathlib import Path
import numpy as np
from .io import ROOT,load,save,rows,append,seed,digest,prepare_data
from .algorithms import Algorithms,conditions,kl


def initialize(cfg,out):
    out.mkdir(parents=True,exist_ok=True)
    if (out/'config.json').exists() and load(out/'config.json')!=cfg:
        raise ValueError('Config changed: use a new output directory')
    save(out/'config.json',cfg)
    source_files=list((ROOT/'experiments_qwen').rglob('*.py'))+list((ROOT/'textgrain').glob('*.py'))
    hashes={str(p.relative_to(ROOT)):digest(p) for p in source_files}
    path=out/'code_manifest.json'
    frozen=any((out/name).exists() for name in ('pilot.json','development.jsonl','test.jsonl'))
    if frozen and path.exists() and load(path)!=hashes:raise ValueError('Code changed since this run began; use a new output directory')
    save(path,hashes)


def model_for(cfg,out):
    from .model import Model
    source=load(ROOT/'experiments_qwen/data/model_source.json')
    model=Model(cfg,source)
    save(out/'environment.json',dict(python=platform.python_version(),**model.manifest))
    return model,Algorithms(cfg,model.vocab)


def sample(cfg,model,alg,out,record,condition,split,repeat=0,bank=False):
    path=out/f'{split}.jsonl'
    identity=(record['id'],condition['id'],repeat)
    if any((r['id'],r['condition']['id'],r['repeat'])==identity for r in rows(path)):return None
    rng=np.random.default_rng(seed(cfg['seed'],split,record['id'],repeat))
    try:
        value,b=model.generate(record['prompt'],alg,condition,rng,bank_stride=cfg['bank_stride'] if bank else None)
        result=dict(id=record['id'],domain=record['domain'],split=split,repeat=repeat,
                    condition=condition,references=record['references'],sampling_seed=seed(cfg['seed'],split,record['id'],repeat),**value)
        # Unknown-prompt, text-only detection is primary; original IDs are a debug check.
        result['detection']={str(n):{family:alg.score(value['retokenized'][:n] if n else value['retokenized'],family)
              for family in ('textgrain','kgw','mcmark','gumbel')} for n in (64,0)}
        result['original_detection']=alg.score(value['tokens'],condition['family'],value['prompt_tokens'])
        if bank:
            for i,(p,h) in enumerate(b):
                np.savez_compressed(out/'bank'/f"{record['id']}_{i}.npz",p=p,history=np.array(h),prompt=record['id'])
        append(path,result)
        print(f"{split}: {record['id']} {condition['id']} repeat={repeat} {value['seconds']:.1f}s",flush=True)
        return result
    except Exception as e:
        append(out/'failures.jsonl',dict(id=record['id'],condition=condition,split=split,repeat=repeat,error=repr(e)))
        raise


def fixed_bracket(evaluate,target):
    """Bracket at practical lambda values instead of probing a near-LP endpoint."""
    value=1.;observed=evaluate(value)
    if observed>=target:
        lo=value
        for _ in range(20):
            hi=lo*2
            if evaluate(hi)<=target:return lo,hi
            lo=hi
    else:
        hi=value
        for _ in range(20):
            lo=hi/2
            if evaluate(lo)>=target:return lo,hi
            hi=lo
    raise RuntimeError('Could not bracket development fixed-lambda KL target')


def develop(cfg,model,alg,out,data):
    (out/'bank').mkdir(exist_ok=True)
    control=conditions(cfg)[0]
    for rec in data:
        if rec['split']=='development':sample(cfg,model,alg,out,rec,control,'development',bank=True)
    bank=[]
    for path in sorted((out/'bank').glob('*.npz')):
        with np.load(path) as z:bank.append((z['p'],z['history'].tolist()))
    expected=sum(r['split']=='development' for r in data)*len(range(0,cfg['tokens'],cfg['bank_stride']))
    if len(bank)!=expected:raise ValueError(f'Incomplete prefix bank {len(bank)}/{expected}; do not match')
    def mean_kl(kind,value):
        vals=[kl(alg.transform(p,h,dict(kind=kind,value=value))[0],p) for p,h in bank]
        return float(np.mean(vals))
    targets={str(beta):mean_kl('textgrain',beta) for beta in (.05,.1,.2)}
    matched={}; diagnostics=[]
    def match(name,kind,target,lo,hi,increasing=True):
        # Endpoints are included: report mismatch when target cannot be bracketed.
        candidates=[]
        for x in (lo,hi):candidates.append((abs(mean_kl(kind,x)-target),x))
        for _ in range(18):
            mid=(lo+hi)/2; val=mean_kl(kind,mid);candidates.append((abs(val-target),mid))
            if (val<target)==increasing:lo=mid
            else:hi=mid
        _,value=min(candidates); actual=mean_kl(kind,value);matched[name]=value
        diagnostics.append(dict(id=name,value=value,target_kl=target,achieved_kl=actual,error=actual-target))
        print(f'matched {name}: {value:g}, KL {actual:g} target {target:g}',flush=True)
    for beta in (.05,.1,.2):match(f'kgw_{beta:g}','kgw',targets[str(beta)],0,12)
    lo,hi=fixed_bracket(lambda value:mean_kl('fixed',value),targets['0.1'])
    match('fixed','fixed',targets['0.1'],lo,hi,increasing=False)
    match('mixture','mixture',targets['0.1'],0,1)
    match('soft','soft',targets['0.1'],0,12)
    save(out/'matched.json',matched);save(out/'matching_diagnostics.json',dict(targets=targets,matched=diagnostics,bank_size=len(bank)))
    save(out/'conditions.json',conditions(cfg,matched))


def generate(cfg,model,alg,out,data):
    panel=conditions(cfg,load(out/'matched.json'))
    for rec in data:
        if rec['split']=='calibration':sample(cfg,model,alg,out,rec,panel[0],'calibration')
    for condition in panel:
        for rec in data:
            if rec['split']=='test':sample(cfg,model,alg,out,rec,condition,'test')
    chosen=[r for r in data if r['split']=='test' and r['domain']=='longform'][:cfg['diversity_prompts']]
    for condition in panel:
        if condition['id'] not in ('control','tg_0.05','tg_0.1','tg_0.2','unregularized','mixture'):continue
        for rec in chosen:
            for rep in range(cfg['diversity_repeats']):sample(cfg,model,alg,out,rec,condition,'diversity',rep)


def pilot(cfg,model,alg,out,data):
    from .algorithms import kl
    prompt=data[0]['prompt'];history=model.prompt(prompt);p,_=model.probabilities(history)
    q,_=alg.transform(p,history,dict(kind='control'))
    assert np.array_equal(p,q)
    check=[]
    # Include every algorithm, before development tuning, to expose loader/numerics issues.
    defaults={**{f'kgw_{b:g}':2. for b in (.05,.1,.2)},'fixed':1.,'mixture':.5,'soft':1.}
    for c in conditions(cfg,defaults):
        q,d=alg.transform(p,history,c)
        check.append(dict(condition=c,kl=kl(q,p),diagnostics=d))
        assert np.isclose(q.sum(),1) and np.all(q>=0)
    # Validate the real BF16 checkpoint's cached decoding, not just a tiny fixture.
    _,past=model.probabilities(history[:-1])
    cached,_=model.probabilities([history[-1]],past)
    cache_tv=float(np.abs(cached-p).sum()/2)
    if cache_tv>.02:raise ArithmeticError(f'Cached BF16 distribution mismatch: TV={cache_tv}')
    original_cfg=model.cfg;model.cfg={**cfg,'tokens':8}
    generations=[]
    try:
        for condition in (conditions(cfg)[0],conditions(cfg)[4],
                          dict(id='unregularized',kind='unregularized',family='textgrain'),
                          dict(id='fixed',kind='fixed',family='textgrain',value=1.)):
            value,_=model.generate(prompt,alg,condition,np.random.default_rng(42))
            detection=alg.score(value['tokens'],condition['family'],value['prompt_tokens'])
            assert detection==alg.score(value['tokens'],condition['family'],value['prompt_tokens'])
            generations.append(dict(condition=condition,generation=value,detection=detection))
    finally:model.cfg=original_cfg
    save(out/'pilot.json',dict(checks=check,cache_total_variation=cache_tv,
        cache_max_abs_error=float(np.abs(cached-p).max()),generations=generations,
        estimated_main_hours_range=[min(x['generation']['seconds'] for x in generations)/8*204800/3600,
                                   max(x['generation']['seconds'] for x in generations)/8*204800/3600]))



def main():
    ap=argparse.ArgumentParser(__doc__);ap.add_argument('stage',choices=['prepare','download','pilot','develop','generate','evaluate','all'])
    ap.add_argument('--config',default=str(ROOT/'experiments_qwen/config/main.json'))
    ap.add_argument('--out',default=str(ROOT/'output/qwen35_main'))
    args=ap.parse_args();cfg=load(args.config);out=Path(args.out)
    initialize(cfg,out)
    if args.stage in ('prepare','all'):prepare_data(cfg,ROOT/'experiments_qwen/data')
    if args.stage in ('download','all'):
        from .model import download
        download(cfg,ROOT/'experiments_qwen/data')
    if args.stage in ('prepare','download'):return
    data=load(ROOT/'experiments_qwen/data/splits.json')
    for name in ('splits.json','sources.json'):
        value=load(ROOT/'experiments_qwen/data'/name)
        if (out/name).exists() and load(out/name)!=value:raise ValueError('Dataset changed since run started')
        save(out/name,value)
    if args.stage=='evaluate':
        from .report import report
        report(cfg,out,data);return
    model,alg=model_for(cfg,out)
    if args.stage in ('pilot','all'):pilot(cfg,model,alg,out,data)
    if args.stage in ('develop','all'):develop(cfg,model,alg,out,data)
    if args.stage in ('generate','all'):generate(cfg,model,alg,out,data)
    if args.stage=='all':
        from .report import report
        report(cfg,out,data)

if __name__=='__main__':main()
