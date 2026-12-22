"""Extend the frozen Qwen panel without changing its algorithms or calibration."""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments_qwen.io import load, save, rows, digest
from experiments_qwen.run import initialize, sample
from experiments_qwen.algorithms import Algorithms, kl
from experiments_qwen.report import interval, wilson

BASE = ROOT / 'output/qwen35_main_v3'
OUT = ROOT / 'output/qwen35_beta_extension_v2'
PRIOR = ROOT / 'output/qwen35_beta_extension_v1'
BETAS = [.65, .7, .85, .9]


def status(stage, state='running', **extra):
    save(OUT / 'pipeline_status.json', dict(pid=os.getpid(), stage=stage,
         state=state, updated=time.time(), **extra))


def summarize():
    base = rows(BASE / 'test.jsonl') + rows(PRIOR / 'test.jsonl')
    extra = rows(OUT / 'test.jsonl')
    panel = load(BASE / 'conditions.json') + load(PRIOR / 'conditions.json') + load(OUT / 'conditions.json')
    cuts = load(BASE / 'calibration_frozen.json')['values']
    original = load(BASE / 'summary.json')
    table = []
    for c in panel:
        records = [r for r in base + extra if r['condition']['id'] == c['id']]
        for domain in ('all', 'longform', 'finance'):
            rs = [r for r in records if domain == 'all' or r['domain'] == domain]
            if not rs:
                continue
            kls = [np.mean([d['token_kl'] for d in r['diagnostics']]) for r in rs]
            gen = [1000 * r['seconds'] / len(r['tokens']) for r in rs]
            transform = [1000 * np.mean([d['transform_seconds'] for d in r['diagnostics']]) for r in rs]
            budget = [d for r in rs for d in r['diagnostics'] if 'achieved_beta' in d]
            for length in ('0', '64'):
                family = c['family']
                hits = sum(r['detection'][length][family]['score'] > cuts[length][family] for r in rs)
                negative = next(r for r in original if r['condition'] == 'control'
                    and r['domain'] == domain and r['length'] == length) if family == 'textgrain' else next(
                    r for r in original if r['condition'] == c['id'] and r['domain'] == domain and r['length'] == length)
                table.append(dict(condition=c['id'], kind=c['kind'], beta=c.get('value') if c['kind'] in ('control', 'textgrain') else None,
                    domain=domain, length=length, n=len(rs), mean_token_kl=float(np.mean(kls)), kl_ci=interval(kls),
                    hits=hits, tpr=hits/len(rs), tpr_wilson=wilson(hits,len(rs)),
                    generation_ms_per_token=float(np.mean(gen)), generation_ci=interval(gen),
                    watermark_transform_ms_per_token=float(np.mean(transform)), transform_ci=interval(transform),
                    generated_fpr=negative['generated_fpr'], reference_fpr=negative['reference_fpr'],
                    mean_achieved_beta=float(np.mean([d['achieved_beta'] for d in budget])) if budget else None,
                    budget_positions=len(budget), nonconverged=sum(not d['converged'] for d in budget),
                    over_requested=sum(d['achieved_beta'] > d['requested_beta'] + 1e-5 for d in budget)))
    save(OUT / 'summary_with_timing.json', table)
    with (OUT / 'summary_with_timing.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0])); writer.writeheader(); writer.writerows(table)
    main = [r for r in table if r['domain']=='all' and r['length']=='0']
    lines = ['Qwen3.5-9B high-beta extension and timing', '',
        'Same 100 test prompts, key, test sampling seeds, BF16 checkpoint and frozen calibration thresholds.',
        'Additional authorized sweep: beta=.65,.7,.85,.9; combined report includes prior .5,.6,.8,1.0 levels. No score-based regeneration.',
        'generation_ms_per_token = saved generation wall time / 128 generated tokens.',
        'It includes prompt prefill, model steps, CPU transfers, full-vocabulary KL, sampling and decode/retokenization.',
        'It excludes model loading and detector scoring. This is instrumented experiment throughput, not production decode-only speed.',
        'watermark_transform_ms_per_token measures only the probability-transform call, including its PRF and solver.',
        'Existing conditions retain their original timing measurements; sequential run order and warmup are not randomized.',
        'Do not subtract the control total time to infer watermark overhead. Use the separate transform metric.',
        'At beta=0 control, transform time is the common no-op probability-copy call.',
        'KL is realized selected-column KL; budget feasibility refers to the cross-column average.', '',
        'condition | n | mean token KL | full-text hits | generation ms/token | transform ms/token | over-budget positions']
    lines += [f"{r['condition']} | {r['n']} | {r['mean_token_kl']:.6f} | {r['hits']}/{r['n']} | {r['generation_ms_per_token']:.3f} | {r['watermark_transform_ms_per_token']:.3f} | {r['over_requested']}" for r in main]
    lines += ['', '100/100 is empirical detection on this fixed test set, not guaranteed population detection.',
        'Higher beta can saturate due to transport feasibility and finite solver iterations; nonmonotonic detection is possible.',
        'Any over-budget positions and nonconvergence are retained, not treated as successful strict-budget enforcement.']
    (OUT / 'REPORT_WITH_TIMING.txt').write_text('\n'.join(lines)+'\n')
    plots(main)


def plots(main):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    tg = sorted([r for r in main if r['kind'] in ('control','textgrain')], key=lambda r:r['beta'])
    for name, key, label in [('beta_mean_kl','mean_token_kl','Actual-path mean token KL (nats/token)'),
                             ('beta_tpr','tpr','Detection rate (control: FPR)'),
                             ('beta_time','generation_ms_per_token','Instrumented generation time (ms/token)')]:
        fig, ax = plt.subplots(figsize=(8.5,6))
        ax.plot([r['beta'] for r in tg], [r[key] for r in tg], 'o-', color='#087f7a')
        if key == 'tpr':
            ax.set_ylim(-.025,1.05)
            for r in tg:
                lo,hi=r['tpr_wilson'];ax.vlines(r['beta'],lo,hi,color='#087f7a',alpha=.6)
        if key == 'generation_ms_per_token':
            ax.plot([r['beta'] for r in tg], [r['watermark_transform_ms_per_token'] for r in tg], 's--',label='Watermark transform only')
            ax.lines[0].set_label('Generation including experiment instrumentation');ax.legend(frameon=False,fontsize=9)
        ax.set(xlabel='Requested entropy budget beta',ylabel=label);ax.grid(alpha=.15)
        fig.subplots_adjust(left=.13,right=.97,top=.95,bottom=.24)
        fig.text(.13,.13,'Qwen3.5-9B | 100 prompts/complete condition | fixed 128 generated tokens',fontsize=9)
        fig.text(.13,.085,'Same frozen calibration thresholds; extension is exploratory. Control detection is FPR.',fontsize=9)
        fig.text(.13,.04,'Numerical budget exceptions and nonconvergence are reported separately.',fontsize=9)
        fig.savefig(OUT/(name+'.png'),dpi=180);plt.close(fig)


def validate(model, alg):
    records=rows(OUT/'test.jsonl');data=load(OUT/'splits.json');ids={r['id'] for r in data if r['split']=='test'}
    cuts=load(BASE/'calibration_frozen.json')['values'];errors={};budget={}
    for c in load(OUT/'conditions.json'):
        rs=[r for r in records if r['condition']['id']==c['id']]
        assert len(rs)==100 and {r['id'] for r in rs}==ids
        ds=[d for r in rs for d in r['diagnostics'] if 'achieved_beta' in d]
        budget[c['id']]=dict(positions=len(ds), nonconverged=sum(not d['converged'] for d in ds),
            over_requested=sum(d['achieved_beta']>d['requested_beta']+1e-5 for d in ds),
            max_excess_nats=max([0.]+[d['mean_column_kl']-c['value']*d['token_entropy'] for d in ds]))
        for r in rs:
            assert r['condition']==c and len(r['tokens'])==len(r['diagnostics'])==128
            assert np.isfinite(r['seconds']) and r['seconds']>0
            assert all(np.isfinite(d['token_kl']) and d['token_kl']>=0 and d['transform_seconds']>=0 for d in r['diagnostics'])
        r=rs[0];encoded=model.tokenizer.encode(r['text'],add_special_tokens=False)
        assert encoded==r['retokenized']
        for n in ('0','64'):
            assert alg.score(encoded[:int(n)] if int(n) else encoded,'textgrain')==r['detection'][n]['textgrain']
        history=r['prompt_tokens'].copy();past=None;seen=set();diff=[]
        for t,token in enumerate(r['tokens']):
            p,past=model.probabilities(history if past is None else [r['tokens'][t-1]],past)
            context=tuple(history[-alg.wm.context_width:]);masked=context in seen
            q,_=alg.transform(p,history,dict(kind='control') if masked else c)
            diff.append(abs(kl(q,p)-r['diagnostics'][t]['token_kl']))
            seen.add(context);history.append(token)
        errors[c['id']]=max(diff);assert max(diff)<1e-4
        print('KL replay',c['id'],max(diff),flush=True)
    for name,value in load(OUT/'code_manifest.json').items():assert digest(ROOT/name)==value
    assert load(OUT/'thresholds.json')==load(BASE/'calibration_frozen.json')
    save(OUT/'independent_audit.json',dict(passed=True,scope='Data integrity and metric replay; numerical budget feasibility reported separately.',
         records=len(records), detector_replays=4, kl_replay_positions=512, kl_replay_max_errors=errors,budget=budget))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['run','report']);args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.stage=='report':summarize();return
    with (OUT/'pipeline.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg=load(BASE/'config.json');cfg['betas']=BETAS
        initialize(cfg,OUT)
        script_hash=digest(__file__)
        if (OUT/'extension_source.json').exists():assert load(OUT/'extension_source.json')['sha256']==script_hash
        save(OUT/'extension_source.json',dict(path=str(Path(__file__).relative_to(ROOT)),sha256=script_hash))
        for name,value in load(BASE/'code_manifest.json').items():assert digest(ROOT/name)==value
        for name in ('splits.json','calibration_frozen.json'):
            if (OUT/name).exists():assert load(OUT/name)==load(BASE/name)
            save(OUT/name,load(BASE/name))
        save(OUT/'thresholds.json',load(BASE/'calibration_frozen.json'))
        save(OUT/'conditions.json',[dict(id=f'tg_{b:g}',kind='textgrain',family='textgrain',value=b) for b in BETAS])
        save(OUT/'provenance.json',dict(parent=str(BASE.relative_to(ROOT)),betas=BETAS,exploratory=True,
             stopping_rule='Run all four additional predefined levels .65,.7,.85,.9 after the prior extension completes; report all observations.',
             parent_hashes={n:digest(BASE/n) for n in ('config.json','splits.json','calibration_frozen.json','code_manifest.json','test.jsonl')},
             fixed_sampling_split='test',tokens=128,expected_responses=400,expected_scores=800))
        status('waiting_for_prior_sweep')
        while True:
            prior=load(PRIOR/'pipeline_status.json')
            if prior.get('state')=='failed':raise RuntimeError('Prior extension failed; inspect its log before continuing')
            if prior.get('state')=='finished' and prior.get('stage')=='all':break
            time.sleep(20)
        save(OUT/'prior_extension_hashes.json',{name:digest(PRIOR/name) for name in ('test.jsonl','conditions.json','independent_audit.json')})
        status('loading')
        from experiments_qwen.model import Model
        model=Model(cfg,load(BASE/'environment.json')['model']);alg=Algorithms(cfg,model.vocab)
        assert model.manifest['blocked_token_ids']==load(BASE/'environment.json')['blocked_token_ids']
        save(OUT/'environment.json',model.manifest)
        data=[r for r in load(OUT/'splits.json') if r['split']=='test']
        for c in load(OUT/'conditions.json'):
            status('generate',condition=c['id'])
            for rec in data:sample(cfg,model,alg,OUT,rec,c,'test')
        status('verify');save(OUT/'finalize_status.json',dict(phase='replaying_metrics'))
        validate(model,alg)
        status('evaluate');summarize()
        save(OUT/'completion_audit.json',dict(complete=True,test_records=400,conditions=4))
        save(OUT/'finalize_status.json',dict(phase='complete'))
        status('all','finished',exit_code=0)


if __name__=='__main__':
    try:main()
    except Exception as error:
        OUT.mkdir(exist_ok=True);status('failed','failed',error=repr(error));raise
