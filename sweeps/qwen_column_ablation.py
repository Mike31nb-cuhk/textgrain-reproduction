"""Fixed beta=.2, B=16; vary M only. Original scientific sources remain frozen."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/matplotlib-watermark')
import sys,csv,fcntl,time,copy,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from experiments_qwen.io import load,save,rows,digest
from experiments_qwen.run import initialize,sample
from experiments_qwen.report import threshold,auc
from budgeted_ot import BudgetAlgorithms,solve_budget
from textgrain.core import keyed_table,block_probabilities,entropy,gumbel_score
import qwen_budget_ot as common

BASE=ROOT/'output/qwen35_main_v3'
PRIOR=ROOT/'output/qwen35_budget_ot'
OUT=ROOT/'output/qwen35_column_ablation'
MS=[16,32,64,128];NEW=MS[1:];BETA=.2
common.OUT=OUT

class ColumnAlgorithms(BudgetAlgorithms):
    def transform(self,p,history,condition):
        if condition['kind']=='column_ot':
            assert condition['columns']==self.wm.columns
            q,d=super().transform(p,history,{**condition,'kind':'budget_ot'})
            d['columns']=self.wm.columns
            return q,d
        return super().transform(p,history,condition)

def cfg_for(m):
    return {**load(BASE/'config.json'),'columns':m,'betas':[BETA]}

def condition(m):
    return dict(id=f'columns_{m}_beta_0.2',kind='column_ot',family='textgrain',value=BETA,columns=m)

def status(stage,state='running',**kw):
    save(OUT/'pipeline_status.json',dict(stage=stage,state=state,pid=os.getpid(),updated=time.time(),**kw))

def write_csv(path,table):
    if not table:return
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=table[0]);w.writeheader();w.writerows(table)

def initialize_run():
    OUT.mkdir(exist_ok=True)
    cfg={**cfg_for(16),'column_sweep':MS,'new_columns':NEW}
    initialize(cfg,OUT)
    save(OUT/'splits.json',load(BASE/'splits.json'))
    save(OUT/'conditions.json',[condition(m) for m in NEW])
    save(OUT/'configs_by_columns.json',{str(m):cfg_for(m) for m in MS})
    sources={p:digest(ROOT/p) for p in ['sweeps/budgeted_ot.py','sweeps/qwen_budget_ot.py','sweeps/qwen_column_ablation.py']}
    if (OUT/'extension_source.json').exists():assert load(OUT/'extension_source.json')==sources,'Source changed; inspect before resuming'
    save(OUT/'extension_source.json',sources)
    for p,h in load(BASE/'code_manifest.json').items():assert digest(ROOT/p)==h
    assert load(PRIOR/'final_independent_audit.json')['passed']
    parents={str((folder/name).relative_to(ROOT)):digest(folder/name) for folder,names in [
        (BASE,['config.json','calibration.jsonl','splits.json','calibration_frozen.json','test.jsonl']),
        (PRIOR,['test.jsonl','final_independent_audit.json'])] for name in names}
    if (OUT/'parent_hashes.json').exists():assert load(OUT/'parent_hashes.json')==parents
    save(OUT/'parent_hashes.json',parents)
    save(OUT/'provenance.json',dict(columns=MS,blocks=16,beta=BETA,reward='standardized Gumbel',
        new_responses=300,new_primary_scores=600,reused_responses=100,
        held_fixed=['Qwen3.5-9B checkpoint','BF16 non-thinking','key','B=16','context=4','beta=.2','certified solver','test prompts','sampling seeds','128 generated tokens'],
        calibration='Rescore the SAME 100 original unwatermarked calibration responses and 100 references separately for each new M; freeze before test generation.',
        detection='Original Gamma-based score; text-only full and first-64 detector tokens. Test FPR from original unwatermarked test responses and references.',
        rng='Existing keyed PRF unchanged. Changing matrix shape changes row-major random assignments and column index; reward tables are not nested across M.',
        scope='Single-key exploratory sweep, equal beta rather than exactly matched actual KL. No claim of universal dominance over KGW.',
        stopping='All three new M levels, all 100 prompts each; no score-dependent early stopping.',
        timing='Sequential instrumented generation, not randomized production timing. Report generation and transform separately.'))
    return sources

def diagnose():
    path=OUT/'fixed_prefix_diagnostic.json'
    if path.exists():assert load(path)['passed'];return
    env=load(BASE/'environment.json');rng=np.random.default_rng(20261116)
    files=[]
    for domain in ('longform','finance'):
        candidates=sorted((BASE/'bank').glob(f'{domain}_*_0.npz'))
        files.extend(candidates[i] for i in sorted(rng.choice(len(candidates),16,replace=False)))
    values=[]
    for i,path in enumerate(files):
        with np.load(path) as z:p=z['p'];history=z['history'].tolist()
        reference_partition=None
        for m in MS:
            alg=ColumnAlgorithms(cfg_for(m),env['vocab']);table=keyed_table(alg.vocab,history,alg.key,alg.wm)
            if reference_partition is None:reference_partition=table.partition
            else:assert np.array_equal(table.partition,reference_partition)
            rho=block_probabilities(p,table.partition,16);h=float(entropy(p));started=time.monotonic()
            pi,d=solve_budget(rho,table.costs,BETA*h);elapsed=time.monotonic()-started
            y=gumbel_score(table.gumbels);null=rho[:,None]*np.ones((1,m))/m
            expected=float(np.sum(pi*y));base=float(np.sum(null*y))
            assert d['row_error']<1e-8 and d['column_error']<1e-8 and d['dual_gap']<=1e-5
            assert d['mean_column_kl']<=BETA*h+1e-9
            values.append(dict(prefix=path.name,columns=m,mean_column_kl=d['mean_column_kl'],budget=BETA*h,
                expected_detection_score=expected,null_expected_score=base,expected_score_gain=expected-base,
                solve_ms=elapsed*1000,dual_gap=d['dual_gap'],row_error=d['row_error'],column_error=d['column_error']))
        print('DIAGNOSTIC',i+1,'/32',flush=True)
    summary=[]
    for m in MS:
        rr=[r for r in values if r['columns']==m]
        summary.append(dict(columns=m,prefixes=32,**{k:float(np.mean([r[k] for r in rr])) for k in ['mean_column_kl','expected_detection_score','null_expected_score','expected_score_gain','solve_ms']},
                            budget_utilization=sum(r['mean_column_kl'] for r in rr)/sum(r['budget'] for r in rr)))
    save(OUT/'fixed_prefix_diagnostic.json',dict(passed=True,scope='32 development prefixes: 16 per domain, position zero. All columns averaged; not sampled-token observations.',records=values,summary=summary))
    write_csv(OUT/'fixed_prefix_summary.csv',summary)

def score_controls(alg,tok,split):
    source=rows(BASE/('calibration.jsonl' if split=='calibration' else 'test.jsonl'))
    generated={r['id']:r for r in source if split=='calibration' or r['condition']['id']=='control'}
    data=[r for r in load(BASE/'splits.json') if r['split']==split]
    assert len(generated)==len(data)==100
    scored=[]
    for i,r in enumerate(data):
        for kind,ids in [('generated',generated[r['id']]['retokenized']),('reference',tok.encode(r['references'][0],add_special_tokens=False)[:128])]:
            ds={str(n):alg.score(ids[:n] if n else ids,'textgrain') for n in (0,64)}
            scored.append(dict(id=r['id'],kind=kind,detection=ds))
        if i%25==24:print('CONTROLS',split,'M',alg.wm.columns,i+1,'/100',flush=True)
    return scored

def calibrate(tok):
    env=load(BASE/'environment.json');frozen={};per_condition={}
    for m in NEW:
        path=OUT/f'calibration_M{m}.json'
        if path.exists():item=load(path)
        else:
            status('calibrate',columns=m)
            rr=score_controls(ColumnAlgorithms(cfg_for(m),env['vocab']),tok,'calibration')
            cuts={};summary={}
            for length in ('0','64'):
                scores={k:[r['detection'][length]['score'] for r in rr if r['kind']==k] for k in ('generated','reference')}
                cut=max(threshold(v,.01) for v in scores.values())
                cuts[length]={'textgrain':cut};summary[length]={k:sum(x>cut for x in v)/len(v) for k,v in scores.items()}
            item=dict(columns=m,values=cuts,calibration_fpr=summary,records=rr,rule='Strict score > max(separate empirical 99th-percentile cutoffs); calibration only.')
            save(path,item)
        assert item['columns']==m and len(item['records'])==200
        frozen[str(m)]=item['values'];per_condition[condition(m)['id']]=item['values']
    frozen['16']={n:{'textgrain':load(BASE/'calibration_frozen.json')['values'][n]['textgrain']} for n in ('0','64')}
    combined=dict(values=load(BASE/'calibration_frozen.json')['values'],by_condition=per_condition,by_columns=frozen,
                  rule='Each M calibrated separately. values is legacy fallback only; by_condition is authoritative for new conditions.')
    path=OUT/'calibration_frozen.json'
    if path.exists():assert load(path)==combined
    else:save(path,combined)
    save(OUT/'thresholds.json',combined)

def prior_records():return [r for r in rows(PRIOR/'test.jsonl') if r['condition']['value']==BETA]

def report(records):
    frozen=load(OUT/'calibration_frozen.json') if (OUT/'calibration_frozen.json').exists() else None
    table=[];prior=prior_records()
    for m in MS:
        rs=prior if m==16 else [r for r in records if r['condition']['columns']==m]
        if not rs:continue
        control_path=OUT/f'test_controls_M{m}.json';controls=load(control_path) if control_path.exists() else None
        for domain in ('all','longform','finance'):
            rr=[r for r in rs if domain=='all' or r['domain']==domain]
            if not rr:continue
            dd=[d for r in rr for d in r['diagnostics'] if 'achieved_beta' in d]
            for length in ('0','64'):
                cut=(frozen['by_columns'][str(m)][length]['textgrain'] if frozen else load(BASE/'calibration_frozen.json')['values'][length]['textgrain'])
                scores=[r['detection'][length]['textgrain']['score'] for r in rr]
                row=dict(condition=condition(m)['id'],columns=m,beta=BETA,blocks=16,domain=domain,length=length,n=len(rr),complete=len(rs)==100,reused=m==16,
                    hits=sum(x>cut for x in scores),tpr=sum(x>cut for x in scores)/len(scores),threshold=cut,
                    theoretical_hits=sum(x>-math.log(.01) for x in scores),
                    mean_token_kl=float(np.mean([np.mean([d['token_kl'] for d in r['diagnostics']]) for r in rr])),
                    mean_column_kl=float(np.mean([d['mean_column_kl'] for d in dd])),
                    budget_utilization=sum(d['mean_column_kl'] for d in dd)/sum(BETA*d['token_entropy'] for d in dd),
                    generation_ms_per_token=float(np.mean([1000*r['seconds']/128 for r in rr])),
                    watermark_transform_ms_per_token=float(np.mean([1000*np.mean([d['transform_seconds'] for d in r['diagnostics']]) for r in rr])),
                    over_budget=sum(d['mean_column_kl']>BETA*d['token_entropy']+1e-9 for d in dd),max_dual_gap=max(d['dual_gap'] for d in dd))
                for kind in ('generated','reference'):
                    negatives=[r['detection'][length]['score'] for r in controls if r['kind']==kind] if controls and domain=='all' else None
                    row[kind+'_fpr']=sum(x>cut for x in negatives)/len(negatives) if negatives else None
                    row[kind+'_auc']=auc(scores,negatives) if negatives else None
                table.append(row)
    save(OUT/'summary_with_timing.json',table);write_csv(OUT/'summary_with_timing.csv',table)
    main=[r for r in table if r['domain']=='all' and r['length']=='0']
    save(OUT/'progress.json',dict(responses=len(records),expected_responses=300,primary_scores=2*len(records),expected_primary_scores=600,
        reused_responses=100,complete_new_conditions=sum(r['complete'] for r in main if not r['reused'])))
    (OUT/'RESULTS.txt').write_text('\n'.join(['B=16, beta=.2, Gumbel rewards; M=16 reused, M=32/64/128 new.',
        'M | n/100 | mean token KL | full hits | gen ms/token | transform ms/token | generated FPR | reference FPR',
        *[f"{r['columns']} | {r['n']}/100 | {r['mean_token_kl']:.6f} | {r['hits']} | {r['generation_ms_per_token']:.2f} | {r['watermark_transform_ms_per_token']:.2f} | {r['generated_fpr']} | {r['reference_fpr']}" for r in main]])+'\n')
    return table

def plot(table):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    audited=load(OUT/'audit.json') if (OUT/'audit.json').exists() else {}
    rr=[r for r in table if r['domain']=='all' and r['length']=='0' and r['complete'] and (r['reused'] or r['condition'] in audited)]
    short={r['columns']:r for r in table if r['domain']=='all' and r['length']=='64'}
    kgw=next(r for r in load(BASE/'summary.json') if r['condition']=='kgw_0.2' and r['domain']=='all' and r['length']=='0')
    dest=OUT/'figures';dest.mkdir(exist_ok=True)
    fig,axes=plt.subplots(1,3,figsize=(14,4.5))
    ms=[r['columns'] for r in rr]
    axes[0].plot(ms,[r['tpr'] for r in rr],'o-',label='Full text',color='tab:blue')
    axes[0].plot(ms,[short[m]['tpr'] for m in ms],'s-',label='First 64 detector tokens',color='tab:orange')
    axes[0].axhline(kgw['tpr'],ls='--',lw=1,color='0.4',label='KGW reference (full)')
    axes[0].set(xlabel='Columns M',ylabel='Detection rate',title='Detection vs column count',ylim=(0,1.05))
    axes[0].yaxis.set_major_formatter(PercentFormatter(1));axes[0].legend(frameon=False,fontsize=8,loc='lower right')
    axes[1].plot([r['mean_token_kl'] for r in rr],[r['tpr'] for r in rr],'o-',color='tab:blue')
    for i,r in enumerate(rr):axes[1].annotate(f"M={r['columns']}",(r['mean_token_kl'],r['tpr']),xytext=(8,12 if i%2==0 else -18),textcoords='offset points',fontsize=9)
    axes[1].scatter([kgw['mean_token_kl']],[kgw['tpr']],marker='D',color='0.4',s=35,label='KGW reference')
    axes[1].set(xlabel='Mean token KL (nats/token)',ylabel='Full-text detection rate',title='Actual distortion vs detection',ylim=(0,1.05))
    axes[1].yaxis.set_major_formatter(PercentFormatter(1));axes[1].legend(frameon=False,fontsize=8,loc='lower right');axes[1].margins(x=.3)
    axes[2].plot(ms,[r['generation_ms_per_token'] for r in rr],'o-',label='Generation',color='tab:blue')
    axes[2].plot(ms,[r['watermark_transform_ms_per_token'] for r in rr],'s-',label='Watermark transform',color='tab:orange')
    axes[2].set(xlabel='Columns M',ylabel='Milliseconds / generated token',title='Instrumented runtime');axes[2].legend(frameon=False,fontsize=8)
    for ax in (axes[0],axes[2]):ax.set_xscale('log',base=2);ax.set_xticks(MS,labels=[str(m) for m in MS])
    for ax in axes:ax.spines[['top','right']].set_visible(False)
    fig.tight_layout(rect=(0,.15,1,.95))
    fig.text(.5,.065,f'Qwen3.5-9B | B=16, beta=0.2 | 100 prompts/point | {len(rr)-1}/3 new levels audited; M=16 reused.',ha='center',fontsize=9)
    fig.text(.5,.025,'Per-M calibration thresholds; equal beta is not equal actual KL. KGW is a reference, not exactly KL-matched. Sequential timing.',ha='center',fontsize=8.5,color='0.4')
    for ext in ('png','svg'):fig.savefig(dest/f'column_sweep.{ext}',dpi=220,facecolor='white')
    plt.close(fig)

def final_audit(records):
    assert len(records)==300
    base={r['id']:r for r in prior_records()};assert len(base)==100
    for r in records:
        assert r['sampling_seed']==base[r['id']]['sampling_seed'] and r['prompt_tokens']==base[r['id']]['prompt_tokens']
    audits=load(OUT/'audit.json');assert len(audits)==3 and all(r['passed'] for r in audits.values())
    ds=[d for r in records for d in r['diagnostics'] if 'achieved_beta' in d]
    assert all(d['mean_column_kl']<=BETA*d['token_entropy']+1e-9 for d in ds)
    for p,h in load(OUT/'extension_source.json').items():assert digest(ROOT/p)==h
    for p,h in load(OUT/'parent_hashes.json').items():assert digest(ROOT/p)==h
    for p,h in load(BASE/'code_manifest.json').items():assert digest(ROOT/p)==h
    save(OUT/'final_independent_audit.json',dict(passed=True,new_responses=300,new_primary_scores=600,reused_responses=100,
        conditions=4,over_budget_positions=0,max_dual_gap=max(d['dual_gap'] for d in ds),
        max_model_kl_replay_error=max(a['max_kl_replay_error'] for a in audits.values()),
        replay_positions=384,same_prompts_and_sampling_seeds=True,per_M_calibration_frozen_before_generation=True))
    save(OUT/'completion_audit.json',dict(complete=True,responses=300,primary_scores=600,conditions=3,reused_conditions=1))
    save(OUT/'finalize_status.json',dict(phase='complete'));status('all','finished')

def main():
    if len(sys.argv)>1 and sys.argv[1]=='report':plot(report(rows(OUT/'test.jsonl')));return
    OUT.mkdir(exist_ok=True)
    with (OUT/'pipeline.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);initialize_run();status('diagnose');diagnose()
        import torch
        from transformers import AutoTokenizer
        torch.set_num_threads(4)
        env=load(BASE/'environment.json');tok=AutoTokenizer.from_pretrained(env['model']['path'],local_files_only=True)
        calibrate(tok)
        for m in MS:
            path=OUT/f'test_controls_M{m}.json'
            if not path.exists():
                status('score_test_controls',columns=m)
                save(path,score_controls(ColumnAlgorithms(cfg_for(m),env['vocab']),tok,'test'))
        records=rows(OUT/'test.jsonl');plot(report(records))
        if len(sys.argv)>1 and sys.argv[1]=='prepare':status('prepared','ready');return
        status('loading')
        from experiments_qwen.model import Model
        model=Model(cfg_for(16),env['model']);assert model.manifest['blocked_token_ids']==env['blocked_token_ids']
        save(OUT/'environment.json',model.manifest)
        data=[r for r in load(BASE/'splits.json') if r['split']=='test']
        done={(r['id'],r['condition']['id']) for r in records}
        audit=load(OUT/'audit.json') if (OUT/'audit.json').exists() else {}
        for m in NEW:
            alg=ColumnAlgorithms(cfg_for(m),model.vocab);c=condition(m)
            if c['id'] in audit and all((r['id'],c['id']) in done for r in data):continue
            status('generate',columns=m,condition=c['id'])
            for rec in data:
                if (rec['id'],c['id']) in done:continue
                r=sample(cfg_for(m),model,alg,OUT,rec,c,'test')
                if r is not None:records.append(r);done.add((rec['id'],c['id']));report(records)
            status('verify',columns=m,condition=c['id']);common.validate_condition(model,alg,c,records)
            plot(report(records));print('COMPLETE M',m,flush=True)
        final_audit(records);print('ALL COMPLETE',flush=True)

if __name__=='__main__':
    try:main()
    except Exception as e:
        OUT.mkdir(exist_ok=True);status('failed','failed',error=repr(e));raise
