import csv
import itertools
import math
import re
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from .io import ROOT,load,save,rows
from .algorithms import Algorithms


def threshold(scores,alpha):
    # Strict score > threshold, conservative empirical calibration with ties.
    s=np.sort(scores)
    if not len(s):raise ValueError('No calibration observations')
    return float(s[max(0,math.ceil((1-alpha)*len(s))-1)])

def wilson(hits,n):
    if not n:return [0.,1.]
    z=1.95996398454;p=hits/n;den=1+z*z/n
    mid=(p+z*z/(2*n))/den;half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [mid-half,mid+half]

def auc(pos,neg):
    if not len(pos) or not len(neg):return None
    ranks=rankdata(np.r_[pos,neg]);n=len(pos)
    return float((ranks[:n].sum()-n*(n+1)/2)/(n*len(neg)))

def auc_interval(pos,neg,nboot=2000):
    if len(pos)!=len(neg):raise ValueError('Paired prompt bootstrap needs matched observations')
    rng=np.random.default_rng(191);pos=np.array(pos);neg=np.array(neg)
    indices=rng.integers(0,len(pos),size=(nboot,len(pos)))
    return np.quantile([auc(pos[i],neg[i]) for i in indices],[.025,.975]).tolist()


def interval(values,nboot=2000):
    if not len(values):return None
    values=np.array(values,float);rng=np.random.default_rng(909)
    means=[float(np.mean(rng.choice(values,len(values)))) for _ in range(nboot)]
    return np.quantile(means,[.025,.975]).tolist()

def bigrams(text):
    words=re.findall(r"\w+",text.lower());return set(zip(words,words[1:]))

def report(cfg,out,data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from transformers import AutoTokenizer
    from rouge_score.rouge_scorer import RougeScorer
    environment=load(out/'environment.json')
    tokenizer=AutoTokenizer.from_pretrained(environment['model']['path'],local_files_only=True)
    alg=Algorithms(cfg,environment['vocab'])
    panel=load(out/'conditions.json');test=rows(out/'test.jsonl');cal=rows(out/'calibration.jsonl')
    byid={r['id']:r for r in data}
    expected={r['id'] for r in data if r['split']=='test'}
    errors=[]
    for c in panel:
        actual=[r['id'] for r in test if r['condition']['id']==c['id']]
        if len(actual)!=len(expected) or set(actual)!=expected:errors.append(f"{c['id']}: {len(actual)}/{len(expected)} test records")
    calibration_ids={r['id'] for r in data if r['split']=='calibration'}
    if len(cal)!=len(calibration_ids) or {r['id'] for r in cal}!=calibration_ids:errors.append('Incomplete calibration')
    for r in test+cal:
        if len(r['tokens'])!=cfg['tokens'] or len(r['diagnostics'])!=cfg['tokens']:
            errors.append('Incomplete token trace: '+r['id'])
        if any(not np.isfinite(d['token_kl']) or d['token_kl'] < -1e-9 for d in r['diagnostics']):
            errors.append('Invalid KL: '+r['id'])
    if errors:
        save(out/'completion_audit.json',dict(complete=False,errors=errors));raise ValueError('; '.join(errors))
    negatives={}
    for split,records in [('calibration',cal),('test',[r for r in test if r['condition']['id']=='control'])]:
        negatives[split]={'generated':records,'reference':[]}
        for rec in data:
            if rec['split']!=split:continue
            refs=rec['references']; text=refs[0] if isinstance(refs,list) and refs else refs if isinstance(refs,str) else ''
            if not text:raise ValueError('Missing reference '+rec['id'])
            ids=tokenizer.encode(text,add_special_tokens=False)[:cfg['tokens']]
            negatives[split]['reference'].append(dict(id=rec['id'],domain=rec['domain'],retokenized=ids,
                detection={str(n):{f:alg.score(ids[:n] if n else ids,f) for f in ('textgrain','kgw','mcmark','gumbel')} for n in (64,0)}))
    cuts={}
    for n in ('64','0'):
        cuts[n]={}
        for family in ('textgrain','kgw','mcmark','gumbel'):
            cuts[n][family]=max(threshold([r['detection'][n][family]['score'] for r in negatives['calibration'][kind]],cfg['fpr']) for kind in ('generated','reference'))
    save(out/'thresholds.json',dict(rule='strict score > threshold; maximum of separate generated/reference empirical cutoffs',values=cuts))
    result=[];scorer=RougeScorer(['rougeL'],use_stemmer=False)
    for c in panel:
        group=[r for r in test if r['condition']['id']==c['id']]
        mean_kls=[np.mean([d['token_kl'] for d in r['diagnostics']]) for r in group]
        for n in ('64','0'):
            family=c['family'];cut=cuts[n][family]
            for domain in ('all','longform','finance'):
                selected=sorted([r for r in group if domain=='all' or r['domain']==domain],key=lambda r:r['id'])
                scores=[r['detection'][n][family]['score'] for r in selected]
                decisions=[s>cut for s in scores]
                entry=dict(condition=c['id'],kind=c['kind'],value=c.get('value'),domain=domain,length=n,
                    n=len(selected),threshold=cut,tpr=float(np.mean(decisions)),tpr_ci=interval(decisions,cfg['bootstrap']),
                    mean_token_kl=float(np.mean([np.mean([d['token_kl'] for d in r['diagnostics']]) for r in selected])),
                    kl_ci=interval([np.mean([d['token_kl'] for d in r['diagnostics']]) for r in selected],cfg['bootstrap']),
                    mean_seconds=float(np.mean([r['seconds'] for r in selected])),
                    mean_scored=float(np.mean([r['detection'][n][family]['n_scored'] for r in selected])))
                for kind in ('generated','reference'):
                    neg_records=sorted([r for r in negatives['test'][kind] if domain=='all' or r['domain']==domain],key=lambda r:r['id'])
                    if [r['id'] for r in neg_records]!=[r['id'] for r in selected]:raise ValueError('Unpaired negatives')
                    neg=[r['detection'][n][family]['score'] for r in neg_records]
                    hits=sum(s>cut for s in neg)
                    entry.update({f'{kind}_fpr':hits/len(neg),f'{kind}_fpr_ci':wilson(hits,len(neg)),f'{kind}_auc':auc(scores,neg),f'{kind}_auc_ci':auc_interval(scores,neg,cfg['bootstrap'])})
                result.append(entry)
    save(out/'summary.json',result)
    with (out/'summary.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(result[0]));writer.writeheader();writer.writerows(result)
    diagnostics={}
    for c in panel:
        samples=[r for r in test if r['condition']['id']==c['id']]
        ds=[d for r in samples for d in r['diagnostics']]
        diagnostics[c['id']]=dict(tokens=len(ds),solver_failures=sum(d.get('converged') is False for d in ds),
            mean_transform_seconds=float(np.mean([d['transform_seconds'] for d in ds])),
            max_row_error=max(d.get('row_error',0) for d in ds),
            max_column_error=max(d.get('column_error',0) for d in ds),
            mean_rougeL=float(np.mean([max(scorer.score(ref,r['text'])['rougeL'].fmeasure for ref in r['references']) for r in samples])))
    save(out/'diagnostics.json',diagnostics)
    diversity=rows(out/'diversity.jsonl');grouped=defaultdict(list)
    for r in diversity:grouped[(r['condition']['id'],r['id'])].append(r)
    div=[]
    for (condition,prompt),rs in grouped.items():
        if len(rs)!=cfg['diversity_repeats']:raise ValueError('Incomplete diversity group')
        sims=[]
        for a,b in itertools.combinations(rs,2):
            aa,bb=bigrams(a['text']),bigrams(b['text']);sims.append(len(aa&bb)/len(aa|bb) if aa|bb else 1.)
        div.append(dict(condition=condition,prompt=prompt,unique_ratio=len({r['text'] for r in rs})/len(rs),jaccard=float(np.mean(sims))))
    expected_div=cfg['diversity_prompts']*6
    if len(div)!=expected_div:raise ValueError(f'Incomplete diversity: {len(div)}/{expected_div}')
    save(out/'diversity_summary.json',div)
    aggregated=[]
    for c in sorted({r['condition'] for r in div}):
        rs=[r for r in div if r['condition']==c]
        aggregated.append(dict(condition=c,n_prompts=len(rs),
            unique_ratio=float(np.mean([r['unique_ratio'] for r in rs])),
            unique_ci=interval([r['unique_ratio'] for r in rs],cfg['bootstrap']),
            mean_jaccard=float(np.mean([r['jaccard'] for r in rs])),
            jaccard_ci=interval([r['jaccard'] for r in rs],cfg['bootstrap'])))
    save(out/'diversity_aggregate.json',aggregated)
    main=[r for r in result if r['domain']=='all' and r['length']=='0']
    tg=[r for r in main if r['kind'] in ('control','textgrain')]
    for name,x,y in [('beta_mean_kl',[r['value'] for r in tg],[r['mean_token_kl'] for r in tg]),
                     ('beta_tpr',[r['value'] for r in tg],[r['tpr'] for r in tg])]:
        fig,ax=plt.subplots();ax.plot(x,y,'o-');ax.set(xlabel='Entropy budget beta',ylabel='Mean token KL (nats)' if 'kl' in name else 'TPR');fig.tight_layout();fig.savefig(out/f'{name}.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,6))
    for r in main:
        ax.scatter(r['mean_token_kl'],r['tpr']);ax.annotate(r['condition'],(r['mean_token_kl'],r['tpr']),fontsize=8)
    ax.set(xlabel='Mean token KL (nats)',ylabel='TPR');fig.tight_layout();fig.savefig(out/'kl_tpr.png',dpi=180);plt.close(fig)
    save(out/'completion_audit.json',dict(complete=True,test_records=len(test),calibration_records=len(cal),diversity_records=len(diversity),conditions=len(panel)))
    lines=['Qwen3.5-9B watermark experiment results','',
      'All methods use the same BF16 checkpoint. Fixed 128-token generation; text-only detection.',
      'Thresholds target empirical calibration FPR 1%; test FPR and uncertainty are reported separately.',
      'Small samples cannot establish population FPR=1%. References are not assumed human-authored.',
      'Entropy budgets constrain average column KL, not every selected column or semantic quality.',
      'MCMark uses native binomial-tail hit evidence; repeated contexts are excluded and first 4 text tokens supply context.', '',
      'condition | mean token KL | TPR | generated FPR | reference FPR']
    lines += [f"{r['condition']} | {r['mean_token_kl']:.4f} | {r['tpr']:.3f} | {r['generated_fpr']:.3f} | {r['reference_fpr']:.3f}" for r in main]
    (out/'REPORT.txt').write_text('\n'.join(lines)+'\n')
