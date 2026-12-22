"""Watermark transforms; original implementations archived in vendor/ for review.

KGW uses MarkLLM's CPU time/left PRF (prefix=1, gamma=.5, hash=15485863).
MCMark uses the author's SHA256(private_key + int64 context bytes), CPU torch
randperm/randint, rounded contiguous splits, overflow redistribution, and hit score.
CPU PRNG is explicit: torch CUDA permutations are a different watermark code.
"""
from dataclasses import asdict
from functools import lru_cache
import hashlib
import math
import numpy as np
from scipy.optimize import linprog
from scipy.special import logsumexp, gammaln
from scipy.stats import gamma, norm, binom
from textgrain.core import (WatermarkConfig, keyed_table, block_probabilities,
    entropy, solve_coupling, fixed_lambda_coupling, coupling_kl, detect, correct_marginals)
from textgrain.gumbel_max import keyed_gumbel_max, detect_gumbel_max


def kl(q, p):
    positive = q > 0
    if np.any(p[positive] == 0):
        return float('inf')
    return float(np.sum(q[positive] * np.log(q[positive] / p[positive])))


@lru_cache(maxsize=8)
def transport_constraints(b, m):
    from scipy.sparse import lil_matrix
    a = lil_matrix((b + m, b*m))
    for i in range(b): a[i, i*m:(i+1)*m] = 1
    for j in range(m): a[b+j, j::m] = 1
    return a.tocsr()


def unregularized(rows, costs):
    b, m = costs.shape
    r = linprog(costs.ravel(), A_eq=transport_constraints(b,m),
                b_eq=np.r_[rows, np.full(m,1/m)], bounds=(0,None), method='highs',
                options={'presolve':False,'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
    if not r.success: raise RuntimeError(r.message)
    # Remove floating point marginal residuals before lifting to token probabilities.
    return correct_marginals(r.x.reshape(b,m),rows,np.full(m,1/m))


class Algorithms:
    def __init__(self, cfg, vocab):
        self.cfg, self.vocab = cfg, vocab
        self.key = cfg['key'].encode()
        self.wm = WatermarkConfig(cfg['blocks'],cfg['columns'],cfg['context_width'])
        self._prf = None

    def kgw_green(self, history):
        import torch
        if self._prf is None:
            self._prf = torch.randperm(self.vocab, generator=torch.Generator().manual_seed(15485863))
        seed = (15485863 * int(self._prf[int(history[-1]) % self.vocab])) % self.vocab
        ids = torch.randperm(self.vocab, generator=torch.Generator().manual_seed(seed))[:self.vocab//2]
        mask = np.zeros(self.vocab, bool); mask[ids.numpy()] = True
        return mask

    def mc_code(self, history):
        import torch
        ctx = np.asarray(history[-self.wm.context_width:], dtype=np.int64).tobytes()
        seed = int.from_bytes(hashlib.sha256(self.key+ctx).digest(),'big') % (2**32-1)
        rng = torch.Generator().manual_seed(seed)
        perm = torch.randperm(self.vocab,generator=rng).numpy()
        j = int(torch.randint(self.wm.columns,(1,),generator=rng).item())
        group = np.empty(self.vocab,dtype=int)
        for i in range(self.wm.columns):
            group[perm[round(self.vocab*i/self.wm.columns):round(self.vocab*(i+1)/self.wm.columns)]] = i
        return group,j

    def transform(self, p, history, condition):
        name = condition['kind']; diag = {}
        if name == 'control': return p.copy(), diag
        if name == 'kgw':
            weights = np.where(self.kgw_green(history),np.exp(condition['value']),1.)
            q = p*weights; return q/q.sum(),diag
        if name == 'gumbel':
            w = keyed_gumbel_max(p,history[-self.wm.context_width:],self.key)
            q = np.zeros_like(p); q[w] = 1
            return q,diag
        if name == 'mcmark':
            groups,j = self.mc_code(history); m = self.wm.columns
            rho = block_probabilities(p,groups,m)
            scale = np.minimum(m,np.divide(1,rho,out=np.full(m,np.inf),where=rho>0))
            overflow = np.maximum(m*rho-1,0)
            remaining = max(0.,1-scale[j]*rho[j])
            mass = remaining*overflow/overflow.sum() if overflow.sum()>0 else np.zeros(m)
            mass[j] = scale[j]*rho[j]
            factor = np.divide(mass,rho,out=np.zeros(m),where=rho>0)
            q = p*factor[groups]; return q/q.sum(),diag
        table = keyed_table(self.vocab,history,self.key,self.wm)
        rho = block_probabilities(p,table.partition,self.wm.blocks)
        h = float(entropy(p)); m = self.wm.columns
        base = rho[:,None]*np.full((1,m),1/m)
        if name == 'textgrain':
            result = solve_coupling(rho,table.costs,h,condition['value'])
            pi = result.coupling; diag = result.diagnostics()
        elif name == 'fixed': pi = fixed_lambda_coupling(rho,table.costs,condition['value'])
        elif name in ('unregularized','mixture'):
            pi = unregularized(rho,table.costs)
            if name == 'mixture': pi = (1-condition['value'])*base+condition['value']*pi
        elif name == 'soft':
            with np.errstate(divide='ignore'): log_r = np.log(rho)[:,None]-condition['value']*table.costs
            r = np.exp(log_r-logsumexp(log_r,axis=0)); pi = r/m
        else: raise ValueError(name)
        r = pi*m
        factor = np.divide(r[:,table.column],rho,out=np.zeros_like(rho),where=rho>0)
        q = p*factor[table.partition]
        if not np.isclose(q.sum(),1,atol=1e-8): raise ArithmeticError('Invalid lifted probability')
        q /= q.sum()
        # Average conditional KL is valid even for the biased soft comparator.
        positive = pi>0
        average = float(np.sum(pi[positive]*np.log((pi/base)[positive]))) if np.all(base>0) else sum(kl(r[:,j],rho) for j in range(m))/m
        diag.update(column=table.column, mean_column_kl=average,
                    row_error=float(np.abs(pi.sum(1)-rho).max()),
                    column_error=float(np.abs(pi.sum(0)-1/m).max()))
        return q,diag

    def score(self,tokens,family,prompt=None):
        if family == 'textgrain':
            d = asdict(detect(tokens,vocab_size=self.vocab,key=self.key,config=self.wm,prompt_tokens=prompt))
        elif family == 'gumbel':
            d = detect_gumbel_max(tokens,vocab_size=self.vocab,key=self.key,
                                  context_width=self.wm.context_width,prompt_tokens=prompt)
        else:
            history = [] if prompt is None else list(prompt)
            seen = set(); hits = 0; n = 0; repeated = 0
            width = 1 if family == 'kgw' else self.wm.context_width
            for w in tokens:
                context = tuple(history[-width:])
                if len(context)==width:
                    # KGW native scorer counts repeats; MCMark masks repeated contexts.
                    if family=='mcmark' and context in seen: repeated+=1
                    else:
                        seen.add(context); n+=1
                        if family=='kgw': hits+=int(self.kgw_green(history)[w])
                        else:
                            groups,j=self.mc_code(history); hits+=int(groups[w]==j)
                history.append(w)
            null = .5 if family=='kgw' else 1/self.wm.columns
            z = (hits-n*null)/math.sqrt(n*null*(1-null)) if n else 0.
            d = dict(n_scored=n,statistic=z,p_value=float(norm.sf(z)) if n else 1.,
                     repeated_contexts=repeated,hits=hits)
        # Monotone native evidence on comparable calibration scale; never use it
        # as an uncalibrated universal AI detector.
        d['score'] = float(-norm.logsf(d['statistic']) if family in ('kgw','mcmark') and d['n_scored'] else
                           -gamma.logsf(d['statistic'],a=d['n_scored']) if d['n_scored'] else 0.)
        if family=='mcmark':
            d['p_value']=float(binom.sf(d['hits']-1,d['n_scored'],1/self.wm.columns)) if d['n_scored'] else 1.
            d['score']=float(-binom.logsf(d['hits']-1,d['n_scored'],1/self.wm.columns)) if d['n_scored'] else 0.
        if not math.isfinite(d['score']):
            # Gamma upper-tail asymptotic only when scipy's survival underflows.
            t=d['statistic']; n=d['n_scored']
            d['score']=float(t-(n-1)*math.log(t)+gammaln(n))
        return d


def conditions(cfg, matched=None):
    out = [dict(id='control',kind='control',family='textgrain',value=0.)]
    out += [dict(id=f'tg_{b:g}',kind='textgrain',family='textgrain',value=b) for b in cfg['betas'] if b>0]
    if matched is None: return out
    out += [dict(id=f'kgw_{b:g}',kind='kgw',family='kgw',value=matched[f'kgw_{b:g}']) for b in (.05,.1,.2)]
    out += [dict(id='mcmark',kind='mcmark',family='mcmark'),dict(id='gumbel',kind='gumbel',family='gumbel')]
    out += [dict(id=k,kind=k,family='textgrain',value=matched.get(k,0)) for k in ('fixed','unregularized','mixture','soft')]
    return out
