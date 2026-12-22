"""KL-constrained reward maximization, separate from the frozen A.1 solver.

Primal: min <cost, pi>, fixed marginals, KL(pi || rho x uniform) <= beta H(P).
The nonnegative KL multiplier is a dual variable, not an added primal penalty.
An LP endpoint is used only when feasible. Otherwise optimize the convex dual,
round marginals, enforce feasibility, and certify a primal-dual objective gap.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from experiments_qwen.algorithms import Algorithms, unregularized
from textgrain.core import keyed_table, block_probabilities, entropy, coupling_kl, correct_marginals


def solve_budget(rows, costs, budget, *, _permuted_retry=False):
    m = costs.shape[1]
    active = rows > 0
    rho = rows[active]
    reward = -costs[active]
    base = rho[:, None] * np.ones((1, m)) / m
    lp = unregularized(rho, costs[active])
    lp_kl = coupling_kl(lp, rho)
    if lp_kl <= budget or budget <= 0:
        pi = lp if budget > 0 else base
        info = dict(solver_status='LP feasible' if budget > 0 else 'zero budget',
                    dual_gap=0., multiplier=0. if budget > 0 else None, iterations=0,
                    raw_row_error=0., feasibility_mix=0.)
    else:
        # Removing one row potential fixes the additive gauge.
        log_rho = np.log(rho)[:, None]
        def evaluate(x):
            a = np.r_[x[:-1], 0.]
            lam = x[-1]
            logits = log_rho + (reward-a[:, None])/lam
            log_z = logsumexp(logits, axis=0)
            q = np.exp(logits-log_z)
            pi = q/m
            information = np.sum(pi*(logits-log_z-log_rho))
            value = a@rho + lam*(np.mean(log_z)+budget)
            grad = np.r_[(rho-pi.sum(1))[:-1], budget-information]
            return float(value), grad, pi
        x = np.r_[np.zeros(len(rho)-1), 1.]
        best = None
        iterations = 0
        for attempt in range(6):
            # Only retry uncertified cases with a centered/rescaled objective.
            # Tiny budgets otherwise disappear in relative function tolerances.
            scale = 1. if attempt < 3 else max(budget,1e-8)
            offset = 0. if attempt < 3 else float(np.sum(base*reward))
            def objective(z):
                value,grad,_=evaluate(z)
                return (value-offset)/scale,grad/scale
            result = minimize(objective, x, jac=True, method='L-BFGS-B',
                              bounds=[(None,None)]*(len(rho)-1)+[(1e-12,None)],
                              options=dict(ftol=1e-15, gtol=1e-10, maxiter=2000, maxls=60, maxcor=30))
            iterations += result.nit
            upper, _, raw = evaluate(result.x)
            pi = correct_marginals(raw,rho,np.full(m,1/m))
            mix = 0.
            if coupling_kl(pi,rho) > budget:
                lo,hi=0.,1.
                for _ in range(45):
                    mid=(lo+hi)/2
                    if coupling_kl((1-mid)*pi+mid*base,rho)>budget:lo=mid
                    else:hi=mid
                mix=hi;pi=(1-mix)*pi+mix*base
            gap = max(0.,float(upper-np.sum(pi*reward)))
            if best is None or gap < best[0]: best=(gap,pi.copy(),result.x.copy(),mix,raw)
            if gap <= 2e-6: break
            x=result.x.copy()
        gap,pi,x,mix,raw=best
        if gap > 1e-5:
            # A near-zero multiplier can trap quasi-Newton line searches on
            # almost deterministic prefixes. Restart independently with SQP.
            scale=max(budget,1e-8);offset=float(np.sum(base*reward))
            fresh=minimize(objective,np.r_[np.zeros(len(rho)-1),1.],jac=True,method='SLSQP',
                           bounds=[(None,None)]*(len(rho)-1)+[(1e-8,None)],
                           options=dict(ftol=1e-13,maxiter=3000))
            iterations+=fresh.nit
            upper,_,raw=evaluate(fresh.x)
            candidate=correct_marginals(raw,rho,np.full(m,1/m));mix=0.
            if coupling_kl(candidate,rho)>budget:
                lo,hi=0.,1.
                for _ in range(45):
                    mid=(lo+hi)/2
                    if coupling_kl((1-mid)*candidate+mid*base,rho)>budget:lo=mid
                    else:hi=mid
                mix=hi;candidate=(1-mix)*candidate+mix*base
            fresh_gap=max(0.,float(upper-np.sum(candidate*reward)))
            if fresh_gap<gap:gap,pi,x=fresh_gap,candidate,fresh.x
        if gap > 1e-5 and not _permuted_retry:
            # The eliminated row potential fixes a numerical gauge. Reorder
            # coordinates to avoid a poorly conditioned gauge near the LP edge.
            # This changes neither objective nor constraints; certify as usual.
            for order in (np.argsort(rows,kind='stable'),np.roll(np.arange(len(rows)),1)):
                if np.array_equal(order,np.arange(len(rows))):continue
                try:
                    candidate,other=solve_budget(rows[order],costs[order],budget,_permuted_retry=True)
                except ArithmeticError:
                    continue
                restored=np.zeros_like(costs);restored[order]=candidate
                other['solver_status']='KL constrained; row-permutation retry certified'
                other['iterations']+=iterations
                return restored,other
        if gap > 1e-5: raise ArithmeticError(f'Uncertified KL-constrained OT: gap={gap}, budget={budget}')
        info=dict(solver_status='KL constrained; dual certified',dual_gap=gap,
                  multiplier=float(x[-1]),iterations=iterations,
                  raw_row_error=float(np.max(np.abs(raw.sum(1)-rho))),feasibility_mix=mix)
    full = np.zeros_like(costs);full[active]=pi
    loss=coupling_kl(pi,rho)
    if loss > budget+1e-9:raise ArithmeticError('KL budget exceeded')
    info.update(mean_column_kl=loss,lp_column_kl=lp_kl,
                row_error=float(np.max(np.abs(full.sum(1)-rows))),
                column_error=float(np.max(np.abs(full.sum(0)-1/m))),converged=True)
    return full,info


class BudgetAlgorithms(Algorithms):
    def transform(self,p,history,condition):
        if condition['kind']!='budget_ot':return super().transform(p,history,condition)
        table=keyed_table(self.vocab,history,self.key,self.wm)
        rho=block_probabilities(p,table.partition,self.wm.blocks)
        h=float(entropy(p));beta=condition['value']
        pi,diag=solve_budget(rho,table.costs,beta*h)
        factor=np.divide(pi[:,table.column]*self.wm.columns,rho,out=np.zeros_like(rho),where=rho>0)
        q=p*factor[table.partition];q/=q.sum()
        diag.update(column=table.column,requested_beta=beta,token_entropy=h,
                    achieved_beta=diag['mean_column_kl']/h if h else 0.)
        return q,diag
