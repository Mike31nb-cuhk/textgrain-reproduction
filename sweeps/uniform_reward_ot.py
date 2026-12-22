"""Reward-distribution ablation: same underlying U, partition, column and detector.

Baseline reward: standardized -log(-log(U)); ablation: sqrt(12)*(U-.5).
Population mean/std standardization changes no exact constrained maximizer.
The shared detector remains s=-log(1-U), implemented via the original Gumbel CDF.
"""
import numpy as np
from budgeted_ot import BudgetAlgorithms,solve_budget
from textgrain.core import keyed_table,block_probabilities,entropy,_rng

def uniform_reward(history,key,wm):
    context=tuple(history[-wm.context_width:])
    u=_rng(key,context,b'gumbels').random((wm.blocks,wm.columns))
    u=np.clip(u,np.nextafter(0.,1.),np.nextafter(1.,0.))
    return np.sqrt(12.)*(u-.5),u

class UniformRewardAlgorithms(BudgetAlgorithms):
    def transform(self,p,history,condition):
        if condition['kind']!='uniform_reward':return super().transform(p,history,condition)
        table=keyed_table(self.vocab,history,self.key,self.wm)
        reward,_=uniform_reward(history,self.key,self.wm)
        rho=block_probabilities(p,table.partition,self.wm.blocks)
        h=float(entropy(p));beta=condition['value']
        pi,diag=solve_budget(rho,-reward,beta*h)
        factor=np.divide(pi[:,table.column]*self.wm.columns,rho,out=np.zeros_like(rho),where=rho>0)
        q=p*factor[table.partition];q/=q.sum()
        diag.update(column=table.column,requested_beta=beta,token_entropy=h,
                    achieved_beta=diag['mean_column_kl']/h if h else 0.,reward_distribution='uniform_standardized')
        return q,diag
