"""Matched fine-tuning arms starting from the same PD model and Muon/AdamW states."""
import json
import os
from pathlib import Path
import shutil
import sys
import torch
import fb
from primal_dual import ResidualBatch, ResidualOperator

class WholeBalance(ResidualOperator):
    def equilibrium_seed(self, owner, r):
        return r + r.sum(dim=0,keepdim=True)

class BalanceBatch(ResidualBatch):
    def metrics(self):
        result=super().metrics()
        result['balance_objective_N2']=result.pop('dynamics_half_sum_squared_N2')
        return result

def main():
    arm=os.environ['BALANCE_ARM']
    if arm not in ('base','net'):raise ValueError(arm)
    fb.Operator=WholeBalance if arm=='net' else ResidualOperator
    fb.Batch=BalanceBatch if arm=='net' else ResidualBatch
    fb.runner.learning_rate=lambda config,step:1e-4
    objective=('PD fixed-lr continuation '+arm+' from 500k; '+
               ('half sum of squared free force plus half squared total force' if arm=='net' else 'half sum of squared free force')+
               '; exact loss VJP at recorded post-trial branches plus SOC-FB')
    out=Path(sys.argv[1])
    out.mkdir(exist_ok=True)
    if not (out/'checkpoint.pt').exists():
        source=Path('primal_dual_500k/checkpoint.pt')
        shutil.copy2(source,out/'checkpoint.pt')
        (out/'protocol.json').write_text(json.dumps({'overrides':{'gradient':objective}}))
    fb.main(objective)

if __name__=='__main__':main()
