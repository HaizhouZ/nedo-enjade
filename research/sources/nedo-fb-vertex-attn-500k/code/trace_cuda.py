"""Low-rate checkpoints on transitions, and progress markers in pinned CPU memory."""
import os
import torch
from pathlib import Path

class StageTrace:
    def __init__(self, enabled):
        self.enabled=enabled
        self.phases=['pending','world ready','network','assembly + matvec','recover',
                     'native advance','refresh','merit','network backward','finished']
        if enabled:
            self.codes=torch.arange(len(self.phases),device='cuda',dtype=torch.int32)
            self.host=torch.zeros(1,dtype=torch.int32,pin_memory=True)
    def mark(self,index):
        if self.enabled:
            self.host.copy_(self.codes[index:index+1],non_blocking=True)
    def error(self,world):
        if self.enabled:
            index=int(self.host[0])
            record=dict(step=world.net.pool.step+1,last_completed=self.phases[index],
                        selected=world.host_sel.tolist(),warm=world.warm,
                        frames=[(e.clip,e.check.get('frame'),e.remaining) for e in world.samples])
            print('CUDA phase trace',record,flush=True)
            import json
            (Path(os.environ['NEDO_PHASE_TRACE'])/'failure.json').write_text(json.dumps(record,default=str))
