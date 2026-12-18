"""Read-only taps on the predicted correction, before geometry checks. Ratios >1 fail."""
import torch, csv
from pathlib import Path

class Trace:
    def __init__(self, net, w, tag):
        self.rows=[]
        self.out=Path(tag).parent.parent/'proposals'/(Path(tag).stem+'.csv')
        self.buffer=torch.empty(7,device='cuda')
        def see(m,args,kwargs,d):
            i,j=w.edges
            move=d.square().sum(-1).amax().sqrt()
            edge=((d[:,i]-d[:,j]).square().sum(-1)/w.change_limit).amax().sqrt()
            pen=move/w.max_move_sq.sqrt().amax()
            self.buffer.copy_(torch.cat((d.abs().amax((0,1))*1000,
                torch.stack([move*1000,pen,edge,m.next_state.abs().amax()]))))
        net.register_forward_hook(see,with_kwargs=True)
    def add(self,k,t,ok):
        keys='dx_mm dy_mm dz_mm move_mm move_ratio edge_ratio max_operator_m_per_N'.split()
        self.rows.append(dict(frame=k,outer=t,valid=ok,**dict(zip(keys,self.buffer.tolist()))))
    def save(self):
        self.out.parent.mkdir(exist_ok=True)
        with self.out.with_suffix('.tmp').open('w') as f:
            w=csv.DictWriter(f,fieldnames=self.rows[0]);w.writeheader();w.writerows(self.rows)
        self.out.with_suffix('.tmp').replace(self.out)
