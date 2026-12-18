"""Per-node temporal blocks. Single CPU thread per process. Shared pretrained backbone; all four FFNs new."""
import rl_cpu as env
from rl_cpu import *
import torch.nn as nn
import torch.nn.functional as F
import time
folder=root/'temporal'
tag=mode+str(seed)
class Memory(nn.Module):
    def __init__(self,kind,w=96):
        super().__init__()
        self.kind=kind;self.h=()
        lin=lambda a,b:nn.Linear(a,b,bias=False)
        if kind=='mlp':self.ff=nn.Sequential(lin(w,4*w),nn.GELU(),lin(4*w,w))
        if kind=='gru':self.cell=nn.GRUCell(w,w,bias=False)
        if kind=='min':self.inp=lin(w,2*w);self.out=lin(w,w)
        if kind=='mamba':
            self.inp=lin(w,2*w);self.out=lin(w,w)
            self.conv=nn.Parameter(torch.empty(3,w).uniform_(-3**-.5,3**-.5))
            self.xproj=lin(w,6+8);self.dt=nn.Linear(6,w)
            nn.init.uniform_(self.dt.weight,-6**-.5,6**-.5)
            delta=torch.empty(w).uniform_(math.log(.001),math.log(.1)).exp()
            self.dt.bias.data.copy_(torch.log(torch.expm1(delta)))
            self.Alog=nn.Parameter(torch.arange(1,5).float().log().repeat(w,1))
            self.D=nn.Parameter(torch.ones(w))
    def forward(self,x):
        if getattr(self,'frame_features',None) is not None:
            x=x+self.frame_proj(self.frame_features)
        if self.kind=='mlp':return self.ff(x)
        if self.kind=='gru':
            h=self.cell(x,self.h[0] if self.h else None);self.h=(h,);return h
        u,z=self.inp(x).chunk(2,-1)
        if self.kind=='min':
            h=torch.lerp(self.h[0] if self.h else torch.zeros_like(u),u,z.sigmoid())
            self.h=(h,);return self.out(h)
        # Mamba-1 recurrent step, no fast CUDA scan. State axes vertex,channel,mode.
        if self.h:a,b,p=self.h
        else:a=b=torch.zeros_like(u);p=0.
        f=F.silu(a*self.conv[0]+b*self.conv[1]+u*self.conv[2])
        dt,B,C=self.xproj(f).split([6,4,4],-1)
        delta=F.softplus(self.dt(dt))
        v=torch.exp(-delta[:,:,None]*self.Alog.exp())*p+(delta*f)[:,:,None]*B[:,None,:]
        self.h=(b,u,v)
        return self.out(((v*C[:,None,:]).sum(-1)+self.D*f)*F.silu(z))
from m3_block import M3
block=M3() if mode=="mthree" else Memory(mode)
actor.blocks[0].mlp=block
def resetstep(q,st,k):
    if k==0:
        block.h=()
        st=(st[0],torch.zeros_like(st[1]),torch.zeros_like(st[2]))
    elif k%3==0:block.h=detach(block.h)
    return step(q,st,k)
env.step=resetstep

def enable_frame_input():
    """Attach after loading older weights and before creating the optimizer."""
    if mode not in ('mamba','mthree'):raise ValueError(mode)
    if not hasattr(block,'frame_proj'):
        block.frame_proj=nn.Linear(4,96,bias=False)
        nn.init.zeros_(block.frame_proj.weight)

def run(*args,carry_mamba_state=None,frame_input=True,**kw):
    """Carry only detached Mamba state within one rollout. No cross-frame secants."""
    if carry_mamba_state is None:carry_mamba_state=mode in ('mamba','mthree')
    if not carry_mamba_state:
        return env.run(*args,**kw)
    if mode not in ('mamba','mthree'):
        raise ValueError('SSM carry requires Mamba-1 or Mamba-3')
    block.h=()
    delta=None
    def observe(d):
        nonlocal delta
        delta=None if d is None else torch.from_numpy(d.reshape(-1,3)).float()
    def advance(q,st,k):
        if k:return resetstep(q,st,k)
        if block.h:
            # No convolution buffer, previous key or previous value across frames.
            keep=(2,) if mode=='mamba' else (0,1)
            block.h=tuple(v.detach() if j in keep else torch.zeros_like(v)
                          for j,v in enumerate(block.h))
        if frame_input and hasattr(block,'frame_proj'):
            # First frame has no predecessor. A stationary transition still has flag=1.
            xyz=torch.zeros_like(st[1][0]) if delta is None else torch.asinh(delta/0.001)
            flag=torch.full_like(xyz[:,:1],float(delta is not None))
            block.frame_features=torch.cat((xyz,flag),dim=-1)
        try:
            return step(q,st,0)
        finally:
            block.frame_features=None
    try:
        return env.run(*args,step_fn=advance,inertia_hook=observe,**kw)
    finally:
        block.h=()
def train():
    mats=[];others=[]
    for n,p in actor.named_parameters():
        (mats if p.ndim==2 and not n.endswith(('Alog','conv')) else others).append(p)
    optim=[torch.optim.Muon(mats,lr=1e-4,adjust_lr_fn='original'),torch.optim.AdamW(others,lr=1e-4)]
    print('block',sum(p.numel() for p in block.parameters()),'model',sum(p.numel() for p in actor.parameters()),flush=True)
    with open(folder/(tag+'.train'),'w') as file:
        w=csv.writer(file);w.writerow(['j','case','hz','norm','G','mm'])
        for j,args in enumerate(schedule(100+seed,80)):
            rows,_=run(*args,3,train=True)
            norm=torch.nn.utils.clip_grad_norm_(actor.parameters(),1.,error_if_nonfinite=True)
            update(optim,actor)
            w.writerow([j,*args[:2],float(norm),np.mean([r[3] for r in rows]),rows[-1][5]]);file.flush()
            if j%10==0:print(j,float(norm),rows[-1][5],flush=True)
    torch.save(actor.state_dict(),folder/(tag+'.pt'))
@torch.no_grad()
def validate():
    with open(folder/(tag+'.csv'),'w') as file:
        w=csv.writer(file);w.writerow('i hz frame G Q mm drift velocity'.split())
        for i in test_ids:
            for hz in rates:
                rows,_=run(i,hz,1.23+i*.71,8)
                w.writerows(rows);file.flush()
    assert not torch.cuda.is_initialized() and 'enjade' not in sys.modules
if __name__=='__main__':
    if mode in ('mamba','mthree'):
        folder=root/'temporal_frame'
        folder.mkdir(exist_ok=True)
        enable_frame_input()
    train();validate();print('done')
