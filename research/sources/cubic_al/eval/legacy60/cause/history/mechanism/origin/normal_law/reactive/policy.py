from pathlib import Path
import torch,copy
from torch import nn
from nedo.state import History
from nedo.nn.network import LearnedOptimizer,NormalizeBackward,node_features
from enjade.model.data import TransitionPhase
dest=Path(__file__).resolve().parent
modes=['hidden','dir','work','react']
def model():
 net=LearnedOptimizer().cuda().eval().requires_grad_(False)
 net.load_state_dict(torch.load('train/weights_500000.pt',map_location='cpu',weights_only=True)['network'])
 return net
def newhead(net):
 h=copy.deepcopy(net.scale_head)
 fc=nn.Linear(96+21,96,device='cuda')
 with torch.no_grad():
  fc.weight.zero_();fc.weight[:,:96].copy_(h[0].weight);fc.bias.copy_(h[0].bias)
 h[0]=fc
 return h.requires_grad_(True)
def gather_hist(wb):
 return History(*(t.index_select(0,wb.sel) for t in (wb.hist.last_gradient,wb.hist.last_update,wb.hist.log_scale)))
@torch.no_grad()
def features(net,wb,probe=True):
 g=-wb.force()
 hist=gather_hist(wb)
 f,raw=node_features(gradient=g,history=hist,pinned=wb.mask)
 hidden,d=net.encode(f.flatten(0,1),wb.graph)
 d=d.reshape_as(g)
 u=hidden.view(len(g),wb.n,-1).mean(1)
 base=net.scale_controller(u)
 s0=(hist.log_scale+base[:,None]).clamp_min(-20.)
 d0=d*s0.exp()
 def cos(x,y):return (x*y).sum(1)/((x.square().sum(1)*y.square().sum(1)).clamp_min(1e-30).sqrt())
 direction=torch.cat([d.mean(1),d.abs().mean(1),d.square().mean(1).sqrt(),d.abs().amax(1)],1)
 work=cos(d,g)
 phys=torch.zeros_like(direction[:,:6])
 err=torch.zeros((),device=g.device)
 if probe:
  # Rebind the same contacts at the nominal proposal. No multiplier recovery, no DAT step.
  be=wb.backend
  orig=torch.stack(be.trials)
  delta=torch.zeros_like(orig)
  delta[wb.sel[:,None],wb.idx[None,:]]=d0
  def eval_trial(o):
   for bind in o.states[TransitionPhase.TRIAL_BIND]:bind()
   be.evaluate_native(o,first=0,refresh=False)
  for mode in range(2):
   torch._foreach_copy_(be.trials,list((orig if mode else orig+delta).unbind(0)))
   wb.stage(eval_trial)
   if not mode:ga=-wb.force()
  err=(wb.force()+g).flatten(1).norm(dim=1).div(g.flatten(1).norm(dim=1).clamp_min(1.e-16)).amax()
  a=(d*g).sum(1);b=(d*ga).sum(1)
  phys=torch.cat([cos(d,ga),b/(a.abs()+b.abs()).clamp_min(1e-20)],1)
 return torch.cat([u,direction,work,phys],1),raw,hist.log_scale,d,s0,err
def mask_for(mode):
 if mode=='frozen':mode='hidden'
 return (torch.arange(117,device='cuda') < dict(hidden=96,dir=108,work=111,react=117)[mode]).float()
def proposal(head,mask,inp):
 x,g,prev,d,s0,err=inp
 ctrl=2*torch.tanh(head(x*mask)*.5)-1
 log=(prev+NormalizeBackward.apply(ctrl[:,None])).clamp_min(-20.)
 step=log.exp()*d
 return step,History(g,step,log)
@torch.no_grad()
def advance(wb,dx,h):
 be=wb.backend
 full=dx.new_zeros((len(wb.owners),len(be.trials[0]),3))
 full[wb.sel[:,None],wb.idx[None,:]]=dx
 enabled=torch.zeros(len(wb.owners),dtype=torch.bool,device=dx.device)
 enabled.index_fill_(0,wb.sel,True)
 be.load_proposal(full,enabled);be.advance(wb.stage)
 for a,b in zip((wb.hist.last_gradient,wb.hist.last_update,wb.hist.log_scale),(h.last_gradient,h.last_update,h.log_scale)):a.index_copy_(0,wb.sel,b)
 g=-wb.force()
 return g,wb.valid(g)
