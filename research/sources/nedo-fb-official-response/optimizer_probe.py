"""One isolated optimizer update per batch from the same 500k state.
Training uses NeDO head normalization. Diagnostic J^T v differentiates the actual
forward function, with identity derivatives for the two forward identities.
No weights or optimizer state are written. The same complete checkpoint is restored
before every virtual batch, including the zero-gradient reference.
"""
import os,copy,math
from pathlib import Path
import torch
from torch.nn.utils import parameters_to_vector as flat
import fb
from nedo.train import runner
from nedo.nn.network import LearnedOptimizer,MIN_LOG_SCALE
from nedo.state import History
from triton_graph import SymmetricTritonGraph
from tune import calibrated
from response import tangent_activation
from calibration import save
out=Path(os.environ['OUT'])
B=8

def main():
    ck=torch.load('../checkpoint.pt',map_location='cpu',weights_only=True)
    ref=torch.load('../weights_500000.pt',map_location='cpu',weights_only=True)['network']
    assert ck['step']==500000 and ck['config']['train']['batch_size']==B
    assert all(torch.equal(ref[k],t) for k,t in ck['network'].items())
    cfg=fb.load_train_config(Path(os.environ['O'])/'train.yaml')
    net=LearnedOptimizer().cuda().train();net.load_state_dict(ref)
    shadow=LearnedOptimizer().cuda().train()
    params=tuple(net.parameters())
    original=flat(params).detach()
    def param_mask(prefix):
        return flat([torch.full_like(p,float(name.startswith(prefix))) for name,p in net.named_parameters()]).double()
    scale_params=param_mask('scale_head.')
    dir_params=param_mask('direction_head.')
    assert (scale_params*dir_params).sum()==0
    optim=runner.build_optimizers(shadow,cfg.train)
    @torch.no_grad()
    def one_step(gs):
        shadow.load_state_dict(ref)
        for name,opt in optim.items():
            opt.load_state_dict(copy.deepcopy(ck['optimizers'][name]))
            for pg in opt.param_groups:
                pg['lr']=torch.as_tensor(pg['lr'],device='cuda')
        for p,grad in zip(shadow.parameters(),gs):p.grad=grad.clone()/B
        for opt in optim.values():opt.step()
        return (flat(shadow.parameters())-original).double()
    zero=one_step([torch.zeros_like(p) for p in params])
    print('control step',zero.norm().item(),flush=True)
    cache={}
    def hook(key):
        def f(m,x,y):cache[key]=y
        return f
    handles=[head[-1].register_forward_hook(hook(tag)) for head,tag in
             [(net.direction_head,'u'),(net.scale_head,'z')]]
    results=[]
    for tag in ['baseline','tail6','leaky6']:
        data=torch.load(out/'data'/f'fork_{tag}.pt',map_location='cpu',weights_only=True)
        n=data['steps'].size(1);e=data['edges'].cuda();e=torch.cat([e,e.flip(0)],1)
        graph=SymmetricTritonGraph.build(torch.cat([e+n*j for j in range(B)],1),n*B)
        mask=data['mask'].cuda()
        with calibrated(net,tag):
            for t in (5,10,15):
                seq=[i for i,(_,j) in enumerate(data['coords']) if t==j]
                assert len(seq)==60
                # Two circular windows per state, each window has 8 different frames.
                for off in range(0,60,4):
                    ids=[seq[(off+j)%60] for j in range(B)]
                    packet=data['steps'][ids].cuda()
                    g,l,p,s,seed,expected=[t.contiguous() for t in packet.split(3,-1)]
                    h=History(l,p,s[:,:1].contiguous())
                    assert (l!=0).any((1,2)).all()
                    proposal,_=net(gradient=g,history=h,pinned=mask,graph=graph)
                    maxerr=(proposal.detach()-expected).abs().max()
                    assert maxerr<3.e-8,maxerr.item()
                    u=cache['u'].view_as(g);z=cache['z']
                    direction=u.tanh()
                    slope=1.-direction.square()
                    if tag=='tail6':
                        direction=tangent_activation(u)
                        slope=slope.clamp_min(.03)
                    elif tag=='leaky6':
                        direction=.97*direction+.03*u
                        slope=.97*slope+.03
                    scale=(h.log_scale+(2.*(z*.5).tanh()-1.)).clamp_min(MIN_LOG_SCALE).exp()
                    physical=direction*scale
                    torch.testing.assert_close(physical,proposal,atol=0.,rtol=0.)
                    # Actual training backprop uses both per-head normalization functions.
                    grads=torch.autograd.grad(proposal,params,seed,retain_graph=True)
                    normalized=flat(grads).detach().double()/B
                    delta=one_step(grads)
                    d_only=torch.autograd.grad((proposal*0.).sum()+((direction * ((seed*scale.detach()) /
                         (seed*scale.detach()).flatten(1).norm(dim=1)[:,None,None].clamp_min(1e-30))).sum()),params,retain_graph=True)
                    d_norm=flat(d_only).detach().double()/B
                    s_norm=normalized-d_norm
                    # Split output differential into per-node direction and shared scale paths.
                    delta_d=one_step(d_only)
                    # Pure diagnostic on parameter updates. Preserve every private-head
                    # gradient. Only vary the scale branch contribution to the shared trunk.
                    def mixed(fraction):
                        gs=[g if key.startswith(('scale_head.','direction_head.')) else
                            gd+fraction*(g-gd) for (key,_),g,gd in zip(net.named_parameters(),grads,d_only)]
                        return one_step(gs)
                    no_shared_scale=mixed(0.)
                    half_shared_scale=mixed(.5)
                    directions=torch.stack([delta,delta-zero,-normalized/normalized.norm(),
                                             -d_norm/normalized.norm(),-s_norm/normalized.norm(),
                                             delta*dir_params,delta*scale_params,delta_d,delta_d-zero,no_shared_scale,half_shared_scale])
                    idx=g.abs().flatten(1).argmax(1)
                    records=[]
                    for b in range(B):
                        scalar=(physical[b]*seed[b]).sum()
                        peak=physical[b].flatten()[idx[b]]*seed[b].flatten()[idx[b]]
                        peak_dir=(direction[b]*scale[b].detach()*seed[b]).flatten()[idx[b]]+0.*peak
                        def vjp(x):
                            return flat(torch.autograd.grad(x,params,retain_graph=True)).double()
                        contribution=directions@vjp(scalar)
                        peak_d=directions@vjp(peak_dir)
                        peak_contribution=directions@vjp(peak)
                        records.append(torch.cat([contribution,peak_contribution,peak_d,torch.stack([
                            slope[b].flatten()[idx[b]],g[b].flatten()[idx[b]],seed[b].flatten()[idx[b]],
                            maxerr,delta.norm(),(delta-zero).norm()])]))
                    for b,row in enumerate(torch.stack(records).cpu().tolist()):
                        keys='merit full_new full_sgd full_sgd_d full_sgd_s full_head_d full_head_s full_freeze_s full_freeze_s_new full_block full_half peak_merit peak_new peak_sgd peak_sgd_d peak_sgd_s peak_head_d peak_head_s peak_freeze_s peak_freeze_s_new peak_block peak_half dir_merit dir_new dir_sgd dir_sgd_d dir_sgd_s dir_head_d dir_head_s dir_freeze_s dir_freeze_s_new dir_block dir_half slope g seed output_error step_norm step_new_norm'.split()
                        frame,_=data['coords'][ids[b]]
                        results.append(dict(tag=tag,frame=frame,t=t,window=off,**dict(zip(keys,row))))
                    del proposal,physical,grads
                print(tag,t,len(results),flush=True)
                save(out/'data/optimizer_split.csv',results)
    assert torch.equal(original,flat(params))
    for h in handles:h.remove()
if __name__=='__main__':main()
