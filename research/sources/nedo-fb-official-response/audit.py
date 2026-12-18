"""Audit the historical NeDO dual-head without changing its architecture or parameter values."""
import torch,numpy as np,os,csv,math
from pathlib import Path
import fb
from nedo.nn import network as nn
from nedo.state import History
from triton_graph import SymmetricTritonGraph
out=Path(os.environ['OUT'])
def save(name,rows):
    with open(out/'data'/name,'w') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]))
        wr.writeheader();wr.writerows(rows)
def main():
    net=nn.LearnedOptimizer().cuda().train()
    net.load_state_dict(torch.load('../weights_500000.pt',map_location='cpu',weights_only=True)['network'])
    traces=[];pert=[]
    for k in range(11,16):
        z=torch.load(out/'data'/f'seed_{k}.pt',map_location='cuda',weights_only=True)
        e=z['edges'];g=z['g'];seed=z['seed'].unsqueeze(0);i=2141;j=(0,i,2)
        h=History(z['last'],z['dx'],z['log_scale']);mask=z['pinned'];N=g.size(1)
        graph=SymmetricTritonGraph.build(torch.cat((e,e.flip(0)),1),N)
        near=(e==i).any(0)
        nbr=torch.unique(e[:,near])
        far=torch.ones(N,device='cuda',dtype=torch.bool);far[nbr]=False
        r0=nn.free_rms(g,mask)
        def physical(x,fixed=False):
            r=r0 if fixed else nn.free_rms(x,mask)
            f=nn.feature_channels(x,h,mask[None,:,None],r,h.log_scale.exp())
            if hasattr(net,'_response_constants'):
                from response import inputs,base_square,cold_start
                assert not cold_start(h).any()
                m=mask[None,:,None]
                base=base_square(g,m,r0) if fixed else None
                f=inputs(x,h,m,r,h.log_scale.exp(),net._response_constants[0],fixed_base=base)
                hidden=net.input_encoder(f[0])
                for block in net.blocks:hidden=block(hidden,graph)
                hidden=net.output_norm(hidden)
                raw=net.direction_head(hidden)
                d=raw.tanh()
                if net._response_activation=='leaky':d=.97*d+.03*raw
                if net._response_activation=='algebraic':d=raw*torch.rsqrt(1.+raw.square())
            else:hidden,d=net.encode(f[0],graph)
            ctrl=net.scale_controller(hidden.mean(0)[None,None,:])
            s=(h.log_scale+ctrl).clamp_min(nn.MIN_LOG_SCALE).exp()
            return f,d[None],s,d[None]*s
        def fetch(m,x,out):taps.append(out)
        taps=[]
        hooks=[m.register_forward_hook(fetch) for m in [net.direction_head[-1],net.scale_head[-1]]]
        d,hn=net(gradient=g,history=h,pinned=mask,graph=graph)
        for hdl in hooks:hdl.remove()
        logit,controller=taps
        seed_to_direction=seed*hn.log_scale.exp().detach()
        seed_to_scale=(seed*d.detach()).sum(1,keepdim=True)
        a,b,wd,ws=torch.autograd.grad(d,[logit,controller,net.direction_head[-1].weight,net.scale_head[-1].weight],seed)
        un=seed_to_direction/seed_to_direction.norm()
        us=seed_to_scale/seed_to_scale.norm()
        direction_slope=1-logit.tanh().square()
        if getattr(net,'_response_activation',None)=='leaky':direction_slope=.97*direction_slope+.03
        if getattr(net,'_response_activation',None)=='algebraic':direction_slope=(1.+logit.square()).pow(-1.5)
        controller_slope=1-(controller/2).tanh().square()
        torch.testing.assert_close(a,un[0]*direction_slope,atol=1e-6,rtol=1e-4)
        torch.testing.assert_close(b,us*controller_slope,atol=1e-6,rtol=1e-4)
        # The forward input is detached in training. This independent graph ONLY
        # measures sensitivity to changes in the observed force at fixed history.
        x=g.clone().requires_grad_()
        f,u,scale,y=physical(x)
        torch.testing.assert_close(d,y)
        h_full=torch.autograd.grad(y[j],x)[0]
        h_fixed=torch.autograd.grad(physical(x,True)[3][j],x)[0]
        share=g[j].square()/g.square().sum()
        s=scale[0,0,2]
        row=dict(k=k,alpha=z['alpha'],force=-g[j],feature=f[j],rms=r0,
            direction=u[j],dz_mm=d[j]*1000,input_slope=1-(f[j]/10)**2,
            rms_self_share=share,rms_remaining=1-share,direction_slope=direction_slope[i,2],
            ctrl_slope=controller_slope[0,0,2],seed=seed[j],linear=z['linear'][i,2],
            soc=seed[j]-z['linear'][i,2],seed_dir=seed_to_direction[j],
            normed_dir=un[j],logit_grad=a[i,2],head_vjp_norm=a.norm(),
            local_share_before=un[j].square(),local_share_after=a[i,2].square()/a.square().sum(),
            ctrl_vjp_norm=b.norm(),wd_norm=wd.norm(),ws_norm=ws.norm(),
            full_elasticity=h_full[j]*g[j]/y[j],fixed_rms_elasticity=h_fixed[j]*g[j]/y[j],
            scale_mm=s*1000)
        row={key:float(v.detach() if torch.is_tensor(v) else v) for key,v in row.items()}
        traces.append(row)
        with torch.no_grad():
            for kind in ['self','remote','all']:
                for factor in (.5,1.,1.05,1.25,2.,4.):
                    test=g.clone()
                    if kind=='self':test[j]*=factor
                    elif kind=='remote':test[:,far]*=factor
                    else:test*=factor
                    if kind=='remote':assert torch.equal(test[:,nbr],g[:,nbr])
                    for fixed in [False,True]:
                        f,u,scale,y=physical(test,fixed)
                        pert.append(dict(k=k,kind=kind,m=factor,fixed=int(fixed),feature=float(f[j]),direction=float(u[j]),scale_mm=float(scale[0,0,2]*1e3),dz_mm=float(y[j]*1e3)))
    save('signal.csv',traces);save('perturb.csv',pert)
    print(traces[-1])
    print([a for a in pert if a['k']==15 and a['m']==2])
if __name__=='__main__':main()
