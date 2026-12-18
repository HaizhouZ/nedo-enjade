"""Paired local and distant force probes on the original frozen 60 x 3 states.
Neither trajectory nor parameters are changed. Direct sensitivity freezes the effective RMS.
"""
import torch,sys,json,csv,math
import numpy as np
from pathlib import Path
from training.nedo_fb.model import load_eval,DualHead,tails
from training.nedo_fb.upstream.nn.network import free_rms,soft_clip
from training.nedo_fb.triton_graph import SymmetricTritonGraph
root=Path('../nedo-fb-official-response/data')
@torch.no_grad()
def check(net,tag):
    legacy=tag=='old'
    dest=Path('corrected/response')
    dest.mkdir(parents=True,exist_ok=True)
    result={}
    allrows=[]
    for scene in ('mesh','plane'):
        data=torch.load(root/f'{scene}_frozen_states.pt',map_location='cpu',weights_only=True)
        n=data['steps'].size(1); b=8
        edges=data['edges'].cuda()
        e=torch.cat([edges,edges.flip(0)],dim=1)
        graph=SymmetricTritonGraph.build(torch.cat([e+n*j for j in range(b)],1),b*n)
        pin=data['mask'].cuda()
        mask=pin[None,:,None]
        count=3*(~pin).sum()
        for start in range(0,len(data['meta']),b):
            g,prev,last,logs,_=data['steps'][start:start+b].cuda().split(3,-1)
            h=torch.cat([g*0+prev,last,logs,torch.ones_like(last[...,:1])],-1)
            real=net(gradient=g,history=h,pinned=pin,graph=graph)
            idx=torch.arange(b,device='cuda')
            peak=g.abs().flatten(1).argmax(1)
            I=(idx,peak//3,peak%3)
            near=torch.zeros_like(g[...,0],dtype=torch.int32)
            near[idx,peak//3]=1
            near.scatter_reduce_(1,e[1].expand(b,-1),near[:,e[0]],reduce='amax')
            size=g.norm(dim=2).masked_fill(near.bool()|pin[None,:],torch.nan)
            i=size.nanmedian(1).indices
            J=(idx,i,g[idx,i].abs().argmax(1))
            assert not near[idx,i].any() and (g[J]!=0).all()
            share=g[I].square()/g.square().sum((1,2))
            def base(a):
                if legacy:return free_rms(a,pin)
                r2=free_rms(a,pin).square()
                rest=r2-a.abs().amax((1,2),keepdim=True).square()/count
                return torch.minimum(r2,torch.maximum(r2/16,rest/.75)).sqrt()
            fixed=base(g)
            def run(peak,ordinary=1.,freeze=False):
                a=g.clone()
                a[I]*=peak
                a[J]*=ordinary
                r=fixed if freeze else base(a)
                pair=(.5*(a.square().sum(-1,keepdim=True)+prev.square().sum(-1,keepdim=True))).sqrt()
                den=torch.maximum(r,.5*(r+pair/6.)).clamp_min(torch.finfo(g.dtype).tiny)
                if legacy:den=r
                past=den
                if net.protect_current:
                    den=torch.minimum(den,torch.maximum(r,.5*(r+a.norm(dim=2,keepdim=True)/6.))).clamp_min(torch.finfo(a.dtype).tiny)
                if net.separate_local:
                    den=torch.maximum(r,.5*(r+a.norm(dim=2,keepdim=True)/6.)).clamp_min(torch.finfo(g.dtype).tiny)
                    past=torch.maximum(r,.5*(r+prev.norm(dim=2,keepdim=True)/6.)).clamp_min(torch.finfo(g.dtype).tiny)
                f=torch.cat([soft_clip(a/den),soft_clip(prev/past),soft_clip(last/logs.exp())],-1)
                x=net.input_encoder(f.flatten(0,1))
                for layer in net.blocks:x=layer(x,graph)
                x=net.output_norm(x)
                u=net.direction_head(x).reshape(b,n,3)
                sign=tails.unit_direction(u) if net.unit_calibration else tails.direction(u) if net.tail_calibration else u.tanh()
                z=net.scale_head(x.reshape(b,n,-1).mean(1,keepdim=True))
                empty=(prev==0).all((1,2),keepdim=True)&(last==0).all((1,2),keepdim=True)
                c=math.log(3.)
                if not legacy:z=torch.where(empty,(z-c)/3.+c,z)
                ctrl=tails.scale(z/2.) if net.tail_calibration else (z/2.).tanh()
                lg=logs[:,:1]+(2.*ctrl-1.)
                y=lg.clamp_min(-20.).exp()*sign
                if peak==ordinary==1:
                    torch.testing.assert_close(y,real,atol=2.e-8,rtol=1.e-4)
                ds=tails.unit_slope(u[I]) if net.unit_calibration else tails.direction_slope(u[I]) if net.tail_calibration else 1-u[I].tanh().square()
                cs=tails.scale_slope(z/2.) if net.tail_calibration else 1.-(z/2.).tanh().square()
                return y[I],y[J],f[I],ds,(cs/(1. if legacy else torch.where(empty,3.,1.))).amin((1,2)),(lg<=-20.).sum((1,2))
            y,d,f,slope,ctrl,floor=run(1.)
            yf,_,ff,*_=run(2.,freeze=True)
            yd,dd,*_=run(2.)
            weak=(run(1.,1.25)[1]-run(1.,.75)[1]).abs()
            remote=(run(2.,1.25)[1]-run(2.,.75)[1]).abs()
            vals=torch.stack([share,(ff-f).abs(),(yf-y).abs()*1e6,(yd-y)*g[I].sign()*1e6,
                 slope,ctrl,floor,weak*1e6,remote*1e6,(dd-d).abs()*1e6],1)
            assert vals.isfinite().all()
            for l,line in enumerate(vals.cpu().tolist()):
                frame,t,_=data['meta'][start+l]
                allrows.append(dict(scene=scene,frame=frame,t=t,**dict(zip('share fixed_df fixed_um signed_um slope min_controller_slope scale_floor weak_um remote_weak_um drift_um'.split(),line))))
        v=[x for x in allrows if x['scene']==scene and x['t']!=1]
        cold=[x for x in allrows if x['scene']==scene and x['t']==1]
        assert len(v)==180 and len(cold)==60
        weak=[x for x in v if x['share']>=.25]
        result[scene]=dict(N=len(v),fixed_zero=sum(x['fixed_um']==0 for x in v),
            fixed_median_um=np.median([x['fixed_um'] for x in v]),
            negative_direction=sum(x['signed_um']<0 for x in v),
            min_direction_slope=min(x['slope'] for x in v),weak_count=len(weak),
            retention=np.median([x['remote_weak_um']/x['weak_um'] for x in weak if x['weak_um']>0]),
            zero_weak=sum(x['weak_um']==0 for x in weak),
            drift_um=np.median([x['drift_um'] for x in weak]),
            cold_controller_low=sum(x['min_controller_slope']<1e-4 for x in cold),
            warm_controller_low=sum(x['min_controller_slope']<1e-4 for x in v),
            at_scale_floor=sum(x['scale_floor'] for x in v))
    with (dest/f'{tag}.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=allrows[0]);writer.writeheader();writer.writerows(allrows)
    (dest/f'{tag}.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(tag,result,flush=True)
if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction((4<<30)/torch.cuda.get_device_properties(0).total_memory)
    for f in sys.argv[1:]:
        if f=='old':
            from matched import read
            check(read('old')[0],'old')
        elif f=='reference':
            x=DualHead().cuda().eval()
            x.load_state_dict(torch.load('../nedo-fb-natural-schur-soc-500k/run/weights_500000.pt',weights_only=True,map_location='cpu')['network'])
            check(x,'reference')
        else:
            net,k=load_eval(Path(f))
            check(net,f'{k:06d}')
