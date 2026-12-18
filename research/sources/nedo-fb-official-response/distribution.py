"""Measure fixed-history response and VJP on archived trial trajectories, one peak DOF per frame."""
import numpy as np,torch,os,csv,math
from pathlib import Path
import fb
import nedo.nn.network as nn
from nedo.state import History
from triton_graph import SymmetricTritonGraph
from normalize import features
from temperatures import install
out=Path(os.environ['OUT'])
@torch.no_grad()
def main():
    ref=torch.load('../weights_500000.pt',map_location='cpu',weights_only=True)['network']
    net=nn.LearnedOptimizer().cuda().eval()
    rows=[]
    for mode in ['mesh','plane']:
        z=torch.load(out/'data'/f'{mode}_frozen_states.pt',map_location='cpu',weights_only=True)
        t=z['steps'];N=t.size(1)
        mask=z['mask'].cuda();e=z['edges'].cuda()
        e=torch.cat((e,e.flip(0)),1)
        B=8
        graph=SymmetricTritonGraph.build(torch.cat([e+j*N for j in range(B)],1),N*B)
        for K,D,R in [(0,1,0),(6,1,0),(0,1.5,0),(6,1.5,0),(6,1.5,16),(8,1.5,0),(4,1.5,0),(6,1.375,0),(6,2.,0)]:
            install(net,ref,D,D)
            for off in range(0,len(t),B):
                x=t[off:off+B].cuda()
                g,h0,p,s,seed=x.split(3,-1)
                h=History(h0,p,s[:,:1,:]+math.log(D))
                block=g.abs().flatten(1).argmax(1)
                idx=torch.arange(B,device='cuda')
                i=(idx,block//3,block%3)
                far=torch.ones((B,N),dtype=torch.int32,device='cuda')
                far[idx,block//3]=False
                adj=far[:,e[0]]
                far.scatter_reduce_(1,e[1].expand(B,-1),adj,reduce='amin')
                far=far.bool()
                drive=g.clone();drive[i]*=2
                remote=torch.where(far[:,:,None],2*g,g)
                rho=nn.free_rms(g,mask)
                def obs(G,r):
                    feat=features(G,h,mask[None,:,None],r,h.log_scale.exp(),K,.5,R) if K else nn.feature_channels(G,h,mask[None,:,None],r,h.log_scale.exp())
                    x,d=net.encode(feat.flatten(0,1),graph)
                    d=d.view_as(g)
                    c=net.scale_controller(x.view(B,N,-1).mean(1,keepdim=True))
                    l=(h.log_scale+c).clamp_min(nn.MIN_LOG_SCALE)
                    return feat,d,l.exp(),d*l.exp(),1-((c+1)/2).square()
                f,u,S,y,cs=obs(g,rho)
                f2,u2,S2,y2,_=obs(drive,nn.free_rms(drive,mask))
                ff,uf,Sf,yf,_=obs(drive,rho)
                fr,ur,Sr,yr,_=obs(remote,nn.free_rms(remote,mask))
                norm=lambda a:a.flatten(1).norm(dim=1)
                dgrad=seed*S
                vgrad=(1-u.square())*dgrad
                spe=(seed*y).sum(1,keepdim=True)
                xx=1-u.square()
                q=torch.stack([g[i].abs()/rho[:,0,0],f[i].abs(),(f2[i]-f[i]).abs(),(ff[i]-f[i]).abs(),
                     xx[i],(u2[i]-u[i]).abs(),(uf[i]-u[i]).abs(),(ur[i]-u[i]).abs(),
                     ((y2[i]-y[i])*g[i].sign())*1e6,(yf[i]-y[i]).abs()*1e6,
                     norm(vgrad)/norm(dgrad).clamp_min(1e-20),
                     norm(spe*cs)/norm(spe).clamp_min(1e-20),
                     norm(dgrad*(xx<.02)).square()/norm(dgrad).square().clamp_min(1e-30),
                     norm(g*((1-(f[...,:3]/10).square())<.02)).square()/norm(g).square().clamp_min(1e-30),
                     norm((fr[...,:3]-f[...,:3])*(~far[:,:,None]))/norm(f[...,:3]*(~far[:,:,None])).clamp_min(1e-20),
                     g[i].abs(),seed[i],u[i],y[i]*1e6,S[idx,0,block%3]*1e6],1)
                for b,row in enumerate(q.cpu().tolist()):
                    fr0,t0,al=z['meta'][off+b]
                    labels="peak_rms peak_f local_f fixed_f slope dir_change fixed_dir_change remote_dir_change neg_move fixed_move vjp_direction vjp_scale grad_sat_mass input_sat_mass remote_feature_change abs_g seed direction um step_scale".split()
                    rows.append(dict(scene=mode,K=K,D=D,R=R,frame=fr0,t=t0,alpha=al,**dict(zip(labels,row))))
    with open(out/'data/aggregate.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
