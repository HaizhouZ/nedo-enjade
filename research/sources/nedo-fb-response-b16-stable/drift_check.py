"""CPU-only readout decomposition on identical recorded signals. No optimization."""
from pathlib import Path
import json
import torch
import numpy as np
from training.nedo_fb.model import DualHead,normalized_features,free_rms
from training.nedo_fb.upstream.nn.network import MeshGraph
R=Path('corrected')
def network(label):
    if label.startswith("old"):
        path=Path('../nedo-fb-natural-schur-soc-500k/run')/f'weights_{int(label[3:]):06d}.pt'
    else:path=R/'run'/f'weights_{int(label[3:]):06d}.pt'
    m=DualHead().eval()
    m.load_state_dict(torch.load(path,weights_only=True,map_location='cpu')['network'])
    return m
def vecnorm(x):return x.flatten(1).norm(dim=1)
@torch.no_grad()
def measure():
    nets={s:network(s) for s in ('old500000','new50000','new250000','new500000')}
    stats={}
    for k,m in nets.items():
        stats[k]=dict(norm_projection=m.direction_head[-1].weight.norm().item(),
            norm_first=m.direction_head[0].weight.norm().item(),norm_gamma=m.output_norm.weight.norm().item(),
            norm_all=sum(w.square().sum().item() for w in m.parameters())**.5)
    out={}
    for source in ('mesh','plane'):
        d=torch.load(Path('../nedo-fb-official-response/data')/(source+'_frozen_states.pt'),map_location='cpu',weights_only=True)
        n=d['steps'].shape[1];b=4
        mask=d['mask']
        ids=[i for i,(_,t,_) in enumerate(d['meta']) if t!=1]
        edge=d['edges'];edge=torch.cat([edge,edge.flip(0)],1)
        graph=MeshGraph.build(torch.cat([edge+i*n for i in range(b)],1),b*n)
        for start in range(0,len(ids),b):
            g,prev,dx,log,seed=d['steps'][ids[start:start+b]].split(3,-1)
            features=normalized_features(g,prev,dx,free_rms(g,mask),log[:,:1].exp(),mask[None,:,None])
            hidden={};delta={}
            for k,m in nets.items():
                x=m.input_encoder(features.flatten(0,1))
                for block in m.blocks:x=block(x,graph)
                x=m.output_norm(x).reshape(b,n,96)
                h=m.direction_head[:-1](x); u=m.direction_head[-1](h)
                z=m.scale_head(x.mean(1,keepdim=True))
                s=(log[:,:1]+2*(z/2).tanh()-1).clamp_min(-20).exp()
                signal=seed*s
                signal=signal/vecnorm(signal)[:,None,None].clamp_min(1.e-30)
                delta[k]=signal*(1-u.tanh().square())
                hidden[k]=h
                v={'feature_rms':h.square().mean((1,2)).sqrt(),'raw_dir_peak':u.abs().amax((1,2)),'dlogit_norm':vecnorm(delta[k])}
                for name,signal_in in [('own',delta[k]),('same_old',delta['old500000'])]:
                    # Per-instance weight gradient. The latter uses the identical
                    # upstream logit cotangent from the archived model.
                    grad=signal_in.transpose(1,2)@h
                    v['grad_'+name]=vecnorm(grad)
                if k=='new500000':
                    v['grad_new_delta_old_h']=vecnorm(delta[k].transpose(1,2)@hidden['old500000'])
                for key,value in v.items():out.setdefault(k,{}).setdefault(key,[]).extend(value.tolist())
        print('checked',source,len(ids),flush=True)
    for k,d in out.items():
        stats[k].update({key:np.median(x) for key,x in d.items()})
        stats[k]['n']=len(d['feature_rms'])
        assert stats[k]['n']==360
    print(json.dumps(stats,indent=1))
    (R/'drift_check.json').write_text(json.dumps(stats,indent=2,allow_nan=False))
if __name__=='__main__':
    torch.set_num_threads(6)
    measure()
    assert not torch.cuda.is_initialized()
