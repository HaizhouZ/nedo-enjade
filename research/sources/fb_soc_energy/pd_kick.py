import csv
import torch
import numpy as np
from pd_load_probe import out, clip, x, n, view, forces, pause_if_requested

def evaluate_correction(state,probe,body,saved):
    o=probe.owner
    op=state.local.contacts[o]
    line=state.search
    kick=torch.zeros_like(op.x)[None]
    factor=kick.new_ones(())
    state.search=lambda proposal:line(proposal)*factor+kick
    def step():state.step(False)
    def reset(k):
        X=np.concatenate([saved[k-2],body[k-1]])
        Y=np.concatenate([saved[k-3],body[k-2]])
        clip.state=X,(X-Y)*300,np.concatenate([x,body[k]])
        probe.prepare(k)
        state.prepare([0],[0])
    reset(685)
    step();step()
    graph=torch.cuda.CUDAGraph()
    from evaluate import gpu
    with gpu._suspend_capture_gc(),torch.cuda.graph(graph,stream=torch.cuda.current_stream()):step()
    pd_weights={k:v.clone() for k,v in state.net.state_dict().items()}
    previous=torch.load('train/weights_500000.pt',map_location='cuda',weights_only=True)['network']
    with (out/'kick.csv').open('w',buffering=1) as file:
        wr=csv.writer(file)
        wr.writerow('frame condition before_rms_N after_rms_N load_N net_z_N objective predicted_dloss_per_up_m pretrial_diff_um'.split())
        for k in [685,905,995]:
            ref=None
            for label,scale,up in [('base',1,0),('zero',0,0),('half',.5,0),('double',2,0),('up_1um',1,1),('down_1um',1,-1),('previous_model',1,0),('base_repeat',1,0)]:
                pause_if_requested(torch.cuda.synchronize)
                kick.zero_();factor.fill_(1)
                state.net.load_state_dict(pd_weights)
                reset(k)
                for _ in range(14):graph.replay()
                before=op.x.clone()
                if ref is None:ref=before
                rms=op.rhs[:n].double().norm()/n**.5
                if label=='previous_model':state.net.load_state_dict(previous)
                factor.fill_(scale);kick[0,:n,2].fill_(up*1e-6)
                graph.replay()
                assert state.result[0] and not view(o.integration.status)[0,2]
                q,g,_,_,_,_=state.local.score(state,state.force())
                _,vals=forces(o,op.x,op.free)
                wr.writerow([k,label,float(rms),float(vals[2]),float(vals[0]),float(vals[4]),float(q),float(g[0,:,2].double().sum()),float((before-ref).abs().max())*1e6])
            print('kick',k,flush=True)
