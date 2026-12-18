"""Conditional Gaussian energy on actual line-searched PCG trial increments."""
import torch,math
from fb import exact_step,History,SymmetricTritonGraph,pause_if_requested
def fit(state,states,path):
    # Four fixed train frames and four interleaved unseen frames.
    net=state.net
    b=4
    n=state.n
    e=torch.cat([state.edges,state.edges.flip(0)],1)
    graph=SymmetricTritonGraph.build(torch.cat([e+i*n for i in range(b)],1),b*n)
    samples=torch.stack(states).reshape(2,b,15,3,n,3).transpose(1,2).contiguous()
    assert torch.isfinite(samples).all()
    torch.save(samples.cpu(),path/'teacher.pt')
    opt=torch.optim.AdamW(net.parameters(),lr=1.e-4,weight_decay=0.,capturable=True,fused=True)
    buf=torch.empty_like(samples[0,0])
    scale=state.hist.log_scale.expand(b,-1,-1).clone()
    def predict():
        g,prev,d=buf.unbind(1)
        update,h=exact_step(net,g,History(prev,d,scale.clone()),state.mask,graph)
        return update,h.log_scale
    target=torch.empty_like(buf[:,0])
    def load(which,j):
        buf.copy_(samples[which,j])
        if j==0:scale.fill_(math.log(net.initial_scale))
        target.copy_(truth[which,j])
    truth=torch.stack(state.pcg_targets).reshape(2,b,15,n,3).transpose(1,2).contiguous()
    torch.save(truth.cpu(),path/'target.pt')
    assert torch.isfinite(truth).all()
    @torch.no_grad()
    def report(step):
        for i in range(2):
            results=[]
            for j in range(15):
                load(i,j)
                d,s=predict()
                scale.copy_(s)
                results.append(torch.stack([(d-target).square().mean(),target.square().mean(),(d*target).sum(),d.square().sum(),target.square().sum()]))
            a=torch.stack(results).double()
            z=a.sum(0)
            print('fit',step,['train','held'][i],'rmse_um',1e6*(z[0]/15).sqrt().item(),'teacher_um',1e6*(z[1]/15).sqrt().item(),'cos',(z[2]/(z[3]*z[4]).sqrt()).item(),'early_late_um',((a[[0,4,14],0]).sqrt()*1e6).tolist(),flush=True)
    def train():
        opt.zero_grad(set_to_none=True)
        d,s=predict()
        loss=.5*((d-target)*1.e5).square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        scale.copy_(s.detach())
    report(0)
    with torch.enable_grad():
        for j in range(15):
            load(0,j);train()
        graph_train=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph_train,stream=torch.cuda.current_stream()):train()
        for it in range(1,200):
            pause_if_requested(torch.cuda.synchronize)
            for j in range(15):
                load(0,j);graph_train.replay()
            if it in (19,99,199):report((it+1)*15)
    torch.save({'network':net.state_dict()},path/'fit.pt')
