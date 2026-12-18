"""One-step, zero-moment diagnostics. No stored optimizer states at the two historical snapshots."""
from diag_trace import *
from training.nedo_fb import optim
from torch.nn.utils import parameters_to_vector,vector_to_parameters
from pathlib import Path
def measure(w,net):
    g=-w.force()
    q=local_units(w.context,torch.stack(w.contact_stiffness))
    inputs=dict(gradient=g,history=w.hist.clone(),q=q,pinned=w.mask,graph=w.graph)
    with torch.enable_grad():
        d,parts=net(**inputs,trace=True)
        grads=torch.autograd.grad(d,parts, d.detach()/d.detach().square().sum())
        return torch.cat([x.reshape(-1) for x in grads]),inputs,rms(d.detach())
@torch.no_grad()
def main():
    src,ini=sources()
    tag=lambda k:f'{arm}/run/weights_{k:06d}.pt'
    w,probe,net=build(tag(6000),src)
    alpha=torch.ones((),device='cuda')
    def reset(k):
        probe.prepare(k)
        w.prepare([0],[0])
    for j in range(2):
        reset(605);step(w,net,alpha,score=False);w.warm+=1
    f=make_replay(lambda:step(w,net,alpha,score=False))
    bases={}
    for k in (6000,400000):
        net.load_state_dict(torch.load(tag(k),map_location='cpu',weights_only=True)['network'])
        x,y=[],[]
        for i,fr in enumerate(range(605,1201,10)):
            reset(fr)
            v,inp,norm=measure(w,net)
            if i==30:
                ref=inp,norm
            x.append(v)
            if f()['ok']:y.append(measure(w,net)[0])
        X,Y=torch.stack(x),torch.stack(y)
        bases[k]=(X,Y,ref)
        print('sensitivity',arm,k,X.shape,Y.shape,flush=True)
    pairs=torch.load(f'diagnosis/{arm}_grads.pt',map_location='cpu',weights_only=True)
    print('pool',len(pairs),flush=True)
    results=[]
    for k in (6000,400000):
        net.load_state_dict(torch.load(tag(k),map_location='cpu',weights_only=True)['network'])
        X,Y,(ref,norm)=bases[k]
        origin=parameters_to_vector(net.parameters()).clone()
        Vsize=net.vector.weight.numel()
        for name,ck,t,b,r,u in pairs:
            if ck!=k:continue
            raw,unit=r.cuda(),u.cuda()
            record=dict(arm=arm,k=k,source=name,t=t,live=b)
            for method,grad in [('raw',raw),('unit',unit)]:
                for p,x,h in zip(net.parameters(),origin.split([p.numel() for p in net.parameters()]),grad.split([p.numel() for p in net.parameters()])):
                    p.copy_(x.view_as(p))
                    p.grad=h.view_as(p)
                opts=optim.build_optimizers(net,CONFIG)
                for obj in opts.values():
                    for group in obj.param_groups:group['lr']=optim.learning_rate(CONFIG,k)
                    obj.step()
                delta=parameters_to_vector(net.parameters())-origin
                proj=dot(origin[-Vsize:],grad[-Vsize:])
                f1=X@delta;f2=Y@delta
                actual=rms(net(**ref))/norm-1.
                record.update({method+'_'+s:float(v) for s,v in dict(proj=proj,delta=delta.norm(),dM=dot(raw,delta),dU=dot(unit,delta),dV=dot(origin[-Vsize:],delta[-Vsize:]),log1=f1.mean(),log2=f2.mean(),posit1=(f1>0).float().mean(),posit2=(f2>0).float().mean(),p905=f1[30],check905=actual).items()})
            results.append(record)
        save(f'diagnosis/{arm}_updates.csv',results)
        print(arm,k,'complete',flush=True)
if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction((4<<30)/torch.cuda.get_device_properties(0).total_memory)
    with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):main()
