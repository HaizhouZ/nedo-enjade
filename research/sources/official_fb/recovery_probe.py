from evaluate import *
from fb import Area
from sphere import target,n,body
from fixed_sampler import advance_recorded_frame
import math,csv
class Targets:
    def __getitem__(self,i):return target(i+1)
@torch.no_grad()
def main():
    a=np.load('warm/710.npz')
    clip.state=a['q'],a['v'],a['y']
    clip.targets=Targets()
    net=LearnedOptimizer().cuda().eval()
    net.load_state_dict(torch.load('train/weights_500000.pt',map_location='cpu',weights_only=True)['network'])
    area=Area()
    with area:
        probe=Probe(clip,300,p.margin,gap=p.gap,fb_width=p.fb_width,material=ShellMaterial(thickness=th,young=E,density=400.,bending_modulus=D),stiffness=p.stiffness,friction=p.friction,check_assembly=False,hybrid_dat='auto',cold_reseed=True,quadratic=False)
        s=AcceptedSample('sphere',p,probe(710,check_contacts=False),probe)
        assert not s.check['status']
        state=WorldBatch([s],net,1)
    h=state.hist
    def rollout(num):
        r=[state.force().square().mean().sqrt().item()]
        for i in range(num):
            pause_if_requested(torch.cuda.synchronize)
            ok,fin,post,pre=state.run([0],train=False)
            assert ok[0] and np.isfinite(post[0]),(i,probe.owner.integration.status.numpy(),post)
            assert pre[0]==r[-1]
            r.extend(post)
        return r
    warmup=[]
    for k in range(710,721):
        if k>710:
            advance_recorded_frame(s,k)
            s.check['frame']=k
        state.prepare([0],[])
        if k==720:break
        r=rollout(15)
        s.can_continue=state.commit([0])[0]
        assert s.can_continue
        err=np.abs(probe.world.positions()[n:]-body[k+1]).max()
        print(k,r[0],r[-1],float(err),h.log_scale.exp().flatten().tolist(),flush=True)
        warmup.append(r)
    be=state.backend
    o=s.owner;hist=o.contact.history
    def snap():
        count=int(o.integration.status[0,1].item())
        ids=torch.from_dlpack(hist.rows)[0,:count].long()
        ids=ids[ids>=0].unique()
        def get(x):return torch.from_dlpack(x)[0].index_select(0,ids).cpu().numpy()
        def getT(x):return torch.from_dlpack(x)[0].index_select(1,ids).T.cpu().numpy()
        return dict(keys=getT(hist.keys),data=getT(hist.data),state=get(hist.state),inp=get(o.assembly.contact_inputs),c=get(o.contact.compliance),x=be.trials[0].cpu().numpy().copy())
    for j in range(1,16):
        pause_if_requested(torch.cuda.synchronize)
        if j in (1,3,6,10,15):
            f=state.force()
            dx,hn=net(gradient=-f,history=h,pinned=state.mask,graph=state.graph)
            torch.cuda.synchronize();area.park(False)
            for label,scale in [('pre',None),('minus',.99),('plus',1.01),('post',1.)]:
                if scale is not None:
                    area.park(True)
                    delta=dx.new_zeros((1,len(be.trials[0]),3)).index_copy_(1,state.idx,dx*scale)
                    be.step(delta,torch.ones(1,device='cuda',dtype=torch.bool),state.stage)
                    assert state.valid(state.force()).item()
                info=snap()
                np.savez('recovery/%d_%s.npz'%(j,label),**info)
                if j==1:print(label,{k:v.shape for k,v in info.items()})
            for t,x in zip((h.last_gradient,h.last_update,h.log_scale),(hn.last_gradient,hn.last_update,hn.log_scale)):t.copy_(x)
        else:rollout(1)
if __name__=='__main__':
    with gpu.stream(gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):main()
