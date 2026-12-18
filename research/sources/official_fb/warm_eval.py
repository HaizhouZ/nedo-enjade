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
    native=[state.force(),state.backend.trials[0],state.backend.anchors[0],torch.from_dlpack(probe.world.velocity)]
    snapshot=[x.clone() for x in native]
    tensors=[h.last_gradient,h.last_update,h.log_scale]
    saved=[t.clone() for t in tensors]
    torch.cuda.synchronize()
    area.park(False)
    results={}
    for key in ['warm','cold','scale_only','history_only','repeat']:
        if key!='warm':area.park(True)
        for t,x in zip(tensors,saved):t.copy_(x)
        if key in ['cold','scale_only']:
            h.last_gradient.zero_();h.last_update.zero_()
        if key in ['cold','history_only']:h.log_scale.fill_(math.log(net.initial_scale))
        assert all(torch.equal(x,y) for x,y in zip([state.force()]+native[1:],snapshot))
        r=rollout(200)
        results[key]=r
        print(key,[r[i] for i in (0,1,5,15,30,50,100,200)],np.median(r[151:]),flush=True)
        Path('warm/results.json').write_text(json.dumps(dict(warmup=warmup,scale=saved[2].exp().flatten().tolist(),curves=results)))
    with open('warm/curves.csv','w') as f:
        writer=csv.writer(f);writer.writerow(['outer',*results]);writer.writerows((i,*v) for i,v in enumerate(zip(*results.values())))
if __name__=='__main__':
    with gpu.stream(gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):main()
