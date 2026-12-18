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
    rows=[]
    for j in range(1,16):
        pre=state.force().clone()
        dx,hn=net(gradient=-pre,history=h,pinned=state.mask,graph=state.graph)
        trial=be.trials[0].clone()
        anchor=be.anchors[0].clone()
        base=pre.square().mean().sqrt().item()
        g=pre*(dx.norm()/pre.norm())
        torch.cuda.synchronize()
        area.park(False)
        row={'k':j,'pre':base,'dx_um':dx.square().mean().sqrt().item()*1e6,'cos':torch.nn.functional.cosine_similarity(dx.flatten(),pre.flatten(),dim=0).item()}
        for name,v in [('repeat',dx),('zero',dx*0),('quarter',dx*.25),('half',dx*.5),('double',dx*2),('neg_grad',g),('full',dx)]:
            pause_if_requested(torch.cuda.synchronize)
            if name!='repeat':area.park(True)
            assert torch.equal(pre,state.force()) and torch.equal(be.trials[0],trial) and torch.equal(be.anchors[0],anchor)
            delta=dx.new_zeros((1,len(be.trials[0]),3)).index_copy_(1,state.idx,v)
            be.step(delta,torch.ones(1,device='cuda',dtype=torch.bool),state.stage)
            post=state.force()
            assert state.valid(post).item()
            row[name]=post.square().mean().sqrt().item()
            if name=='zero':
                row['zero_trial_um']=(be.trials[0]-trial)[state.idx].abs().max().item()*1e6
                row['zero_anchor_um']=(be.anchors[0]-anchor)[state.idx].abs().max().item()*1e6
        for t,x in zip((h.last_gradient,h.last_update,h.log_scale),(hn.last_gradient,hn.last_update,hn.log_scale)):t.copy_(x)
        rows.append(row)
        print(j,*[round(row[k],6) for k in ('pre','zero','quarter','half','full','double','neg_grad','cos','zero_trial_um','zero_anchor_um')],flush=True)
        Path('warm/probe'+sys.argv[1]+'.json').write_text(json.dumps(rows))
if __name__=='__main__':
    with gpu.stream(gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):main()
