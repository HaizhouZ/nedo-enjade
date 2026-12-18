"""Branch a continuous sphere replay in-place. No training or line search."""
import csv,sys,math,time,os,hashlib,json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from training.nedo_fb import fb,arena
from training.nedo_fb.rotate import Sphere,ShellMaterial,Physics,Probe,AcceptedSample,advance_recorded_frame,xy
from training.nedo_fb.model import LinearAblation
from training.nedo_fb.scale_memory import NativeDual
from training.nedo_fb.protocol import config
from training.nedo_fb.validate import no_assembly
from sphere60 import ResetSphere,ref,source
gpu=fb.gpu
out=Path('cross')
def load(tag):
    if tag=='raw':
        f=ref.parent/'weights_500000.pt'
        assert hashlib.sha256(f.read_bytes()).hexdigest()=='dd1160219532f39bc77e55ca3f90bae24718b39e58dc1018f86235d608b5e493'
        model=NativeDual(config('native'))
    else:
        f=Path('jobs')/tag/'run/weights_500000.pt'
        model=LinearAblation(config(tag))
    ck=torch.load(f,weights_only=True,map_location='cpu')
    if tag!='raw':assert ck['step']==500000
    model.load_state_dict(ck['network'],strict=True)
    return model.cuda().eval()
def init(net,mode):
    area=arena.Area()
    clip=ResetSphere(ref,600) if mode=='pcg' else Sphere(ref,600)
    if mode=='pcg':clip.traj=np.load('../contact3/rollout/PCG5x8_settled.npz')['q']
    D=.003*1.1/50
    mat=ShellMaterial(thickness=.001,young=52000.,density=400.,bending_modulus=D)
    p=Physics(300.,.001,.0005,.0001,.0005,52000.,400.,D*12*(1-.3**2)/(52000.*.001**3),.6,100.)
    with area:
        probe=Probe(clip,300,p.margin,gap=p.gap,fb_width=p.fb_width,material=mat,stiffness=p.stiffness,friction=p.friction,check_assembly=False,hybrid_dat='auto',cold_reseed=True,quadratic=True)
        clip.materials={i:dict(young=52000.,thickness=.001) for i in range(5)}
        sample=AcceptedSample('rotation',p,{'frame':601},probe)
        w=fb.WorldBatch([sample],net,1)
    o=w.owners[0]
    assert o.linesearch is None and w.memory is None
    if not net.training:o.pcg.initialize=o.assembly.call_prefix=o.assembly.call_material=no_assembly
    return area,clip,probe,sample,w
class Snapshot:
    def __init__(self,area,w):
        size=(16<<30)-area.left
        assert 0<size<4<<30
        self.saved=[(a,torch.empty(n,device='cuda',dtype=torch.uint8)) for a,n in [(arena.chunks[0].address,size)]+area.saved if n]
        op=w.local.contacts[w.owners[0]]
        self.tensors=[(v,torch.empty_like(v)) for v in [w.hist,*w.rhs,op.B,op.old,op.old_n,op.keys,op.pb,op.po,op.live,op.rhs,op.g,op.stiff,op.eq_seed,op.metric,op.free.r,*w.backend.enabled]]
        print('saved MB',round((sum(v.numel() for a,v in self.saved)+sum(t.numel()*t.element_size() for t,v in self.tensors))/1e6),flush=True)
    def transfer(self,restore):
        st=torch.cuda.current_stream().cuda_stream
        for a,b in self.saved:
            src,dst=(b.data_ptr(),a) if restore else (a,b.data_ptr())
            gpu._cuda(arena.c.cudaMemcpyAsync,dst,src,b.numel(),arena.c.cudaMemcpyKind.cudaMemcpyDeviceToDevice,st)
        for v,b in self.tensors:
            if restore:v.copy_(b)
            else:b.copy_(v)
names='ok geometry pre_force pre_net pre_schur pre_snet force net schur snet soc dx dot_gd fx fy fz dx0 dy0 dz0 sx sy sz ux uy uz dsx dsy dsz mass_dz bulk_z contact_z'.split()+[f'L{i}{a}' for i in range(5) for a in 'xyz']
def capture(w,net):
    op=w.local.contacts[w.owners[0]]
    w.net=net
    g=torch.cuda.CUDAGraph()
    rms=lambda t:torch.linalg.vector_norm(t)/math.sqrt(w.n)
    def stat_pre():
        r=op.rhs[:w.n];b=w.rhs[0][:w.n]
        return torch.stack([rms(r),r.sum(0).norm(),rms(b),b.sum(0).norm()])
    with gpu._suspend_capture_gc(),torch.cuda.graph(g,stream=torch.cuda.current_stream()):
        pre=stat_pre()
        scale=torch.where(w.hist[0,0,9]>0,w.hist[0,0,6:9],math.log(.0001))
        w.step(False)
        op.apply(op.g,op.eq_seed,3)
        post=stat_pre()
        r=op.rhs[:w.n]; d=w.hist[0,:,3:6];logs=w.hist[0,0,6:9]
        inertia_dz=(d[:,2]*op.free.mass[:w.n,0]).sum()/op.free.dt.square()
        bulk=-op.free.r[:w.n,2].sum().reshape(1)
        rec=torch.cat([w.result[:1],w.result[-1:],pre,post,op.metric.sum().reshape(1),w.moved,w.slope,
            r.sum(0),d.mean(0),logs.exp(),(d/logs.exp()).mean(0),logs-scale,inertia_dz,bulk,r[:,2].sum().reshape(1)-bulk,
            r.reshape(5,-1,3).sum(1).flatten()])
    assert rec.numel()==len(names)
    return g,rec
def history(w,mode):
    if mode=='zero':w.hist.zero_()
    elif mode=='only_s':w.hist[...,:6].zero_()
    elif mode=='no_s':w.hist[...,6:9].fill_(math.log(1e-4))
    elif mode=='no_g':w.hist[...,:3].zero_()
    elif mode=='no_d':w.hist[...,3:6].zero_()
    elif mode=='full':pass
    else:raise KeyError(mode)
def run(g,t):
    graph,rec=g
    rs=[]
    for i in range(t):
        graph.replay()
        row=rec.tolist()
        rs.append(row)
        if not row[0]:break
    return rs
@torch.no_grad()
def main(tag,mode='full',count=600):
    nets={a:load(a) for a in ('raw','half')}
    first=605 if tag=='pcg' else 601
    area,clip,probe,sample,w=init(nets['raw'] if tag=='pcg' else nets[tag],tag)
    o=w.owners[0];op=w.local.contacts[o]
    probe.prepare(first);w.prepare([0],[0])
    for m in nets.values():
        w.net=m
        w.step(False)
        op.apply(op.g,op.eq_seed,3)
    w.warm=2
    graphs={a:capture(w,m) for a,m in nets.items()}
    snap=Snapshot(area,w)
    fn=out/(tag+'_'+mode)
    save=open(fn.with_suffix('.csv'),'w')
    wr=csv.writer(save);wr.writerow(['src','frame','variant','dst','outer',*names])
    def record(k,variant,dst,rs):
        wr.writerows([tag,k,variant,dst,i+1,*r] for i,r in enumerate(rs))
    frames=list(range(605,1201,10)) if tag=='pcg' else list(range(601,1201))
    t0=time.monotonic()
    angle=np.zeros(5)
    initial=xy(clip.q[:w.n])
    ini=np.load(source)['initial']
    eps=[]; qv=[]
    for j,k in enumerate(frames[:count]):
        if tag=='pcg' or k==601:probe.prepare(k)
        else:
            advance_recorded_frame(sample,k);sample.check['frame']=k
        w.prepare([0],[0] if tag=='pcg' or k==601 else [])
        if tag=='pcg':
            err=np.max(np.abs(ini[j]-w.backend.trials[0][:w.n].cpu().numpy()))
            assert err<1e-6,err
        if tag=='pcg' or (k%10==5 and mode=='full'):
            snap.transfer(False)
            h0=w.hist.clone();r0=op.rhs.clone();b0=w.rhs[0].clone();x0=op.x.clone()
            if tag!='pcg':
                qv.append([k,torch.from_dlpack(probe.world.position_data).cpu().numpy().copy(),torch.from_dlpack(probe.world.velocity).cpu().numpy().copy(),h0.cpu().numpy()[0],r0[:w.n].cpu().numpy(),b0[:w.n].cpu().numpy(),x0[:w.n].cpu().numpy()])
            arms=[(a,'full') for a in nets] if tag=='pcg' else [(a,b) for a in nets for b in ('full','zero')]+[(tag,b) for b in ('only_s','no_s','no_d','no_g')]
            for dst,variant in arms:
                snap.transfer(True)
                assert all(torch.equal(v,z) for v,z in [(w.hist,h0),(op.rhs,r0),(w.rhs[0],b0),(op.x,x0)])
                history(w,variant)
                rs=run(graphs[dst],15)
                record(k,variant,dst,rs)
                if tag==dst and variant=='full':dup=rs
            snap.transfer(True)
            if tag=='pcg':
                save.flush()
                continue
        if mode!='full':history(w,mode)
        rs=run(graphs[tag],15)
        record(k,'trajectory',tag,rs)
        if not rs[-1][0]:
            print('failed',k,len(rs));break
        if k%10==5 and mode=='full':
            eps.append([k,*np.abs(np.array(rs)-np.array(dup)).max(0)])
            save.flush()
        if k%100==0 or k in (601,605):
            print(tag,k,'net',rs[-1][7],'rms',rs[-1][6],'secs',round(time.monotonic()-t0,2),flush=True)
        trial=xy(w.backend.trials[0][:w.n].cpu().numpy())
        phase=np.angle((trial*initial.conj()).sum(1))
        angle=np.unwrap(np.stack([angle,phase]),axis=0)[1]
        sample.can_continue=w.commit([0])[0]
        if not sample.can_continue:
            print('commit failed',k);break
    save.close()
    print(tag,mode,k,'angle',np.rad2deg(angle).mean(), 'seconds',time.monotonic()-t0,flush=True)
    if eps:
        np.savetxt(fn.with_suffix('.diff'),eps,header='frame '+' '.join(names))
        print('repeat median & max diffs (force/net)',np.percentile(np.array(eps)[:,[7,8]],[50,100],axis=0))
        np.savez(fn.with_suffix('.npz'),**{key:np.stack(v) for key,v in zip(('frames','q','v','hist','r','b','x'),zip(*qv))})
if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction(10*2**30/torch.cuda.get_device_properties(0).total_memory)
    st=torch.cuda.Stream()
    with torch.cuda.stream(st),gpu.stream(gpu.Stream(handle=st.cuda_stream)):main(sys.argv[1],sys.argv[2],int(sys.argv[3]) if len(sys.argv)>3 else 600)
