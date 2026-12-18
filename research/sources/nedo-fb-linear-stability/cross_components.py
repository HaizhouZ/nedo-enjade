"""Paired causal interventions. Preserve all contact and solver state; no checkpoint edits."""
from cross_replay import *
class Mix(torch.nn.Module):
    def __init__(self,h,r,w,variant):
        super().__init__()
        self.h,self.r,self.variant=h,r,variant
        self.mass=w.local.contacts[w.owners[0]].free.mass[:w.n,0].clone()
        self.mass/=self.mass.sum()
        self.z=torch.tensor([0.,0.,1.],device='cuda').view(1,1,3)
    def forward(self,**kw):
        h=self.h(**kw)
        r=self.r(**kw)
        v=self.variant
        use_raw=v=='R-Hz'
        self.src=self.r if use_raw else self.h
        self.next_scale=self.src.next_scale
        self.scale_ok=self.src.scale_ok
        # Mass-weighted vertical mean, independent of hidden factorizations.
        shift=(((r-h)[0,:,2]*self.mass).sum())*self.z
        if v=='H+Rz':return h+shift
        if v=='R-Hz':return r-shift
        raise KeyError(v)
    def commit(self,*args):return self.src.commit(*args)
@torch.no_grad()
def main2():
    h,r=load('half'),load('raw')
    area,clip,probe,sample,w=init(h,'half')
    o=w.owners[0];op=w.local.contacts[o]
    probe.prepare(601);w.prepare([0],[0])
    for m in [h,r]:
        w.net=m
        w.step(False)
        op.apply(op.g,op.eq_seed,3)
    w.warm=2
    models={'H':h,'R':r,**{v:Mix(h,r,w,v) for v in ('H+Rz','R-Hz')}}
    graphs={a:capture(w,m) for a,m in models.items()}
    snap=Snapshot(area,w)
    save=open(out/'parts.csv','w');wr=csv.writer(save)
    wr.writerow(['src','frame','variant','dst','outer',*names])
    start=time.monotonic()
    def record(k,v,rs):wr.writerows(['half',k,v,'half',i+1,*row] for i,row in enumerate(rs))
    schemes={'half50':[('H',50)],'raw15':[('R',15)],'raw_first5':[('R',5),('H',10)],'raw_last5':[('H',10),('R',5)],
        'half_swap_z':[('H+Rz',5),('H',10)],'raw_swap_z':[('R-Hz',5),('H',10)]}
    for k in range(601,1201):
        if k==601:probe.prepare(k)
        else:
            advance_recorded_frame(sample,k);sample.check['frame']=k
        w.prepare([0],[0] if k==601 else [])
        if k%10==5:
            snap.transfer(False)
            h0=w.hist.clone();r0=op.rhs.clone();b0=w.rhs[0].clone();x0=op.x.clone()
            for variant,schedule in schemes.items():
                snap.transfer(True)
                assert all(torch.equal(v,z) for v,z in [(w.hist,h0),(op.rhs,r0),(w.rhs[0],b0),(op.x,x0)])
                rows=[]
                for sg,n in schedule:
                    rows+=run(graphs[sg],n)
                    if not rows[-1][0]:break
                record(k,variant,rows)
            snap.transfer(True)
            save.flush()
        rs=run(graphs['H'],15)
        assert rs[-1][0],(k,len(rs))
        if k%10==5:record(k,'repeat',rs)
        sample.can_continue=w.commit([0])[0]
        assert sample.can_continue
        if k%100==0 or k==605:print(k,round(time.monotonic()-start,2),flush=True)
    save.close()
if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction(10*2**30/torch.cuda.get_device_properties(0).total_memory)
    st=torch.cuda.Stream()
    with torch.cuda.stream(st),gpu.stream(gpu.Stream(handle=st.cuda_stream)):main2()
