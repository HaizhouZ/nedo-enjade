"""Long replay of the two diagnostics, without changing weights or any launchers."""
from cross_components import Mix
from cross_replay import *
@torch.no_grad()
def run_policy(mode):
    h,r=load('half'),load('raw')
    area,clip,probe,sample,w=init(h,'half')
    op=w.local.contacts[w.owners[0]]
    probe.prepare(601);w.prepare([0],[0])
    for m in [h,r]:
        w.net=m
        w.step(False)
        op.apply(op.g,op.eq_seed,3)
    w.warm=2
    base=capture(w,h)
    if mode=='mean5':head=capture(w,Mix(h,r,w,'H+Rz'))
    assert mode in ('mean5','more30')
    rows=[]
    initial=xy(clip.q[:w.n]);angle=np.zeros(5);start=time.monotonic()
    with open(out/('roll_'+mode+'.csv'),'w') as f:
        wr=csv.writer(f);wr.writerow(['frame','outer','angle','initial_z',*names])
        for k in range(601,1201):
            if k==601:probe.prepare(k)
            else:
                advance_recorded_frame(sample,k);sample.check['frame']=k
            w.prepare([0],[0] if k==601 else [])
            zbar=op.x[:w.n,2].mean().item()
            if mode=='mean5':
                rr=run(head,5)
                if rr[-1][0]:rr+=run(base,10)
            else:rr=run(base,30)
            if not rr[-1][0]:
                print('failed',k,len(rr));break
            trial=xy(w.backend.trials[0][:w.n].cpu().numpy())
            angle=np.unwrap(np.stack([angle,np.angle((trial*initial.conj()).sum(1))]),axis=0)[1]
            wr.writerow([k,len(rr),np.rad2deg(angle).mean(),zbar,*rr[-1]])
            sample.can_continue=w.commit([0])[0]
            if not sample.can_continue:print('commit failed',k);break
            if k%100==0:
                print(mode,k,round(np.rad2deg(angle).mean(),3),round(time.monotonic()-start,1),flush=True)
                f.flush()
if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction(10*2**30/torch.cuda.get_device_properties(0).total_memory)
    st=torch.cuda.Stream()
    with torch.cuda.stream(st),gpu.stream(gpu.Stream(handle=st.cuda_stream)):run_policy(sys.argv[1])
