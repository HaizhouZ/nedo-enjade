"""Paired inference-only removal of the learned absolute gradient input, same 60 trial states."""
from pathlib import Path
import sys,torch,os,numpy as np, csv
import sphere60
from training.nedo_fb import fb
from training.nedo_fb.model import load_eval
from training.nedo_fb.validate import no_assembly,trial_metrics
old_load=sphere60.load_model
@torch.no_grad()
def current(k,zero,src,ini):
    w=Path(f'absolute/run/weights_{k:06d}.pt')
    tag=Path('zero-column' if zero else 'with-column')/'run'/w.name
    tag.parent.parent.mkdir(exist_ok=True,parents=True)
    net=old_load(w)
    if zero:
        net.input_encoder[0].weight[:,9].zero_()
    sphere60.load_model=lambda p:net
    if not (tag.parent.parent/'sphere'/(tag.stem+'.csv')).is_file():
        sphere60.run(str(tag),src,ini)
    return tag.parent.parent/'sphere'/(tag.stem+'.csv')
def read(p):
    st={}
    for row in csv.DictReader(p.open()):
        assert float(row['max_init_error_m'])<1e-6
        st.setdefault(int(row['frame']),{})[int(row['outer'])]=row
    assert set(st)==set(range(605,1201,10))
    return st
def main():
    s=np.load('../../cloud/neural/base/starts.npz')
    for k in map(int,sys.argv[1:]):
        a,b=[read(current(k,z,dict(zip(s['frames'],s['q'])),s['initial'])) for z in (False,True)]
        for t in (1,5,15):
            va,vb=[set(i for i,d in q.items() if d.get(t,{}).get('valid')=='True') for q in (a,b)]
            common=va&vb
            print(k,t,'with/zero/both',len(va),len(vb),len(common),end=' ')
            if common:
                for f in ('force_rms_N','net_N','soc_J','step_m'):
                    x,y=[np.array([float(q[i][t][f]) for i in sorted(common)]) for q in (a,b)]
                    print(f,'%.5g %.5g %d'%(np.median(x),np.median(y),sum(x<y)),end=' ')
            print(flush=True)
if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction((4<<30)/torch.cuda.get_device_properties(0).total_memory)
    with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):main()
