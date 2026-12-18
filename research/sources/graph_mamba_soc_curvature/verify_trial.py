"""Replay archived proposals to isolate the new loss from the policy scaling."""
import trial_gradient as t, importlib.util
from pathlib import Path
from fb import torch,gpu
base=Path('../graph_mamba_direct_lr')
spec=importlib.util.spec_from_file_location('archived_soc',base/'code/soc.py')
prev=importlib.util.module_from_spec(spec)
spec.loader.exec_module(prev)
def check(w,s,f,area,req,out):
    # Old D for this test only. The second assembly sets the new loss matrix.
    new=w.local.linearize
    def old_scale(world):
        d=prev.Operator.linearize(w.local,world)
        new(world)
        return d
    w.local.linearize=old_scale
    w.prepare([0],[0])
    for _ in range(15):assert t.step(w)[0]['ok']
    assert w.commit([0])[0]
    s.can_continue=True
    t.advance_recorded_frame(s,s.check['frame']+1)
    assert s.recorded_upload.status.item()==0
    w.prepare([0],[])
    for _ in range(4):assert t.step(w)[0]['ok']
    restore=t.snapshot(w,area,req)
    def trial(it,d=None):
        restore()
        w.net.load_state_dict(weights[it])
        if d is not None:
            h=w.net.register_forward_hook(lambda m,args,y:(d[None],y[1]))
        row,g=t.step(w)
        if d is not None:h.remove()
        assert row['ok']
        return row,w.history.dx[0].clone(),g[0].clone()
    a,b=[trial(it) for it in (40000,50000)]
    v=b[1]-a[1]
    for (row,d,g),ref,expected in zip((a,b),(.01672277,.05370120),(.0444544,.241233)):
        fd=(trial(50000,d+.02*v)[0]['q']-trial(50000,d-.02*v)[0]['q'])/.04
        proj=float((v*g).sum())
        print(row,'reference',ref,'gradient',proj,'fd',fd,flush=True)
        assert abs(row['q']-ref)<2e-5 and abs(row['force']-expected)<1.e-4
        assert abs(fd-proj)<.002*abs(proj)
    print('physical trial PASS',flush=True)
if __name__=='__main__':
    with gpu.stream(gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):
        weights={i:torch.load(base/'run'/f'weights_{i:06d}.pt',map_location='cuda',weights_only=True)['network'] for i in (40000,50000)}
        t.run(50000,('layered4',),check,'verification',weights_dir=base/'run')
