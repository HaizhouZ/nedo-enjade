from rl_cpu import *
import rl_cpu as env
def check(q,st,k):
    if not k:
        assert not st[1].any() and not st[2].any()
    else:
        assert st[1].any() and st[2].any()
    return step(q,st,k)
args=(4,30,1.23+4*.71,4)
with torch.no_grad():
    fresh=run(*args,step_fn=check)[0]
    def oldreset(q,st,k):return step(q,st if k else (st[0],*q.start()[1:]),k)
    assert fresh==run_with_history(*args,step_fn=oldreset)[0]
    legacy=run_with_history(*args)[0]
    assert fresh[0]==legacy[0] and fresh[1]!=legacy[1]
    assert fresh==run(*args)[0]
if mode in ('mamba','mthree'):
    import temporal_cpu as tc
    def trial():return tc.run(*args,carry_mamba_state=True,train=True)[0]
    a=trial()
    assert not tc.block.h and all(torch.isfinite(p.grad).all() for p in actor.parameters())
    assert a==trial()
    b=tc.run(*args,carry_mamba_state=False,train=True)[0]
    assert a[0]==b[0] and a[1]!=b[1]
    tc.enable_frame_input()
    seen=[]
    def inspect(module,inputs):
        if module.frame_features is not None:
            seen.append(module.frame_features.clone())
            if len(seen)>1:
                assert all(not h.requires_grad for h in module.h)
                keep=(2,) if mode=='mamba' else (0,1)
                assert all(bool(v.any())==(j in keep) for j,v in enumerate(module.h))
    hook=tc.block.register_forward_pre_hook(inspect)
    actor.zero_grad()
    assert tc.run(*args,train=True)[0]==a
    hook.remove()
    assert len(seen)==4 and not seen[0].any()
    assert all(x[:,3].eq(1).all() and x[:,:3].abs().sum()>0 for x in seen[1:])
    g=tc.block.frame_proj.weight.grad
    assert torch.isfinite(g).all() and g[:,:3].norm()>0 and g[:,3].norm()>0
    with torch.no_grad():
        tc.block.frame_proj.weight.normal_(0,.01)
        c=tc.run(*args)[0]; d=tc.run(*args,frame_input=False)[0]
        assert c[0]==d[0] and c[1]!=d[1] and c==tc.run(*args)[0]
assert not torch.cuda.is_initialized() and 'enjade' not in sys.modules
print(mode,'PASS')
