"""CPU regression test of the same cold and continued motion clock used by CUDA graphs."""
from types import SimpleNamespace as Item
import numpy as np
from motion_clock import at_time, next_target, available, consecutive_ends

def test():
    rng = np.random.default_rng(317)
    q = rng.normal(size=(60,7,3)).astype(np.float32)
    pin = np.array([0,1,0,1,1,0,1],dtype=bool)
    targets = q[1:].copy()
    untouched=targets.copy()
    frames = np.r_[1:20,21:59]
    clip = Item(positions=q,targets=targets,driven=pin,ends=consecutive_ends(frames,len(q)))
    assert clip.ends[20]==0 and clip.ends[12]==20
    checked=0
    for hz in (32.154162692785206,60.,90.,120.,300.,393.414855,480.):
        clip.src_hz=hz
        for origin in (1,12,19,21,55):
            for step in range(1,129):
                t=origin+step*hz/300
                end=20 if origin<20 else 59
                assert available(clip,origin,step,300)==(t<=end)
                if t>end:
                    try:at_time(clip,origin,step,300)
                    except ValueError:break
                    raise AssertionError('extrapolated')
                sample=Item(probe=Item(clip=clip,hz=300),check={'origin':origin,'frame':origin+step-2,'window_length':step-1})
                pred=next_target(sample) if step>1 else at_time(clip,origin,step,300)
                lo,hi=int(np.floor(t)),int(np.ceil(t))
                ref=q[lo,pin].astype(float)*(1-(t-lo))+q[hi,pin].astype(float)*(t-lo)
                np.testing.assert_allclose(pred[pin],ref,atol=5e-7,rtol=1e-6)
                checked+=1
    np.testing.assert_array_equal(untouched,targets)
    print('PASS physical target timestamps',checked,'including slow/fast clips, empty intervals and end of motion')
if __name__=='__main__':test()
