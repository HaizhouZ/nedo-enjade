"""Cache only device work. CPU draws, status, and current targets remain live."""
import torch
from motion_clock import next_target
from enjade.common import runtime as gpu
from training.enjade_cloth_gradient import refresh_cloth_force

def launch(owner,key,fn):
    cache=owner._nedo_graphs if hasattr(owner,'_nedo_graphs') else {}
    owner._nedo_graphs=cache
    stream=torch.cuda.ExternalStream(gpu.current_stream().cuda_stream)
    with torch.cuda.stream(stream):
        if key not in cache:
            graph=torch.cuda.CUDAGraph()
            cap=torch.cuda.Stream()
            with gpu._suspend_capture_gc(), torch.cuda.stream(cap), gpu.stream(gpu.Stream(handle=cap.cuda_stream)):
                graph.capture_begin()
                try:fn()
                finally:graph.capture_end()
            cache[key]=graph
        cache[key].replay()

def reset_frame(sample,frame,continued):
    o=sample.owner;h=o.contact.history;probe=sample.probe;clip=probe.clip
    assert not probe.quadratic and probe.cold_reseed
    if continued:
        assert sample.can_continue and frame==sample.check['frame']+1
        if clip.targets is not None:sample.recorded_upload.target_only(next_target(sample))
    else:sample.recorded_upload(*clip.timestep(frame,1/probe.hz))
    def reset():
        if continued:h.previous.copy_(h.rows)
        else:
            for buf,clean in probe.scratch:buf.copy_(clean)
            for arr in (h.control,o.plane.data.active,o.plane.data.state):arr.zero_()
            h.free_count.fill_(h.free.shape[-1]);h.order_rank.fill_(-1)
        o.integration.status[:,2:].zero_()
        o.begin_frame()
        refresh_cloth_force(o,1)
    launch(o,'advance' if continued else 'reset',reset)

def reset_quadratic_frame(sample,frame,continued):
    """Capture the original native BSR refresh. Inputs and physics stay outside the graph."""
    pr=sample.probe
    assert pr.quadratic and pr.cold_reseed and not pr.check_assembly
    o=pr.owner
    h=o.contact.history
    clip=pr.clip
    if continued:
        assert sample.can_continue and frame==sample.check['frame']+1
        if clip.targets is not None:
            sample.recorded_upload.target_only(next_target(sample))
    else:
        sample.recorded_upload(*clip.timestep(frame,1/pr.hz))
    def reset():
        if continued:
            o.integration.status[:,2:].zero_()
            h.previous.copy_(h.rows)
            for buf,clean in pr.assembly_scratch:buf.copy_(clean)
            h.order_rank.fill_(-1)
        else:
            for buf,clean in pr.scratch:buf.copy_(clean)
            for arr in (h.control,o.plane.data.active,o.plane.data.state):arr.zero_()
            h.free_count.fill_(h.free.shape[-1])
            h.order_rank.fill_(-1)
            o.integration.status[:,2:].zero_()
        o.begin_frame()
        if continued:
            for call in o.refresh_calls[1]:
                if call is o.assembly.refresh[0]:
                    h.control[0,3:4].fill_(1)
                call()
        else:
            o.refresh_outer(1)
    launch(o,'bsr_continue' if continued else 'bsr_reset',reset)
