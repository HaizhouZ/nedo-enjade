"""Snapshot persistent enjade state for one counterfactual post-trial evaluation."""
import torch,arena
from enjade.common import runtime as gpu
from training.enjade_dual_training import NativeDualTraining

class Backup:
    def __init__(self,samples):
        area=samples[0].owner.integration.trial._allocation.pool
        begin=arena.chunks[0].address
        end=begin+(16<<30)-area.left
        # Immutable cold-reset copies and the matrix index are not touched by
        # the force-only refresh. Exclude their potentially large buffers.
        skip=set()
        for s in samples:
            data=s.owner.assembly.data
            for t in [x for _,x in s.probe.scratch]+[data.bits,data.metadata,data.coefficients,data.destinations]:
                addr=t._allocation.address
                n=t._allocation.nbytes
                if begin<=addr and addr+n<=end and n>=65536:
                    skip.add((addr,addr+((n+255)//256)*256))
        for addr,(n,src,line) in area.src.items():
            if n < 65536:continue
            if src in ('contact/dat_rows.py','model/mesh.py','common/prepare.py','assembly/plan.py','bsr/step.py') or (src,line) in (('contact/runtime_dat.py',234),):
                skip.add((addr,addr+n))
        ptr=begin
        regions=[]
        for l,r in sorted(skip):
            if l>ptr:regions.append((ptr,l-ptr))
            ptr=max(ptr,r)
        if end>ptr:regions.append((ptr,end-ptr))
        # Extra allocations are transient DAT workspace. Its packed header is persistent.
        self.regions=regions+area.saved.copy()
        size=sum(n for _,n in self.regions)
        print('branch MiB',round(size/2**20,1),flush=True)
        self.store=torch.empty(size,device='cuda',dtype=torch.uint8)
    def copy(self,restore):
        stream=torch.cuda.current_stream().cuda_stream
        dst=self.store.data_ptr()
        c=arena.c
        for ptr,size in self.regions:
            a,b=(ptr,dst) if restore else (dst,ptr)
            gpu._cuda(c.cudaMemcpyAsync,a,b,size,c.cudaMemcpyKind.cudaMemcpyDeviceToDevice,stream)
            dst+=size

def advance(be,o):
    # At the raw trial only forces, contact rows, and the SOC VJP are needed.
    # Leave persistent BSR indexing and sparse coefficients at the pre-trial state.
    def run():
        o._reset_predictor(False)
        o.finish_outer()
        be._when(be.flags[o][1],lambda:NativeDualTraining.evaluate_native(be,o,first=0))
    be._when(be.flags[o][0],run)
