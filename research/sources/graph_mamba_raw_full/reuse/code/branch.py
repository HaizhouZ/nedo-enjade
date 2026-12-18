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
        self.parts={}
        size=0
        for sample in samples:
            mark,done=sample.probe.world_span
            ptr=begin+(16<<30)-mark[0]
            stop=begin+(16<<30)-done[0]
            assert ptr<stop<=end
            regions=[]
            for l,r in sorted(skip):
                if r<=ptr or l>=stop:continue
                if l>ptr:regions.append((ptr,l-ptr))
                ptr=max(ptr,r)
            if stop>ptr:regions.append((ptr,stop-ptr))
            regions+=area.saved[mark[-1]:done[-1]]
            self.parts[sample.owner]=(size,regions)
            size+=sum(n for _,n in regions)
        print('branch MiB',round(size/2**20,1),flush=True)
        self.store=torch.empty(size,device='cuda',dtype=torch.uint8)
    def copy(self,o,restore):
        stream=gpu.current_stream().cuda_stream
        offset,regions=self.parts[o]
        dst=self.store.data_ptr()+offset
        c=arena.c
        for ptr,size in regions:
            a,b=(ptr,dst) if restore else (dst,ptr)
            gpu._cuda(c.cudaMemcpyAsync,a,b,size,c.cudaMemcpyKind.cudaMemcpyDeviceToDevice,stream)
            dst+=size

    def counterfactual(self,be,o,op,delta):
        def run():
            with torch.cuda.stream(torch.cuda.ExternalStream(gpu.current_stream().cuda_stream)):
                self.copy(o,False)
                op.apply(op.g,delta,1)
                o._reset_predictor(False)
                o.finish_outer()
                be._when(be.flags[o][1],lambda:NativeDualTraining.evaluate_native(be,o,first=0))
                op.apply(be.outputs[o],op.x,2)
                op.apply(op.g,op.eq_seed,3)
                self.copy(o,True)
        be._when(be.flags[o][0],run)
