"""Use the enjade native dual transition with the existing SOC force provider.

The stock constructor compiles a second cloth force kernel for each shape.
Here the SOC operator owns the full force and directly populates outputs.
"""
import torch
from enjade.common import runtime as gpu
from training import enjade_dual_training as dual

class SOCBackend(dual.NativeDualTraining):
    def __init__(self,owners,*,quadratic=False,energy_diagonal=False):
        if quadratic or energy_diagonal:
            raise ValueError("SOC operator supplies the frozen matrix and force")
        self.quadratic=False
        self.anchors=[]
        self.trials=[]
        self.soft_steps=[]
        self.solver_steps=[]
        self.outputs={}
        self.force={}
        self.flags={}
        self.enabled=[]
        self.refresh_calls={}
        self.fused_contact_filter=False
        self.energy_diagonals=[]
        view=torch.from_dlpack
        for o in owners:
            w=o.integration
            self.anchors.append(view(w.anchor).view(-1,3))
            self.trials.append(view(w.trial).view(-1,3))
            self.soft_steps.append(view(o.assembly.data.soft_result))
            self.solver_steps.append(view(o.assembly.data.displacement).view(-1,3))
            self.outputs[o]=torch.empty_like(self.trials[-1])
            self.force[o]=lambda:None
            self.refresh_calls[o]=o.contact.refresh_calls[1]
            enabled=gpu.zeros((1,),dtype=gpu.int32,device=w.positions.device)
            if dual._COMPILED_GATE is None:
                dual._COMPILED_GATE=dual.cute.compile(dual._launch_gate,enabled.as_cute(0),
                    dual.cutlass.Int32(1),dual.cutlass.Int64(0),dual.driver.CUstream(0))
            self.flags[o]=((enabled,1,gpu.Stream()),(w.status[0,2:3],0,gpu.Stream()))
            self.enabled.append(view(enabled).view(()))
