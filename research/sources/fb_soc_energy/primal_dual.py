"""Truncated primal-dual training with post-trial equilibrium and SOC residuals."""
import fb
import torch
from enjade.common.fields import Field
from shell_vjp import ShellDerivative
from soc import Operator

OBJECTIVE = ("PD residual v1: half the sum of free-vertex squared equilibrium forces in N^2 "
             "(unit reference 1 N) plus SOC-FB merit (unit reference 1 J). "
             "Differentiate the current recovery on its recorded branch and stencils. "
             "Hold the incoming dual and the iteration history fixed during backward.")

class ResidualOperator(Operator):
    def __init__(self,be,owners,n,train):
        super().__init__(be,owners,n,train)
        self.shell={o:ShellDerivative(o,n) for o in owners}
        self.seed={}
        self.mass={}
        for o,op in self.contacts.items():
            self.seed[o]=torch.zeros_like(op.x)
            start=int(op.i[0,Field.particle_mass])
            self.mass[o]=op.s[0,start:start+n,None]

    def equilibrium_seed(self,o,r):
        return r

    def score(self,world,post):
        def evaluate(o):
            op=self.contacts[o]
            seed=self.seed[o]
            seed[:op.n].copy_(self.equilibrium_seed(o,-op.rhs[:op.n]))
            # Mode 4 uses the equilibrium seed in both contact Jacobians:
            # +J_pre^T K^T J_post r plus the complete SOC-FB derivative.
            op.metric.zero_()
            from soc import mesh, planes, triton
            op.g.zero_()
            mesh[(32,)](op.x,op.i,*op.inputs,op.B,op.old,op.keys,op.x,op.g,op.rhs,seed,
                        op.metric,op.cap,op.N,Field.fb_inverse,Field.mesh_width,4)
            if op.p:
                planes[(triton.cdiv(op.N,128),op.p)](op.x,op.i,op.s,*op.plane,op.pb,op.po,
                    op.live,op.x,op.g,op.rhs,seed,op.metric,op.N,op.plane[2].shape[2],
                    op.plane[4].shape[2],Field.fb_inverse,Field.plane_width,
                    Field.collision_thickness,Field.old_q,Field.pair_table,4)
            shell=self.shell[o]
            op.g[:op.n].add_(seed[:op.n]*self.mass[o]/shell.dt.square())
            shell.apply(op.x,seed,op.g)
        world.stage(evaluate)
        def collect(items):
            return torch.stack(items).index_select(0,world.sel)
        r=collect([-op.rhs[:op.n] for op in self.contacts.values()])
        seed=collect([self.seed[o][:op.n] for o,op in self.contacts.items()])
        g=collect([op.g[:op.n] for op in self.contacts.values()])
        a,b,_=collect([op.metric for op in self.contacts.values()]).unbind(1)
        dynamics=.5*(r*seed).sum((1,2))
        return dynamics+a+b,g,dynamics,a,b,r

class ResidualBatch(fb.Batch):
    def metrics(self):
        record=super().metrics()
        record['loss']=record.pop('contact_objective_J')
        record['dynamics_half_sum_squared_N2']=record.pop('contact_work_J')
        record['equilibrium_component_rms_N']=record.pop('balance_rms')
        return record

def main():
    fb.Operator=ResidualOperator
    fb.Batch=ResidualBatch
    import os
    if os.environ.get('PD_REPORTING')=='1':
        from pd_reporting import TrainingReport
        out=fb.Path(fb.sys.argv[1])
        out.mkdir(parents=True,exist_ok=True)
        report=TrainingReport(out,OBJECTIVE)
        fb.main(OBJECTIVE,report.record,report.checkpoint)
        report.run.finish()
    else:
        fb.main(OBJECTIVE)

if __name__=='__main__':
    main()
