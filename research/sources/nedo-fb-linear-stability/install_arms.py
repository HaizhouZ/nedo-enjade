from pathlib import Path as P
d=P('training/nedo_fb')
p=d/'protocol.py'
s=p.read_text().replace('    "combined":','''    "penalty": dict(backward="per-branch-normalize-then-output-l2"),
    "joint": dict(backward="joint-normalize-then-output-l2"),
    "combined":''').replace('        return data','''        if self.arm in ("penalty","joint"):
            data.update(direction_reg_rms=.2,delta_reg_l2=1.25,normalization=self.backward)
        return data''')
p.write_text(s)
p=d/'model.py'
reg=P('../nedo-fb-linear-regularized/training/nedo_fb/model.py').read_text()
s=p.read_text().replace('class LinearAblation(NeDOFB):',reg[reg.index('class RegularizedBranch'):reg.index('class LinearAblation')]+'''class JointBranch(torch.autograd.Function):
    """Normalize the physical pair together before adding activation regularization."""
    @staticmethod
    def forward(ctx,u,z,ru,rz):
        ctx.radii=(ru,rz)
        ctx.save_for_backward(u,z)
        return u,z
    @staticmethod
    def backward(ctx,gu,gz):
        u,z=ctx.saved_tensors
        ru,rz=ctx.radii
        peak=torch.maximum(gu.abs().amax((1,2),True),gz.abs().amax((1,2),True))
        good=peak>0
        peak=torch.where(good,peak,1.)
        a=gu/peak
        b=gz/peak
        size=(a.square().sum((1,2),True)+b.square().sum((1,2),True)).sqrt()
        den=torch.where(good,size,1.)
        return (a/den+torch.where(good,u/ru,0.),b/den+torch.where(good,z/rz,0.),None,None)


class LinearAblation(NeDOFB):''')
s=s.replace('''        direction=NormalizeBackward.apply(self.direction_head[2](u))
        delta=NormalizeBackward.apply(self.scale_head[2](v))''','''        direction=self.direction_head[2](u)
        delta=self.scale_head[2](v)
        if self.cfg.arm=="penalty":
            direction=RegularizedBranch.apply(direction,.2*math.sqrt(3*n))
            delta=RegularizedBranch.apply(delta,1.25)
        elif self.cfg.arm=="joint":
            direction,delta=JointBranch.apply(direction,delta,.2*math.sqrt(3*n),1.25)
        else:
            direction=NormalizeBackward.apply(direction)
            delta=NormalizeBackward.apply(delta)''')
p.write_text(s)
for f in ['results.py','validate_worker.py','response_worker.py','continue_local.py','resume.py','await_event.py','local.sh']:
 p=P(f)
 s=p.read_text().replace("['control','combined','decay','clip','norm','forget']","['control','penalty','decay','clip','norm','joint']").replace("control combined decay clip norm forget","control penalty decay clip norm joint").replace('control decay clip norm forget combined','control decay clip norm penalty joint').replace("['decay','clip','norm','forget']","['decay','clip','norm','penalty']").replace("['control','combined']","['control','joint']").replace("control|decay|","control|penalty|joint|decay|")
 if f=='await_event.py':s=s[:s.index("    base=P('../nedo-fb-linear-regularized/jobs/reg')")]+s[s.index("    if (cloud/'started').exists()"):]
 p.write_text(s)
