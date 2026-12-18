"""Inspect force recovery and the applied proposal on selected live sphere steps."""
import csv
import torch
from enjade.common.fields import Field
from pd_load_probe import out,n,forces
from primal_dual import ResidualOperator

class LiveTrace:
    def __init__(self,state,o):
        self.state=state
        self.op=state.local.contacts[o]
        self.o=o
        self.frames={605,650,685,805,905,995}
        self.fp=(out/'load_live.csv').open('w',buffering=1)
        self.writer=None
    def before(self):
        s,op=self.state,self.op
        status,rows,_,st,data,c,p=op.inputs
        ix=rows[0,:int(status[0,1])].long()
        ix=ix[ix>=0]; ix=ix[c.reshape(-1)[ix]>0]
        packet=p[0,ix]
        ids=packet[:,:4].contiguous().view(torch.int32).long()
        wt=packet[:,4:8].double()
        hi=torch.where(wt!=0,ids,-1).amax(1)
        mask=(hi>=n)&(hi<n+2562)
        self.rows=ix[mask]
        self.ids=ids[mask].clamp_min(0)
        self.wt=wt[mask,:,None]
        self.pre=op.x.double().clone()
        self.st=st[0,self.rows].double().clone()
        self.data=data[0].T[self.rows].double().clone()
        self.rho=c.reshape(-1)[self.rows].double()*op.i[0,Field.fb_inverse].view(torch.float32)
        self.width=op.i[0,Field.mesh_width].view(torch.float32).double()
        self.hist=s.hist.log_scale.exp().flatten().clone()
        return -op.rhs[:n].double().clone()
    def after(self,k,j,prior):
        op=self.op
        d=op.z.double()
        norm=self.st[:,4:7]
        dot=lambda a,b:(a*b).sum(1)
        old=self.st[:,:3]
        def recovered(delta, lam):
            y=((self.pre+delta)[self.ids]*self.wt).sum(1)
            gap=dot(y,norm)-self.data[:,15]
            s=y-self.data[:,:3]; s-=dot(s,norm)[:,None]*norm
            L=dot(lam,norm);mu=self.data[:,12]
            a=self.rho*L-gap-mu*s.norm(dim=1)
            b=self.rho[:,None]*(lam-L[:,None]*norm)/mu[:,None]-mu[:,None]*s
            bn=b.norm(dim=1)
            def root(t,m):
                return torch.where(t<self.width*(m+1),t/((m+1)*self.rho),(t-self.width)/(m*self.rho)).clamp_min(0.)
            stick=root(a,1)
            return torch.where(bn>self.rho*stick,root(a+bn,2),stick)
        actual=dot(op.old[self.rows,17:20].double(),norm)
        calc=recovered(d,old)
        err=(actual-calc).abs().sum()/(actual.sum().abs()+1e-15)
        assert err < 0.01,(k,j,float(err))
        q,g,dyn,a,b,res=self.state.local.score(self.state,self.state.force())
        R,vals=forces(self.o,op.x,op.free)
        torch.testing.assert_close(R,-res[0].double(),rtol=.0002,atol=.0003)
        du=d[:n]
        trial_step=op.x[:n].double()-self.pre[:n]
        r = {'frame':k,'outer':j,'incoming_load':dot(old,norm).clamp_min(0).sum(),'same_stencil_load':actual.sum(),
             'recover_at_d0':recovered(torch.zeros_like(d),old).sum(),'recover_from_lam0':recovered(d,old*0).sum(),
             'post_load':vals[0],'rms_N':vals[2],'torque_Nm':vals[3],'net_z_N':vals[4],'neg_gap_mm':vals[5],
             'rms_before':prior.norm()/n**.5,'alpha':self.state.search.stats[0,0],
             **{f'pre_scale_{axis}_um':self.hist[i]*1e6 for i,axis in enumerate('xyz')},
             **{f'post_scale_{axis}_um':self.state.hist.log_scale.exp().flatten()[i]*1e6 for i,axis in enumerate('xyz')},
             'step_um':du.norm()*1e6/n**.5,'trial_step_um':trial_step.norm()*1e6/n**.5,'merit':q[0],
             'soc':(a+b)[0],'dmerit_d_logstep':(g[0].double()*du).sum(),'recovery_relative_error':err}
        if self.writer is None:
            self.writer=csv.DictWriter(self.fp,fieldnames=list(r));self.writer.writeheader()
        self.writer.writerow({key:float(v) for key,v in r.items()})
