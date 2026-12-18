"""Evaluate both models at the same observations on either model's trajectory."""
from pathlib import Path
import torch, fb, learned_rms, sys, json
import runpy,math
Original=runpy.run_path('../nedo-fb-attention-rms/code/learned_rms.py')['LearnedOptimizer']
class Ablate(learned_rms.LearnedOptimizer):
    def readout(self,h):
        scores=(h*self.query).sum(-1,keepdim=True)/math.sqrt(48)
        a=torch.softmax(scores,dim=1)
        p=(a*h).sum(1,keepdim=True)
        m=h.mean(1,keepdim=True)
        dp=m if mode in ['meanDir','meanBoth'] else p
        sp=m if mode in ['meanScale','meanBoth'] else p
        # Keep the learned attention weights fixed for this observation.
        hn=torch.nn.functional.layer_norm(h,(h.shape[-1],))
        pn=(a*hn).sum(1,keepdim=True)
        if mode in ['normScale','normBoth']:sp=pn
        if mode in ['normDir','normBoth']:h,dp=hn,pn
        self.u_in=h
        u=self.direction_head(torch.cat((h,dp.expand_as(h)),dim=-1))
        l=self.scale_head(sp)*.5
        return u,l,a
from nedo.state import History
class Trace(learned_rms.LearnedOptimizer):
    def forward(self,*,gradient,history,pinned,graph):
        def capture(module,args,result):
            self.buf=(args[0],result)
        def observe(net,x,h):
            handle=net.scale_head.register_forward_hook(capture)
            dx,hnew=net(gradient=x,history=h,pinned=pinned,graph=graph)
            handle.remove()
            pooled,pre=self.buf
            return dx,hnew,pooled,pre
        old=observe(official,gradient,history)
        new=observe(att,gradient,history)
        dt={}
        for nm,(dx,hnew,pooled,pre) in [('old',old),('new',new)]:
            ctl=hnew.log_scale-history.log_scale
            dt[nm+'_dmm']=dx.norm(dim=-1).median()*1e3
            dt[nm+'_scale']=hnew.log_scale.exp().max()*1e3
            dt[nm+'_rms']=pooled.square().mean().sqrt()
            dt[nm+'_premax']=pre.abs().max()
            for i in range(3):dt[nm+'_ctl'+str(i)]=ctl[0,0,i]
        dt['net_peak']=att.stat_a.max()
        dt['prior_scale']=history.log_scale.exp().max()*1e3
        dt['prev_dx']=history.last_update.norm(dim=-1).median()*1e3
        dt['fin']=gradient.norm(dim=-1).square().mean().sqrt()
        dt['fmax']=gradient.norm(dim=-1).max()
        dt['dir_prev_max']=(history.last_update/history.log_scale.exp()).abs().max()
        self.details=dict(zip(dt,torch.stack(list(dt.values())).tolist()))
        if mode=='inputAttn':return old[:2]
        if mode not in ['newDir-oldScale','oldDir-newScale']:return new[:2]
        source,controller=(new,old) if mode=='newDir-oldScale' else (old,new)
        log=controller[1].log_scale
        direction=source[0]/source[1].log_scale.exp()
        update=direction*log.exp()
        return update,History(source[1].last_gradient,update,log)
src=Path('code/pd_validate.py').read_text().split('"""Fixed starts')[1].split('"""',1)[1].split("if __name__=='__main__':")[0]
src=src.replace('from learned_rms import LearnedOptimizer','LearnedOptimizer=Trace')
src=src.replace('            world=fb.WorldBatch','            if family not in ("moving_support_4_layers","obstacle"):continue\n            world=fb.WorldBatch')
src=src.replace('                if valid:', '''                row.update(net.details)
                row.update(native_status=int(world.status[0]),diag=world.diag[0].tolist())
                if valid:''')
src=src.replace("tmp.write_text(json.dumps(result,allow_nan=False))","tmp.write_text(json.dumps(result,allow_nan=True))")
exec(compile(src,'<validation>','exec'))
with fb.gpu.stream(fb.gpu.Stream(handle=fb.torch.cuda.current_stream().cuda_stream)):
 for step in [int(n) for n in sys.argv[1:]]:
    official=Original().cuda().eval()
    att=Ablate().cuda().eval()
    f=Path(f'seed317/run/weights_{step:06d}.pt')
    official.load_state_dict(torch.load(Path('../nedo-fb-attention-rms/attention/run')/f.name,map_location='cpu',weights_only=True)['network'])
    att.load_state_dict(torch.load(f,map_location='cpu',weights_only=True)['network'])
    for mode in ['normBoth','normScale','normDir']:
        print(step,mode,flush=True)
        evaluate(f,Path(f'head_check/{step}_{mode}.json'))
