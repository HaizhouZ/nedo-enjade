"""Run from ../contact3/official_spin_audit after sourcing env.sh. No repo changes."""
from pathlib import Path
here=Path(__file__).resolve().parent
base=here.parent/'contact3/official_spin_audit/spin.py'
code=base.read_text()
def edit(a,b):
    global code
    assert code.count(a)==1,a
    code=code.replace(a,b)
edit('root=out.parent','root=out.parent\nout=target')
edit("('trace','plain',","('control','replay','at_start','within','all','no_dx','mild','scale','direction','plain',")
edit("env=dict(vars(sg),",'''src=patch(src,'    update, history = self.network(', """    prior=thishistory.last_gradient
    change=self.status[0]==0
    if condition in ('within','no_dx','mild','scale','direction'):
        change=~change
    if condition=='all':
        change=self.status[0]>=0
    if condition in ('at_start','within','all','mild','scale','direction'):
        gain=gradient.norm()/prior.norm().clamp_min(1e-24)
        if condition=='mild':
            gain=gain.sqrt()
        thishistory=History(torch.where(change,prior*gain,prior),thishistory.last_update,thishistory.log_scale)
    if condition=='no_dx':
        thishistory=History(prior,torch.where(change,0.,thishistory.last_update),thishistory.log_scale)
    update, history = self.network(""")
src=patch(src,'    proposal = solver.constrain(', """    if condition in ('scale','direction'):
        original_step,orig=self.network(gradient=gradient[None],history=state.history,pinned=solver.model.pinned,graph=solver.graph)
        if condition=='scale':
            update=original_step * (history.log_scale - orig.log_scale).exp()
        else:
            update=update * (orig.log_scale-history.log_scale).exp()
            history=orig
    proposal = solver.constrain(""")
env=dict(vars(sg),''')
edit(" if mode!='trace':return",""" idx=ig.status[:1].long().clamp(0,14)
 vals=torch.stack([g.norm(),u.norm(),h.log_scale.exp().mean(),(prop-ig.state.candidate).norm()])
 measures.index_copy_(0,idx,vals[None])
 if mode!='trace':return""")
edit('modify=modify,observe=observe','modify=modify,observe=observe,History=History')
edit("buf=torch.empty(6","measures=torch.zeros(15,4,device=device)\nbuf=torch.empty(6")
edit(" for k in range(601,1201):"," history_metrics=[]\n for k in range(601,1201):")
edit("  q[k-600].copy_", "  history_metrics.append(measures.clone())\n  q[k-600].copy_")
edit(" np.savez(path/'motion.npz',phi=phi,xyz=xyz)",""" arr=torch.stack(history_metrics).cpu().numpy()
 np.savez(path/'metrics.npz',phi=phi,metrics=arr)
 print('gradient_before_15/before_1',np.median(arr[:,-1,0]/arr[:,0,0]),flush=True)""")
if __import__('os').environ.get('FIXED'):
    edit("path=out/(date+'_'+mode)","path=out/('fixed_'+date+'_'+mode)")
    edit(" for k in range(601,1201):", """ fixed=out/('fixed_'+date+'_control')
 for k in range(601,1201):
  tap0=(k-605)%10==0
  if mode=='control':
   if tap0:
    old_h=s.history
    torch.save([s.positions,s.velocity,s.previous_velocity,old_h.last_gradient,old_h.last_update,old_h.log_scale],fixed/f'{k}.pt')
   if not tap0 and k>1195:break
  else:
   if not tap0:continue
   pos,vel,vp,old,move,log_s=torch.load(fixed/f'{k}.pt',map_location=device,weights_only=True)
   s=State(pos,vel,previous_velocity=vp,history=History(old,move,log_s),frame=k-601)""")
    edit("  history_metrics.append(measures.clone())","  if tap0:history_metrics.append(measures.clone())")
    edit(" xyz=zup(q[:,inv]).cpu().numpy()", """ arr=torch.stack(history_metrics).cpu().numpy()
 assert arr.shape==(60,15,4) and np.isfinite(arr).all()
 np.savez(path/'matched.npz',metrics=arr)
 print('matched',date,mode,np.median(arr[:,-1,0]),np.median(arr[:,-1,0]/arr[:,0,0]),flush=True)
 return
 xyz=zup(q[:,inv]).cpu().numpy()""")
if __import__('os').environ.get('END15'):
    assert __import__('os').environ.get('FIXED') and all(not x.endswith(':control') for x in __import__('sys').argv[1:])
    edit("control=os.environ.get", "c=replace(c,solver=replace(c.solver,iterations=16))\ncontrol=os.environ.get")
    edit("measures=torch.zeros(15,", "measures=torch.zeros(16,")
    edit("idx=ig.status[:1].long().clamp(0,14)\n vals", "idx=ig.status[:1].long().clamp(0,15)\n vals")
    edit("arr.shape==(60,15,4)", "arr.shape==(60,16,4)")
    edit("path/'matched.npz'", "path/'end15.npz'")
if __import__("os").environ.get("REPEAT"):
    here=here/("repeat"+__import__("os").environ["REPEAT"])
    here.mkdir(exist_ok=True)
exec(compile(code,str(base),'exec'),dict(__file__=str(base),target=here,__name__='__main__'))
