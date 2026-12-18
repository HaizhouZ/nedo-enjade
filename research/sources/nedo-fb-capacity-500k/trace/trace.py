from pathlib import Path
import os,sys
home=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(home/'rotation'))
src=(home/'rotation/benchmark_scale_only.py').read_text()
src=src.replace('  def step():\n   state.step(False)',"""  rows=torch.empty((count*outer,14),device='cuda',dtype=torch.float32)
  op=state.local.contacts[o]
  def step():
   pre=op.rhs[:n].square().sum(-1).mean().sqrt()
   prev=op.x[:n].clone()
   code=status[0,2].clone()
   scale0=state.hist.log_scale.exp().max()
   state.step(False)
   rms=op.rhs[:n].square().sum(-1).mean().sqrt()
   dx=(op.x[:n]-prev).norm(dim=1)
   a=torch.stack([code.float(),status[0,2].float(),diag.flatten()[0].float(),state.result[0].float(),pre,rms,scale0,state.hist.log_scale.exp().max(),state.hist.last_update.norm(dim=-1).max(),dx.max(),dx.square().mean().sqrt(),op.x[:n].abs().max(),status[0,0].float(),status[0,1].float()])
   rows.index_copy_(0,meter.i.reshape(-1).long(),a[None])""")
src=src.replace(' if trace_load:return',""" data=rows[600*outer:k*outer].cpu().numpy()
 np.savetxt("outer.csv",np.column_stack((np.repeat(np.arange(601,k+1),outer),np.tile(np.arange(1,outer+1),k-600),data)),delimiter=',',fmt='%.10g',header='frame,j,code_pre,code_post,diag,valid,pre_N,post_N,s_pre_m,s_post_m,dx_model_max_m,dx_trial_max_m,dx_trial_rms_m,xmax_m,count0,count1',comments='')
 Path('status.json').write_text(json.dumps(dict(last=k,error=error)))
 return""")
src=src.replace("weights=Path('../weights_'+tag+'.pt')","weights=Path(os.environ['WEIGHT'])")
sys.argv=[sys.argv[0],'500000','15','8','1800']
exec(compile(src,'<trace>','exec'))
