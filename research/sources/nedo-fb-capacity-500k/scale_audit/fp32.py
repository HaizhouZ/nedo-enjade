"""Native precision, run the exact loss and backward on each outer. Frozen weights."""
from pathlib import Path
import os,sys
home=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(home/'rotation'))
s=(home/'rotation/benchmark_scale_only.py').read_text()
s=s.replace("weights=Path('../weights_'+tag+'.pt')","weights=Path(os.environ['WEIGHT'])")
s=s.replace('  def step():\n   state.step(False)',"""  op=state.local.contacts[o]
  buf=torch.empty((count*outer,19),device='cuda')
  def step():
   ls=state.hist.log_scale.clone()
   before=op.rhs[:n].square().sum(-1).mean().sqrt()
   with torch.enable_grad():
    state.step(True)
   after=op.rhs[:n].square().sum(-1).mean().sqrt()
   d=state.hist.last_update[0]
   factor=(state.hist.log_scale-ls).exp().reshape(3)
   raw=(d.double()*(state.local.frozen[o][1]+op.g[:n]).double()).sum(0).float()
   row=torch.cat([state.result[:3],status[0,2:3].float(),torch.stack([before,after,d.norm(dim=1).amax()*1000,state.local.frozen[o][0],op.metric.sum(),raw.sum()]),factor,raw,net.scale_head[-1].bias.grad])
   buf.index_copy_(0,meter.i.reshape(-1).long(),row[None])""")
s=s[:s.index(' if trace_load:return')]+"""
 data=buf[600*outer:k*outer].cpu().numpy()
 keys='frame j ok finite eligible status before_N after_N peak_mm q_J soc_J common_J factor_x factor_y factor_z raw_x raw_y raw_z bias_x bias_y bias_z'
 np.savetxt('fp32.csv',np.column_stack((np.repeat(np.arange(601,k+1),outer),np.tile(np.arange(1,outer+1),k-600),data)),fmt='%.10g',header=','.join(keys.split()),comments='',delimiter=',')
"""+"\nif __name__=='__main__':"+s.rsplit("if __name__=='__main__':",1)[1]
sys.argv=[sys.argv[0],'500000','15','8','1800']
exec(compile(s,'<fp32>','exec'))
