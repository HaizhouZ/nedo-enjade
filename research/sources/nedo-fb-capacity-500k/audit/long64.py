from pathlib import Path
import sys,os
home=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(home/'rotation'))
s=(home/'rotation/benchmark_scale_only.py').read_text()
s=s.replace("weights=Path('../weights_'+tag+'.pt')","weights=Path(os.environ['WEIGHT'])")
s=s.replace('  assert o.linesearch is None',"""  import accum
  accum.install(state.local.contacts[o])
  assert o.linesearch is None""")
s=s[:s.index(' if trace_load:return')]+"""
 stop=k-first+1
 np.savez("summary.npz",r=residuals[:stop].cpu().numpy(),v=speed[first-1:k].cpu().numpy(),q=trials[first-1:k:25].cpu().numpy(),end=trials[k-1].cpu().numpy())
 Path("status.json").write_text(json.dumps(dict(last=k,error=error)))
"""+"\nif __name__=='__main__':"+s.rsplit("if __name__=='__main__':",1)[1]
sys.argv=[sys.argv[0],'500000','15','8','1800']
exec(compile(s,'<accumulation trial>','exec'))
