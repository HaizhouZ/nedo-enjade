"""Replay the same pre-outer state without changing any parameters."""
from pathlib import Path
import sys,os,csv
import fb
from enjade.common.fields import Field
home=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(home/'rotation'),str(home/'audit')]
src=(home/'rotation/benchmark_scale_only.py').read_text()
src=src.replace("weights=Path('../weights_'+tag+'.pt')","weights=Path(os.environ['WEIGHT'])")
s=(home.parent/'nedo-fb-physical-time-500k/run/rotation/sensitivity/paired.py').read_text()
exec(s[s.index('def sub('):s.index("sub(' for k in range(first,count+1):")])
snap=" op=state.local.contacts[o]"+s.split("''' op=state.local.contacts[o]")[1].split(' scales=[25')[0]
sub('  assert o.linesearch is None',"""  import accum
  accum.install(state.local.contacts[o])
  assert o.linesearch is None""")
sub(' for k in range(first,count+1):',snap+Path(__file__).with_name('probe.inc').read_text()+' for k in range(first,count+1):')
sub('    g2.replay()', '''    if ((check_from==741 and (k,j)==(741,6)) or (check_from==760 and k>=760 and j in (1,2,3,4))) and valid.item():
     inspect(k,j)
    g2.replay()
    if k>=check_from and (k,j) in postcheck:
     saved=postcheck.pop((k,j))
     checks=[(a-b).abs().max().item() for a,b in zip(saved,(op.x[:n],h.log_scale,h.last_update,op.rhs[:n]))]
     checkwriter.writerow([k,j,*checks]);checkfile.flush()
''')
src=src[:src.index(' if trace_load:return')]+"""
 handle.close();side.close();checkfile.close()
 Path('status.json').write_text(json.dumps(dict(last=k,error=error)))
"""+"\nif __name__=='__main__':"+src.rsplit("if __name__=='__main__':",1)[1]
check_from=int(os.environ['START_FRAME'])
sys.argv=[sys.argv[0],'500000','15','8',str(check_from+2)]
exec(compile(src,'<scale-audit>','exec'))
