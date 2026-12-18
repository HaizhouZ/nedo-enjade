import subprocess as sp,sys,time,os
from pathlib import Path
sp.run([sys.executable,"verify_signal.py"],stdout=open("check_start.log","w"),stderr=sp.STDOUT,check=True)
for name in ['native','raw','projected','complement','panel']:
 if Path(name+'.done').exists():continue
 args=[name+'.py'] if name in ['complement','panel'] else ['fb.py',name,'6000']
 with open(name+'.log','a') as log:
  print('starting',name,flush=True)
  sp.run([sys.executable,'-u',*args],stdout=log,stderr=sp.STDOUT,check=True)
 if name=="panel":sp.run(["bash","finish.sh"],check=True)
 Path(name+'.done').touch()
