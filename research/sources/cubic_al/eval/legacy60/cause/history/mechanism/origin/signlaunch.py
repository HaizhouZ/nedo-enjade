import os,subprocess,socket,sys
from pathlib import Path
d=Path(__file__).resolve().parent
ps=[]
for s,folder in zip(socket.socketpair(),['control_fb','embedded']):
 with open(d/(sys.argv[1]+folder+'.log'),'w') as f:
  ps.append(subprocess.Popen(['bash','run',str(d/'sign.py')],env=dict(os.environ,FD=str(s.fileno())),pass_fds=(s.fileno(),),cwd=d.parents[6]/('cubic_al_'+folder),stdout=f,stderr=subprocess.STDOUT))
 s.close()
assert all([p.wait()==0 for p in ps])
