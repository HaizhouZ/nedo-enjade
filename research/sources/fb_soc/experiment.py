import os,sys
from pathlib import Path
steps=[['verify.py'],['fb.py','train','6000'],['paired.py'],['report.py'],['contact_eval.py'],['rotate.py','fbsoc_settled','15','8','1800'],['rotation_report.py']]
i=int(sys.argv[1]) if len(sys.argv)>1 else 0
if i==0:
 import verify
 verify.check()
else:
 import runpy
 sys.argv=steps[i]
 runpy.run_path(sys.argv[0],run_name='__main__')
if i+1<len(steps):os.execv(sys.executable,[sys.executable,'-u','experiment.py',str(i+1)])
