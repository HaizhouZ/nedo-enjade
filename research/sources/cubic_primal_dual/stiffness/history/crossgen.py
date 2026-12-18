from pathlib import Path
s=Path('stiffness/probe.py').read_text().split(' from enjade.common.fields')[0]
s=s.replace(' with area:probe=', ''' requested={}
 def record_alloc(frame,event,value):
  if event=='return' and frame.f_code.co_name=='__init__' and frame.f_code.co_filename==arena.__file__:
   obj=frame.f_locals.get('self')
   if hasattr(obj,'address'):requested[obj.address]=max(requested.get(obj.address,0),obj.nbytes)
 sys.setprofile(record_alloc)
 with area:probe=''').replace(' w,o=probe.world',' sys.setprofile(None)\n w,o=probe.world')
d=Path(__file__).resolve().parent
(d/'crossreplay.py').write_text(s+(d/'crossbody.inc').read_text())
