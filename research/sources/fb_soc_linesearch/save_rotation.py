import sys,os,traceback
def save_now():
 import numpy as np, torch
 frame=sys._getframe()
 while frame and not (frame.f_code.co_name=='main' and 'traj' in frame.f_locals):frame=frame.f_back
 if frame is None:raise RuntimeError('no simulation frame')
 a=frame.f_locals
 torch.cuda.synchronize()
 end=min(len(a['times'])-1,a['k']-1,1200)
 print('saving rotation through',end,flush=True)
 a['state'].search.report()
 np.savez('eval/rotation_only.npz',trial=a['trials'][:end].cpu().numpy(),q=a['traj'][:end].cpu().numpy(),metrics=a['meter'].data[:end].cpu().numpy(),ms=a['times'][:end],stats=a['speed'][:end].cpu().numpy())
 print('saved',end,flush=True)
try:save_now()
except BaseException:
 traceback.print_exc()
 os.kill(os.getpid(),19)
else:os._exit(0)
