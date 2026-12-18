"""Reproduce an early outlier in a separate short-lived copy of the trainer."""
from training.nedo_fb import fb,train
from enjade.common.fields import Field
import torch,sys,json
from pathlib import Path
import numpy as np
old=fb.Batch.iterate_and_backward
saved=0
def inspect(batch,episodes,selected,**kw):
    global saved
    ret=old(batch,episodes,selected,**kw)
    world=batch.pool.world
    energy=world.trial_log[:,3].nan_to_num(nan=-1.).detach()
    i=int(energy.argmax())
    if float(energy[i])>1e10 and saved<6:
        j=selected[i]
        own=world.owners[j]
        obj=world.local.contacts[own]
        X=obj.x.detach();status,rows,keys,st,data,compliance,coeff=obj.inputs
        s=rows[0,:int(status[0,1])].long()
        s=s[(s>=0)&(s<obj.cap)]
        s=s[compliance.flatten()[s]>0]
        out={'trial':world.trial_log[i], 'frame':episodes[j].check['frame'],'source':str(episodes[j].clip),'step':batch.pool.step+1,
            'n':obj.n,'x':X,'pre':world.hist[j,:,:3],'d':world.hist[j,:,3:6], 'bulk':obj.free.r, 'residual':obj.rhs,
            's':s,'st':st.view(-1,8)[s],'data':data.reshape(-1,obj.cap)[:,s].T,
            'c':compliance.flatten()[s],'P':coeff.view(-1,20)[s],
            'q':obj.i[0,Field.fb_inverse].view(torch.float32),'w':obj.i[0,Field.mesh_width].view(torch.float32),
            'post':obj.g,'B':obj.B[s],'old':obj.old[s],
            'plane':tuple(x.cpu() for x in obj.plane),
            'dt':obj.free.dt,'mass':obj.free.mass,'target':obj.free.target,
            'area':obj.metric,'same':(obj.keys.view(2,-1)[:,s]==keys.view(2,-1)[:,s]).all(0)}
        out={k:v.detach().cpu().clone() if torch.is_tensor(v) else v for k,v in out.items()}
        torch.save(out,Path(sys.argv[1])/f'outlier_{saved}.pt')
        print('outlier',saved,out['step'],out['frame'],out['trial'].tolist(),out['area'].tolist(),flush=True)
        saved+=1
    return ret
fb.Batch.iterate_and_backward=inspect
with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):
    train.train(Path(sys.argv[1])/'run',220,317)
