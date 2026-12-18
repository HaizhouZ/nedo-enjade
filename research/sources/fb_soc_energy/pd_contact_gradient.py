"""Group the recovery transpose by the post-trial contact supplying its adjoint."""
import torch

def components(op,r):
    status,slots,keys,state,_,_,packets=op.inputs
    live=slots[0,:int(status[0,1])].long()
    live=live[live>=0]
    live=live[(keys[0,:,live]==op.keys[0,:,live]).all(0)&(op.inputs[5].flatten()[live]>0)]
    post=packets[0,live]
    pre=op.old[live]
    def rows(p):
        return p[:,:4].contiguous().view(torch.int32).long(),p[:,4:8].double()
    ids,w=rows(post); before,bw=rows(pre)
    free=(ids>=0)&(ids<len(r))
    jr=(r.double()[ids.clamp(0,len(r)-1)]*(free*w)[:,:,None]).sum(1)
    normal=state[0,live,4:7].double()
    normal=torch.nn.functional.normalize(normal,dim=1)
    jr_n=(jr*normal).sum(1,keepdim=True)*normal
    active=(ids>=0)&(w!=0)
    hi=torch.where(active,ids,-1).amax(1)
    lo=torch.where(active,ids,100000).amin(1)
    Kt=pre[:,8:17].double().reshape(-1,3,3)
    for label,group in {'intralayer':(hi<13005)&(hi//2601==lo//2601),'interlayer':(hi<13005)&(hi//2601!=lo//2601),'sphere':(hi>=13005)&(hi<15567),'floor':hi>=15567}.items():
        mask=group[:,None]&(before>=0)&(before<len(r))&(bw!=0.)
        for component,local in [('normal',jr_n),('tangent',jr-jr_n)]:
            f=(Kt @ local[:,:,None]).squeeze(2)
            out=torch.zeros_like(r,dtype=torch.double)
            out.index_add_(0,before[mask],(bw[:,:,None]*f[:,None])[mask])
            yield label+'_'+component,out
