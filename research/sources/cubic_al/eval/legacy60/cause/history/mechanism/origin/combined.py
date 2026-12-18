from mix import *
def main():
 with open(here/'impact.csv','w') as f:
  w=csv.writer(f);w.writerow('source ck input main other gain_F gain_C transfer_F transfer_C avg_F avg_C signal_size_only signal_sign_only signflip fb_shrink c_shrink gF gC signed magnitude'.split())
  for src in ['default','moving_support_4_layers']:
   for ck in ['F60000','C60000']:
    for law in 'FC':
     second='C' if law=='F' else 'F'
     tag=law*2
     def file(k,ext):return here/f'sign_{src}_{ck}_{tag}{k}.{ext}'
     if not all(file(k,'pt').exists() for k in 'FCSM'):continue
     def avg(k):
      import numpy as np
      d=np.genfromtxt(file(k,'csv'),delimiter=',',skip_header=1)
      return d[d[:,1]>=50,7].mean()
     x,y=[torch.load(file(k,'pt'),weights_only=True,map_location='cpu') for k in 'FC']
     result=[float(gain(hhead(b,a['fixed'][:,:96])).mean()) for a,b in [(x,x),(y,y),(y,x),(x,y)]]
     import numpy as np
     def stats(k):
      v=np.load(file(k,'npz'))['trace'].transpose(2,0,1,3).reshape(3,-1,3).astype(float)
      a,b=v[:2] if law=='F' else v[1::-1]
      A=a[:,2]/np.maximum(np.linalg.norm(a,axis=1),1.e-30);B=b[:,2]/np.maximum(np.linalg.norm(b,axis=1),1.e-30)
      swap=A*B<0
      return [swap.mean(),(A>0).mean(),(B>0).mean(),A.mean(),B.mean(),np.where(swap,A-B,0).mean(),np.where(~swap,A-B,0).mean()]
     avgstats=np.mean([stats(k) for k in 'FCSM'],0)
     w.writerow([src,ck,law,law,second,*result,*[avg(k) for k in 'FCMS'],*avgstats])
if __name__=='__main__':main()
