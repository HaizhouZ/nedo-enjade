 records=[]
 for k in range(615,end,20):
  control(1.)
  reset(k)
  for j in range(start):graph.replay()
  valid()
  fork.copy()
  curr=rhs.clone()
  for period,phase in [(0,0),(0,1),(0,-1)]+[(p,s) for p in [16,8,4,2] for s in (1,-1)]+[(0,2)]:
   fork.copy(True)
   assert torch.equal(curr,rhs)
   for i in range(20):
    sign=phase*(1-2*((i//(period//2))%2)) if period else (phase if phase!=2 else 0)
    if i>=16:sign=0
    if i in (0,16) or (period>0 and i<16 and i%(period//2)==0):
     control(1.+amplitude*sign)
     lookup.replay()
    if i==16:
     back=rms(rhs)*1.e3
    graph.replay()
    if i in (15,16,19):
     valid()
     records.append((k,period,phase,i+1,sign,float(rms(rhs)*1.e3),float(rms(actual())*1.e3),float(back) if i>=16 else 0.))
  if k%100==15:print(k,len(records),flush=True)
 with open(root/f'{outtag}_release.csv','w') as file:
  wr=csv.writer(file);wr.writerow('frame period phase iteration sign rhs applied restored_rhs'.split());wr.writerows(records)
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):run(sys.argv[1])
