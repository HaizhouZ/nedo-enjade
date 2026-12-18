s=open('fb.py').read()
s=s.replace('        self.warm=0','''        self.timings=[torch.cuda.Event(enable_timing=True,external=True) for _ in range(8)]
        self.tm=[]
        self.warm=0''')
for i,key in enumerate(['        pre=self.force()', '            dx,hn,leaves=sample_step', '            be.load_proposal(full,enabled)','            be.advance(self.stage)','            self.local.refresh(self.owners,2)','            post=self.force()','            self.grad_stats=backward_unit','        self.result=torch.cat']):
 s=s.replace(key,' '*(len(key)-len(key.lstrip()))+f'self.timings[{i}].record()\n'+key)
s=s.replace('        self.contributed=int(a[b+1])','''        if self.capture:
            self.tm.append([x.elapsed_time(y) for x,y in zip(self.timings,self.timings[1:])])
            if len(self.tm) in (300,500):print("GPU timing",self.n,np.round(np.mean(self.tm[20:],0),4),flush=True)
        self.contributed=int(a[b+1])''')
open('profile_train.py','w').write(s)
