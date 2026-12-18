from reduced import *
class Tune(Reduced):
 def __init__(self,wt):
  nn.Module.__init__(self)
  for k,v in wt.items():self.register_parameter(k,nn.Parameter(v))
 def forward(self,x,G):
  return super().forward(x,G)
if __name__=='__main__':
 name=sys.argv[2]
 s=t.cuda.Stream()
 with t.cuda.stream(s):fit(sys.argv[1],'t'+name, int(sys.argv[3]), 1,lambda _:Tune(t.load(here/sys.argv[1]/(name+'.pt'),map_location='cpu',weights_only=True)))
