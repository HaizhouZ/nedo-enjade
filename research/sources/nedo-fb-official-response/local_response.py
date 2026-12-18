import csv,os,torch,numpy as np,math
from pathlib import Path
import fb
from nedo.nn.network import LearnedOptimizer,free_rms,node_features
from nedo.state import History
from temperatures import configure,install
from triton_graph import SymmetricTritonGraph
save=Path(os.environ['OUT'])
device='cuda'
@torch.no_grad()
def main():
    ref=torch.load('../weights_500000.pt',map_location='cpu',weights_only=True)['network']
    n=LearnedOptimizer().to(device).eval()
    probes=[torch.load(save/'data'/f'obs_{k}.pt',map_location=device,weights_only=True) for k in range(12,16)]
    e=probes[0]['edges']
    graph=SymmetricTritonGraph.build(torch.cat((e,e.flip(0)),1),probes[0]['g'].size(1))
    i=2141
    rows=[]
    for div,temp in [(1,10),(1,40),(1,100),(2,10),(4,10),(8,10),(12,10),(16,10),(24,10),(32,10),(4,5),(8,5),(16,5)]:
        configure(div,temp)
        for d in (1.,2.,4.):
            install(n,ref,d,d)
            for k,z in enumerate(probes,12):
                H=History(z['last'],z['dx'],z['log_scale']+math.log(d))
                x=z['g']
                for m in (.5,.95,1.,1.05,1.25,2.,4.):
                    g=x.clone()
                    g[0,i,2]*=m
                    f,_=node_features(gradient=g,history=H,pinned=z['pinned'])
                    y,h=n(gradient=g,history=H,pinned=z['pinned'],graph=graph)
                    size=h.log_scale[0,0,2].exp()
                    a=y[0,i,2]
                    vals=torch.stack([-g[0,i,2],free_rms(g,z['pinned']).reshape(()),f[0,i,2],f[0,i,5],a/size,size*1e3,a*1e3]).tolist()
                    rows.append((div,temp,d,k,m,*vals))
    fields='div temp D outer factor force rms feature prev_feature direction scale_mm dz_mm'.split()
    with open(save/'data/local_response.csv','w') as f:
        wr=csv.writer(f);wr.writerow(fields);wr.writerows(rows)
    for a,b,c in sorted(set(x[:3] for x in rows)):
        r={x[4]:x[5:] for x in rows if x[:4]==(a,b,c,15)}
        print(a,b,c,'%.4f %.4f %.5f %.5f %.5f %.5f'%(r[1][2],r[1][4],r[1][-1],r[2][-1],r[4][-1],(r[1.05][-1]-r[.95][-1])/(.1*r[1][-1])))
if __name__=='__main__':main()
