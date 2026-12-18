from prune import *
import copy
for tag in ['fb','prox']:
 d=load(tag,train)
 G=d['G'][:,0]
 src={**json.load(open(tag+'_drop.json')),**json.load(open(tag+'_small.json'))}
 models={}
 for name in (['base','b85g12n12','b85g20n10','oldn12','b92g20n6','dropPptH'] if tag=='fb' else ['base','oldn10','b92g12n10','b92g5n4','oldn6']):
  model=src[name];c=np.array(model['controller'])
  w=np.exp(c[2,:,None])*model['weight'][0]
  pred=np.einsum('bijk,ij,ik->bi',G[:,:,1:,1:],w,w)
  truth=G[:,:,0,0]
  for how,fac in [('mix',np.sqrt(truth.sum(1)/pred.sum(1))[:,None]),('axis',np.sqrt(truth/pred))]:
   calibrated=copy.deepcopy(model)
   gain=np.median(fac,axis=0)
   calibrated['controller'][2]=(c[2]+np.log(gain)).tolist()
   print(tag,name,how,gain)
   models[name+how]=calibrated
 Path(tag+'_cold.json').write_text(json.dumps(models))
