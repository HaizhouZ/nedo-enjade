from learn_fit import *
models={'base':net,'jac':'jac'}
for name in ['online','energy','position','endpoint','imitate']:
    m=copy.deepcopy(net).eval()
    m.load_state_dict(torch.load(dest/(name+('' if name=='imitate' else '_0_30')+'.pt'),map_location='cpu',weights_only=True))
    models[name]=m
with torch.no_grad(),open(dest/'transfer.csv','w') as f:
    w=csv.writer(f)
    w.writerow(['case','hz',*models])
    for i in [0,16,26,1,4,17,19,20,21,45]:
        obj=Membrane(i)
        for hz in (30,60,300):
            q=Problem(obj,hz)
            w.writerow([i,hz,*[assess(m,q)['mm50'] for m in models.values()]])
            f.flush()
assert not torch.cuda.is_initialized() and 'enjade' not in sys.modules
