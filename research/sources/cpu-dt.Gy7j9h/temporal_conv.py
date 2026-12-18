from temporal_cpu import *
actor.load_state_dict(torch.load(folder/(tag+'.pt'),weights_only=True,map_location='cpu'))
def forget(q,st,k):
    if block.h:block.h=(*block.h[:2],torch.zeros_like(block.h[2]))
    return resetstep(q,st,k)
env.step=forget
with torch.no_grad(),open(folder/(tag+'.nossm'),'w') as file:
    w=csv.writer(file);w.writerow('i hz frame G Q mm drift velocity'.split())
    for i in test_ids:
        for hz in rates:
            rows,_=run(i,hz,1.23+i*.71,8,carry_mamba_state=False)
            w.writerows(rows);file.flush()
print('done')
