"""Vary only the length of the second proposal relative to the per-trial feasibility boundary."""
from diag_trace import *
@torch.no_grad()
def main():
    src,ini=sources()
    w,probe,net=build(f'{arm}/run/weights_400000.pt',src)
    one=torch.ones((),device='cuda')
    gain=one.clone()
    def reset(fr):
        probe.prepare(fr)
        w.prepare([0],[0])
    for j in range(2):
        reset(605);step(w,net,one);step(w,net,gain);w.warm+=1
    f1=make_replay(lambda:step(w,net,one))
    f2=make_replay(lambda:step(w,net,gain))
    selected=[z for z in csv.DictReader(open(f'diagnosis/{arm}_trace.csv')) if z['ck']=='400000' and float(z['a_ok']) and max(float(z['b_edge']),float(z['b_move']))>1]
    rows=[]
    for eta in (.1,.5,.9,1.1):
        for row in selected:
            frame=int(row['frame'])
            limit=max(float(row['b_edge']),float(row['b_move']))
            t=eta/limit
            reset(frame);first=f1()
            assert first['ok']
            gain.fill_(t)
            z=f2()
            guard=max(z['edge'],z['move'])
            assert abs(guard-eta)<.002,(guard,eta)
            valid=bool(z['ok'])
            rec=dict(frame=frame,eta=eta,t=t,threshold=1/limit,guard=guard,valid=int(valid),quad_dt=z['gtd']+t*z['dtad'],merit_dt=z['rad'] if valid else '',soc_dt=z['soc_rad'] if valid else '',total=z['total'] if valid else '',applied=valid*z['rad'],force=z['force'] if valid else '')
            rows.append(rec)
        save(f'diagnosis/{arm}_boundary.csv',rows)
        pool=[z for z in rows if z['eta']==eta and z['valid']]
        print(arm,eta,len(pool),len(selected),'shrink',sum(z['merit_dt']>0 for z in pool),'med q,soc,full,force',*[np.median([z[key] for z in pool]) if pool else '-' for key in ('quad_dt','soc_dt','merit_dt','force')],flush=True)
if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction((4<<30)/torch.cuda.get_device_properties(0).total_memory)
    with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):main()
