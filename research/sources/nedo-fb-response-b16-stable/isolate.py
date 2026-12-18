from preflight import *
@torch.no_grad()
def run():
    torch.manual_seed(CONFIG.seed)
    net=DualHead().cuda().eval()
    pool=fb.Pool(CONFIG,net,'cuda',torch.Generator().manual_seed(CONFIG.seed))
    w=pool.world
    path='../nedo-fb-natural-schur-soc-500k/run/weights_500000.pt'
    state=torch.load(path,weights_only=True,map_location='cpu')['network']
    for label,dir_cap,scale_cap in [('tanh',False,False),('dir',True,False),('ctrl',False,True)]:
        net.load_state_dict(state)
        net(gradient=-w.force(),history=w.hist,pinned=w.mask,graph=w.graph,trace=True)
        if not dir_cap:net.readout_peaks[0].zero_()
        if not scale_cap:net.readout_peaks[1].zero_()
        net.project_observed()
        r=fixed(net,False,None)
        Path('logs/frozen_'+label+'.json').write_text(json.dumps(r,allow_nan=False))
        print(label,r['complete'],*[float(np.median([x[k] for x in r['records'] if x['outer']==15 and x['valid']])) for k in ('force_rms_N','net_N','soc_J')],flush=True)
        torch.cuda.synchronize()
        gc.collect()
if __name__=='__main__':
    stream=torch.cuda.Stream()
    with torch.cuda.stream(stream),fb.gpu.stream(fb.gpu.Stream(handle=stream.cuda_stream)):run()
