from audit_setup import *
stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):
 s=setup(sample_at,sampler,'sphere',Path('frame.npz'),720,True,pcg_inner=100)
 assert not s.check['status']
 s.owner.linesearch=None
 run,stage,records,backend,A=worker.prepare_corrections(s,net,None,None,native_fb=True,smcg_exact=True,full_graph=True)
 setup(s.probe.prepare,720)
 metrics={};n,_=run(s,200,diagnostics=metrics)
 assert n==len(records)==200 and s.can_continue
 data=torch.stack(records).squeeze(2)
 print(data.shape,data[:,4].square().mean((1,2)).sqrt()[[0,4,19,49,99,199]])
 torch.save(data.cpu(),'diagnosis/path.pt')
