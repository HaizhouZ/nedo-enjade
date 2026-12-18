import evaluate as ev
ev.ROOTS={'schur':ev.Path('bench')}
ev.weights=lambda key:ev.Path('bench/weights_001200.pt')
ev.OUT=ev.Path('bench/eval')
ev.sys.argv[:]=['smoke_eval.py','schur']
with ev.gpu.stream(ev.gpu.Stream(handle=ev.torch.cuda.current_stream().cuda_stream)):
    ev.evaluate()
