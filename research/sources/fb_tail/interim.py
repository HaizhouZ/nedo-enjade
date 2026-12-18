import evaluate,panel
from fb import torch,gpu
with gpu.stream(gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):
    evaluate.evaluate()
    panel.run()
