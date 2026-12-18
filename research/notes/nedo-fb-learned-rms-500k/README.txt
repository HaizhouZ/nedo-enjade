# 可学习的一跳邻域均方权重

源模型为 nedo-fb-physical-time-500k 的 SOC-FB 双头版本。相同 seed 317、batch 8、1/300 秒、50 万步，从头训练。没有修改原版实验目录。

对同一布料实例，G 是当前自由顶点梯度的每分量全局均方，L 是自身加网格边一跳的每分量均方。当前梯度与前一轮梯度共用分母 √((1−w)G+wL)。w = sigmoid(local_logit)，全网共享。初始化 local_logit = 0，交由现有的 AdamW 优化，其他参数的初始值与原版逐位相同。训练图由每个样本的自由顶点图拼成，各样本的统计量互相独立。接触力已经进入梯度，接触模板不作为统计邻居。

训练与验证使用 code/learned_rms.py 的 LearnedOptimizer。加载权重时需要使用这个类并严格加载 local_logit。code/check_rms.py 对照双精度直接计算，检查旧参数初始化、局部比例反传和 AdamW 更新。W&B 的 train/rms_local_weight 为 w，train/rms_logit_gradient 为记录步实际反传的 logit 梯度。

从本目录运行 python status.py 可与全局 RMS 训练比较相同步数吞吐和配对留出集指标。每 1 万步保存权重，第 1 万步和每 5 万步验证，结束后自动用 50 万及 45 万步权重分别回放旋转球。回放与 RMS 扫描同样仅用尺度头，每帧 15 轮，不加额外线搜索。失败记录保存在 run/rotation 下的 *_scale_only_failure.json 中。

这个对照同时改变了局部统计的引入与权重的训练。单独判断学习比例的收益还需要比较固定 50% 的训练。
