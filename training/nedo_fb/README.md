# NeDO-FB · nedo-fb-natural-linear-v1

训练、验证和旋转球测试统一从 `python -m training.nedo_fb` 进入。唯一的模型定义在 [model.py](model.py)，固定参数在 [protocol.py](protocol.py)，三者都调用 [WorldBatch.run](fb.py) 更新试探状态。这个入口不从外部 NeDO 仓库、运行目录或旧训练器加载代码。

## 运行

本次构建使用 [EnJade e1ee399](https://github.com/HaizhouZ/enjade/commit/e1ee399c672af7435a19ae951bf20bc37012dde3)。完整提交号保存在 [enjade-revision.txt](enjade-revision.txt)。切换提交后请重新构建基础库和隔离扩展。旧实验的配置和权重由各自协议标识。

需要带 `torch.optim.Muon` 的 CUDA PyTorch、Triton、CuTe 和 [enjade 的 nedo 分支](https://github.com/HaizhouZ/enjade/tree/nedo)。先按 enjade 的构建说明编译原生库，再在本仓库根目录创建配对接触扩展。已有可用 `.enjade-training/ready` 的环境可跳过构建。

```bash
export ENJADE_ROOT="$(realpath ../enjade)"
python -m pip install -e . -r "$ENJADE_ROOT/requirements-kernel.txt"
python training/build_pair_contact.py
```

激活训练环境，从仓库根目录执行。将 `NEDO_DATASET` 指向含 `recorded_roots.txt` 的数据目录。五层旋转球使用本地数据文件 `data-fb/rotation/{full,settled}.npz`，它们不随 Git 分发。

```bash
export NEDO_DATASET="$PWD/../dataset"
python -m training.nedo_fb inspect
python -m training.nedo_fb train outputs/natural-v1
python -m training.nedo_fb inspect outputs/natural-v1/weights_500000.pt
python -m training.nedo_fb validate outputs/natural-v1/weights_500000.pt outputs/natural-v1/held_out.json
python -m training.nedo_fb rotate outputs/natural-v1/weights_500000.pt outputs/natural-v1/rotation.json
```

默认从零训练 500,000 步。`--init-seed` 只设置网络初始化，数据和验证种子保持 317。初始化种子写入每份权重和恢复点。加 `--steps 512` 可在单独目录做启动检查，学习率仍按全程计算。每 10,000 步和最后一步保存权重与恢复点。第 10,000 步、每 50,000 步及结束时自动验证。指标写入 `train.jsonl`，不自动上传。手动验证和测试需要新的输出文件名。

重复同一训练命令会从 `checkpoint.pt` 恢复参数、优化器和采样器随机状态，重新创建仿真世界并冷启动模型历史。恢复点不保存完整的在途轨迹。旧权重或配置不匹配时直接报错，即使所有张量形状一致。修改前向、更新规则或目标时应同时更新版本号。

## 固定行为

- 每个自由顶点输入九维。当前梯度和上一轮梯度共用当前样本自由分量的 RMS，上一轮位移除以上一轮尺度。保留 LayerNorm、单跳邻域均值和残差连接。隐藏宽度 96。
- 方向头直接输出三维向量。尺度头对每个样本的顶点特征取均值，预测三个对数尺度增量。初始尺度 1e-4，位移等于方向逐分量乘以更新后的尺度。输入没有 softclip，两个头都没有 tanh 或硬裁剪。非有限量和失效仿真状态仍会被检查。
- 同一条连续轨迹保留梯度、位移和对数尺度，跨轮不反传。换样本时清空。数据集只提供起始状态和运动边界。enjade 负责原生布料装配和双状态推进，使用 hybrid DAT 和本地 SOC-FB 乘子恢复。训练、验证和旋转球均关闭线搜索。
- 每轮优化冻结的 Schur 二次增量 `0.5 dᵀAd − bᵀd` 加更新后 trial 的 SOC-FB 项。前者对位移的梯度为 `Ad − b`，后者通过乘子恢复反传。力平衡 RMS 单独报告，按自由顶点计算。训练日志的 merit 和 force_rms_N 是最近一次更新的有效样本均值。
- 每个头分别做逐样本反传 L2 归一化。批量 8，种子 317，固定 dt 为 1/300 秒，训练迭代预算从 10、20、30 抽取，验证和旋转球每帧 15 轮。使用编译的 PyTorch Muon、融合 AdamW 和 CUDA Graph。
- 验证每个留出场景族固定取一个起点。旋转球从第 601 帧开始，默认 600 帧。失效时保留诊断并返回失败。比较跟转角时要固定起点、线搜索设置和迭代预算。

## 回归检查

```bash
python -m unittest discover -s training/tests -p test_nedo_fb.py
python -m training.nedo_fb.check_formula
```

第二项只比对二次增量及其位移梯度表达式与 [Natural.lean](Natural.lean) 中的定义。它不验证整个 CUDA 实现。
