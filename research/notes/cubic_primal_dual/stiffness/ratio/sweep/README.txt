# 接触刚度扫描

五层布旋转球，时间步长 1/300 s，摩擦系数 0.6。沿用 615–1195 每隔 20 帧的 30 帧，逐帧冷启动 15 轮，不训练。每个档位从第 0 轮开始保持参数不变。66 组扫描，另有 26 组关键档位重复。所有帧均计入。

## 如何读数

- 上排两个存档来自 nedo-cubic-capacity 的 w96d1 与 hard_w96d1，分别使用 500k 权重和原有求解流程。初始 trial 取 contraction/init.npy 的同一可行起点。普通三次和硬三次同时缩放球、地面与布间的 k，基准 1000 N/m，半径 2 mm。硬三次同时缩放基础势与屏障。barrier 组只改屏障项系数 γ，基础三次不动，保留相同硬三次权重和可行性处理。屏障在距离低于 1 mm 时生效。按更新的载荷计算摩擦。
- 下排用同一份 official_fb/train/weights_500000.pt、同一 enjade 状态和双状态推进。prox 延续此前的普通近端三次，a 为 5e5 N/m² 乘倍率。fb 同时调法向和切向 fb_scale，默认 100。normal 和 tangent 用之前单独构建的隔离内核，只改对应尺度，另一项维持 100。只调法向也会通过法向载荷影响摩擦。求值、回代共用同一个接触包。FB scale 同时影响算法线性化与柔顺性，不能与三次 k 作数值等同。上下两排的初值、约束和接触力定义不同。
- R 是 trial 自由顶点三维力平衡向量的 RMS，单位 mN。enjade 组使用实际回写乘子独立散射，初始乘子为零。rhs 单列下一次更新看到的预求值力。上排直接使用能量梯度。K 是当轮有效接触的法向局部刚度 RMS，单位 N/m。上排使用力律导数，下排使用装配包的法向投影，均非全矩阵特征值。Z、L、T 是竖直平移法向、层间反向平移法向、层间反向平移切向相对于惯性项的方向刚度比。
- summary.csv 和 traces.csv 为第一遍。先逐帧计算区间比值再取中位数。q 为区间两端残差比的几何每步因子，不证明单调或渐近收缩。up10_15 是第 15 轮残差高于第 10 轮的帧数。pairs.csv 逐帧比较不同档位。repeat.csv 为三次独立回放。只保存 0、1、2、3、5、10、15 轮的上排曲率，其他轮的曲率栏留空。力平衡每轮都有。
- FB 默认和近端三次 1024 倍的末轮 K 接近，前面各轮 K、接触集合及切向曲率均未对齐。这个事后比较仅检验“末轮单个刚度统计量是否足够解释残差”，没有隔离完整的刚度谱或直接测位置误差。

## 结果

从 0.25 到 4 倍，普通和硬三次的 30 帧末轮绝对残差全都增加。同样的变化只作用于屏障项时，15 帧增大，配对比中位数为 0.99。FB 前三轮放大主要由法向尺度推动，后期切向尺度也有影响。FB 在 scale 400 下，第 15 轮比第 10 轮恶化的帧数达到 16–18/30。普通和硬三次的 16 倍极端组出现严重尾部误差，详见 repeat.csv。

## 复算

从当前目录的上一级执行。依赖此前的本地运行环境、检查点、几何和独立内核。新生成的屏障源码副本仅在本实验目录中使用。

```sh
bash sweep_native.sh fb prox normal tangent
bash sweep_cubic.sh w96d1
bash sweep_cubic.sh hard_w96d1
bash sweep_barrier.sh
BEGIN=1 NREP=3 LEVELS=0.25,1,4 bash sweep_native.sh fb
BEGIN=1 NREP=3 LEVELS=1,1024 bash sweep_native.sh prox
BEGIN=1 NREP=3 LEVELS=0.25,1,4,16 bash sweep_cubic.sh w96d1
BEGIN=1 NREP=3 LEVELS=0.25,1,4,16 bash sweep_cubic.sh hard_w96d1
cd sweep
python report.py
python verify.py
python plot.py
```
