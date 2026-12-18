# 旋转球中地面接触的同起点回放

在原 30 帧里，16 帧的 FB 初始 trial 顶点全部位于硬三次的障碍平面正间距区域。保留这些帧，其余 14 帧没有投影或改造。两边共用原帧位置、速度、目标运动和逐位相同的 trial 初值。不同模型使用各自冷启动的历史、求解器和 500k 权重。比较集中在地面，几何间距直接取世界竖直坐标。该结论没有覆盖球面跟转、层间自接触或不可行起点。

每帧固定初始离地不足 1 mm 的顶点。共 14896 个顶点帧样本。paired.csv 的 tag 为 fb 或硬三次屏障倍率。gap 和 lift 分别是同一批点的高度中位数、相对起点的位移中位数，单位 μm。fraction_clear 为当前间距至少 1 mm 的比例。remaining 是到 1 mm 的正缺口总和除以初始值。1 mm 仅作共用几何标尺，不是两种接触的共同平衡位置。各帧等权取中位数。step 是相邻求解轮的高度差，不代表物理速度。

ground.csv 单独检查 FB 地面接触包，覆盖每一轮的全部地面候选。chi 为装配的法向竖直平移刚度与惯性刚度之比。rebuilt 按 enjade normal_response 逐点重算，zero_lambda 仅将传入乘子设为零重算该指标，保持几何、顺应性和接触权重固定，未干预仿真推进。active_depth_um 按当轮活跃接触统计，样本会变化。

在上级目录依次执行以下命令。
```sh
bash response_fb.sh fb
bash response_hard.sh hard_w96d1
bash paired_hard.sh hard_w96d1
FACTORS='0 4' bash paired_strength.sh
cd response
python analysis.py
```
