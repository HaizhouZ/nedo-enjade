# 五层旋转球固定 60 帧

从 fb_native_ep 目录运行 bash fixed60.sh，再运行 python fixed60/report.py 和 python fixed60/plot.py。输入文件校验值见 sha256.txt。固定使用 PCG5x8_settled 的 q，帧号 605 到 1195，间隔 10。每帧按原回放脚本独立冷启动。两边从同一个快照恢复。检查 trial、接触键、状态、接触几何和插值模板，并对照上次 common.npz 的初始球面接触记录。原始 FB500 不启用后来增加的割线修正。PCG 每轮 8 次内迭代，原生线搜索。双方各 15 轮，300 Hz，摩擦系数 0.6。

每次更新后，在 trial 上用布与球之间的接触乘子计算 sum(mu L |v_t| + lambda_t dot v_t) / sum(mu L |v_t|)。逐帧比值保留在 frames.csv，分母为零记为 nan。仅该轮的配对统计跳过对应帧。rounds.csv 列出中位数、均值、有效对数和严格小于计数。第一轮两边均接近 100%，微小浮点差异无实际胜负含义。原始 contact.npz 键为 帧号_方法_轮次，0 表示 PCG。每行字段依次为法向载荷、切向力大小、摩擦半径、修正间隙、法向 FB、切向速度大小、切向 FB、切向功率、耗散缺口、法向柔度、平均切向柔度。

## FB 法向与解析切向实验

从上级目录执行 bash hybrid60.sh 和 python fixed60/hybrid_report.py。复用同一份 contact.npz 作为基线。hybrid60.py 逐帧核对起始球面接触。primal_tangent.py 针对当前 300 Hz 纯网格场景，在 trial 更新后、dual 写回前及刷新接触后、计算 RHS 前均重算切向力。保留 FB 法向装配和法向曲率，切向使用当前恢复的法向乘子与官方 0.01 m/s 平滑律，覆盖布球和布布网格接触。只统计布球接触。该实现仅供当前 FB500 推理对照，未修改 enjade 原仓库，未重训。低速下平滑律不等价于严格静摩擦。混合与原始 FB500 的第 985、1005 帧第 3 轮均无有效分母，缺口百分比使用 58 对，其余轮使用 60 对。RHS 是各自本构下的自由顶点装配残差。PCG 未采集该项。

## 恢复后追加一次原生切向 FB 更新

在上级目录执行 `bash gs60.sh` 和 `python fixed60/gs_report.py`。gs60.py 在相同的 60 帧逐帧校验初始布球接触。fb_tangent_sweep.py 在每轮原生恢复后、写回前，用当前 trial 和新法向乘子执行一次 radial_tangent_response 和圆盘投影。所有网格接触参与更新，耗散只统计布球。没有替换摩擦律，更新顺序与原生不同。gs_verify.py 检查零滑移保留、滑动和零载荷。

gs_frames.csv 为逐帧数据，gs_rounds.csv 默认报告中位数。pct 是每帧耗散缺口占最大摩擦耗散功率的百分比，按三方有效交集统计。weighted_slip_mps 是按摩擦半径加权的切向相对速率。PCG 未保存 RHS。三个分支均单独冷启动，每帧 15 轮，不能据此推断长轨迹稳定性。
