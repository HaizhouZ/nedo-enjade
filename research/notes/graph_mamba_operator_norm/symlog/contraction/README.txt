# 单跳图网络的收缩条件与测试

## 输出饱和和闭环收缩的关系

取 $T(x)=x+c\tanh(f(x)/c)$。一维时 $T'=1+\mathrm{sech}^2(f/c) f'$。原点处取 $f(x)=x$ 就得到 $T'(0)=2$。限幅只控制一步位移，无法保证相邻状态靠拢。严格收缩要约束可达状态上整个更新的增益。参见 Tsukamoto 等的收缩理论综述 和 Revay 等的递归平衡网络。

## 冻结对称正定子问题的一个充分条件

设 $Ax=b$，自由度上 $0\prec A\preceq D$，且 $D$ 为固定正对角矩阵。一个可行选择是完整对称矩阵逐行绝对值之和构成的对角阵。下述结构保留固定的对角缩放残差通路，图网络仅控制修正与更新后的记忆。

$$
v=D^{-1/2}(b-Ax),\quad (u,h^+)=G_\theta(v,h),\quad
x^+=x+D^{-1/2}(v+u).
$$

令 $G_\theta(0,0)=0$，且在联合欧氏范数下 Lipschitz 常数 $\rho<1$。这样 $(A^{-1}b,0)$ 是固定点，计算中仅需对角元的平方根倒数。feedback.py 采用无偏置通道矩阵、两两排序、按顶点度对称归一化的无向图传播 $P$，及 $[z,Pz]/\sqrt 2$ 的拼接。排序不扩张，$\|P\|_2\le 1$，拼接不扩张。每次参数更新后将三个通道矩阵的最大奇异值分别约束到至多 1，最后把整个联合输出乘以 $\rho$。推理阶段不计算奇异值。网络可表达无界的一次正齐次修正。

对同一个方程上的两个状态取差分 $\delta$。定义 $E=\|\delta x\|_A^2+\|\delta h\|^2$ 和 $\mu=\lambda_{\min}(D^{-1/2}AD^{-1/2})$。利用 $\delta v=-D^{-1/2}A\delta x$，有

$$
\begin{aligned}
E^+-E &\le -2\langle\delta v,\delta v+\delta u\rangle
 +\|\delta v+\delta u\|^2 +\|\delta h^+\|^2-\|\delta h\|^2\\
&=-\|\delta v\|^2-\|\delta h\|^2+\|\delta u\|^2+\|\delta h^+\|^2\\
&\le -(1-\rho^2)(\|\delta v\|^2+\|\delta h\|^2)\\
&\le -\mu(1-\rho^2)E .
\end{aligned}
$$

最后一步使用 $\|\delta v\|^2\ge\mu\|\delta x\|_A^2$ 和 $\mu\le1$。这个界在病态问题上可能非常慢。任意额外的无约束历史旁路都会使此推导失去依据。

## SOC-FB 试验的边界

真实求解中试探位置、anchor、乘子、活跃集、历史和记忆共同推进。实际 D 来自布料行和加接触灵敏度近似。完整系统没有验证 $A\preceq D$、对称正定性或固定度量。理论只适用于上述冻结问题。实际试验测量固定帧中两个 trial 的自由顶点位置 RMS 距离，未测整个状态的最坏方向。起始距离为 10 μm，vertical 为统一竖直平移，noise 为随机顶点位移，duplicate 为无扰动重复回放。先重新绑定试探位置，再通过原生接触和历史推进五轮。所有网络均不使用线搜索。

distance.csv 中 600 和 6000 代表训练步数，cap0.1 代表逐分量 0.1 mm 的 tanh。负编号为 JointFeedback 随机初始化，绝对值是乘到 D 上的固定倍数。例外是 -40，表示 D 乘 4 且关闭网络修正，仅保留缩放残差。该倍率用于检查灵敏度，没有任何乘子标签或训练更新。新结构和既有训练存档所处的训练阶段不同，无法用此表判断最终性能优劣。

在 graph_mamba_operator_norm 目录执行

~~~bash
(source env.sh && "$PY" symlog/contraction/feedback.py)
bash symlog/distance.sh
python3 symlog/contraction/stats.py
~~~
