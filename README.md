# 空间生态反馈公共物品博弈与独立 Q-learning

**Spatial eco-evolutionary public goods game with independent Q-learning**

This project studies how the learning rate and discount factor affect cooperation, recurrent drops in cooperation, and the growth of spatial clusters. Each agent plays in five overlapping groups on a periodic square lattice. Local cooperation changes the environment, which in turn changes the public goods multiplier and the state observed by each learner.

## 快速运行

在仓库根目录使用 Python 3.13。实验使用 Python 3.13.5。短程验证比较扫描程序与多时刻斑图 Notebook 的 50 轮分块均值和最终数组，包含三组参数，每组 2,000 轮。

```bash
python -m pip install -r requirements.txt
python learning_parameter_effects/scan.py --verify-only
```

运行 [单次仿真脚本](plot_spatial_patterns.py) 可以生成末轮合作策略和局部环境的 PNG 与 PDF。

```bash
python plot_spatial_patterns.py
```

在 Jupyter 中可以直接运行[多时刻斑图](plot_spatial_snapshots.ipynb)、[末轮斑图](plot_spatial_patterns.ipynb)和[两种折扣因子的时间序列](gamma_timeseries_style/gamma_cooperation_comparison.ipynb)。前两个示例使用 18 万轮，第三个示例读取仓库内两条由种子 2026 的扫描轨迹按对数间距抽取的合作率序列。

## 模型

每个格点有四个最近邻，行和列分别采用周期边界。动作 $a_i=1$ 表示合作，$a_i=0$ 表示背叛。初始时随机选取一半智能体作为合作者，局部环境 $n_i$ 在 $[0,1)$ 上均匀取样，Q 表元素服从标准正态分布。

每个智能体有自己的 $3\times 2$ Q 表。决策状态取决于自身环境，三个区间为 $[0,1/3)$、$[1/3,2/3)$ 和 $[2/3,1]$。每轮同步选择动作，以概率 $\varepsilon$ 等概率探索两个动作，其余时候选 Q 值较大的动作，平局选背叛。

设 $G_j$ 为以 $j$ 为中心的五人组。用当轮动作和更新前的环境计算组内合作率、协同因子与玩家的平均净收益。

$$
x_j(t)=\frac{1}{5}\sum_{k\in G_j}a_k(t),\qquad
r_j(t)=r_{\min}+(r_{\max}-r_{\min})n_j(t)
$$

$$
\pi_i(t)=\frac{c}{5}\sum_{j\in G_i}r_j(t)x_j(t)-c\,a_i(t)
$$

组中心的环境根据该组合作率更新。$\mathcal N_i$ 为四个最近邻。基准实验中 $D=0$，每组至少有三人合作时，环境向恢复方向变化。

$$
n_i(t+1)=\mathrm{clip}_{[0,1]}\left[n_i(t)+\delta\left(x_i(t)-\frac{1}{1+\theta}\right)
+D\sum_{j\in\mathcal N_i}(n_j(t)-n_i(t))\right]
$$

用新环境确定下一状态 $s_i'$。每位智能体只更新当前状态 $s_i$ 和当轮所选动作 $a_i$ 对应的表项。

$$
Q_i^{t+1}(s_i,a_i)=(1-\alpha)Q_i^t(s_i,a_i)
+\alpha\left[\pi_i(t)+\gamma\max_{a'}Q_i^t(s_i',a')\right]
$$

## 学习参数的影响

基准设置为 $L=50$、$N=2500$、$\theta=1$、$\delta=0.1$、$r_{\min}=4$、$r_{\max}=8$、$\varepsilon=0.01$、$D=0$、$c=1$。每组参数从随机初态出发，使用种子 2026、2027 和 2028。

| 学习率 $\alpha$ | 折扣因子 $\gamma$ | 平均合作率 | 波动跨度（百分点） | 后期表现 |
| ---: | ---: | ---: | ---: | --- |
| 0.1 | 0.1 | 99.50% | 0.07 | 平稳高合作 |
| 0.1 | 0.9 | 98.58% | 5.21 | 间歇回落 |
| 0.1 | 0.996 | 93.80% | 42.70 | 近周期振荡，低谷间隔约 20,100 轮 |
| 0.5 | 0.996 | 90.86% | 40.35 | 近周期振荡，低谷间隔约 2,750 轮 |

这四组均运行 180 万轮，取末尾 120 万轮统计。先按 50 轮分块平均合作率，再对每条轨迹计算 $P_{95}-P_5$，最后对三个种子取平均。近周期判定要求至少六个突出度达到 5 个百分点、相隔至少 500 轮的低谷，三个后期窗口均出现低谷，且低谷间隔的变异系数不超过 0.2。

![学习率与折扣因子对平均合作率、波动跨度、回落频率和近周期振荡的影响](reference/fig01_parameter_maps.png)

[128 组参数汇总](reference/parameter_summary.csv) · [384 条轨迹的统计与分窗检查](reference/per_seed_results.csv) · [分状态 Q 值差和状态密度](reference/fig04_q_gap_state_density_2x2.png) · [空间相位](reference/spatial_cooperation_phase.png) · [团簇生长](reference/cluster_growth_during_oscillation.png)

## 约化理论

合作波能否只用几个变量描述？[wp3_theory](wp3_theory/) 从学习规则推导每个格点两个变量的平均场方程：价值水平 $v=(1-\gamma)\max Q$ 和 Q 值差 $d=Q_C-Q_D$。推导见 [derivation.md](wp3_theory/derivation.md)。方程只适用于环境饱和（$n=1$）的区间。

![崩溃轨迹、恢复阈值、平面波周期、约化方程的螺旋波、周期对比和随学习率的修正](reference/wp3_theory.png)

**方程** 时间用 $\tau=\alpha t$ 计，$G$ 为他人合作带来的收益，$V=\max(Q_C,Q_D)$，$c$ 为平均动作。

$$
\frac{dQ_C}{d\tau}=c\,(G+0.6+\gamma V-Q_C),\qquad
\frac{dQ_D}{d\tau}=(1-c)(G+\gamma V-Q_D)
$$

$d>0$ 时 $c=1-\varepsilon/2$，$d<0$ 时 $c=\varepsilon/2$，$d=0$ 时 $c$ 取使 $d$ 保持为零的值。方程不含 $\alpha$，所以 $\alpha$ 主要改变快慢，$\alpha T$ 几乎不变。

- **崩溃是两个 Q 值贴在一起下滑。** 合作率由 $v$ 唯一决定，$v\ge6.1$ 时与固定 $v$ 的模拟相差不超过 0.5%。$\alpha\le0.1$ 时，微观模拟在恢复之前与方程的 $v$ 相差不超过 0.03（图 a）。
- **恢复早于平均场的预测。** 方程中的滑动态到 $v=5.46$ 才消失，微观模拟在 5.8 到 6.0 就恢复。原因是动作逐轮随机交替，合作区在 $v<6.15$ 时就能侵入滑动区（图 b）。这个阈值由固定 $v$ 的模拟单独测得，没有用到周期。

**平面波** 在实测波长处比较 14 组参数的周期，实测值取自 WP2（[#11](https://github.com/zcy229ecnu/spatial-eco-q-learning/pull/11)）。

| | 周期误差的中位数 | 误差范围 |
| --- | ---: | ---: |
| 只用方程 | 9.4% | +5.6% 至 +18.2% |
| 加入恢复阈值 | 4.1% | −1.5% 至 +12.6% |

加入恢复阈值后，$\alpha\le0.3$ 的四组误差不超过 1.6%。误差最大的是 $\varepsilon=0.0025$（图 c、e）。

**螺旋波** 约化方程在 $200\times200$ 格点上维持稳定旋转的螺旋波，36 个周期后四个核都还在（图 d）。但波长偏短：加入恢复阈值后为 25 至 31 格，是实测的 45% 至 67%，周期相应偏短 5% 至 14%。只用方程时周期误差不超过 7.6%，但这是波长偏短与平面波周期偏长互相抵消的结果。方程中能维持波的最短环长也只有实测的 40% 至 64%，两处偏差可能同源，原因尚未查明。

**同步振荡的周期** 均匀方程的静息态是稳定的，同步振荡要靠探索噪声反复触发。把学习规则在全体合作附近线性化，统计 Q 值差降到零的累计次数，达到固定次数时记为崩溃。该次数只用基准点 $\alpha=0.5,\gamma=0.996,\varepsilon=0.01$ 确定，约为 31。

$L=50$、19 组参数、各 3 个种子的比较中，17 组误差不超过 7%，中位数 2.6%。例外是 $\alpha=0.5$ 时的 $\gamma=0.999$（+16%）和 $\gamma=0.99$（−11%）。$\alpha=0.5$ 的 9 组可以拟合为

$$
\alpha T\approx\frac{A}{1-\gamma}+B\,\frac{2}{\varepsilon}
$$

| | $A$ | $B$ | 最大误差 |
| --- | ---: | ---: | ---: |
| 微观模拟 | 3.41 | 2.28 | 14% |
| 理论 | 3.57 | 1.96 | 22% |

$A$ 中有 0.76 来自崩溃本身，其余来自价值的松弛。$B$ 来自未选动作的滞后。两项相加只是双指数过程的近似。其他 $\alpha$ 需要乘一个修正因子，理论也能给出（图 f）：

| $\alpha$ | 0.05 | 0.1 | 0.2 | 0.3 | 0.5 | 0.7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 微观模拟 | 1.74 | 1.52 | 1.31 | 1.19 | 1.06 | 0.94 |
| 理论 | 1.73 | 1.50 | 1.32 | 1.21 | 1.06 | 0.91 |

$\alpha$ 越小，各格点的 Q 值差越集中，要等平均值降得更低才有格点触发崩溃，所以 $\alpha T$ 更长。行波由相邻的崩溃区触发，不需要等待成核，因此没有这项修正。

**植入斑块** 方程低估了斑块的传播能力。斑块保持 25 个单位时间，方程要到恢复后 775 至 925 个单位时间才允许传播，WP1（[#10](https://github.com/zcy229ecnu/spatial-eco-q-learning/pull/10)）中 2×2 及更大的斑块在 300 左右就有约六成以上能传播。方程没有包含 Q 值差在格点之间的分散，这可能是主要原因。

[波](reference/wp3_waves_summary.csv) · [同步周期](reference/wp3_sync_summary.csv) · [公式系数](reference/wp3_formula_summary.csv) · [恢复阈值](reference/wp3_recovery.csv) · [植入斑块](reference/wp3_patch.csv)

## 复现原实验

扫描程序在每条轨迹内部按固定顺序更新，轨迹之间并行。各组合先运行 90 万轮，随后依据[参数汇总表](reference/parameter_summary.csv)中的目标轮数分段延长。使用 `--reproduce` 可按原实验的续跑顺序和随机数种子执行。运行中断后可用相同命令继续。

**代表性参数组合**

```bash
python learning_parameter_effects/scan.py --reproduce --point 0.1 0.1 --point 0.1 0.9 --point 0.1 0.996 --point 0.5 0.996
python learning_parameter_effects/analyze.py --partial
```

**完整扫描与绘图**

```bash
python learning_parameter_effects/scan.py --reproduce
python learning_parameter_effects/analyze.py
python learning_parameter_effects/figures.py
```

完整扫描包含 8 个学习率、16 个折扣因子和 3 个种子。最长的组合运行 1,260 万轮。每条轨迹取后期约三分之二的样本，分为三个等长窗口，检查合作率均值、合作率标准差和平均环境的变化。每个组合的检查点存放在 `learning_parameter_effects/checkpoints/`，统计表和图像保存在各脚本所在目录。

**Q 值、空间相位和团簇**

完成代表性参数组合或完整扫描后，可执行以下脚本。回放会核对合作率、环境序列和最终状态。分状态 Q 值只对当时处于该状态的智能体取平均。团簇按四邻居连通，用每个格点 50 轮内的合作比例划分，主阈值为 75%。

```bash
python learning_parameter_effects/q_state_dynamics/replay.py
python learning_parameter_effects/q_state_dynamics/figures.py
python learning_parameter_effects/q_state_dynamics/compact_figure.py
python learning_parameter_effects/spatial_wave_check/replay_spatial.py
python learning_parameter_effects/spatial_wave_check/diagnose.py
python learning_parameter_effects/spatial_wave_check/track_candidates.py
python learning_parameter_effects/spatial_wave_check/figure.py
python learning_parameter_effects/spatial_wave_check/candidate_ring_figure.py
python learning_parameter_effects/cluster_growth_check/analyze.py
python learning_parameter_effects/cluster_growth_check/figure.py
```

运行 `python learning_parameter_effects/animate_patterns.py` 可以生成 $\alpha=0.5,\gamma=0.996$ 的 5 秒动画。中文标签需要系统中有中文字体。单次演示和 Notebook 支持并行更新，使用 `USE_PARALLEL = False` 可固定单条轨迹的随机数顺序。

**约化理论**

各组可以单独运行，16 核共需约 17 分钟，其中螺旋波最久。`spiral` 需要先有 `recovery` 和 `ring` 的结果。汇总程序需要 `spiral` 和 `sync` 在本机生成的检查点。

```bash
python wp3_theory/experiments.py
python wp3_theory/report.py
```

测试需要另外安装 pytest。

```bash
python -m pip install pytest
python -m pytest tests/test_wp3_theory.py
```

## 其他实验

| 脚本 | 内容 |
| --- | --- |
| [periodic_search.py](periodic_theta1/periodic_search.py) 和 [change_learning.py](periodic_theta1/change_learning.py) | 搜索周期振荡，再从相同的振荡快照改变学习参数 |
| [scan_ratio.py](ratio_transition_current/scan_ratio.py) | 比较协同因子比值与初始条件 |
| [compare_delta.py](delta1_current/compare_delta.py) | 比较环境更新步长和状态切换 |
| [check_coexistence.py](coexistence_current/check_coexistence.py) | 检查合作与背叛偏好的共存情况 |
| [refine_rmax.py](rmax_rise_current/refine_rmax.py) 和 [continue_rmax.py](rmax_rise_current/continue_rmax.py) | 加密扫描 $r_{\max}$ 并延长未通过分窗检查的轨迹 |
| [snapshots_gamma09](snapshots_gamma09/) | 复现 $100\times100$ 格点上的 $\gamma=0.9$ 案例并执行机制对照 |

同一行内的脚本按列出顺序运行。大网格案例先运行 `run_case.py`，再将其输出的 `PHASE_CACHE` 路径作为 `--candidates` 参数传给 `plot_case.py` 和 `render_animation.py`。`diagnose_oscillation.py` 读取同一案例的参数，比较冻结环境、冻结 Q 表和固定邻居贡献的结果。
