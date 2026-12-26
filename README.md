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

## 波的尺度与有限尺寸

合作的崩溃和恢复在大格点上组成旋转的螺旋波。[wp2_waves](wp2_waves/) 测量波的周期、波长和速度，跟踪螺旋核，并检验格点多大时波会取代全局同步。下文以 $\alpha=0.5,\gamma=0.996,\varepsilon=0.01$ 为基准点，时间常以该参数下的波周期 $T$ 为单位。

![螺旋核、波长、平面波色散关系、核寿命、同步比例、临界边长、螺旋波寿命和核数](reference/wp2_waves.png)

**周期、波长和波速** 每次只改变一个参数，$L=200$，各 4 个种子。波前速度由局部崩溃时刻的平面拟合得到，与波长的测量互相独立，两者满足 $\lambda\approx1.06\,vT$。

| 参数 | 周期 $T$（轮） | 波长 $\lambda$（格） | 波前速度 $v$（格/千轮） | 最短环长（格） |
| --- | ---: | ---: | ---: | ---: |
| 基准点 | 1,931 | 42.7 | 20.8 | 24.5 |
| $\alpha=0.05$ | 18,961 | 37.2 | 1.9 | 22.3 |
| $\alpha=0.1$ | 9,557 | 37.8 | 3.8 | 21.8 |
| $\alpha=0.7$ | 1,364 | 45.9 | 31.2 | 27.5 |
| $\gamma=0.99$ | 1,247 | 56.6 | 42.3 | 38.5 |
| $\gamma=0.999$ | 4,184 | 38.4 | 8.7 | 20.5 |
| $\varepsilon=0.0025$ | 3,857 | 68.7 | 16.8 | 49.0 |
| $\varepsilon=0.04$ | 1,149 | 39.6 | 32.2 | 24.8 |

- $\alpha$ 几乎只改变快慢。它增大 14 倍，$\alpha T$ 始终在 948 到 967 之间，波长只增加约 23%。
- $\gamma$ 和 $\varepsilon$ 同时改变周期和波长。在扫描范围内，$T$ 约按 $(1-\gamma)^{-0.53}$ 和 $\varepsilon^{-0.43}$ 变化，这只是经验拟合。
- 在宽 24 格的环上放一个平面波，再逐步抽掉列，可以测出每个波长对应的周期，以及波还能存活的最短环长。后者就是波速与不应期的乘积。14 组参数中，二维螺旋波的周期与环上同波长平面波的周期相差都不超过 1.4%（图 c）。环宽取 48 格时最短环长不变，取 12 格时波容易中断。

**螺旋核的数量和寿命** 仓库原有的相位奇点检测要求奇点四角的振幅都不低于中位数的 15%。螺旋核中心的振幅接近零，这条规则会漏掉多数真实的核，并把其余的核切成短片段。基准点上，它平均只找到 5 个核，拟合寿命约 $0.3T$。去掉这条规则后是 19 个，拟合寿命约 $370T$（图 d）。跟踪规则与原程序相同。

| 参数，$L=200$ | 每万格的核数 | 94 个周期内消失的核 | 拟合寿命（周期） |
| --- | ---: | ---: | ---: |
| $\alpha=0.05$ | 3.8 | 0 | 未观察到消失 |
| $\alpha=0.1$ | 3.9 | 1 | 约 5,800，仅 1 次事件 |
| 基准点 | 4.7 | 19 | 368 |
| $\gamma=0.99$ | 2.4 | 192 | 18 |
| $\varepsilon=0.0025$ | 1.8 | 90 | 29 |

事件数为 4 个种子之和，寿命只统计存在超过一个周期的核。$L=100$ 与 $L=200$ 的核密度在基准点上相同（均为 4.7）。这里的密度取自第 50 至 150 个周期，之后仍会变化。

**同步概率随边长的变化** 从随机初态运行 100 个周期，每个边长 20 个种子。临界边长 $L_{50}$ 是同步比例降到一半的位置，方括号内为 95% 自助法区间。

| 参数 | $L_{50}$ | $L_{50}$ / 最短环长 | $L_{50}/\lambda$ |
| --- | ---: | ---: | ---: |
| $\varepsilon=0.04$ | 48 [45, 52] | 1.9 | 1.21 |
| $\gamma=0.999$ | 51 [48, 54] | 2.5 | 1.33 |
| 基准点 | 53 [49, 57] | 2.2 | 1.24 |
| $\alpha=0.1$ | 58 [54, 62] | 2.7 | 1.53 |
| $\gamma=0.99$ | 69 [64, 74] | 1.8 | 1.22 |
| $\varepsilon=0.0025$ | 86 [83, 90] | 1.8 | 1.26 |

临界边长与"波速 × 不应期"同量级，并随它增大，支持尺寸假设 H3，但两者不是严格的正比。以螺旋波长为单位时更一致，约为 1.2 到 1.5 个波长。

**波能维持多久** 基准点上，$L\le80$ 运行至多 2,000 个周期，$L=100$ 和 $200$ 运行 2,500 个周期（约 490 万轮）。转为同步后提前停止。

| $L$ | 种子数 | 同步 | 平面波 | 螺旋波 | 螺旋波的拟合寿命（周期） |
| ---: | ---: | ---: | ---: | ---: | --- |
| 50 | 20 | 16 | 4 | 0 | 136 [81, 248] |
| 60 | 20 | 10 | 9 | 1 | 670 [410, 1,170] |
| 80 | 20 | 5 | 11 | 4 | 1,320 [800, 2,360] |
| 100 | 12 | 3 | 2 | 7 | 4,400 [1,890, 13,600] |
| 200 | 4 | 0 | 0 | 4 | 高于 2,700 |

- **螺旋波是长寿命的亚稳态。** $L=200$ 的 4 个种子始终是螺旋波，但核成对消失，数量从 20 至 30 个降到 4 至 6 个，仍在减少（图 h）。
- **螺旋波消失后有两种归宿：** 全局同步，或没有核的平面波。后者沿边或沿对角方向绕格点一周，周期与同波长的环相差不到 1%，形成后在记录时间内没有再改变。
- **核也可以持续再生。** $\gamma=0.99$ 时噪声不断产生新的核对，$L=200$ 的核数在 2,500 个周期内稳定在 8 个左右。
- **大格点上同步与波共存。** 从同步初态出发，200 个周期后 $L=50$ 至 $200$ 的 60 条轨迹中有 59 条仍同步。随机初态在大格点上得不到同步，是因为初始过程留下了螺旋核，而不是同步态本身失稳。$L=200$ 时同步度已降到 0.62 至 0.80，更大的格点未检验。

[波的逐条结果](reference/wp2_waves.csv) · [波的汇总](reference/wp2_waves_summary.csv) · [环长与周期](reference/wp2_ring_summary.csv) · [同步比例](reference/wp2_sync_summary.csv) · [长时运行](reference/wp2_long_runs.csv) · [螺旋波寿命](reference/wp2_lifetime_summary.csv)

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

**波的尺度与有限尺寸**

四组实验可以单独运行，4 核共需约 2.5 小时，中断后可用相同命令继续。`waves` 组每个进程约需 3 GB 内存，16 GB 的机器应使用 3 个进程。汇总程序需要本机生成的检查点。

```bash
python wp2_waves/wave_experiments.py waves --workers 3
python wp2_waves/wave_experiments.py ring sync long
python wp2_waves/wave_report.py
```

测试需要另外安装 pytest。

```bash
python -m pip install pytest
python -m pytest tests/test_wp2_waves.py
```

运行 `python learning_parameter_effects/animate_patterns.py` 可以生成 $\alpha=0.5,\gamma=0.996$ 的 5 秒动画。中文标签需要系统中有中文字体。单次演示和 Notebook 支持并行更新，使用 `USE_PARALLEL = False` 可固定单条轨迹的随机数顺序。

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
