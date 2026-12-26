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

这四组的三个种子各自处于同一种时空状态，因此可以直接平均。其他参数和更大的格点未必如此，见[按时空状态分类](#按时空状态分类)。这四组均运行 180 万轮，取末尾 120 万轮统计。先按 50 轮分块平均合作率，再对每条轨迹计算 $P_{95}-P_5$，最后对三个种子取平均。近周期判定要求至少六个突出度达到 5 个百分点、相隔至少 500 轮的低谷，三个后期窗口均出现低谷，且低谷间隔的变异系数不超过 0.2。

> **基准区间后期环境饱和。** 384 条扫描轨迹的后期平均环境都在 0.99 以上。在上表四组参数上把环境固定为 $n=1$，回落、振荡和波依旧出现，幅度和周期几乎不变。这一区间的动态来自学习，不能作为生态反馈起作用的证据。$n=1$ 时 $r=8$，多合作一次的单轮净收益为 $8/5-1=0.6>0$，后期也不是社会困境。

![学习率与折扣因子对平均合作率、波动跨度、回落频率和近周期振荡的影响](reference/fig01_parameter_maps.png)

图中每格是三个种子的平均。其中 9 格混合了两种状态，应改用[分状态统计](reference/wp0_scan_summary.csv)。

[128 组参数汇总](reference/parameter_summary.csv) · [384 条轨迹的统计与分窗检查](reference/per_seed_results.csv) · [分状态 Q 值差和状态密度](reference/fig04_q_gap_state_density_2x2.png) · [空间相位](reference/spatial_cooperation_phase.png) · [团簇生长](reference/cluster_growth_during_oscillation.png)

## 按时空状态分类

同一组参数的不同种子可能进入不同的时空状态。例如 $\alpha=0.1,\gamma=0.999$ 的三个种子，一个全局同步，跨度 44 个百分点；两个是螺旋波，跨度 13 和 15 个百分点。对它们取平均得到的数值不属于任何一条轨迹。[wp0_baseline](wp0_baseline/) 先给每条轨迹分类，再在同一状态内统计。

![128 组参数的时空状态、三种结构的斑图、状态数随格点边长的变化和各种子的波动跨度](reference/wp0_regimes.png)

每条轨迹取后期约三分之二，把每 50 轮内的合作比例按 $2\times2$ 格点合并，再做标准差为 2 个格点的高斯平滑。同步度 $\chi$ 是全局合作率的标准差与局部合作率标准差之比，所有格点同起同落时为 1，局部周期互相抵消时趋于 0。

| 状态 | 判据 |
| --- | --- |
| 平稳 | 局部标准差低于 0.02 |
| 切换 | 三个窗口的 $\chi$ 跨过 0.6，且相差至少 0.3 |
| 全局同步 | $\chi\ge0.6$，再按上文的近周期判据分为近周期和间歇 |
| 波 | $\chi<0.6$，局部自相关主峰不低于 0.6。半数以上相位图含相位奇点的记为螺旋波，否则相位绕格点一周不归零的记为平面波 |
| 不规则局部活动 | 其余轨迹 |

**原扫描，$L=50$。** 384 条轨迹中，平稳 109 条，全局同步 137 条（近周期 114，间歇 23），波 9 条（螺旋 8，平面 1），不规则局部活动 129 条。波只出现在 $\gamma\ge0.996$，这 9 条中有 7 条在 $\gamma=0.999$。其中 8 条也通过了近周期判据，可见只看全局低谷间隔分不开同步和波。128 组参数中有 9 组混合了两种状态。

**格点放大后，全局同步让位于螺旋波。** 每组 12 个种子，格内依次为同步、波、切换的种子数。$\alpha=0.1$ 运行 60 万轮，$\alpha=0.5$ 运行 40 万轮。

| $\alpha,\gamma$ | 环境 | $L=50$ | $L=100$ | $L=200$ |
| --- | --- | ---: | ---: | ---: |
| 0.1, 0.996 | 演化 | 9 / 2 / 1 | 0 / 12 / 0 | 0 / 12 / 0 |
| 0.1, 0.996 | 固定 $n=1$ | 9 / 2 / 1 | 1 / 11 / 0 | 0 / 12 / 0 |
| 0.5, 0.996 | 演化 | 5 / 4 / 3 | 0 / 12 / 0 | 0 / 12 / 0 |
| 0.5, 0.996 | 固定 $n=1$ | 9 / 1 / 2 | 0 / 12 / 0 | 0 / 12 / 0 |

**固定环境几乎不改变各状态内的数值。** 周期在同步态取全局低谷间隔的中位数，在波态取局部周期。跨度为种子均值，单位为百分点。

| $\alpha,\gamma$ | 状态 | 周期，演化 / 固定 | 跨度，演化 / 固定 |
| --- | --- | ---: | ---: |
| 0.1, 0.996 | 同步，$L=50$ | 20,125 / 20,075 | 42.7 / 42.4 |
| 0.1, 0.996 | 波，$L=200$ | 9,550 / 9,550 | 2.1 / 2.5 |
| 0.5, 0.996 | 同步，$L=50$ | 2,750 / 2,750 | 40.3 / 40.0 |
| 0.5, 0.996 | 波，$L=200$ | 1,950 / 1,950 | 2.7 / 3.1 |

另外两组代表性参数没有出现持续的波：

- $\alpha=0.1,\gamma=0.1$ 在三种边长和两种环境下全部平稳。
- $\alpha=0.1,\gamma=0.9$ 是由局部成核、再扫过整个格点的回落，跨度始终约 5 个百分点。$L$ 从 50 增至 200，低谷间隔的中位数从约 32,000 轮降到 15,000 轮，$\chi$ 从 0.88 降到 0.66。$L=200$ 时已接近同步的下限，12 个种子中有 2 个落在同步之外。

**解读时需要注意**

- $L=50$ 的状态比例与运行长度有关。$\gamma=0.996$ 的 7 条切换轨迹全部由波转为同步，没有反向的例子。$\alpha=0.5$ 时演化与固定环境的同步数为 5 和 9，在 12 个种子下差异不显著（Fisher 精确检验 $p=0.21$）。
- $L=200$ 的波在 40 万至 60 万轮内稳定。更长时间后是否仍存在，尚未检验。
- 阈值在试验轨迹和首批结果上确定。$\chi$ 的阈值在 0.5 到 0.65 之间变动时，扫描中最多 12 条、尺寸实验中最多 4 条轨迹改变状态。波与其他状态的划分对自相关阈值 0.5 到 0.7 不敏感。

[扫描的逐条分类](reference/wp0_scan_per_seed.csv) · [扫描的分状态统计](reference/wp0_scan_summary.csv) · [尺寸与固定环境实验的逐条结果](reference/wp0_ensemble_per_seed.csv) · [分状态统计](reference/wp0_ensemble_summary.csv)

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

**时空状态分类**

下列程序不依赖上面的检查点。更新内核与 `scan.py` 逐位一致，`scan` 会按原续跑顺序重算 384 条轨迹，并与已发表的统计逐条核对。4 核机器上两步分别约需 80 和 45 分钟，中断后可用相同命令继续。

```bash
python wp0_baseline/run.py ensemble
python wp0_baseline/run.py scan
python wp0_baseline/summarize.py
```

测试需要另外安装 pytest。

```bash
python -m pip install pytest
python -m pytest tests
```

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
