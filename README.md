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

## 合作波的机制

背叛为何会在合作占优时成片扩散，又为何总能恢复？[wp1_mechanism](wp1_mechanism/experiments.py) 用三类干预检验"过时的 $Q_D$ 使群体成为可激发介质"这一解释，环境均正常演化，$\varepsilon=0.01$。

![Q 值差的空间图与波前剖面、反事实更新的影响、崩溃深度和植入斑块的传播率](reference/wp1_mechanism.png)

**波前和不应期** 波前到达后，$Q_C$ 和 $Q_D$ 贴在一起同步下降，局部合作率约为 55% 到 60%，并非全体转为背叛。恢复时 $Q_C$ 每轮都在更新，先行回升。$Q_D$ 只靠探索更新，落在后面，两者之差先扩大到约 80，再慢慢缩小。下一次波前到来时，差值通常还没有降到零（图 a、b）。

**反事实更新** 每轮以概率 $p$ 用"只有自己改变动作"的收益和下一状态更新未选动作的 Q 值。少量更新不能稳定合作，反而使 $Q_D$ 更快追上 $Q_C$，缩短不应期。$\alpha=0.5,\gamma=0.996$ 时，$p$ 从 0 增至 0.1，两次崩溃之间的间隔由约 1,500 轮降至 400 轮，崩溃面积由 21% 升至 37%。$p$ 继续增大，崩溃逐渐变浅，最终消失（图 c）。消失的位置随 $\alpha$ 变化。

| 参数 | 崩溃消失时的 $p$ | 说明 |
| --- | --- | --- |
| $\alpha=0.5,\gamma=0.99$ 和 $0.996$ | 0.60 到 0.65 | 随机初态与合作初态一致 |
| $\alpha=0.2,\gamma=0.996$ | 0.45 到 0.50 | 随机初态与合作初态一致 |
| $\alpha=0.1,\gamma=0.996$ | 约 0.3 到 0.4 | 取决于初态，合作初态在 $p\ge0.2$ 时不再崩溃 |

崩溃面积指自身与四邻居在 $25/\alpha$ 轮内的合作率低于 75% 的格点比例。崩溃消失指 5×5 方块的合作率低于 90% 的比例不足 1%。$\alpha=0.1$ 的随机初态衰减很慢，$p\ge0.4$ 时后半段崩溃面积已不足 0.1%，但前半段仍有约 1% 的残留，$p$ 为 0.2 和 0.3 时也未完全平稳，因此该行只是粗略估计。

**崩溃深度** 崩溃期间 $Q_C\approx Q_D$，两者之差的平均漂移为零。设邻域合作率为 $f$，$v=(1-\gamma)\max Q$，合作和背叛的收益为 $P_C=8(1+4f)/5-1$ 和 $P_D=32f/5$，则

$$
f\,(v-P_C)-(1-f)(v-P_D)=\frac{0.6\,p}{1-p}
$$

从全体合作（$v=7$）出发，$p=0$ 时解得 $f=54.7\%$，与实测谷底 54.3% 接近。方程在 $p>0.52$ 时无解，即均匀的崩溃无法维持。实测的消失位置在它两侧，随 $\alpha$ 变化，这一偏离尚未解释。该式没有拟合参数，$\alpha=0.1$ 和 $0.2$ 时与实测谷底相差不超过 0.5 个百分点，$\alpha=0.5$ 时在 $p=0.5$ 处偏高 5.4 个百分点（图 d）。

**临界核和不应期** 在 $L=50$ 的全局崩溃恢复后植入方形斑块，强制其中的个体背叛若干轮，再与随机数相同、没有斑块的对照比较。距斑块 5 格以外比对照多出至少 25 个崩溃格点时，记为传播。表中斑块保持 $25/\alpha$ 轮，观察 $500/\alpha$ 轮，只统计自身没有崩溃的对照。

| 参数 | 恢复后的轮数 | $Q_C-Q_D$ 中位数 | 1×1 | 2×2 | 3×3 | 12×12 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| $\alpha=0.5$ | 0 | 46 | 0% | 0% | 0% | 0% |
| $\alpha=0.5$ | 250 | 73 | 0% | 9% | 11% | 59% |
| $\alpha=0.5$ | 500 | 64 | 0% | 30% | 67% | 100% |
| $\alpha=0.5$ | 750 | 48 | 0% | 55% | 98% | 100% |
| $\alpha=0.1$ | 0 | 34 | 0% | 0% | 0% | 0% |
| $\alpha=0.1$ | 1,500 | 81 | 0% | 0% | 0% | 8% |
| $\alpha=0.1$ | 3,000 | 72 | 0% | 59% | 62% | 97% |
| $\alpha=0.1$ | 4,500 | 52 | 0% | 78% | 95% | 100% |

恢复之初，12×12 的斑块也无法传播。不应期过后，2×2 或 3×3 的斑块已经足够，单个背叛者则需要保持更久（图 e、f）。$\alpha=0.5$ 时，恢复之初与 750 轮后的 Q 值差几乎相同，传播率却相差悬殊，所以不应期不只取决于 Q 值差。一种可能的解释是 Q 值的整体水平也需要恢复。

[反事实更新](reference/wp1_counterfactual_summary.csv) · [崩溃深度](reference/wp1_trough_summary.csv) · [植入斑块](reference/wp1_patch_summary.csv) · [Q 值周期](reference/wp1_cycle.csv)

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

**合作波的机制**

各组实验可以单独运行，4 核共需约 35 分钟，其中反事实更新最久。汇总程序中的图需要 `cycle` 组在本机生成的检查点。

```bash
python wp1_mechanism/experiments.py
python wp1_mechanism/report.py
python -m pytest tests/test_wp1_mechanism.py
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
