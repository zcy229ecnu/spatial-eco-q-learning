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

## Issue #5 第 1 周 · 独立复现收益反馈与状态分档

[复现脚本](learning_parameter_effects/week1_reproduce.py) 将收益反馈 `R` 和状态分档 `S` 设为两个独立开关。`R=1` 使用随环境变化的收益乘数，`R=0` 将乘数固定为 8。`S=1` 按本地环境选择 Q 表的行，`S=0` 从首轮决策到自举更新都只用第 2 行（从 0 编号）。

脚本用相同的随机数流逐块比较 `11` 组与原程序 `advance_fixed` 的轨迹和最终数组，再检查改动未使用的 Q 行会不会影响单行结果，并逐种子核对 `00` 组在不同 θ 下的动作序列摘要。

用种子 4101–4106 运行原参数下的 18 万轮实验，再对 θ = 0.60 单独运行 90 万轮。

```bash
python learning_parameter_effects/week1_reproduce.py --rounds 180000 --workers 32
python learning_parameter_effects/week1_reproduce.py --theta 0.60 --rounds 900000 --workers 32
python learning_parameter_effects/week1_summary.py
```

每个条件的 CSV 和 JSON 记录各条轨迹的种子、随机流、Q 表、环境、最终动作及分块动作摘要。本地生成的 NPZ 另存最终数组和分块轨迹。直接运行时每条轨迹只用 `seed + 50000` 播种一次。指定 `--resume` 续跑时，程序用 `seed + 50000 + previous_rounds` 重新播种。

[各组结果](learning_parameter_effects/week1_results/week1_summary.csv) · [逐种子交互量](learning_parameter_effects/week1_results/week1_interaction_by_seed.csv) · [交互量汇总](learning_parameter_effects/week1_results/week1_interaction_summary.csv)

## Issue #5 第 2 周 · 用新种子确认交互效应

[确认实验](learning_parameter_effects/week2_confirm.py) 用 5101–5120 这 20 个新种子分别运行四组 R/S 条件。主检验点为 θ = 0.60，对照点为 1.00 和 0.35。每个种子下的组别顺序随机打乱并记录，同一种子的四组共用探索随机流。固定时长为 90 万轮，分析末 60 万轮。

同一种子、同一 θ 下，只要有一组未通过分窗检查，四组就一起延长到 180 万轮，分析末 120 万轮。续跑从原快照开始，用 `seed + 950000` 重新播种。固定时长和延长结果分别保存。

在仓库根目录运行完整实验。

```bash
python learning_parameter_effects/week2_confirm.py --workers 32
```

如需分批，用 `--seed-start` 和 `--seed-end` 指定互不重叠的种子范围。每批在独立的工作目录中运行，分别保存各批生成的 `learning_parameter_effects/week2_results` 目录。假设两批结果已分别放在下列两个目录中，可执行以下命令合并。

```bash
python learning_parameter_effects/week2_merge.py --part learning_parameter_effects/week2_parts/dwh --part learning_parameter_effects/week2_parts/cxh --output learning_parameter_effects/week2_results
```

对每个种子先计算交互量及不同 θ 间的配对差，再以种子为单位进行 10000 次自助重采样，估计 95% 区间。

[固定时长结果](learning_parameter_effects/week2_results/week2_fixed_summary.csv) · [逐种子交互量](learning_parameter_effects/week2_results/week2_interaction_by_seed.csv) · [配对区间](learning_parameter_effects/week2_results/week2_bootstrap.csv) · [续跑记录](learning_parameter_effects/week2_results/week2_extended_trajectory.csv)

## Issue #5 第 3 周 · 检验替代解释

[研究设计与结果](learning_parameter_effects/week3_results/README.md) · [逐种子效应](learning_parameter_effects/week3_results/week3_comparison_by_seed.csv) · [配对区间](learning_parameter_effects/week3_results/week3_bootstrap.csv) · [访问频次和驻留时间](learning_parameter_effects/week3_results/week3_visits.csv)

在仓库根目录复跑。默认会重新生成第 2 周的单行快照。若已有相应的 90 万轮 NPZ，可给第一条仿真命令添加 `--snapshots 目录`。汇总依赖仓库内第 2 周固定时长的逐轨迹 CSV。

```bash
python learning_parameter_effects/test_week3.py
python learning_parameter_effects/week3_confirm.py --workers 32 --output learning_parameter_effects/week3_parts/all
python learning_parameter_effects/week3_merge.py --part learning_parameter_effects/week3_parts/all --check-arrays
python learning_parameter_effects/week3_figure.py
```

分批运行时用 `--seed-start` 和 `--seed-end` 指定闭区间。可继续按种子升序、θ 依次为 0.60、1.00、0.35 的顺序用 `--offset`（从 0 开始）和 `--count` 切分。每批使用独立的输出目录，合并时对每个目录传一次 `--part`。重复或缺失条件会触发错误。

若保留了第 2 周的 00、10、11 组 NPZ，可在汇总命令中为每个种子分批目录添加一次 `--week2-part 目录`，核对单行快照、复制后的 Q 以及重跑基线的每个时间块和最终数组。

仅用仓库内的 CSV 重算区间和图形时，执行以下两条命令。

```bash
python learning_parameter_effects/week3_merge.py --part learning_parameter_effects/week3_results
python learning_parameter_effects/week3_figure.py
```

## Issue #5 第 4 周 · 局部合作回落、恢复与空间同步

[研究报告与复跑方法](learning_parameter_effects/week4/README.md) · [局部与全局指标](learning_parameter_effects/week4/results/outcomes.png) · [时空图与事件对齐](learning_parameter_effects/week4/results/spacetime.png) · [阈值敏感性](learning_parameter_effects/week4/results/sensitivity.png) · [逐种子配对区间](learning_parameter_effects/week4/results/paired.csv)

在 θ = 0.60、α = 0.5、γ = 0.996 时，以固定 10 × 10 区域的 50 轮合作率跌破 0.70 为回落、回到 0.85 为恢复。按本地环境分档后，L = 50 和 100 下的回落频率都下降，恢复时间缩短。较浅的回落反而更多，罕见的深回落恢复更慢。放大格点后局部波动仍在，全局振幅减小伴随区域间失步。
