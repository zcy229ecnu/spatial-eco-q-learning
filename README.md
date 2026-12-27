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

## P0 因果机制解耦、解析标度、多稳态与有限尺度标度

详见完整分析报告：[P0 研究报告](docs/p0_mechanisms_multistability_fss.md)。

| 目录 / 模块 | 内容 |
| --- | --- |
| [src/spatial_eco_pgg/](src/spatial_eco_pgg/) 与 [tests/test_core_engine.py](tests/test_core_engine.py) | 统一 Numba 核心仿真引擎（逐位复现 `scan.py`）、8 类因果消融核、空间拓扑/关联长度诊断库与解析标度理论模块 |
| [p0_causal_scaling/](p0_causal_scaling/) | 80 组固定健康环境对照（$\delta=0, n\equiv 1$）、$\varepsilon$ 扫描、9 模式机制消融、Softmax $\beta$ 扫描、双时间尺度主标度律与 3 变量有效模型（含 3 张汇总图与 CSV） |
| [p0_multistability_fss/](p0_multistability_fss/) | 7 组高 $\gamma$ 多稳态点 15 种子系综 + 二维螺旋波/平面行波吸引子诊断，以及 $L\in\{25,50,75,100,150,200\}$ 有限尺度标度分析（含 3 张汇总图与 CSV） |

```bash
python -m pip install -e .
pytest -v tests/
```

## P1 严格社会困境、低 $\theta$ 活跃生态切换、空间扩散与 Weitz 反向反馈对照

详见完整分析报告：[P1 研究报告](docs/p1_dilemma_eco_coupling.md)。

| 目录 / 脚本 | 内容 |
| --- | --- |
| [p1_dilemma_eco_coupling/run_dilemma_hysteresis.py](p1_dilemma_eco_coupling/run_dilemma_hysteresis.py) | 严格社会困境（$r_{\max}\le 5$）流体共存带、4 类初始条件磁滞回线与 $\gamma$ 跨期生态保态互惠 |
| [p1_dilemma_eco_coupling/run_active_eco_theta.py](p1_dilemma_eco_coupling/run_active_eco_theta.py) | 低 $\theta\in[0.25,1.0]$ 活跃生态切换、$S_2\leftrightarrow S_1\leftrightarrow S_0$ 跨态频率与周期调制 |
| [p1_dilemma_eco_coupling/run_diffusion_scan.py](p1_dilemma_eco_coupling/run_diffusion_scan.py) | 空间环境扩散 $D\in[0,0.2]$ 多状态空间尺度 $\xi_n(D)$、$L=100$ 标度验证与非单调 $\theta_c(D)$ |
| [p1_dilemma_eco_coupling/run_weitz_comparison.py](p1_dilemma_eco_coupling/run_weitz_comparison.py) 与 [run_weitz_global_pool.py](p1_dilemma_eco_coupling/run_weitz_global_pool.py) | 局域与全局池 Weitz 反向反馈对照、反事实更新因果分水岭与 5 项双机制判据（含 4 张汇总图与 CSV） |

## P2 网络拓扑、种群异质性与工程架构重构

详见完整分析报告：[P2 研究报告](docs/p2_topology_heterogeneity_refactor.md)。仓库中所有历史侧翼脚本均已移除 `nbformat` + `exec()` 补丁并统一迁至 [`src/spatial_eco_pgg/`](src/spatial_eco_pgg/)。

| 目录 / 脚本 | 内容 |
| --- | --- |
| [src/spatial_eco_pgg/networks.py](src/spatial_eco_pgg/networks.py) 与 [legacy_compat.py](src/spatial_eco_pgg/legacy_compat.py) | 通用 CSR 网络拓扑库（方格 / 小世界 / 4-正则 / ER / BA 无标度）、异质 $(\alpha_i,\gamma_i)$ 与混合 Fermi 模仿核及零 `nbformat` 兼容层 |
| [p2_topology_heterogeneity/run_network_topology.py](p2_topology_heterogeneity/run_network_topology.py) | 小世界重连（$p\in[0,1]$）捷径同步与 5 类拓扑恒定 $r$ / 按度缩放 $r$ 双对照基准 |
| [p2_topology_heterogeneity/run_param_heterogeneity.py](p2_topology_heterogeneity/run_param_heterogeneity.py) | 连续 $(\alpha_i,\gamma_i)$ 对数无序不对称性与双峰起搏器/快慢双频牵引 |
| [p2_topology_heterogeneity/run_hybrid_q_fermi.py](p2_topology_heterogeneity/run_hybrid_q_fermi.py) | 混合 Q-learning + Fermi 社会模仿种群淬灭阈值 $\phi_c(K)$ 与严格社会困境 +18 pp 共生效应（含 3 张汇总图与 CSV） |

## 全模型参数盘点、稳态精细扫描与非学习参数对振荡及二维螺旋波的影响

详见完整分析报告：[全参数稳态与螺旋波研究报告](docs/all_params_and_spiral_waves.md)。

| 目录 / 脚本 | 内容 |
| --- | --- |
| [param_sweep_nonlearning/run_fine_cooperation_sweep.py](param_sweep_nonlearning/run_fine_cooperation_sweep.py) | 12 组模型参数 2,796 条轨迹自适应稳态扫描（90 万–540 万轮，99.25% 通过三窗口检验） |
| [param_sweep_nonlearning/run_nonlearning_osc_spirals_1.py](param_sweep_nonlearning/run_nonlearning_osc_spirals_1.py) | $r_{\max}, \varepsilon, r_{\min}, c, L$ 在 $L=50$ 与 $L=100$ 上对宏观振荡及二维螺旋波涡旋/波速/波长的定量扫描（792 组） |
| [param_sweep_nonlearning/run_nonlearning_osc_spirals_2.py](param_sweep_nonlearning/run_nonlearning_osc_spirals_2.py) | $\theta, \delta, D, n_0, f_{C,0}, \sigma_{Q,0}$ 在基准与活跃生态耦合下对振荡和螺旋波的定量扫描（1,052 组）与 Q 对齐初态对照（256 组，含 4 张汇总图与 CSV） |
