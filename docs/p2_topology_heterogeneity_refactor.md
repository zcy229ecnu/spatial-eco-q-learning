# P2 研究报告：网络拓扑、种群异质性与工程架构重构

本报告系统完成 [Issue #1](https://github.com/zcy229ecnu/spatial-eco-q-learning/issues/1) 的 **【P2】网络拓扑、种群异质性与工程架构重构** 全部任务，从网络拓扑结构、个体学习参数异质性、Q-learning 与 Fermi 社会模仿混合种群三个维度严格检验陈旧 $Q_D$ 滞后雪崩振荡与严格社会困境合作的鲁棒性，并完成全仓库的工程架构统一重构。

---

## 一、工程架构重构（零 `nbformat` / 零 `exec()`）

### 1.1 统一核心仿真包扩展
在 [`src/spatial_eco_pgg/`](../src/spatial_eco_pgg/) 中新增两个核心模块：
- **[`src/spatial_eco_pgg/networks.py`](../src/spatial_eco_pgg/networks.py)**：通用压缩稀疏行（CSR）网络拓扑库与 Numba 并行仿真核：
  - 内置 5 类平均度严格匹配 $\langle k\rangle=4$ 的确定性简单连通图生成器：`lattice_2d_csr`、二维 `watts_strogatz_2d_csr`、`random_regular_csr`、`erdos_renyi_csr` 与 `barabasi_albert_csr`，并提供 `graph_stats` 计算度矩、异质度 $\langle k^2\rangle/\langle k\rangle^2$、聚集系数与平均最短路径 $\ell$。
  - 通用并行内核 `advance_graph_blocks` / `advance_graph_blocks_batch` 原生支持任意度异质重叠公共物品小组（含经典恒定协同因子 $r_j$ 与按组规模归一化协同因子 $r_{\text{eff}, j} = r_j (k_j+1)/5$ 双对照）、逐个体学习参数数组 $(\alpha_i, \gamma_i)$、混合 `Q-learner + Fermi 模仿者` 及分亚群合作率实时遥测。
- **[`src/spatial_eco_pgg/legacy_compat.py`](../src/spatial_eco_pgg/legacy_compat.py)**：提供确定性顺序单步推进核 `advance_at_gamma` 及 3 个无入侵钩子变体（`advance_at_gamma_with_switches`、`advance_at_gamma_with_greedy`、`advance_at_gamma_intervention`），与原 `plot_spatial_snapshots.ipynb` 逐位等价。

### 1.2 全仓库旧脚本清理与回归验证
- 将仓库中全部 6 个此前依赖 `nbformat` 读取 Notebook + 字符串替换 + `exec()` 注入的脚本全部重构为直接导入 `spatial_eco_pgg`：
  - [`coexistence_current/check_coexistence.py`](../coexistence_current/check_coexistence.py)
  - [`delta1_current/compare_delta.py`](../delta1_current/compare_delta.py)
  - [`periodic_theta1/periodic_search.py`](../periodic_theta1/periodic_search.py)（保持与 `change_learning.py` 完全接口兼容）
  - [`ratio_transition_current/scan_ratio.py`](../ratio_transition_current/scan_ratio.py)（保持与 `rmax_rise_current/refine_rmax.py` 和 `continue_rmax.py` 完全兼容）
  - [`snapshots_gamma09/run_case.py`](../snapshots_gamma09/run_case.py) 与 [`snapshots_gamma09/diagnose_oscillation.py`](../snapshots_gamma09/diagnose_oscillation.py)
- 将 [`plot_spatial_patterns.py`](../plot_spatial_patterns.py) 委托至核心包单 `Generator` 确定性初始化 `initialize_state` 与统一内核，消除双 RNG 重复初始化隐患。
- [`tests/test_p2_networks_heterogeneity.py`](../tests/test_p2_networks_heterogeneity.py) 包含 AST 静态审计测试，确保全仓库非测试 Python 脚本中**零 `nbformat` 导入、零 Notebook `exec()` 注入**，并验证所有 7 个重构脚本均可干净导入、且 CSR 核与 `legacy_compat` 核与核心 `advance_blocks` 达机器精度一致（全套 P0+P1+P2 **17/17 项单元测试通过**）。

### 1.3 并行集群计算记录
全部 P2 生产实验均在 Slurm 集群 `cpu_amd` 分区 `cpu03` 节点并行完成（账号 `dongweihong`，各 24 CPUs，共 72 CPUs，全部 `ExitCode 0:0`）：
- `p2_topology`（`962985`, 24 CPUs, 16m08s）：480 条 $N=2{,}500$, 600,000 轮拓扑扫描（小世界重连 + 5 类网络双对照基准）；
- `p2_hetero`（`962986`, 24 CPUs, 9m18s）：280 条 600,000 轮参数无序与双峰混合轨迹；
- `p2_hybrid`（`962987`, 24 CPUs, 17m24s）：360 条 600,000 轮 Q-learning + Fermi 社会模仿混合轨迹。

---

## 二、结果一：网络拓扑鲁棒性（小世界捷径同步、无标度枢纽放大与困境韧性）

在 $N=2{,}500, \langle k\rangle=4$ 上比较 5 类网络（[`network_graph_stats.csv`](../p2_topology_heterogeneity/results/network_graph_stats.csv)、[`network_ws_rewiring_summary.csv`](../p2_topology_heterogeneity/results/network_ws_rewiring_summary.csv)、[`network_benchmark_summary.csv`](../p2_topology_heterogeneity/results/network_benchmark_summary.csv)）：

![网络拓扑鲁棒性：小世界同步、无标度枢纽与困境韧性](../p2_topology_heterogeneity/results/fig_p2_1_network_topology_robustness.png)

### 2.1 小世界重连（$p \in [0, 1]$）：1% 捷径消除螺旋波多稳态
- 在二维方格（$p=0$）上，快学习高 $\gamma$ 点（$\alpha=0.5, \gamma=0.996$）因螺旋波/全局同步多稳态共存，跨种子振幅标准差高达 `0.183`（均值 `0.306`，近周期率 `75%`）。
- 一旦仅重连 **1% 的边**（$p=0.01$，平均最短路径 $\ell$ 由 `25.0` 骤降至 `14.3`），**螺旋波多稳态彻底消失**：系统在全部 $p\in[0.01, 1.0]$ 上锁定为 **100% 全局同步周期振荡**（`span = 0.410 ± 0.0008`）。
- 物理机制：长程捷径令形核雪崩在 $O(\log N)$ 轮内传遍全网，阻止局部孤立螺旋波核的形成——这也为 P0 的有限尺度标度给出了直接推论：**引入极少量小世界捷径即可在热力学极限下恢复宏观全局振荡**。
- 相反，短视振荡点（$\alpha=0.3, \gamma=0.0$）在强随机重连 $p\to 1$ 时周期拉长近一倍（`2,473 -> 4,840` 轮）且周期性瓦解（`near_periodic_frac -> 0%`），与 P0 退火均匀混合对照结论完全衔接。

### 2.2 五类网络拓扑基准与 Barabási–Albert 无标度枢纽的双面效应

| 拓扑结构（$N=2500, \langle k\rangle=4, \ell, k_{\max}$） | 高 $\gamma=0.996$ 恒定 $r$ (`span` / 周期率) | 短视 $\gamma=0$ 恒定 $r$ (`span`) | 短视 $\gamma=0$ 按度缩放 $r$ (`span`) | 稳态 $\gamma=0.1$ 按度缩放 $r$ (`span`) | 严格困境 $r_{\max}=4.8$ $\langle f_C\rangle$ |
| --- | :---: | ---: | ---: | ---: | ---: |
| **二维方格** ($\ell=25.0, k_{\max}=4$) | `0.427` / 100% | `0.155` | `0.155` | `0.0007` | **0.672** |
| **小世界 $p=0.05$** ($\ell=9.9, k_{\max}=6$) | `0.426` / 100% | `0.150` | `0.152` | `0.0007` | 0.562 |
| **4-正则随机图** ($\ell=6.5, k_{\max}=4$) | `0.427` / 100% | `0.128` | `0.128` | `0.0007` | **0.114** |
| **Erdős–Rényi** ($\ell=5.7, k_{\max}=15$) | `0.393` / 100% | `0.139` | `0.144` | `0.0007` | 0.367 |
| **BA 无标度** ($\ell=4.4, k_{\max}=122$) | `0.368` / 100% | **`0.0115`** | **`0.2009`** | **`0.1851`** (100% 周期!) | **0.431** (`0.479` 缩放) |

- **高 $\gamma$ 振荡跨越全部拓扑的极致鲁棒性**：无论是方格、小世界、随机正则、ER 还是 BA 无标度网络，高 $\gamma=0.996$ 均以 **100% 概率**产生幅度 `35–43 pp` 的规则周期振荡。在 BA 网络中，前 10% 高度枢纽（$k\ge 8$）平均合作率更高（`0.927` vs 普通节点 `0.872`），但同步振幅反而**更大**（`0.418` vs `0.363`），扮演雪崩的全局广播放大器。
- **恒定 $r$ vs 按度缩放 $r$ 揭示无标度枢纽的镜像稳定反转**：
  - 在**恒定 $r=8$**（Santos 经典公共物品博弈）下，BA 枢纽因跨 $k\gg 4$ 个小组平均收益而方差压低 $O(1/k)$，在短视 $\gamma=0$ 时彻底锁死于合作（`fc_hub=0.992`），将整网振荡**完全淬灭**（`span=0.0115`, `0` 跌落）。
  - 在**按度缩放 $r_{\text{eff}}\propto (k+1)/5$** 下，大型枢纽单次探索背叛即可同时向百余名邻居施加巨幅收益冲击，反而在原本全网绝对稳态的 $\gamma=0.1$ 处**自发点燃 100% 周期全局振荡**（`span=0.1851`, $T=35{,}547$ 轮）！
- **严格社会困境（$r_{\max}=4.8, \delta=1.0$）的拓扑排序**：空间局域性保护合作团簇使二维方格合作率最高（`0.672`），而去除空间局域且无枢纽的 4-正则随机图跌至 `0.114`；BA 无标度网络的度异质枢纽结构将困境合作率逆转回升近 4 倍（`0.431–0.479`）。

---

## 三、结果二：个体学习参数异质性 $(\alpha_i, \gamma_i)$ 的不对称鲁棒性与起搏器牵引

数据见 [`hetero_disorder_summary.csv`](../p2_topology_heterogeneity/results/hetero_disorder_summary.csv) 与 [`hetero_bimodal_summary.csv`](../p2_topology_heterogeneity/results/hetero_bimodal_summary.csv)。

![个体学习参数异质性：无序不对称性与起搏器牵引](../p2_topology_heterogeneity/results/fig_p2_2_parameter_heterogeneity.png)

### 3.1 连续对数正态无序 $\sigma \in [0, 2.0]$：$\gamma_i$ 无序超强鲁棒 vs $\alpha_i$ 无序退相干
- **$(1-\gamma_i)$ 无序不仅不破坏振荡，轻度无序反促全局同步**：在 $\alpha=0.1$ 基准下，$\sigma=0$ 因螺旋波多稳态均值为 `0.308`；加入轻度无序 $\sigma=0.50\text{–}0.75$ 后打破螺旋波对称性，将振幅跃升至 `0.431 ± 0.0007`（100% 周期）。即使在极端跨度 $\sigma=2.0$（个体 $1-\gamma_i$ 跨越近 4 个数量级！）下，仍保持 **100% 周期全局振荡**（`span=0.336`, 两亚群相关系数 $r=+0.892$）。
- **$\alpha_i$ 无序在 $\sigma \ge 1.5$ 处显著退相干**：随 $\sigma_{\log\alpha}$ 增至 `1.5 -> 2.0`，宏观振幅由 `0.386` 骤降至 `0.112 -> 0.085`，近周期率归零，亚群相关度跌至 `0.363`。
- **与 P0 标度律的内在统一**：由 P0 理论 $T \propto \alpha^{-1.25}(1-\gamma)^{-0.73}$ 且雪崩招募/恢复速率直接由 $\alpha_i$ 决定——当 $\gamma_i$ 异质但 $\alpha$ 统一时，最不稳定起搏器触发的波前以统一速率扫过全网实现集体锁定；而当 $\alpha_i$ 高度离散时，快个体在慢个体尚未响应前已完成跌落与恢复，从而瓦解宏观相干。

### 3.2 双峰亚群混合：少数起搏器牵引与双频挫折
- **起搏器（$\gamma=0.996$）+ 稳定器（$\gamma=0.1$）混合**：仅混入 **10% 远见起搏器**（$f_1=0.10$），即可拖曳原本稳如磐石的 90% 稳态个体（$\gamma=0.1$）产生高度同步的协同跌落（亚群相关 $r = \mathbf{+0.972}$）；当 $f_1 \ge 0.40$ 时全网进入 100% 周期振荡，周期随 $f_1$ 由 `14.2k` 单调增至 `20.0k` 轮。
- **快慢双频竞争（$\alpha=0.5, T=2.75\text{k}$ vs $\alpha=0.1, T=20\text{k}$）**：在 $f_1 = 0.50$ 处出现鲜明的**双频挫折极小值**（`span = 0.149`, 周期率降至 `0%`）；一旦快学习者占优（$f_1 \ge 0.60$），快起搏器将慢学习者（$\alpha=0.1$）强制牵引至 $T=2.84\text{k}\text{–}3.39\text{k}$ 轮的 **6 倍频大振幅共振**（慢亚群 `span = 0.345`, $r=+0.79$）！而将两亚群空间隔离为左右条带（`stripe`）后，两半区立即退耦为各自固有频率（$r = 0.000$）。

---

## 四、结果三：Q-learning + Fermi 社会模仿混合种群 —— 淬灭阈值与严格困境共生

数据见 [`hybrid_q_fermi_summary.csv`](../p2_topology_heterogeneity/results/hybrid_q_fermi_summary.csv)。

![混合 Q-learning 与 Fermi 社会模仿种群：淬灭阈值与困境共生](../p2_topology_heterogeneity/results/fig_p2_3_hybrid_q_fermi.png)

### 4.1 基准振荡区（$r_{\max}=8, \gamma=0.996$）：高鲁棒性与选择强度依赖淬灭阈值 $\phi_c(K)$
- 引入 Fermi 社会模仿者后，Q-learning 雪崩并非立即消失，而是将 Fermi 模仿者**逐轮严密裹挟同步跌落**（$\phi_{\text{Fermi}}\in[0.10, 0.60]$ 上两物种相关度 $r = \mathbf{+0.993\text{–}+0.999}$），且随 $\phi_{\text{Fermi}}$ 增加显著缩短不应期周期（`19.7k -> 11.2k` 轮）。
- 只有当 Fermi 比例跨过**选择强度依赖的淬灭阈值 $\phi_c(K)$** 后振荡才熄灭：强选择 $K=0.1$ 处 $\phi_c\approx 0.55\text{–}0.60$、基准 $K=0.5$ 处 $\phi_c\approx 0.65\text{–}0.70$、弱选择 $K=2.0$ 处 $\phi_c\approx 0.75$。原因在于强选择（小 $K$）使 Fermi 个体更快依据单轮收益优势（$r=8$ 下 $\pi_C>\pi_D$）回弹至合作，充当雪崩“防火墙”。

### 4.2 严格社会困境（$r_{\max}=4.8, \delta=1.0$）：令人惊叹的 +18 百分点跨物种合作共生！
- 在单轮背叛严格占优的困境点（$r_{\max}=4.8, \delta=1.0, \gamma=0.9, K=0.5$）：
  - 纯 Q-learning 种群（$\phi_{\text{Fermi}}=0.00$）：$\langle f_C\rangle = 0.666$（$\bar{n}=0.741$）；
  - 纯 Fermi 模仿种群（$\phi_{\text{Fermi}}=1.00$）：**完全崩塌**至 $\langle f_C\rangle = \mathbf{0.0125}$（$\bar{n}=0.0008$）；
  - **40% Fermi + 60% Q-learning 混合种群（$\phi_{\text{Fermi}}=0.40$）**：全群合作率反升 **+18.1 百分点**至峰值 **$\langle f_C\rangle = 0.847$**（$\bar{n}=0.945$），其中 Q-learners 自身升至 `0.876`（$\phi=0.60$ 时高达 `0.912`），Fermi 模仿者由 `0.013` 被托举至 `0.812`！
- **跨物种共生机理**：耐心 Q-learners 凭借跨期生态价值差在困境中锚定健康的 $S_2$ 生态绿洲，而无陈旧 $Q_D$ 记忆滞后的 Fermi 模仿者紧随高收益合作邻居迅速扩张并稳定合作团簇；只有当 $\phi_{\text{Fermi}} > 0.75$ 导致 Q-锚点过稀时，系统才崩回纯背叛态。

---

## 五、一键复现指令

```bash
# 全套 17 项单元测试（含 P0 + P1 + P2 及零 nbformat/exec AST 架构审计）
pytest -v tests/

# P2 本地小型冒烟验证（约 40 秒）
python p2_topology_heterogeneity/run_network_topology.py --smoke
python p2_topology_heterogeneity/run_param_heterogeneity.py --smoke
python p2_topology_heterogeneity/run_hybrid_q_fermi.py --smoke

# P2 完整集群扫描与 3 张汇总图生成
python p2_topology_heterogeneity/run_network_topology.py
python p2_topology_heterogeneity/run_param_heterogeneity.py
python p2_topology_heterogeneity/run_hybrid_q_fermi.py
python p2_topology_heterogeneity/make_figures.py
```
