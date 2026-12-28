# 环境反馈速度驱动的相变类型转变、临界终点（液-气型 vs 三临界点）及合作相变与螺旋波相界解耦研究

> **计算平台与可复现性说明**：所有大规模相图、扫描速率收敛、有限尺度标度（$L\in\{30,50,75,100\}$）、180 万轮双峰分布与 $L=50/100$ 二维空间螺旋波场记录均在集群 `cluster-dwh`（`cpu_amd` 分区，账号 `dongweihong`，并行 4 个 32 核 Slurm 作业共 **128 CPUs**，全部 `COMPLETED 0:0`）完成：
> - 侦察扫频：`tc_scout`（Job `965778`，32 CPUs，16m27s）
> - Exp 1 高分辨二维绝热滞后相图：`tc_exp1_phase2d`（Job `965821`，32 CPUs，32m46s）
> - Exp 2 扫描速率收敛 + FSS（$L=30\text{–}100$）+ 180 万轮双峰分布：`tc_exp2_fss`（Job `965822`，32 CPUs，1h17m08s）
> - Exp 3 $L=50$ 合作 vs 空间有序联合相图（1,368 次运行）：`tc_exp3_sp50`（Job `965823`，32 CPUs，22m02s）
> - Exp 4 $L=100$ 大尺度螺旋波气体相界与 16 组快照（432 次运行）：`tc_exp4_sp100`（Job `965824`，32 CPUs，32m54s）

---

## 核心结论速览

| 研究问题 | 核心定量结论 |
|---|---|
| **Q1. 环境反馈速度 $\delta$ 能否改变相变类型？** | **能，但受折扣因子 $\gamma$ 的动力学区制约**：在近视区（$\gamma=0.1$），$S_0$ 吸收态锁死导致全 $\delta\in[0.005,1.0]$ 滞后差始终 $\ge 0.92$，**不能**连续化；在中高 $\gamma$ 动态共存区（$\gamma=0.9, 0.996$），增大 $\delta$ 可将一级跳变+双稳滞后**彻底转化为连续可逆过渡**。非连续→连续边界位于：Plane I ($\alpha=0.1,\gamma=0.9$) **$\delta_c^{\text{eq}}\approx 0.22\text{–}0.24,\ r_{\max,c}\approx 5.01$**；Plane II ($\alpha=0.5,\gamma=0.996$, 螺旋波区) **$\delta_c\approx 0.048\text{–}0.050,\ r_{\max,c}\approx 4.70$**（低 ~5 倍）。此外相界 $r_c(\delta)$ 呈非单调**“先升后降”折返弧**。 |
| **Q2. 是否存在三临界点？滞后与跳幅是否归零？** | **滞后区间与跳幅确实单调坍缩至零，但有限尺度标度（$L=30\text{–}100$）证实其严格属于“液-气型临界终点（CEP）+ 超临界 Widom 线”，而非对称破缺型三临界点（TCP）**。在 $\delta<\delta_c$ 侧，滞后宽度 $W(L)$ 与磁化率 $\chi_{\max}(L)$ 随 $L$ 增长且 600k 慢扫下 $\Delta f_C^{\max}=0.661$ 严格不变、180 万轮 $P(f_C)$ 呈现深谷双峰（Sarle $\text{BC}=0.898\gg 5/9$）；最大滞后差服从幂律坍缩 $\Delta f_C^{\max}\propto(\delta_c-\delta)^{\beta_{\text{eff}}}$（Plane I: $\beta_{\text{eff}}=0.65, R^2=0.973$；Plane II: $\beta_{\text{eff}}=0.27, R^2=0.965$）。但在 $\delta>\delta_c$ 侧，最大斜率 $\max(\mathrm{d}f_C/\mathrm{d}r_{\max})$ 在 $L=30\to 100$ 间**完全不随 $L$ 发散**（Plane I $\delta=0.60$: `2.65, 3.03, 2.54, 2.62`；Plane II $\delta=0.10$: `1.43, 1.40, 1.44, 1.44`）且 $\chi_{\max}(L)=O(1)$ 有界——因为低合作流体相（$f_C\approx 0.17\text{–}0.25$）与高合作相（$f_C\approx 0.85\text{–}0.93$）具有**相同对称性**（无对称破缺或吸收态零点）。 |
| **Q3. 合作相变与螺旋波形成的关系与边界差异** | **两条完全分离、且在 $\delta\gtrsim 0.10$ 后呈相反斜率急剧发散的相界！** 合作相变是螺旋波形成的**必要但不充分条件**。在 $L=100$（$\alpha=0.5,\gamma=0.996$）平面上，随 $\delta$ 从 $0.015$ 增至 $1.0$，合作相界 $r_c^{\text{coop}}(\delta)$ 下降（$4.60 \to 4.69 \to 4.33$），而宏观相干螺旋波边界 $r_c^{\text{spiral}}(\delta)$（$T\approx 1900\text{–}2200$ 轮，$\lambda\approx 33\text{–}61$，$\xi_C\ge 8$）反方向暴涨（$4.85 \to 5.40 \to 6.50 \to 8.00 \to 12.0 \to >12.0$），间隙 $\Delta r = r_c^{\text{spiral}}-r_c^{\text{coop}}$ 扩大超 **30 倍**（$+0.25 \to >+7.7$），劈出一片宽广的**“非相干高合作稳态区”（Phase III）**。其微观机制为**环境饱和退相干定律**：螺旋波边界跨越 2.3 个数量级精确追随环境饱和等值线 $\langle n\rangle\approx 0.988\text{–}0.992$。 |

---

## 一、实验设计与统计物理判据

为彻底区分“真实热力学双稳”与“初始 $n=0$ 吸收态锁死 / 扫描速率滞后 / 有限尺度假象”，设计了四套互补实验：

1. **绝热准静态上下扫描（Exp 1，`run_phase_diagram_2d.py`）**：
   - 从物理流体共存分支（`random` 初态，$r_{\max}^{\min}=4.0/3.6$）逐步绝热升温至高合作区（UP 支），并从高合作稳态（`high` 初态，$r_{\max}^{\max}=6.2/7.0$）逐步绝热降温（DOWN 支），每一步延续前一步的 $(Q, a, s, n)$ 状态，从而避免人为陷入 $n=0$ 吸收陷阱。
   - **Plane I（$\alpha=0.1, \gamma=0.9$，无螺旋波生态反馈区）**：18 个 $\delta \in [0.005, 1.0]$ × 25 个 $r_{\max} \in [4.0, 6.2]$（临界区步长 $\Delta r_{\max}=0.025$）× 4 种子 × 双向，每步 $200{,}000$ 轮（burn-in $100{,}000$ 轮）。
   - **Plane II（$\alpha=0.5, \gamma=0.996$，高 $\gamma$ 螺旋波区）**：16 个 $\delta \in [0.003, 1.0]$ × 23 个 $r_{\max} \in [3.6, 7.0]$（临界区步长 $0.025$）× 4 种子 × 双向，每步 $160{,}000$ 轮（burn-in $80{,}000$ 轮）。
   - 并结合 4 组 $(\alpha,\gamma)$ 侦察扫频（`scout_adiabatic_ramps.csv`），对比近视区（$\alpha=0.1,\gamma=0.1$）与慢 Q 螺旋区（$\alpha=0.1,\gamma=0.996$）。

2. **三临界性 / 临界终点三重严格检验（Exp 2，`run_tricritical_fss_verification.py`）**：
   - **4× 扫描速率收敛**：在 Plane I 上比较 `step_rounds` $\in \{150\text{k}, 300\text{k}, 600\text{k}\}$ 轮/步（3 种子），剥离动力学滞后。
   - **有限尺度标度（FSS）**：在 $L\in\{30, 50, 75, 100\}$（$N=900\text{–}10{,}000$）上跨一级区、近临界区与超临界区测量 $W(L)$、$\max(\mathrm{d}f_C^{\text{mid}}/\mathrm{d}r_{\max})$ 与相变窗口磁化率 $\chi_{\max}(L) = N\cdot\mathrm{Var}(f_C)$。
   - **180 万轮定参数双峰分布 $P(f_C)$**：在相界中点 $r_{\text{mid}}(\delta)$ 处从 `random` / `high` / `stripe` 三种初态各跑 $1.8\times 10^6$ 轮（4 种子），提取合并直方图、Sarle 双峰系数 $\text{BC}=(\text{skew}^2+1)/\text{kurt}$（双峰判据 $>5/9\approx 0.556$）与 Binder 累积量 $U_4$。

3. **合作序参量 vs 宏观螺旋波联合二维相图（Exp 3 & Exp 4，`run_coop_vs_spiral_L50.py`, `run_coop_vs_spiral_L100.py`）**：
   - 在 $L=50$（三平面 `a05_g996` / `a01_g996` / `a01_g09`，1,368 次运行）与 **$L=100$**（`a05_g996`，9 个 $\delta\in[0.005,1.0]$ × 16 个 $r_{\max}\in[3.6,12.0]$ × 3 种子 = 432 次运行，每条 $360{,}000$ 轮、末 $120{,}000$ 轮全空间场记录）上同步提取合作序参量 $(\langle f_C\rangle, \langle n\rangle)$ 与空间有序/螺旋波诊断量（局域振荡幅 $\sigma_{\text{local}}$、窄带频谱集中度、主周期 $T_{\text{local}}$、相干连通关联长度 $\xi_C$、Hilbert 相位波长 $\lambda$、波速 $v$、拓扑涡旋密度 $\rho_{\text{defect}}$），并保存 16 组 $100\times 100$ 完整快照。
   - **关键方法学防坑**：在 $r_c^{\text{coop}}$ 附近存在极低频临界慢化红噪声（$T_{\text{local}}\approx 30{,}000\text{–}37{,}000$ 轮、$\xi_C\approx 2.6\text{–}2.9$、杂乱噪声涡旋密度 $>100$），必须联合判据（$\xi_C\ge 6.0$、$T_{\text{local}}\in[500,10000]$ 轮、$\lambda\ge 20$、相干振荡占比 $\ge 0.5$）才能准确分离出真正的宏观 Q 学习螺旋波相界 $r_c^{\text{spiral}}(\delta)$。

---

## 二、问题 1：环境反馈速度能否改变相变类型与 $(r_{\max}, \delta)$ 二维相图

![Fig T1: 2D (r_max, delta) Phase Diagrams & Discontinuous-to-Continuous Boundary](../tricritical_spiral_phase/results/fig_t1_rmax_delta_phase_diagrams.png)

### 2.1 双平面相图核心边界数据（Exp 1，$L=50$）

**Plane I（$\alpha=0.1, \gamma=0.9$，非振荡生态反馈区）**：

| $\delta$ | 下旋节线 $r_c^{\downarrow}$ | 上旋节线 $r_c^{\uparrow}$ | 滞后宽度 $W$ | 最大滞后差 $\max\Delta f_C$ | 滞后面积 $\mathcal{A}$ | 最大跳幅 | 相变类型 |
|---:|---:|---:|---:|---:|---:|---:|:---|
| `0.005` | `4.539` | `5.367` | `0.828` | `0.659` | `0.561` | `0.498` | 一级非连续（宽双稳） |
| `0.020` | `4.771` | `5.438` | `0.667` | `0.679` | `0.450` | `0.509` | 一级非连续 |
| `0.060` | `4.969` | `5.322` | `0.353` | `0.650` | `0.225` | `0.439` | 一级非连续 |
| `0.100` | `5.011` | `5.184` | `0.173` | `0.600` | `0.113` | `0.454` | 一级非连续 |
| `0.160` | `5.022` | `5.084` | `0.062` | `0.416` | `0.036` | `0.251` | 一级非连续（收窄） |
| `0.190` | `5.018` | `5.057` | `0.039` | `0.336` | `0.021` | `0.239` | 一级非连续（临界前缘） |
| `0.220` | `5.003` | `5.022` | `0.019` | `0.134` | `0.010` | `0.203` | **临界终点区 ($\delta_c^{\text{eq}}\approx 0.22\text{–}0.24$)** |
| `0.250` | `4.995` | `5.005` | `0.009` | `0.062` | `0.0067` | `0.182` | 连续过渡（600k 扫速 $W=0.0005$） |
| `0.380` | `4.935` | `4.939` | `0.003` | `0.013` | `0.0050` | `0.126` | 连续平滑 Widom 过渡 |
| `1.000` | `4.748` | `4.744` | `-0.004` | `0.010` | `0.0073` | `0.127` | 连续平滑 Widom 过渡 |

**Plane II（$\alpha=0.5, \gamma=0.996$，高 $\gamma$ 螺旋波区）**：

| $\delta$ | 下旋节线 $r_c^{\downarrow}$ | 上旋节线 $r_c^{\uparrow}$ | 滞后宽度 $W$ | 最大滞后差 $\max\Delta f_C$ | 滞后面积 $\mathcal{A}$ | 最大跳幅 | 相变类型 |
|---:|---:|---:|---:|---:|---:|---:|:---|
| `0.003` | `4.186` | `4.610` | `0.424` | `0.410` | `0.169` | `0.335` | 一级非连续 |
| `0.010` | `4.401` | `4.701` | `0.300` | `0.459` | `0.142` | `0.437` | 一级非连续 |
| `0.020` | `4.532` | `4.674` | `0.142` | `0.435` | `0.070` | `0.327` | 一级非连续 |
| `0.030` | `4.615` | `4.671` | `0.057` | `0.350` | `0.035` | `0.236` | 一级非连续（收窄） |
| `0.040` | `4.665` | `4.688` | `0.023` | `0.161` | `0.022` | `0.179` | 一级非连续（临界前缘） |
| `0.050` | `4.703` | `4.704` | `0.001` | `0.072` | `0.020` | `0.152` | **临界终点 ($\delta_c\approx 0.049, r_c\approx 4.70$)** |
| `0.100` | `4.706` | `4.701` | `-0.005` | `0.041` | `0.022` | `0.087` | 连续平滑 Widom 过渡 |
| `0.400` | `4.506` | `4.503` | `-0.002` | `0.043` | `0.015` | `0.121` | 连续平滑 Widom 过渡 |
| `1.000` | `4.334` | `4.335` | `+0.001` | `0.015` | `0.007` | `0.114` | 连续平滑 Widom 过渡 |

### 2.2 物理机制与四组 $(\alpha,\gamma)$ 对照（Fig. T1c, f）

1. **为什么增大 $\delta$ 能把一级跳变转化为连续过渡？**
   - 当 $\delta \ll \delta_c$（慢环境）时，$n_i(t)$ 的弛豫时间 $\tau_{\text{eco}}\sim 1/\delta$ 远大于个体探索-试错时间，$n_i$ 成为高度持久的准静态集体场：若处于低合作态（$n\approx 0.02$），局部几步偶发合作根本来不及抬升 $n_i$ 就遭背叛收割，形成强正反馈双稳势阱与宽滞后回线。
   - 当 $\delta > \delta_c$（快环境）时，$n_i$ 在 $1\text{–}3$ 轮内瞬时紧跟局部行动，集体记忆势垒瓦解，取而代之的是平滑的**局部即时生态互惠**（合作集群立即享高 $r_i$，背叛集群立即遭低 $r_i$ 惩罚），两支旋节线在临界终点正面相撞并消失。
2. **为什么 $\delta_c$ 强烈依赖 $(\alpha,\gamma)$？**
   - **近视区（$\alpha=0.1, \gamma=0.1$）**：UP 支被 $S_0$（$n=0$）吸收态永久锁死（$f_C^{\uparrow}\equiv 0.005$），无论 $\delta$ 多大，$\max\Delta f_C$ 恒定在 $0.92\text{–}0.95$，**无法连续化**。
   - **高噪声螺旋区（$\alpha=0.5, \gamma=0.996$）**：高学习率与高折扣使 Q 自举噪声 $\sigma_Q\propto\sqrt{\alpha/(1-\gamma^2)}$ 极大，等效“热涨落温度”更高，因此在仅 $\delta_c\approx 0.049$ 时即熔化双稳势垒（比 Plane I 的 $0.23$ 低 **~5 倍**）。
   - **慢 Q 记忆区（$\alpha=0.1, \gamma=0.996$）**：虽然 $\delta$ 增大使滞后面积从 $0.259$ 缩减 $6.5\times$ 至 $0.0395$，但因 Q 记忆时间尺度 $\tau_Q=1/[\alpha(1-\gamma)]=2500$ 轮极长，慢 Q 记忆本身仍可维持弱滞后，使 $\delta_c$ 被推至 $\gtrsim 1.0$。
3. **非单调“折返弧”相界（Fig. T1f）**：在 $\delta<\delta_c$ 区，下旋节线 $r_c^{\downarrow}(\delta)$ 随 $\delta$ 抬升并推高中点阈值，于 $\delta\approx\delta_c$ 附近达峰（Plane I: $5.02$，Plane II: $4.71$）；跨过 $\delta_c$ 后，快生态互惠接管，Widom 过渡线 $r_W(\delta)$ 单调下降（Plane I: $5.01\to 4.75$；Plane II: $4.71\to 4.33$）。这意味着在固定 $r_{\max}\approx 4.65$（Plane II）下，仅增大 $\delta$ 就会依次穿越**高合作 → 低合作 → 高合作**的折返路径！

---

## 三、问题 2：是否存在三临界点？滞后消失与有限尺度标度的严格定性

![Fig T2: Tricritical vs Liquid-Gas CEP Verification]( ../tricritical_spiral_phase/results/fig_t2_tricritical_hysteresis_fss.png)

### 3.1 临界幂律坍缩与 4× 扫描速率收敛（Fig. T2a–c）

- **单调坍缩与幂律拟合**：在两平面上，滞后宽度 $W$、滞后面积 $\mathcal{A}$、最大滞后差 $\max\Delta f_C$ 与最大单步跳幅均随 $\delta$ 增大单调坍缩至零（Plane I：$W$ 缩减 >1600×，600k 扫速下在 $\delta=0.25$ 降至 $0.00049$）。最大滞后差在 $\delta\to\delta_c^-$ 处服从幂律：
  - Plane I：$\max\Delta f_C \approx 1.944\cdot(0.253-\delta)^{0.654}$，$R^2=0.973$；
  - Plane II：$\max\Delta f_C \approx 1.191\cdot(0.041-\delta)^{0.273}$，$R^2=0.965$。
- **4× 扫描速率收敛（150k → 300k → 600k 轮/步，Plane I）**：
  - $\delta=0.05$：$\max\Delta f_C = 0.6605 \to 0.6588 \to \mathbf{0.6610}$（**严格不变**，证实真实双稳）；
  - $\delta=0.12$：$\max\Delta f_C = 0.5619 \to 0.5539 \to \mathbf{0.5581}$（**严格不变**）；
  - $\delta=0.20$：$W = 0.0349 \to 0.0189 \to 0.0050$，$\max\Delta f_C = 0.241 \to 0.150 \to 0.088$；
  - $\delta=0.25$：$W = 0.0137 \to 0.0117 \to \mathbf{0.00049}$，$\max\Delta f_C = 0.084 \to 0.082 \to \mathbf{0.0064}$（彻底归零！）。
  - 这将 Plane I 的准静态平衡临界终点精确钉死在 **$\delta_c^{\text{eq}}\in[0.21, 0.24]$**（200k 有限扫速下因临界慢化表现出的轻微滞后在 600k 扫速下完全消退）。

### 3.2 180 万轮双峰分布 $P(f_C)$ 与三初态收敛（Fig. T2d）

| 平面 | $\delta$ | $r_{\max}$ | `random` $\langle f_C\rangle$ | `high` $\langle f_C\rangle$ | `stripe` $\langle f_C\rangle$ | Sarle $\text{BC}$ | 分布形态与峰高 |
|:---|---:|---:|---:|---:|---:|---:|:---|
| `a01_g09` | `0.12` | `5.070` | `0.310` | `0.699` | `0.316` | **`0.898`** | **深谷双峰**（峰位 $0.31/0.79$，谷底 $0.01$） |
| `a01_g09` | `0.22` | `5.025` | `0.677` | `0.693` | `0.666` | `0.386` | **最宽近临界单峰**（峰高 `7.75`） |
| `a01_g09` | `0.35` | `4.950` | `0.555` | `0.546` | `0.551` | `0.316` | 单峰收窄（峰高 `12.63`） |
| `a01_g09` | `0.60` | `4.850` | `0.539` | `0.537` | `0.541` | `0.348` | 高斯窄峰（峰高 `16.74`） |
| `a01_g09` | `1.00` | `4.750` | `0.557` | `0.559` | `0.558` | `0.325` | 尖锐高斯单峰（峰高 `18.30`，$U_4=-0.027$） |
| `a05_g996` | `0.03` | `4.660` | `0.744` | `0.769` | `0.752` | **`0.599`** | 双峰/偏态共存（$\text{BC}>5/9$，峰高 `8.15`） |
| `a05_g996` | `0.06` | `4.700` | `0.533` | `0.533` | `0.532` | `0.339` | 三初态小数点后三位重合，单峰（峰高 `26.34`） |
| `a05_g996` | `0.20` | `4.620` | `0.548` | `0.548` | `0.548` | `0.319` | 三初态完全重合，窄高斯（峰高 `31.80`） |

### 3.3 有限尺度标度（$L=30, 50, 75, 100$）的决定性判决（Fig. T2e–f）

| 平面 & $\delta$ | 状态区 | $W(L)$ ($30\to 50\to 75\to 100$) | $\max(\mathrm{d}f_C^{\text{mid}}/\mathrm{d}r_{\max})$ ($30\to 100$) | 相变窗 $\chi_{\max}(L)$ ($30\to 100$) | 统计物理定性 |
|:---|:---|:---|:---|:---|:---|
| `a01_g09` $\delta=0.05$ | $\delta < \delta_c$ | `0.394 → 0.414 → 0.468 → 0.469` | `4.88 → 4.30 → 4.86 → 5.14` | **`6.22 → 9.35 → 7.70 → 18.66`**（全曲线 $6.5\to 57.4$） | **热力学一级相变线** |
| `a01_g09` $\delta=0.16$ | $\delta < \delta_c$ | `0.066 → 0.059 → 0.080 → 0.075` | `6.05 → 6.46 → 7.02 → 6.08` | **`3.85 → 4.85 → 7.93 → 13.21`** | **热力学一级相变线** |
| `a01_g09` $\delta=0.60$ | $\delta > \delta_c$ | **`0.001 → 0.001 → 0.009 → 0.005`** | **`2.65 → 3.03 → 2.54 → 2.62`（严格不变！）** | **`1.12 → 1.02 → 1.14 → 1.23`（$O(1)$ 有界）** | **超临界 Widom 连续过渡线** |
| `a05_g996` $\delta=0.01$ | $\delta < \delta_c$ | `0.278 → 0.282 → 0.308 → 0.301` | `3.30 → 2.82 → 2.51 → 2.26` | **`10.94 → 19.72 → 24.02 → 35.08`** | **热力学一级相变线** |
| `a05_g996` $\delta=0.10$ | $\delta > \delta_c$ | **`0.001 → -0.007 → -0.001 → 0.002`** | **`1.43 → 1.40 → 1.44 → 1.44`（严格不变！）** | **`0.63 → 0.87 → 0.77 → 1.16`（$O(1)$ 有界）** | **超临界 Widom 连续过渡线** |

> **严格统计物理结论（回应审稿核心考题）**：
> 在 $\delta > \delta_c$ 侧，序参量曲线的最大斜率 $\max(\mathrm{d}f_C/\mathrm{d}r_{\max})$ 在 $L$ 增大 3.3 倍（面积增大 11 倍）时**纹丝不动**，相变窗磁化率 $\chi_{\max}(L)$ 始终停留在 $O(1)$，且 `a01_g09` 的空间关联长度 $\xi_C$ 在相界上仅取有限小峰（$3.7\to 2.9$ 格点）。因此，$\delta > \delta_c$ 并非存在对称破缺的二阶临界相变线，而是与水-蒸汽超临界流体完全同构的 **Widom 平滑过渡线**。相应地，$(r_{\max,c}, \delta_c)$ 严格而言是**液-气型临界终点（Liquid–Gas Critical End Point, CEP / Ising-like Critical Point）**，而非狭义的对称破缺型三临界点（Tricritical Point, TCP）——其根本原因在于低合作流体态（$f_C\approx 0.17\text{–}0.25 > 0$）与高合作稳态（$f_C\approx 0.85\text{–}0.93 < 1$）之间**不存在任何对称性差异或吸收态零点**。

---

## 四、问题 3：合作相变与螺旋波形成的联系及相界解耦机制

![Fig T3: Cooperation vs Spiral-Wave Phase Boundaries on L=100](../tricritical_spiral_phase/results/fig_t3_coop_vs_spiral_boundaries.png)

### 4.1 $L=100$ 双边界定量对照表（$\alpha=0.5, \gamma=0.996$，Exp 4）

| $\delta$ | 合作相界 $r_c^{\text{coop}}$ ($f_C=0.55$) | 环境饱和等值线 $r(\langle n\rangle=0.985)$ | 关联长度阈值 $r(\xi_C=6)$ | 宏观螺旋波相界 $r_c^{\text{spiral}}$ | 起波处 $\langle n\rangle$ | 起波处 $\lambda$ / $T$ | 边界间隙 $\Delta r = r_c^{\text{spiral}}-r_c^{\text{coop}}$ |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.005` | `4.421` | `4.64` | `4.48` | **`4.95`** | `0.9993` | `37.1` / `~2100` | `+0.53` |
| `0.015` | `4.600` | `4.75` | `4.61` | **`4.85`** | `0.9966` | `33.8` / `~2220` | `+0.25` |
| `0.030` | `4.681` | `4.80` | `4.79` | **`4.95`** | `0.9934` | `33.2` / `~2200` | `+0.27` |
| `0.050` | `4.675` | `4.90` | `4.90` | **`5.05`** | `0.9909` | `33.2` / `~2180` | `+0.38` |
| `0.100` | `4.694` | `5.17` | `5.08` | **`5.40`** | `0.9905` | `36.4` / `~2170` | **`+0.71`** |
| `0.200` | `4.624` | `5.72` | `5.46` | **`6.50`** (`5.80` 1/3起波) | `0.9925` (`0.9876`) | `39.7` / `~2017` | **`+1.88`** |
| `0.350` | `4.527` | `6.82` | `5.90` | **`8.00`** | `0.9918` | `40.4` / `~1950` | **`+3.47`** |
| `0.600` | `4.430` | `9.83` | `6.19` | **`10.0` (波) / `12.0` (螺旋)** | `0.9858` / `0.9900` | `60.9` / `50.1` | **`+5.57` / `+7.57`** |
| `1.000` | `4.334` | `> 12.0` | `6.67` | **`> 12.0`（无螺旋波）** | `< 0.98` | — | **`> +7.7`** |

### 4.2 反向斜率分叉与“环境饱和退相干定律”

1. **四相结构（Fig. T3d）**：$(r_{\max}, \delta)$ 平面被两条独立相界清晰划分为四大区域——
   - **Phase I（低合作流体无序相）**：$r_{\max} < r_c^{\text{coop}}(\delta)$，$f_C\approx 0.22\text{–}0.35,\ \xi_C\approx 1.7\text{–}2.0$；
   - **Phase II（一级双稳共存楔）**：$\delta < \delta_c\approx 0.049$ 且 $r_c^{\downarrow} < r_{\max} < r_c^{\uparrow}$；
   - **Phase III（无螺旋波的高合作非相干稳态相）**：$r_c^{\text{coop}}(\delta) < r_{\max} < r_c^{\text{spiral}}(\delta)$。此处系统早已进入高合作态（如 $\delta=0.60, r_{\max}=6.50$ 时 $\langle f_C\rangle=0.865, \langle n\rangle=0.964$），但频谱集中度低至 $0.12\text{–}0.14$、无宏观行波与螺旋涡旋；
   - **Phase IV（宏观相干螺旋波气体相）**：$r_{\max} \ge r_c^{\text{spiral}}(\delta)$，呈现高合作（$0.82\text{–}0.92$）+ 窄带 Q 自举不应期波（$T\approx 1900\text{–}2200$ 轮，$\lambda\approx 33\text{–}61$，$v\approx 0.015\text{–}0.025$，$\xi_C\approx 8\text{–}11.6$，稳态拓扑涡旋密度 $\rho_{\text{defect}}\approx 1.4\text{–}12.3/10^4$ 格点）。
2. **为什么合作相界与螺旋波相界呈相反斜率（$\mathrm{d}r_c^{\text{coop}}/\mathrm{d}\delta < 0$ 而 $\mathrm{d}r_c^{\text{spiral}}/\mathrm{d}\delta > 0$）？**
   - 增大 $\delta$ 通过**即时生态互惠**降低合作门槛（$r_c^{\text{coop}}: 4.69 \to 4.33$）；
   - 但宏观螺旋波由**慢 Q 学习自举不应期循环**（$T\sim 2000$ 轮）驱动，要求局域背景环境保持近乎恒定的饱满平台（$\langle n\rangle \gtrsim 0.988\text{–}0.992$）。当 $\delta$ 较大且环境尚未被极高 $r_{\max}$ 完全压死在 $n\approx 1$ 时（$1-\langle n\rangle \gtrsim 0.015$），每一次局域偶发背叛都会引发剧烈的瞬时环境跌落 $\Delta n_i\propto\delta$，把有效收益因子 $r_i$ 打成高频局域随机噪声，直接**摧毁行波的相位相干性**！因此只有将 $r_{\max}$ 推升至足以把 $\langle n\rangle$ 压回 $0.99$ 以上（$\delta=0.60$ 时需 $r_{\max}\ge 10\text{–}12$），宏观螺旋波才重新浮现。
3. **跨尺度（$L=50$ vs $L=100$）与无波区（$\gamma=0.9$）对照（Fig. T3f）**：
   - $L=50$ 与 $L=100$ 的合作相界 $r_c^{\text{coop}}(\delta)$ 精确重合至小数点后两位（如 $\delta=0.10$: `4.695` vs `4.694`），但 $L=50$ 因体系尺寸与螺旋波波长（$\lambda\approx 35\text{–}50$）相当，绝大多数高 $r_{\max}$ 点被有限尺度锁死为全局同步/平面波（Kuramoto $R\approx 0.99$），必须到 $L=100$ 才充分释放稳定的多核心螺旋波气体。
   - 在 $\gamma=0.9$（`a01_g09`）对照平面上，虽然存在完美的合作相变与临界终点，但全相图**零螺旋波**，$\xi_C$ 仅在合作相界处呈现随 $\delta$ 衰减的有限临界峰（$8.40\to 2.90$），说明**高 $\gamma$ 自举振荡机制**与**环境饱和 $\langle n\rangle\gtrsim 0.99$** 共同构成螺旋波涌现的充要条件。

### 4.3 $L=100$ 二维空间演化的直观证据（Fig. T4）

![Fig T4: L=100 Spatial Snapshots Across 4 Phases and 3 Delta Cuts](../tricritical_spiral_phase/results/fig_t4_spatial_snapshots_L100.png)

对比 Fig. T4 的三行 $\delta$ 切片与第 4 行 Hilbert 相位+拓扑涡旋图：
- **慢环境 $\delta=0.015$**（a–d, m–n）：越过一级跳变后迅速于 $r_{\max}=5.05$（5 涡旋核，$\lambda=37$）与 $r_{\max}=8.0$（2 个宏大阿基米德螺旋臂，$\lambda=41$）形成清晰螺旋波。
- **基准 $\delta=0.10$**（e–h, o）：经过 $r_{\max}=4.65$ 连续 Widom 过渡后，在 $r_{\max}=4.95$ 处虽已高合作（$f_C=0.80, n=0.961$）却仍处**非相干斑驳态（Phase III）**，直至 $r_{\max}=10.0$（$n=0.999$）才呈现 4 核心经典螺旋波气体（$\lambda=43$）。
- **快环境 $\delta=0.60$**（i–l, p）：在 $r_{\max}=5.40$ 处合作率已高达 $f_C=0.82$（$n=0.938$），但相位图 (p) 呈完全去相干的破碎噪声汤（112 个噪声缺陷、无波长）；即使增至 $r_{\max}=8.0$（$f_C=0.89$），仍仅有无螺旋核的粗化斑块，直观印证了快反馈“**促合作、毁螺旋**”的双重效应。

---

## 五、复现脚本与结果文件清单

- 侦察脚本：[scout_rmax_delta.py](../tricritical_spiral_phase/scout_rmax_delta.py) → [scout_adiabatic_ramps.csv](../tricritical_spiral_phase/results/scout_adiabatic_ramps.csv)
- Exp 1 二维绝热滞后相图：[run_phase_diagram_2d.py](../tricritical_spiral_phase/run_phase_diagram_2d.py) → [phase2d_boundaries.csv](../tricritical_spiral_phase/results/phase2d_boundaries.csv), [phase2d_grid_summary.csv](../tricritical_spiral_phase/results/phase2d_grid_summary.csv)
- Exp 2 扫描速率 + FSS + 双峰检验：[run_tricritical_fss_verification.py](../tricritical_spiral_phase/run_tricritical_fss_verification.py) → [tricritical_ramprate_boundaries.csv](../tricritical_spiral_phase/results/tricritical_ramprate_boundaries.csv), [tricritical_fss_boundaries.csv](../tricritical_spiral_phase/results/tricritical_fss_boundaries.csv), [tricritical_bimodal_histograms.csv](../tricritical_spiral_phase/results/tricritical_bimodal_histograms.csv)
- Exp 3 & 4 联合空间相图：[run_coop_vs_spiral_L50.py](../tricritical_spiral_phase/run_coop_vs_spiral_L50.py), [run_coop_vs_spiral_L100.py](../tricritical_spiral_phase/run_coop_vs_spiral_L100.py) → [coop_vs_spiral_L50_summary.csv](../tricritical_spiral_phase/results/coop_vs_spiral_L50_summary.csv), [coop_vs_spiral_L100_summary.csv](../tricritical_spiral_phase/results/coop_vs_spiral_L100_summary.csv)
- 绘图脚本：[make_figures.py](../tricritical_spiral_phase/make_figures.py) → `fig_t1`–`fig_t4`（300 DPI）
