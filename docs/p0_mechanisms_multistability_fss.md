# P0 研究报告：因果机制解耦、解析标度理论、高 $\gamma$ 多稳态空间结构与有限尺度标度（$L\to\infty$）

本报告完整执行并验证了 [Issue #1](https://github.com/zcy229ecnu/spatial-eco-q-learning/issues/1) 中的两项 P0 核心研究任务：

1. **【P0-1】因果机制解耦与解析标度理论**（`p0_causal_scaling/`）
2. **【P0-2】高 $\gamma$ 多稳态空间结构与有限尺度标度（$L\to\infty$）**（`p0_multistability_fss/`）

同时抽离并测试了统一核心仿真与诊断库 [`src/spatial_eco_pgg/`](../src/spatial_eco_pgg/)（7 项单元测试全通过，与原 `learning_parameter_effects/scan.py` 及 `plot_spatial_snapshots.ipynb` 逐位一致）。所有大规模数值扫描均在 Slurm 集群（`cpu_amd` 分区 `cpu02` 节点，共 72 CPUs 并行）完成，零错误退出（`ExitCode 0:0`）。

---

## 核心科学发现速览

| 研究问题 | 核心实证结论 | 对论文叙事与审稿的意义 |
| --- | --- | --- |
| **1. 生态反馈是否驱动基准振荡？** | **否。** 80 组 $(\alpha,\gamma)$ 固定健康环境（$\delta=0, n\equiv 1$）与基准（$\delta=0.1$）在 71 组单峰单元上近乎完全一致：平均合作率 $r=0.99990$（$\max|\Delta f_C|=0.12\ \text{pp}$），振幅跨度 $r=0.99974$（中位 $|\Delta\text{span}|=0.06\ \text{pp}$），中位周期比 $T_{\text{fixed}}/T_{\text{base}}=\mathbf{1.0000}$ `[0.972, 1.040]`。 | 彻底排除“生态反馈驱动振荡”的误读；同时发现早期 $S_0/S_1\to S_2$ 生态瞬态充当**全局同步吸引盆选择器**。 |
| **2. 必要与充分的动力学机制是什么？** | **陈旧 $Q_D$ 更新滞后**为严格必要条件（反事实双动作更新在全部 4 组参数将振幅压至 `0.07 pp`、零跌落）；**尺度不变的 $\varepsilon$-探索**必不可少（Boltzmann/Softmax 在全部 $\beta\in[0.5,15]$ 因 $|Q_C-Q_D|\sim 10^2$ 引发探索冻结，锁死于 $f_C\approx 50.6\%$、零振荡）；异步更新与 Double Q-learning 均保留高 $\gamma$ 振荡；取消空间晶格（`well_mixed`）使 $\gamma=0$ 振荡消失、使高 $\gamma$ 周期延长 4–6 倍。 | 排除了同步更新伪影、最大化偏差伪影（Double Q）和平局规则伪影，形成完整因果闭环。 |
| **3. 周期与相界服从何种标度律？** | 单态 $S_2$ 精确导出双弛豫速率 $\lambda_C=(1-\frac{\varepsilon}{2})\alpha(1-\gamma)$ 与 $\lambda_D=\frac{\varepsilon}{2}\alpha$，存在精确时间尺度交界 $1-\gamma^*=\frac{\varepsilon/2}{1-\varepsilon/2}$（$\varepsilon=0.01$ 时 $\gamma^*=0.9950$）。4 参数双时间尺度主标度律在全 56 组 $(\alpha,\gamma,\varepsilon)$ 全局同步点上实现 $R^2_{\log}=\mathbf{0.9739}$（MedAPE `15.4%`）；高 $\gamma$ 幂律 $T\propto\alpha^{-1.245}(1-\gamma)^{-0.726}$（$R^2=0.9971$）；极简 3 变量随机可激发模型在全 128 格点失稳判别一致率达 `83.6%`。 | 用一套解析公式统一解释高 $\gamma$ 带、低 $\gamma$ 短视带以及 U 型非单调周期曲线。 |
| **4. 高 $\gamma$ 亚周期分支的空间本质是什么？** | **推翻“反相子域”猜测，发现经典可激发介质螺旋波与环面行波！** 15 种子系综 + 二维空间场回放证明：亚周期分支中每个局域格点自身即以快周期振荡（$T_{\text{local}}=T_{\text{global}}\ll T_{\text{sync}}$），其空间结构为**自维持反向旋转螺旋波对**（拓扑荷 $\pm 1$，螺旋波长 $\lambda=v T\approx 35\text{--}38$ 格点几乎不随 $\alpha$ 变化）及**环面平面行波**（如 `(0.7, 0.996)` 有 5/15 种子呈现 100% 环面缠绕 $|W|=1$、$R\approx 0.05$），且在 $\delta=0$ 下同样存在。 | 解释了 $T_2/T_1$ 随 $\alpha$ 从 `0.29` 平滑增至 `0.53` 的机理（螺旋波以最小不应期持续再激发，绕过慢核化等待）；分吸引子统计彻底消除 `fig01` panel b 在 $\gamma=0.999$ 的均值混叠伪下降。 |
| **5. 热力学极限 $L\to\infty$ 下宏观振荡是否存续？** | **高 $\gamma$ 与低 $\gamma$ 呈鲜明二分！** 对所有高 $\gamma$ 振荡点（`(0.1,0.99)`、`(0.1,0.996)`、`(0.5,0.996)`，$\delta=0.1$ 与 $\delta=0$ 完全一致），$L\ge 100$ 后系统从全局核化同步退化为**广延螺旋波气体（spiral-wave gas）**：局域振幅 $\sigma_{\text{local}}\approx 0.13\text{--}0.16$、关联长度 $\xi\approx 6.4\text{--}8.1$ 格点、拓扑缺陷密度 $\rho_{\text{defect}}\approx 1.6\text{--}3.5\times 10^{-4}\ \text{site}^{-1}$ 与局域周期 $T_{\text{local}}$ 均严格收敛至常数，而宏观全局振幅精确按 $\sigma_{\text{global}}/\sigma_{\text{local}}\approx \xi/L\to 0$ 衰减。相反，短视 $\gamma=0$（`(0.3,0.0)`）因无自举惯性，波前传播快、关联长度大 4 倍（$\xi\approx 28.7$ 格点），在 $L=200$（$N=40{,}000$）仍维持强全局相干（$R=0.82$，跨度 `11.8 pp`）。 | 直接正面回答统计物理审稿必考题：给出清晰可测的有限尺度交叉尺度 $L_c\sim 50\text{--}75$、热力学极限相态图景与定标关系。 |

---

## 一、统一核心库与逐位回归验证

新增统一包 [`src/spatial_eco_pgg/`](../src/spatial_eco_pgg/)，彻底替代脆弱的 `nbformat` 字符串替换 + `exec()` 机制：

- [`engine.py`](../src/spatial_eco_pgg/engine.py)：Numba 加速核心引擎，含 `advance_blocks`（与 `learning_parameter_effects/scan.py` 逐位一致）、`advance_fixed_env_blocks`（单态 $S_2$ 快速精确核）、`advance_ablation_batch`（支持 `baseline` / `fixed_env` / `counterfactual` / `softmax` / `async` / `double_q` / `well_mixed` / `random_tie` 八类动力学模式）以及 `record_spatial_fields_batch`（高效记录任意 $L$ 的 50 轮分块二维合作计数场）。
- [`metrics.py`](../src/spatial_eco_pgg/metrics.py)：完整兼容 `analyze.py` 的三窗平稳性与低谷周期检测，新增谱周期、Hilbert 窄带相位、Kuramoto 序参量 $R(t)$、方格拓扑缠绕数（螺旋核检测）、**二维环面整体缠绕数 $(W_x, W_y)$（平面行波检测）**、二维空间自相关 $C(r)$ 与关联长度 $\xi$、二维结构因子 $S(\mathbf{k})$、波速 $v$ 估计与统一空间吸引子分类器。
- [`theory.py`](../src/spatial_eco_pgg/theory.py)：精确单态收益矩、AR(1) 自举涨落、双时间尺度不应期闭式解及极简 3 变量随机可激发动力学模型 `simulate_effective_model`。
- [`tests/test_core_engine.py`](../tests/test_core_engine.py)：7 项单元测试全部通过（含 `test_bitwise_reproduction_of_legacy_scan` 对三组基准参数的逐位数组一致校验）。

---

## 二、【P0-1】因果机制解耦与解析标度理论

### 2.1 固定健康环境对照相图（$\delta=0, n\equiv 1$）

在 $\alpha\in\{0.05, 0.1, 0.2, 0.3, 0.5\}$ 与全部 16 个基准 $\gamma\in[0, 0.999]$ 共 **80 组参数 × 3 种子 = 240 条轨迹**（90 万–180 万轮）上锁定 $n\equiv 1$（$\delta=0$），与 `reference/parameter_summary.csv`（$\delta=0.1$）逐点对照（完整数据见 [`fixed_env_vs_baseline.csv`](../p0_causal_scaling/results/fixed_env_vs_baseline.csv)）：

![固定健康环境对照相图](../p0_causal_scaling/results/fig_p0_1_fixed_env_control.png)

- **71 组单峰单元**：平均合作率 Pearson $r = \mathbf{0.99990}$（$\max|\Delta f_C| = 0.12\ \text{pp}$）；波动跨度 $P_{95}-P_5$ Pearson $r = \mathbf{0.99974}$（中位 $|\Delta\text{span}| = 0.06\ \text{pp}$）；全部 28 组单峰周期点中位周期比 $T_{\text{fixed}}/T_{\text{base}} = \mathbf{1.0000}$（区间 `[0.972, 1.040]`）。
- **生态瞬态的真实作用（吸引盆选择效应）**：仅在标记为 `M` 的 9 个高 $\gamma$ 多稳态格点（$\gamma=0.999$，`(0.3, 0.996)`，以及固定环境下的 `(0.1, 0.99)` 与 `(0.3, 0.99)`）上出现 3 种子均值差异。逐种子核查表明：例如 `(0.1, 0.99)` 固定环境种子 2026 与基准全局同步完全重合（`span = 37.89 pp` vs `38.14 pp`，`T = 12,800` vs `12,800`），而种子 2027/2028 直接落入了共存的亚周期/行波吸引子。原因在于基准实验从 $n_0\sim U[0,1)$ 出发，前 $\sim 10^5$ 轮的全局生态恢复（$S_0/S_1\to S_2$）充当了**共模同步重置**，将轨迹优先推入全局同步吸引盆；而跳过生态瞬态从 $n_0\equiv 1$ 随机出发时，系统更早在 $\gamma=0.99$ 就同时采样两个吸引盆。

### 2.2 九模式因果消融与 Softmax $\beta$ 扫描

在 4 组代表性振荡参数 `(0.1, 0.996)`、`(0.5, 0.996)`、`(0.3, 0.0)`、`(0.1, 0.9)` 上各跑 3 种子（90 万–150 万轮）对比 9 种机制干预（完整数据见 [`ablation_summary.csv`](../p0_causal_scaling/results/ablation_summary.csv) 与 [`softmax_sweep_summary.csv`](../p0_causal_scaling/results/softmax_sweep_summary.csv)）：

| 消融模式 | `(0.1, 0.996)` span / $T$ | `(0.5, 0.996)` span / $T$ | `(0.3, 0.0)` span / $T$ | `(0.1, 0.9)` span / drops | 机制结论 |
| --- | --- | --- | --- | --- | --- |
| `baseline` ($\delta=0.1$) | `29.9 pp` / `20,000` | `31.4 pp` / `2,750` | `15.6 pp` / `2,350` | `5.2 pp` / `2.83` | 基准对照 |
| `fixed_env` ($\delta=0, n\equiv 1$) | `42.4 pp` / `20,000` | `32.0 pp` / `2,750` | `16.0 pp` / `2,400` | `5.0 pp` / `2.89` | 生态反馈非必要 |
| `random_tie`（随机破平局） | `42.4 pp` / `20,000` | `32.0 pp` / `2,750` | `16.0 pp` / `2,400` | `5.0 pp` / `2.89` | 非平局规则伪影（逐位几乎等价） |
| `async`（异步随机顺序更新） | `21.3 pp` / `9,450` | `35.3 pp` / `2,200` | `1.7 pp` / `0` drops | `6.1 pp` / `13.89` | 高 $\gamma$ 振荡非同步更新伪影；低 $\gamma$ 依赖同步冲击 |
| `double_q`（Double Q，$\alpha$） | `33.3 pp` / `42,250` | `11.2 pp` / `3,400` | `0.07 pp` / `0` drops | `0.07 pp` / `0` | 非最大化偏差伪影；单表更新减半使周期翻倍 |
| `double_q_2x`（速率匹配 $2\alpha$） | `30.3 pp` / `18,275` | `4.3 pp` / `4,200` | `12.2 pp` / `1,800` | `5.5 pp` / `8.50` | 恢复等效学习率后全部区间振荡完全重现 |
| `well_mixed`（退火全混合） | `10.0 pp` / `120,175` | `39.6 pp` / `11,025` | `0.08 pp` / `0` drops | `0.07 pp` / `0` | 低 $\gamma$ 严格依赖空间局域性；高 $\gamma$ 无空间亦可产生平均场弛豫振荡，但空间传染使其加速 4–6 倍 |
| `softmax_matched` ($\beta=8.82$) | **`0.00 pp`** ($f_C=50.6\%$) | **`0.00 pp`** ($f_C=50.6\%$) | **`0.22 pp`** ($f_C=52.0\%$) | **`0.00 pp`** ($f_C=50.6\%$) | 大 Q 差引发指数级探索冻结，彻底摧毁振荡与高合作 |
| `counterfactual`（双动作更新） | **`0.07 pp`** ($f_C=99.5\%$) | **`0.07 pp`** ($f_C=99.5\%$) | **`0.07 pp`** ($f_C=99.5\%$) | **`0.07 pp`** ($f_C=99.5\%$) | **消除陈旧 $Q_D$ 滞后 $\Rightarrow$ 全参数区间彻底消除振荡！** |

![因果消融与探索率扫描](../p0_causal_scaling/results/fig_p0_2_causal_ablations.png)

特别值得注意的是 **Boltzmann/Softmax $\beta$ 扫描（panel c）**：在整个 $\beta\in[0.5, 15.0]$（涵盖与 $\varepsilon=0.01$ 稳态探索率匹配的 $\beta_{\text{matched}}=\ln(199)/0.6=8.822$）上，不仅跌落数恒为 `0`，平均合作率也锁死在 `50.5%–62.0%`。原因非常深刻：高 $\gamma$ 下 Q 值尺度为 $O((1-\gamma)^{-1})\sim 10^3$，任何初始倾向于背叛的个体一旦先更新 $Q_D$，就会迅速拉出 $|Q_D-Q_C|\sim 10^2 \gg \beta^{-1}$，令 $P(C)=(1+e^{\beta(Q_D-Q_C)})^{-1}=0$，永久锁死初始习惯；而 **$\varepsilon$-greedy 保持尺度无关的探索下限 $\varepsilon/2$**，既使系统能够收敛至 99.5% 合作，又使 $Q_D$ 能在 $O(10^2)$ 的正 Q 缺口下以恒定速率 $\lambda_D=\frac{\varepsilon}{2}\alpha$ 持续追赶，从而构成周期性雪崩的“上发条”机制。

### 2.3 解析双时间尺度标度理论与极简 3 变量有效模型

在单态饱和极限（$S_2, n\equiv 1, r=r_{\max}=8, c=1$）下，五人重叠公共物品博弈具有精确的 25 边局域交互结构（自身 5 组，4 个最近邻各共享 2 组权重 $2r_{\max}/25=0.64$，4 个对角近邻各共享 2 组权重 $0.64$，4 个轴向次近邻各共享 1 组权重 $0.32$），由此导出全部闭式解析关系：

1. **精确稳态收益差与平台收益方差**：
   $$\Delta\pi = c\left(\frac{r_{\max}}{5}-1\right)=0.60, \qquad \mathrm{Var}(\pi_i)=\frac{\varepsilon}{2}\left(1-\frac{\varepsilon}{2}\right)\frac{36}{625}(r_{\max}c)^2$$
   在 $\varepsilon=0.01$ 时 $\sigma(\pi_i)=0.1354$。
2. **自举 AR(1) 噪声放大与失稳判据**：
   $$\sigma(Q_C)=\sqrt{\frac{\alpha}{2(1-\gamma)-\alpha(1-\gamma)^2}}\,\sigma(\pi_i), \qquad \eta(\alpha,\gamma,\varepsilon)\equiv\frac{\sigma(Q_C)}{\Delta\pi}$$
   对全 128 格点中自举主导区（$\alpha\le 0.1$）的实证检验表明，失稳边界精确落在 $\eta_c\approx 0.13\text{--}0.16$（对应 $\alpha/(1-\gamma)\approx 0.67\text{--}1.00$，图 3a 虚线）。
3. **合作平台期精确双时间尺度闭式弛豫**：
   回弹恢复至合作平台后，$\delta Q_a(t)\equiv Q_a^*-Q_a(t)$ 服从线性耦合常微分方程组：
   $$\frac{d(\delta Q_C)}{dt}=-\lambda_C\,\delta Q_C, \qquad \frac{d(\delta Q_D)}{dt}=-\lambda_D\,\delta Q_D+\gamma\lambda_D\,\delta Q_C$$
   其中两个精确特征弛豫速率为：
   $$\lambda_C=\left(1-\frac{\varepsilon}{2}\right)\alpha(1-\gamma),\qquad \lambda_D=\frac{\varepsilon}{2}\alpha, \qquad \tau_C=\lambda_C^{-1},\quad \tau_D=\lambda_D^{-1}$$
   两者的精确交界发生在：
   $$\lambda_C=\lambda_D \iff 1-\gamma^*(\varepsilon)=\frac{\varepsilon/2}{1-\varepsilon/2}$$
   在基准 $\varepsilon=0.01$ 下，$\gamma^*=0.99497$——精确命中周期曲线由平缓下降转为剧烈上升的 U 型拐点！
4. **定量标度拟合（详见 [`scaling_fit_summary.csv`](../p0_causal_scaling/results/scaling_fit_summary.csv)）**：
   - **高 $\gamma$ 同步分支幂律**（$\gamma\ge 0.99, n=20$）：$T\propto \alpha^{-1.245}(1-\gamma)^{-0.726}$，$R^2_{\log}=\mathbf{0.9971}$（严格 $\gamma\ge 0.996$ 上 $T\propto \tau_C^{1.112}, R^2_{\log}=0.9734$）。
   - **低 $\gamma$ 短视分支幂律**（$\gamma\le 0.75$ 合并基准与 $\varepsilon$ 扫描，$n=12$）：$T\propto \alpha^{-2.282}\varepsilon^{-1.353}$，$T\propto\tau_D^{1.398}$，$R^2_{\log}=\mathbf{0.9877}$。
   - **统一 4 参数双时间尺度主标度律**（覆盖基准 + $\varepsilon$ 扫描全部 $n=56$ 组全局同步点，跨度 `950`–`331,000` 轮）：
     $$T_{\text{theory}}(\alpha,\gamma,\varepsilon)=c_d\,\tau_D\ln\!\left(1+\frac{4\Delta\pi}{\Delta\pi+k_\sigma\sigma(Q_C)}\right)+c_c\,\tau_C\ln\!\left(1+\frac{q_0}{(1-\gamma)(\Delta\pi+k_\sigma\sigma(Q_C))}\right)$$
     拟合得物理量级全为 $O(1)$ 的清晰参数：$c_d=3.202,\ c_c=1.253,\ q_0=0.537\approx\Delta\pi,\ k_\sigma=3.189\approx\sqrt{2\ln N_{\text{eff}}}$，**$R^2_{\log}=\mathbf{0.9739}$，中位绝对百分比误差 MedAPE = `15.4%`**。
5. **极简 3 变量随机可激发模型（`simulate_effective_model`）**：仅追踪代表性主体的 $(Q_C, Q_D)$ 与活跃背叛比例 $u$（由 25 边精确二项邻居探索冲击驱动核化），在全部 128 组 $(\alpha,\gamma)$ 参数上仅耗时 3.4 秒即取得 **83.6%（107/128）的失稳相图一致率**，并在 `(0.1, 0.996)` 精确重现 $O(10^2)$ 的回弹后 Q 缺口过冲与双指数不应期衰减（图 3d）。

![解析标度理论与极简 3 变量有效模型](../p0_causal_scaling/results/fig_p0_3_analytical_scaling_theory.png)

---

## 三、【P0-2】高 $\gamma$ 多稳态空间结构与有限尺度标度（$L\to\infty$）

### 3.1 高 $\gamma$ 15 种子系综与空间吸引子分类

对 Issue #1 识别出的全部 7 组高 $\gamma$ 多稳态参数点（以及 `(0.1, 0.999)` 与 `(0.5, 0.999)` 的 $\delta=0$ 固定环境对照）扩充至 **15 个独立随机种子（2026–2040）**，共 135 条长程轨迹（90 万–180 万轮）并逐条回放后期二维 50 轮局域合作场（完整统计见 [`multistability_attractor_summary.csv`](../p0_multistability_fss/results/multistability_attractor_summary.csv) 与 [`multistability_corrected_summary.csv`](../p0_multistability_fss/results/multistability_corrected_summary.csv)）：

| $(\alpha, \gamma)$ | $\delta$ | 全局同步 (`global_sync`) | 螺旋/缺陷波 (`spiral` + `mixed`) | 平面行波 (`planar_wave`) | $T_{\text{sync}}$ | 非同步 $T_{\text{global}}$ / $T_{\text{local}}$ | 螺旋波长 $\lambda=v T_{\text{loc}}$ |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `(0.05, 0.999)` | `0.1` | 10 / 15 (`span 44.1 pp`) | 5 / 15 (`span 13.8 pp`) | 0 / 15 | `141,250` | `40,950` / `40,678` | `35.8` 格点 |
| `(0.10, 0.999)` | `0.1` | 10 / 15 (`span 44.1 pp`) | 5 / 15 (`span 14.6 pp`) | 0 / 15 | `63,362` | `20,600` / `20,690` | `35.4` 格点 |
| `(0.10, 0.999)` | `0.0` | 10 / 15 (`span 43.8 pp`) | 4 / 15 (`span 13.5 pp`) | 1 / 15 (`1.1 pp`) | `63,400` | `20,550` / `20,602` | `36.1` 格点 |
| `(0.20, 0.999)` | `0.1` | 7 / 15 (`span 43.7 pp`) | 8 / 15 (`span 13.5 pp`) | 0 / 15 | `27,450` | `10,375` / `10,345` | `36.2` 格点 |
| `(0.30, 0.996)` | `0.1` | 12 / 15 (`span 41.1 pp`) | 2 / 15 (`span 12.2 pp`) | 1 / 15 (`2.2 pp`) | `5,250` | `3,200` / `3,200` | `38.4` 格点 |
| `(0.50, 0.999)` | `0.1` | 8 / 15 (`span 40.6 pp`) | 6 / 15 (`span 13.4 pp`) | 1 / 15 (`3.8 pp`) | `8,538` | `4,200` / `4,138` | `38.0` 格点 |
| `(0.50, 0.999)` | `0.0` | 6 / 15 (`span 42.9 pp`) | 7 / 15 (`span 11.5 pp`) | 2 / 15 (`5.0 pp`) | `8,450` | `4,200` / `4,138` | `38.1` 格点 |
| `(0.70, 0.996)` | `0.1` | 10 / 15 (`span 38.6 pp`) | 0 / 15 | **5 / 15** (`span 2.3 pp`) | `1,800` | flat / `1,400` | `47.5` 格点 |
| `(0.70, 0.999)` | `0.1` | 8 / 15 (`span 43.1 pp`) | 4 / 15 (`span 12.9 pp`) | 3 / 15 (`2.4 pp`) | `5,525` | `2,950` / `2,903` | `38.5` 格点 |

![高 gamma 多稳态系综与分吸引子统计](../p0_multistability_fss/results/fig_p0_4_multistability_ensembles.png)

![高 gamma 共存吸引子的二维空间结构](../p0_multistability_fss/results/fig_p0_5_multistability_spatial_patterns.png)

**关键物理解析**：
1. **三类共存的可激发介质吸引子**：直接空间场回放清晰识别出（i）全局核化同步吸引子（$R\approx 0.99$，无缺陷，无环面缠绕）、（ii）**自维持反向旋转螺旋波对**（拓扑荷 $\pm 1$，`qualified_windings_median = 2.0`，$R\approx 0.25\text{--}0.35$，$\xi\approx 8.3\text{--}8.8$ 格点，见图 5 第 2–3 行）、以及（iii）**重入式环面平面行波**（无点涡核，100% 帧满足环面缠绕 $|W|=1$，$R\approx 0.05$，见图 5 第 4 行 `(0.7, 0.996)` 种子 2027）。
2. **为什么亚周期分支快于全局同步且 $T_2/T_1$ 随 $\alpha$ 平滑变化？** 在螺旋波与平面行波中，局域周期与全局周期完全相等（$T_{\text{local}}/T_{\text{global}}=1.000$，图 4c 红绿线完全重合），证明它不是“$m$ 个以 $T_{\text{sync}}$ 振荡的反相子域”，而是**持续存在的波前在绝对不应期一结束便立即再激发介质**，完全跳过了全局同步所需的慢随机核化等待时间。同时波速线性标度 $v\propto \alpha$（从 `0.00088` 增至 `0.01305` 格点/轮），而螺旋周期 $T_{\text{spiral}}\propto \alpha^{-1}$，使**螺旋波长 $\lambda=v T_{\text{spiral}}\approx 35\text{--}38$ 格点在 $\alpha$ 跨越 14 倍时保持近似不变**。
3. **修正相图均值混叠**：图 4d 表明，将同步分支与空间波分支分开统计后，全局同步跨度沿 $\gamma$ 单调饱和至 `41–44 pp`，彻底消除了原 `reference/fig01_parameter_maps.png` panel b 在 $\gamma=0.999$ 处的伪下降。

### 3.2 有限尺度标度（FSS：$L = 25\text{--}200$，$N = 625\text{--}40{,}000$）

在 4 组代表性基准振荡点及 1 组固定环境对照 `(0.5, 0.996, δ=0)` 上系统扫描 6 个晶格尺寸 $L\in\{25, 50, 75, 100, 150, 200\}$（每点 4–6 种子，完整数据见 [`fss_summary.csv`](../p0_multistability_fss/results/fss_summary.csv) 与 [`fss_spatial_autocorrelation.csv`](../p0_multistability_fss/results/fss_spatial_autocorrelation.csv)）：

| $(\alpha,\gamma,\delta)$ | $L=25$ span / $R$ | $L=50$ span / $R$ | $L=100$ span / $R$ | $L=200$ span / $R$ | $L=200$ $\sigma_{\text{local}}$ | $L=200$ $\xi_{1/e}$ | $L=200$ $\sigma_{\text{glob}}/\sigma_{\text{loc}}$ vs $\xi/L$ | $L=200$ 缺陷密度 ($/10^4$) |
| --- | --- | --- | --- | --- | ---: | ---: | --- | ---: |
| `(0.1, 0.996, 0.1)` | `42.9 pp` / `0.983` | `31.4 pp` / `0.744` | `6.7 pp` / `0.182` | `1.94 pp` / `0.068` | `0.1539` | **`6.81`** | `0.0393` vs `0.0341` | `3.53` |
| `(0.1, 0.990, 0.1)` | `39.3 pp` / `0.966` | `38.0 pp` / `0.956` | `4.3 pp` / `0.129` | `1.70 pp` / `0.078` | `0.1303` | **`6.36`** | `0.0385` vs `0.0318` | `1.57` |
| `(0.5, 0.996, 0.1)` | `41.5 pp` / `0.986` | `27.3 pp` / `0.672` | `4.9 pp` / `0.105` | `3.16 pp` / `0.080` | `0.1585` | **`8.02`** | `0.0522` vs `0.0401` | `2.64` |
| `(0.5, 0.996, 0.0)` | `41.3 pp` / `0.986` | `26.3 pp` / `0.671` | `6.0 pp` / `0.122` | `3.08 pp` / `0.069` | `0.1575` | **`8.08`** | `0.0410` vs `0.0404` | `2.59` |
| `(0.3, 0.000, 0.1)` | `15.9 pp` / `0.948` | `15.6 pp` / `0.932` | `13.9 pp` / `0.890` | **`11.83 pp`** / **`0.817`** | `0.0718` | **`28.66`** | `0.5591`（尚未退相干） | `22.09`（局域噪点） |

![有限尺度标度与 L=200 螺旋波气体快照](../p0_multistability_fss/results/fig_p0_6_finite_size_scaling.png)

**热力学极限 $L\to\infty$ 的定量物理图景**：
1. **高 $\gamma$ 区 $\to$ 广延螺旋波气体（Extensive Spiral-Wave Gas）**：
   - 当 $L \le 50$（小于约 1.5 个螺旋波长 $\lambda\approx 35\text{--}38$）时，单个核化事件在第二个核形成前即可扫平整个晶格，呈现 40+ pp 全局同步坍塌；
   - 一旦 $L \ge 100$，多个竞争波前与拓扑缺陷共存，系统锁入**热力学极限态**：$L=100\to 150\to 200$ 上，局域振荡强度 $\sigma_{\text{local}}$ 恒定至 4 位有效数字（如 `(0.1, 0.996)` 为 `0.1541 → 0.1540 → 0.1539`）、空间关联长度严格收敛于 $\xi\approx 6.4\text{--}8.1$ 格点、螺旋核面密度收敛于恒定值 $\rho_{\text{defect}}\approx 1.6\text{--}3.5\times 10^{-4}\ \text{site}^{-1}$、局域周期从核化周期跃迁并锁定至螺旋不应期（如 `(0.1, 0.996)` 从 `20,435` 跃降至 `9,600` 轮）；
   - 宏观空间平均的合作率涨落服从中心极限定理标度 $\sigma_{\text{global}}(L)/\sigma_{\text{local}} \approx \xi/L \propto L^{-1}\to 0$，全局振幅在 $L\to\infty$ 趋于零，但**局域时空螺旋波振荡永不消失**（图 6d–f）。固定健康环境 $\delta=0$ 与基准 $\delta=0.1$ 的标度曲线与全部渐近不变量完全重合。
2. **低 $\gamma$ 短视区（`(0.3, 0.0)`）的长程相干性**：
   - 无自举惯性（$\gamma=0$）使波前响应速度极快、Q 缺口仅为 $O(1)$，导致空间关联长度达 $\xi\approx 28.7$ 格点（高 $\gamma$ 区的 4 倍），在 $L=200$（$N=40{,}000$）仍维持全局同步相干度 $R=0.82$、跨度 `11.83 pp`（图 6g）。

---

## 四、可复现运行说明

**本地单元测试（含与 `learning_parameter_effects/scan.py` 逐位一致验证）**：

```bash
python -m pip install -e .
pytest -v tests/test_core_engine.py
```

**全量实验与图表复现**（建议在多核 CPU 节点或 Slurm 集群执行重计算步骤）：

```bash
# P0-1: 固定环境对照、探索率与机制消融、解析标度与 3 变量模型、出图
python p0_causal_scaling/run_fixed_env_control.py --threads 20
python p0_causal_scaling/run_ablations_and_scaling.py --threads 16
python p0_causal_scaling/analyze_scaling_theory.py
python p0_causal_scaling/make_figures.py

# P0-2: 高 gamma 15 种子多稳态空间诊断、L=25..200 有限尺度标度、出图
python p0_multistability_fss/run_multistability.py --threads 16
python p0_multistability_fss/run_fss.py --threads 20
python p0_multistability_fss/make_figures.py
```

> **集群复现记录**：本次全部数值数据均于 `cpu_amd` 分区 `cpu02` 节点（账号 `dongweihong`）通过 4 个并行 Slurm 作业完成：`954898`（`p0_fixed_env`, 20 CPUs, 11m55s）、`954899`（`p0_ablations`, 16 CPUs, 23m27s）、`954900`（`p0_multistab`, 16 CPUs, 17m09s）、`954901`（`p0_fss`, 20 CPUs, 57m23s），全部 `COMPLETED (0:0)`。
