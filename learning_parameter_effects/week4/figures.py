"""Generate Chinese figures from the checked-in Week 4 tables."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "results"
INK, MUTED = "#153348", "#415b6b"
COLORS = ("#ad5226", "#007a72")
available = {f.name for f in font_manager.fontManager.ttflist}
chinese = next((name for name in ("Droid Sans Fallback", "Noto Sans CJK SC", "Microsoft YaHei",
                                   "PingFang SC", "SimHei", "WenQuanYi Zen Hei") if name in available), None)
if not chinese:
    raise RuntimeError("Install a Chinese font such as Noto Sans CJK SC before plotting")
plt.rcParams.update({"font.family": ["DejaVu Sans", chinese],
                     "font.size": 11, "text.color": INK, "axes.labelcolor": MUTED,
                     "axes.titlecolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.spines.bottom": False,
                     "xtick.major.size": 0, "ytick.major.size": 0})


def title(fig, heading, detail):
    fig.text(.035, .945, heading, fontsize=20)
    fig.text(.035, .895, detail, fontsize=12, color=MUTED)


def save(fig, name):
    fig.savefig(OUT / name, dpi=175, facecolor="white")
    plt.close(fig)


def overview():
    df = pd.read_csv(OUT/"summary.csv").query("theta == 0.6 and gamma == 0.996")
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.6))
    fig.subplots_adjust(left=.065, bottom=.125, top=.79, right=.98, hspace=.65, wspace=.29)
    title(fig, "本地分档与局部回落", "θ = 0.60     α = 0.5     γ = 0.996      /      20 个配对种子      /      固定 10 × 10 区域")
    for j, label in enumerate(["10   单行", "11   三行"]):
        fig.text(.755+.115*j, .9, label, color=COLORS[j], fontsize=13)
    panels = [("rate", "每区每 10 万轮回落次数", 1, 34),
              ("rmst2000", "限制平均恢复时间（轮）", 1, 1800),
              ("low_time", "合作率低于 0.70 的区块占比（%）", 100, 37),
              ("local_span", "局部合作率跨度（百分点）", 100, 53),
              ("cooperation_span", "全局合作率跨度（百分点）", 100, 25),
              ("synchrony", "全局与局部波动的同步指数", 1, .79)]
    for ax, (metric, label, scale, limit) in zip(axes.flat, panels):
        ax.set_title(label, fontsize=12, pad=9)
        for s, color in enumerate(COLORS):
            vals = df[df.S == s].sort_values("side")[metric].to_numpy()*scale
            bars = ax.bar(np.arange(2)+.18*(2*s-1), vals, color=color, width=.325)
            ax.bar_label(bars, fmt="%.0f" if metric=="rmst2000" else "%.2f", padding=4, fontsize=10)
        ax.set_xticks([0, 1], ["L = 50", "L = 100"])
        ax.set_ylim(0, limit)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e2e9ee")
    fig.text(.035,.026,"回落阈值为 0.70，恢复阈值为 0.85。恢复时间截至 2000 轮，保留右删失。跨度为第 95 与第 5 百分位数之差。", fontsize=11, color=MUTED)
    save(fig, "outcomes.png")


def spacetime():
    strip = pd.read_csv(OUT/"transect.csv")
    curves = pd.read_csv(OUT/"alignment.csv").query("side == 100 and theta == 0.6 and gamma == 0.996")
    fig = plt.figure(figsize=(12, 10.6))
    title(fig, "同一空间截面上的合作、跨档与决策前 Q 值差",
          "L = 100     θ = 0.60     α = 0.5     γ = 0.996      /      种子 5101，固定第 6 排的 10 个区域，末 1 万轮")
    grid = fig.add_gridspec(3, 3, left=.105, right=.93, top=.825, bottom=.426, wspace=.12,
                            hspace=.22, width_ratios=[1, 1, .022])
    specs = [("cooperation", "合作率", "viridis", .48, 1., 1),
             ("cross", "跨档率（%）", "magma", 0, 6.5, 100),
             ("gap", "Q(C)−Q(D)", "cividis", -1, 224, 1)]
    for i, (metric, label, cmap, lo, hi, scale) in enumerate(specs):
        for s in (0, 1):
            ax = fig.add_subplot(grid[i, s])
            values = strip[strip.job == s].pivot(index="tile", columns="end_round", values=metric)
            im = ax.imshow(values.to_numpy()*scale, cmap=cmap, interpolation="nearest",
                           aspect="auto", extent=[890, 900, 10.5, .5], vmin=lo, vmax=hi)
            ax.set_yticks([1, 5, 10], ["1", "5", "10"] if not s else [])
            if s == 0:
                ax.set_ylabel(label, labelpad=7)
            if i == 0:
                ax.set_title(["10   单行", "11   三行"][s], color=COLORS[s], fontsize=14, pad=9)
            if i == 2:
                ax.set_xlabel("时间（千轮）")
            else:
                ax.set_xticks([])
        fig.colorbar(im, cax=fig.add_subplot(grid[i, 2]))
    fig.text(.035,.322,"以本区跌破 0.70 的 50 轮区块为零点", fontsize=16)
    fig.text(.53,.322,"20 个种子等权", color=MUTED, fontsize=11)
    fig.text(.69,.322,"虚线   单行", color=COLORS[0], fontsize=11)
    fig.text(.83,.322,"实线   三行", color=COLORS[1], fontsize=11)
    lower = fig.add_gridspec(1, 4, left=.065, right=.978, bottom=.1, top=.254, wspace=.36)
    for k, (metric, name, factor) in enumerate([("cooperation","本区合作率（%）",100),
            ("adjacent","四邻区合作率（%）",100), ("cross","本区跨档率（%）",100),
            ("gap","本区 Q(C)−Q(D)",1)]):
        ax = fig.add_subplot(lower[k])
        ax.set_title(name, fontsize=12, pad=10)
        ax.axvline(0, lw=1, ls="--", color="#8297a6")
        for s in (0, 1):
            p = curves[curves.S == s]
            ax.plot(p.lag, p[metric]*factor, lw=2.2, color=COLORS[s], ls=["--", "-"][s])
        ax.set_xticks([-1000, 0, 1000])
        ax.grid(axis="y", color="#e2e9ee")
    fig.text(.5,.034, "相对回落起点的轮数", ha="center", color=MUTED)
    save(fig, "spacetime.png")


def sensitivity():
    data = pd.read_csv(OUT/"sensitivity.csv").query("theta == 0.6 and gamma == 0.996")
    cmap = LinearSegmentedColormap.from_list("delta", ["#006f72","#f7f8f5","#b25324"])
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5))
    fig.subplots_adjust(left=.128, right=.968, top=.795, bottom=.14, wspace=.26, hspace=.34)
    title(fig, "改变阈值后，分档效应会反向", "三行减单行     /     θ = 0.60     α = 0.5     γ = 0.996     /     黑框标出主阈值")
    for i, side in enumerate([50, 100]):
        for j, (metric, lo, hi) in enumerate([("rate", -25, 10), ("rmst2000", -750, 300)]):
            ax = axes[i, j]
            a = data[(data.side == side) & (data.metric == metric)]
            matrix = a.pivot(index="onset", columns="recovery", values="difference")
            norm = TwoSlopeNorm(vmin=lo, vcenter=0, vmax=hi)
            ax.imshow(matrix.values, cmap=cmap, norm=norm, aspect="auto")
            ax.set_yticks(range(3), [f"{n:.2f}" for n in matrix.index])
            ax.set_xticks(range(3), [f"{n:.2f}" for n in matrix.columns])
            if i == 0:
                ax.set_title(["每区每 10 万轮回落次数之差", "限制平均恢复时间之差（轮）"][j], pad=12, fontsize=13)
            if not j:
                ax.set_ylabel(f"L = {side}    回落阈值", labelpad=9)
            if i == 1:
                ax.set_xlabel("恢复阈值")
            for (y, x), v in np.ndenumerate(matrix.values):
                ax.text(x, y, f"{v:+.2f}" if not j else f"{v:+.0f}", ha="center", va="center",
                        fontsize=13, color="white" if abs(norm(v)-.5) > .27 else INK)
            ax.add_patch(Rectangle((.51, .51), .98, .98, facecolor="none", edgecolor=INK, lw=2.4))
    fig.text(.04,.027, "青色表示三行组更低，橙色表示三行组更高。两列分别着色，具体差值见格内数字。", color=MUTED)
    save(fig, "sensitivity.png")


if __name__ == "__main__":
    overview()
    spacetime()
    sensitivity()
