"""C 실험 그래프 (로컬 전용)."""
import sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import out_dir, set_korean_font
OUT = out_dir(sys.argv)
set_korean_font()
plt.rcParams.update({"axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#8a8984", "axes.labelcolor": "#52514e",
                     "xtick.color": "#52514e", "ytick.color": "#52514e", "figure.facecolor": "#fcfcfb",
                     "axes.facecolor": "#fcfcfb", "axes.grid": True, "axes.axisbelow": True,
                     "grid.color": "#e4e3df", "grid.linewidth": 0.6, "font.size": 10})
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
TXT = "#0b0b0b"

def grouped(ax, df, groups, conds, col_fmt, title, ylabel, note=None):
    x = np.arange(len(groups)); w = 0.8 / len(conds)
    for k, c in enumerate(conds):
        v = [df.loc[c, col_fmt(g)] if col_fmt(g) in df.columns else np.nan for g in groups]
        ax.bar(x + (k - (len(conds) - 1) / 2) * w, v, w * 0.9, color=PAL[k], label=c, edgecolor="#fcfcfb", linewidth=1)
    ax.set_xticks(x, groups); ax.set_ylim(0, 1.05); ax.set_ylabel(ylabel); ax.set_title(title, color=TXT, loc="left")
    if note: ax.text(0, -0.16, note, transform=ax.transAxes, fontsize=8, color="#52514e")

# 1) Task3 이체 유형별 recall
r = pd.read_csv(f"{OUT}/task3_conditions.csv")
sz = pd.read_csv(f"{OUT}/transfer_seg_sizes.csv")
conds = list(dict.fromkeys(r["cond"]))
fig, axes = plt.subplots(2, 1, figsize=(11, 8.5))
for ax, sp in zip(axes, ["official", "customer_time"]):
    d = r[r.split == sp].set_index("cond")
    s = sz[(sz.split == sp) & (sz.part == "dev")].iloc[0]
    groups = ["all", "1", "2", "3", "4", "5", "7"]
    labels = [f"전체\n(n={int(s[['1','2','3','4','5','7']].sum())})"] + [f"유형{g}\n(n={int(s[g])})" for g in groups[1:]]
    grouped(ax, d, groups, conds, lambda g: f"r@fpr10_{'all' if g == 'all' else 't' + g}",
            f"이체 200만↑ · {sp} dev · 구간 안 FPR10% recall", "recall")
    ax.set_xticklabels(labels)
axes[0].legend(ncol=5, frameon=False, loc="upper left", bbox_to_anchor=(0, 1.22))
fig.text(0.01, 0.005, "n<40 유형(4·5·7, customer_time의 5)은 표본이 작아 recall이 크게 흔들림", fontsize=8, color="#52514e")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_task3_transfer_recall_by_type.png", dpi=150); plt.close(fig)

# 2) Task3 PR-AUC
fig, ax = plt.subplots(figsize=(8, 4))
x = np.arange(2); w = 0.16
for k, c in enumerate(conds):
    v = [r[(r.split == sp) & (r.cond == c)]["pr_auc"].iloc[0] for sp in ["official", "customer_time"]]
    b = ax.bar(x + (k - 2) * w, v, w * 0.9, color=PAL[k], label=c, edgecolor="#fcfcfb")
    for xi, vi in zip(x + (k - 2) * w, v): ax.text(xi, vi + 0.01, f"{vi:.2f}", ha="center", fontsize=8, color="#52514e")
ax.set_xticks(x, ["official", "customer_time"]); ax.set_ylim(0.5, 0.85); ax.set_ylabel("PR-AUC")
ax.set_title("이체 200만↑ dev PR-AUC (조건별)", loc="left", color=TXT); ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper right")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_task3_transfer_prauc.png", dpi=150); plt.close(fig)

# 3) bootstrap delta forest
b = pd.read_csv(f"{OUT}/task3_bootstrap_delta.csv")
mets = ["pr_auc", "r@fpr10_all", "r@fpr10_t1", "r@fpr10_t2", "r@fpr10_t3"]
pairs = list(dict.fromkeys(b["pair"]))
fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
for ax, sp in zip(axes, ["official", "customer_time"]):
    yy = 0; ticks = []
    for m in mets:
        for k, p in enumerate(pairs):
            row = b[(b.split == sp) & (b.pair == p) & (b.metric == m)].iloc[0]
            ax.errorbar(row["mean"], -yy, xerr=[[row["mean"] - row["lo"]], [row["hi"] - row["mean"]]], fmt="o",
                        color=PAL[k + 1], ms=6, capsize=2, lw=1.5, label=p if m == mets[0] else None)
            yy += 1
        ticks.append((-(yy - 2.5), m)); yy += 0.8
    ax.axvline(0, color="#8a8984", lw=1); ax.set_yticks([t for t, _ in ticks], [m for _, m in ticks])
    ax.set_title(f"{sp}: 조건 차이 (bootstrap 500, 95% CI)", loc="left", color=TXT); ax.set_xlabel("차이 (뒤 조건 - 앞 조건)")
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=9, ncol=4, loc="lower center")
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(f"{OUT}/fig_task3_bootstrap_delta.png", dpi=150); plt.close(fig)

# 4) Task1 gain + drop-one
g = pd.read_csv(f"{OUT}/task1_gain_C+snd9.csv"); dr = pd.read_csv(f"{OUT}/task1_drop_one_delta.csv")
fig, axes = plt.subplots(1, 2, figsize=(12, 6))
order = g[g.split == "official"].sort_values("gain_share")["feature"].tolist()
y = np.arange(len(order))
for k, sp in enumerate(["official", "customer_time"]):
    v = g[g.split == sp].set_index("feature").loc[order, "gain_share"]
    axes[0].barh(y + (k - 0.5) * 0.4, v, 0.36, color=PAL[k], label=sp)
    dd = dr[(dr.split == sp)].set_index("dropped").reindex(order)["pr_auc"]
    axes[1].barh(y + (k - 0.5) * 0.4, dd, 0.36, color=PAL[k], label=sp)
for ax in axes: ax.set_yticks(y, order)
axes[0].set_title("C+snd9 LGBM gain 비중", loc="left", color=TXT); axes[0].legend(frameon=False)
axes[1].set_title("하나씩 빼기: PR-AUC 변화 (음수 = 중요)", loc="left", color=TXT); axes[1].axvline(0, color="#8a8984", lw=1)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_task1_importance.png", dpi=150); plt.close(fig)

# 5) Task4 카드 seg03
c = pd.read_csv(f"{OUT}/task4_card_conditions.csv")
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, sp in zip(axes, ["official", "customer_time"]):
    d = c[(c.segment == "seg03") & (c.split == sp)].set_index("cond")
    grouped(ax, d, ["all", "03", "17", "09"], list(d.index), lambda g: f"r@fpr10_{'all' if g == 'all' else 't' + g}",
            f"카드 seg03 · {sp} · 구간 안 FPR10% recall", "recall")
    ax.set_ylim(0.6, 1.02)
axes[0].legend(frameon=False, fontsize=8, loc="lower right")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_task4_card_seg03.png", dpi=150); plt.close(fig)
print("ok")
