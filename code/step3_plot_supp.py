import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import out_dir, set_korean_font
OUT = out_dir(sys.argv)
set_korean_font()
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "axes.grid": True, "axes.axisbelow": True, "grid.color": "#e4e3df"})
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
R = pd.read_csv(f"{OUT}/supp_variance_transfer.csv")
conds = list(dict.fromkeys(R.cond)); rs = R[R.split.str.startswith("resplit")]
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
for ax, col, ttl in [(axes[0], "pr_auc", "PR-AUC"), (axes[1], "r@fpr10_all", "전체 recall @구간 안 FPR10%")]:
    x = np.arange(len(conds)); g = rs.groupby("cond")[col]
    ax.bar(x, g.mean()[conds], 0.55, yerr=g.std()[conds], color="#86b6ef", capsize=4, label="반복 고객 분할 5회 평균±std")
    for k, sp in enumerate(["official", "customer", "customer_time"]):
        v = R[R.split == sp].set_index("cond").loc[conds, col]
        ax.plot(x + (k - 1) * 0.12, v, "o", ms=7, color=PAL[k + 1], label=sp, markeredgecolor="#fcfcfb")
    ax.set_xticks(x, [c.replace("+", "\n+") for c in conds], fontsize=8); ax.set_title(f"이체 200만↑ {ttl}", loc="left")
    ax.set_ylim(0.25 if col != "pr_auc" else 0.55, 0.85)
axes[0].legend(frameon=False, fontsize=8, loc="upper left")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_supp_variance_transfer.png", dpi=150); plt.close(fig)

A = pd.read_csv(f"{OUT}/supp_group_ablation.csv")
fig, ax = plt.subplots(figsize=(9, 4)); cs = list(dict.fromkeys(A.cond)); x = np.arange(len(cs))
for k, sp in enumerate(["official", "customer_time"]):
    v = A[A.split == sp].set_index("cond").loc[cs, "pr_auc"]
    ax.bar(x + (k - 0.5) * 0.36, v, 0.34, color=PAL[k], label=sp)
    for xi, vi in zip(x + (k - 0.5) * 0.36, v): ax.text(xi, vi + 0.003, f"{vi:.3f}", ha="center", fontsize=8)
ax.set_xticks(x, cs); ax.set_ylim(0.68, 0.82); ax.set_title("새 피처 그룹별 효과 (C+snd9 기준, PR-AUC)", loc="left"); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_supp_group_ablation.png", dpi=150); plt.close(fig)

S = pd.read_csv(f"{OUT}/supp_single_feature_auc.csv"); S = S[S.scope == "transfer>=200만"]
P = S.pivot(index="feature", columns="type", values="auc_sep")
P = P.loc[P.max(axis=1).sort_values(ascending=False).index]
fig, ax = plt.subplots(figsize=(7, 10)); im = ax.imshow(P.values, cmap="Blues", vmin=0.5, vmax=1.0, aspect="auto")
ax.set_xticks(range(P.shape[1]), [f"유형{c}" for c in P.columns]); ax.set_yticks(range(P.shape[0]), P.index, fontsize=8)
for i in range(P.shape[0]):
    for j in range(P.shape[1]):
        v = P.values[i, j]; ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="#fcfcfb" if v > .8 else "#0b0b0b")
ax.set_title("피처 하나만의 유형 vs 정상 AUC (이체 200만↑, max(AUC,1-AUC))", loc="left", fontsize=10); ax.grid(False)
fig.colorbar(im, ax=ax, shrink=0.5); fig.tight_layout(); fig.savefig(f"{OUT}/fig_supp_single_feature_auc.png", dpi=150)
print("ok")
