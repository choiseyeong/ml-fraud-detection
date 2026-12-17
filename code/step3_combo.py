"""C+D 조합 실험 (이체 200만↑). 로컬 전용."""
import sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import HIGH_AMOUNT_THRESHOLD, load_split
from features import V2_COLS
import step3_exp_common as E

OUT = sys.argv[1]
TYPES = ["1", "2", "3", "4", "5", "7"]
D = E.Data("transfer")
SND9 = [("snd", c) for c in D.extra["snd"].columns]
NEW = [("sndv2", c) for c in V2_COLS]
FLOW = [("flow", c) for c in D.extra["flow"].columns]
RCV7 = [("rcv", c) for c in E.RCV7]
hi = D.raw["거래금액"].to_numpy() >= HIGH_AMOUNT_THRESHOLD
CONDS = {
    "C": [], "C+snd9": SND9, "C+snd9+new": SND9 + NEW, "C+rcv7": RCV7, "C+snd9+rcv7": SND9 + RCV7,
    "C+snd9+new+rcv7": SND9 + NEW + RCV7, "C+snd9+new+rcv7+flow": SND9 + NEW + RCV7 + FLOW,
}
PAIRS = [("C", "C+rcv7"), ("C+snd9+new", "C+snd9+new+rcv7"), ("C+snd9+new+rcv7", "C+snd9+new+rcv7+flow"),
         ("C", "C+snd9"), ("C+snd9", "C+snd9+rcv7")]
rows, bs = [], []
for sp in E.SPLITS:
    tr = load_split("transfer", sp, "train").to_numpy(); dv = load_split("transfer", sp, "dev").to_numpy()
    tr, dv = tr[hi[tr]], dv[hi[dv]]
    y, typ = D.y[dv], D.typ[dv]; P = {}
    for c, ex in CONDS.items():
        _, P[c] = E.fit_predict(D, tr, dv, extra=ex)
        rows.append({"split": sp, "cond": c, **E.metrics(y, P[c], typ, TYPES)})
    for a, b in PAIRS:
        d = E.boot_delta(y, typ, TYPES, P[a], P[b])
        d.insert(0, "metric", d.index); d.insert(0, "pair", f"{b} - {a}"); d.insert(0, "split", sp); bs.append(d)
R = pd.DataFrame(rows); B = pd.concat(bs)
R.to_csv(f"{OUT}/combo_conditions.csv", index=False, encoding="utf-8-sig")
B.to_csv(f"{OUT}/combo_bootstrap_delta.csv", index=False, encoding="utf-8-sig")
f = lambda v: f"{v:.3f}"
print(R[["split", "cond", "pr_auc", "roc_auc", "r@fpr1_all", "r@fpr10_all"] + [f"r@fpr10_t{t}" for t in TYPES]].to_string(index=False, float_format=f))
print(R[["split", "cond", "r@fpr5_all"] + [f"r@fpr5_t{t}" for t in TYPES]].to_string(index=False, float_format=f))
print(B[B.metric.isin(["pr_auc", "r@fpr1_all", "r@fpr10_all", "r@fpr10_t1", "r@fpr10_t2", "r@fpr10_t3", "r@fpr10_t4", "r@fpr10_t5"])]
      .to_string(index=False, float_format=lambda v: f"{v:+.3f}"))

# 그래프: snd만 / rcv만 / 둘 다 / 전부
plt.rcParams.update({"font.family": "AppleGothic", "axes.unicode_minus": False, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
                     "axes.grid": True, "axes.axisbelow": True, "grid.color": "#e4e3df"})
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
show = [("C", "C"), ("C+snd9+new", "sender만"), ("C+rcv7", "receiver만"), ("C+snd9+new+rcv7", "sender+receiver"), ("C+snd9+new+rcv7+flow", "전부(+flow)")]
groups = ["all", "1", "2", "3", "4", "5"]
fig, axes = plt.subplots(2, 1, figsize=(11, 8))
for ax, sp in zip(axes, E.SPLITS):
    d = R[R.split == sp].set_index("cond"); x = np.arange(len(groups)); w = 0.8 / len(show)
    for k, (c, lab) in enumerate(show):
        v = [d.loc[c, f"r@fpr10_{'all' if g == 'all' else 't' + g}"] for g in groups]
        ax.bar(x + (k - 2) * w, v, w * 0.9, color=PAL[k], label=f"{lab} ({c})", edgecolor="#fcfcfb")
    ax.set_xticks(x, ["전체"] + [f"유형{g}" for g in groups[1:]]); ax.set_ylim(0, 1.05); ax.set_ylabel("recall")
    ax.set_title(f"이체 200만↑ · {sp} dev · 구간 안 FPR10% recall (C+D 조합)", loc="left")
axes[0].legend(ncol=3, frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, 1.3))
fig.tight_layout(); fig.savefig(f"{OUT}/fig_combo_recall_by_type.png", dpi=150)
