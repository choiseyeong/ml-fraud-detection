"""고액 거래로만 학습하는 실험 (이체): 금액 규칙이 쓸모없는 상황에서 이력 피처가 이상거래를 가르는가?

- 이체 이상거래는 100% 거래금액 >= 200만 원 → 고액 거래만 모으면 "200만 원 이상이면 이상거래" 규칙은 아무것도 못 가름
- 학습: train 중 고액 거래만 (비교용으로 train 전체 학습도 같이 돌림)
- 평가: dev 중 고액 거래만 (두 학습 방식 모두 같은 평가 데이터)
- 모델: balanced LightGBM (기준 모델과 같은 설정)

이력 묶음
  ① 금액과 무관: snd_n_past, snd_is_new_receiver, snd_time_since_last, snd_count_same_day, snd_count_7d
  ② 금액 상대값: snd_amount_ratio, snd_amount_zscore
  ③ 금액 절대값: snd_avg_amount_7d, snd_std_amount_30d
  고액만 학습하면 ②는 더 이상 "200만 원 이상인가"가 아니라 "이 사람 평소보다 얼마나 큰가"만 알려 줌

실행 (code 폴더에서):
  python step1_highamount_train.py official
  python step1_highamount_train.py customer_time
결과: results/step1_highamount_train_transfer_{split}.csv
"""
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, roc_auc_score

from common import PROCESSED_DIR, RESULTS_DIR, load_split
from step1_shortcut import AMOUNT_DERIVED, AMOUNT_LEVEL, MODEL_ORDER, Step1, recall_at_fpr

THRESHOLD = 2_000_000
split = sys.argv[1] if len(sys.argv) > 1 else "official"

args = SimpleNamespace(split=split, stages=["m5"], seeds=[42], balanced=True, sample_frac=None,
                       easy=["거래금액"], models=MODEL_ORDER, topk=6, ablation_model="LGBM",
                       easy_single_ap=0.5, easy_drop=0.01)
exp = Step1("transfer", args)

# ---- 고액 구간 고르기 ----
amount = pd.read_parquet(PROCESSED_DIR / "transfer_raw.parquet", columns=["거래금액"])["거래금액"].to_numpy()
tr = np.asarray(load_split("transfer", split, "train"))
dv = np.asarray(load_split("transfer", split, "dev"))
hi_tr = np.flatnonzero(amount[tr] >= THRESHOLD)
hi_dv = np.flatnonzero(amount[dv] >= THRESHOLD)

train_sets = {
    "전체 학습": (exp.Xtr, exp.ytr, exp.Htr),
    "고액만 학습": (exp.Xtr[hi_tr], exp.ytr[hi_tr], exp.Htr[hi_tr]),
}
exp.Xdv, exp.Hdv = exp.Xdv[hi_dv], exp.Hdv[hi_dv]       # 평가는 항상 dev 고액 구간
ydv = exp.ydv[hi_dv]

y_hi = train_sets["고액만 학습"][1]
print(f"\n[train 고액 구간] {len(hi_tr):,}행, 이상거래 {y_hi.sum():,}건 (비율 {y_hi.mean():.1%}), "
      f"train 전체 이상거래 중 {y_hi.sum() / exp.ytr.sum():.1%}가 이 구간")
print(f"[dev 고액 구간]   {len(hi_dv):,}행, 이상거래 {ydv.sum():,}건 (비율 {ydv.mean():.1%}) "
      f"→ 무작위 수준 PR-AUC = {ydv.mean():.3f}, ROC = 0.5")

# ---- 조건 ----
hist_all = exp.hist_names
hist_ratio = [h for h in hist_all if h not in AMOUNT_LEVEL]       # ①②
hist_none = [h for h in hist_all if h not in AMOUNT_DERIVED]      # ①
HIST_ONLY = "HIST_ONLY"                                           # 거래 피처 없이 이력만
conds = [
    ("A       · 금액 포함, 이력 없음", (), None),
    ("B       · 금액 포함, 이력 ①②③", (), hist_all),
    ("B''     · 금액 포함, 이력 ①", (), hist_none),
    ("C       · 금액 뺌, 이력 없음", ["거래금액"], None),
    ("D-ratio · 금액 뺌, 이력 ①②", ["거래금액"], hist_ratio),
    ("D-amt   · 금액 뺌, 이력 ①", ["거래금액"], hist_none),
    ("H-amt   · 거래 피처 없이 이력 ①만", HIST_ONLY, hist_none),
    ("H-ratio · 거래 피처 없이 이력 ①②만", HIST_ONLY, hist_ratio),
]


def fit_hist_only(hist, Htr, ytr):
    """거래 피처 없이 이력 피처만으로 balanced LGBM 학습 → dev 고액 구간 점수."""
    idx = [hist_all.index(h) for h in hist]
    clf = clone(exp.models["LGBM"])
    clf.set_params(random_state=42)
    clf.fit(Htr[:, idx], ytr)
    return clf.predict_proba(exp.Hdv[:, idx])[:, 1]


rows = []
for mode, (Xtr, ytr, Htr) in train_sets.items():
    exp.Xtr, exp.ytr, exp.Htr = Xtr, ytr, Htr
    print(f"\n--- {mode} ({len(ytr):,}행) ---")
    for label, removed, hist in conds:
        if removed == HIST_ONLY:
            s = fit_hist_only(hist, Htr, ytr)
        else:
            _, s, _, _ = exp.fit_score("LGBM", removed, 42, hist)
        r = recall_at_fpr(ydv, s)
        rows.append({"학습": mode, "조건": label,
                     "PR-AUC": average_precision_score(ydv, s),
                     "ROC": roc_auc_score(ydv, s),
                     "R@FPR1%": r["recall_fpr1"]})
        print(f"  {label:<28} PR-AUC={rows[-1]['PR-AUC']:.3f}  ROC={rows[-1]['ROC']:.3f}")

res = pd.DataFrame(rows)
order = [c[0] for c in conds]
table = res.pivot(index="조건", columns="학습", values=["PR-AUC", "ROC", "R@FPR1%"]).reindex(order)
table = table[[(m, t) for m in ["PR-AUC", "ROC", "R@FPR1%"] for t in ["전체 학습", "고액만 학습"]]]
print(f"\n===== dev 고액(>=200만) 구간 평가, split={split}, balanced LGBM =====")
print(table.to_string(float_format=lambda v: f"{v:.3f}"))

out = RESULTS_DIR / f"step1_highamount_train_transfer_{split}.csv"
res.to_csv(out, index=False, encoding="utf-8-sig")
print(f"\n저장: {out}")
