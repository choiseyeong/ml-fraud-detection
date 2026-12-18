"""고액 거래 실험 (이체): 이력 피처가 '200만 원 이상' 생성 규칙 밖의 정보를 담는가?

실험 1: 모델은 기존과 같이 전체 학습 데이터로 학습하고, dev 중 거래금액 >= 200만 원인 거래에서만 평가
        (이 구간에서는 금액 기준이 모두 '위험'이라고 말하므로, 여기서 더 잘 가르는 정보는 규칙 밖의 정보)
실험 2: 이력 피처(금액 상대값 포함, 절대값 제외)만으로 '거래금액 >= 200만 원'을 예측 → 비율 피처가 규칙을 얼마나 그대로 담는지
"""
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from common import PROCESSED_DIR, load_split
from step1_shortcut import AMOUNT_DERIVED, AMOUNT_LEVEL, MODEL_ORDER, Step1, recall_at_fpr

THRESHOLD = 2_000_000
split = sys.argv[1] if len(sys.argv) > 1 else "official"

args = SimpleNamespace(split=split, stages=["m5"], seeds=[42], balanced=True, sample_frac=None,
                       easy=["거래금액"], models=MODEL_ORDER, topk=6, ablation_model="LGBM",
                       easy_single_ap=0.5, easy_drop=0.01)
exp = Step1("transfer", args)
amount = pd.read_parquet(PROCESSED_DIR / "transfer_raw.parquet", columns=["거래금액"])["거래금액"].to_numpy()
tr = np.asarray(load_split("transfer", split, "train"))
dv = np.asarray(load_split("transfer", split, "dev"))
amt_tr, amt_dv = amount[tr], amount[dv]
hi = amt_dv >= THRESHOLD
ydv = exp.ydv

print(f"\n[확인] 이상거래 중 200만 원 이상 비율 (학습): {(amt_tr[exp.ytr == 1] >= THRESHOLD).mean():.3f}")
print(f"[dev 고액 구간] {hi.sum():,}행 = dev의 {hi.mean():.2%}, 이 안의 이상거래 {ydv[hi].sum():,}건 "
      f"(비율 {ydv[hi].mean():.3%}), dev 전체 이상거래 중 {ydv[hi].sum() / ydv.sum():.1%}가 이 구간")

hist_all = exp.hist_names
hist_ratio = [h for h in hist_all if h not in AMOUNT_LEVEL]
hist_none = [h for h in hist_all if h not in AMOUNT_DERIVED]
conds = [
    ("A  전체 (금액 포함)", (), None),
    ("B  전체 + 이력 전부", (), hist_all),
    ("B' 전체 + 이력(금액은 상대값만)", (), hist_ratio),
    ("B'' 전체 + 이력(금액 무관만)", (), hist_none),
    ("C  금액 제외", ["거래금액"], None),
    ("D-ratio 금액 제외 + 이력(상대값만)", ["거래금액"], hist_ratio),
]
rows = []
for label, removed, hist in conds:
    _, s, _, sec = exp.fit_score("LGBM", removed, 42, hist)
    r_all = recall_at_fpr(ydv, s)
    r_hi = recall_at_fpr(ydv[hi], s[hi])
    rows.append({"조건": label,
                 "전체 PR-AUC": average_precision_score(ydv, s),
                 "고액 PR-AUC": average_precision_score(ydv[hi], s[hi]),
                 "고액 ROC": roc_auc_score(ydv[hi], s[hi]),
                 "고액 R@0.1%": r_hi["recall_fpr0.1"], "고액 R@1%": r_hi["recall_fpr1"]})
    print(f"  {label:<32} done ({sec:.0f}s)")
res = pd.DataFrame(rows)
print(f"\n===== 실험 1: dev 고액(>=200만) 구간 평가, split={split}, balanced LGBM =====")
print(f"고액 구간 무작위 수준 PR-AUC = {ydv[hi].mean():.4f}")
print(res.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

# 실험 2: 이력 피처만으로 '200만 원 이상' 맞히기
idx = [hist_all.index(h) for h in hist_ratio]
idx_none = [hist_all.index(h) for h in hist_none]
ztr, zdv = (amt_tr >= THRESHOLD).astype(int), (amt_dv >= THRESHOLD).astype(int)
out = []
for name, ii in [("이력(금액은 상대값만)", idx), ("이력(금액 무관만)", idx_none),
                 ("snd_amount_ratio 하나", [hist_all.index("snd_amount_ratio")])]:
    clf = LGBMClassifier(n_estimators=100, random_state=42, n_jobs=-1, verbosity=-1)
    clf.fit(exp.Htr[:, ii], ztr)
    p = clf.predict_proba(exp.Hdv[:, ii])[:, 1]
    out.append({"입력": name, "고액 여부 ROC": roc_auc_score(zdv, p), "고액 여부 PR-AUC": average_precision_score(zdv, p)})
print(f"\n===== 실험 2: 이력 피처만으로 '거래금액 >= 200만 원' 예측 (dev 고액 비율 {zdv.mean():.2%}) =====")
print(pd.DataFrame(out).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
res.to_csv(f"../results/step1_highamount_transfer_{split}.csv", index=False, encoding="utf-8-sig")
