"""
STEP 0 보조: LightGBM 불균형 대응 조합 비교 (보고서 5.1, 4.2.4)

보고서 7장 코드 표의 "불균형 처리 비교 (세영 조합 8가지는 보조)"에 해당.
max_delta_step=1이 이체 학습을 안정시키는지 customer_time 분할에서 확인.

8가지 조합: max_delta_step(0/1) × balanced(T/F) × SMOTE(T/F)
데이터: card, transfer
분할: customer_time (가장 보수적)

실행:
    cd ml_project_eda
    python -I code/step0_lgbm_imbalance.py
    python -I code/step0_lgbm_imbalance.py --only card

산출물:
    results/step0_lgbm_imbalance.csv
"""
from __future__ import annotations

import argparse
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I 실행 대비

from common import PROCESSED_DIR, RESULTS_DIR, SEED, evaluate, load_split
from step0_baseline import prepare_features

from lightgbm import LGBMClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, roc_curve
from imblearn.over_sampling import SMOTE


# ============================================================
# 추가 평가 지표
# ============================================================
def minority_f1(y_true, y_pred):
    return float(f1_score(y_true, y_pred, pos_label=1))


def recall_at_fpr(y_true, y_score, target_fpr=0.01):
    """오탐률(FPR)을 target_fpr로 고정했을 때의 재현율(TPR)."""
    fpr, tpr, _ = roc_curve(y_true, y_score)
    idx = np.where(fpr <= target_fpr)[0]
    if len(idx) == 0:
        return 0.0
    return float(tpr[idx[-1]])


# ============================================================
# 실험 설정
# ============================================================
COMBINATIONS = list(product(
    [0, 1],              # max_delta_step
    [False, True],       # balanced
    [False, True],       # smote
))

SPLIT = "customer_time"
SMOTE_STRATEGY = 0.2


# ============================================================
# 실험 실행
# ============================================================
def run_dataset(dataset: str) -> pd.DataFrame:
    print(f"\n{'='*70}")
    print(f"[{dataset}] 데이터 로드 및 피처 준비")
    print("=" * 70)

    raw_path = PROCESSED_DIR / f"{dataset}_raw.parquet"
    df = pd.read_parquet(raw_path)

    t0 = time.time()
    X, y, feature_names = prepare_features(df, dataset)
    print(f"  피처 준비: {X.shape[1]}개 컬럼, {len(y):,}행, "
          f"이상거래율 {y.mean()*100:.3f}% ({time.time()-t0:.1f}s)")

    train_idx = load_split(dataset, SPLIT, "train")
    dev_idx = load_split(dataset, SPLIT, "dev")

    X_train_orig = X[train_idx]
    y_train_orig = y[train_idx]
    X_dev = X[dev_idx]
    y_dev = y[dev_idx]

    print(f"  분할: {SPLIT}")
    print(f"  train={len(train_idx):,} (fraud={y_train_orig.mean()*100:.3f}%)  "
          f"dev={len(dev_idx):,} (fraud={y_dev.mean()*100:.3f}%)")

    results = []

    for mds, balanced, use_smote in COMBINATIONS:
        label = (f"mds={mds} bal={'Y' if balanced else 'N'} "
                 f"smote={'Y' if use_smote else 'N'}")
        t0 = time.time()

        try:
            # SMOTE (train만)
            if use_smote:
                sm = SMOTE(
                    sampling_strategy=SMOTE_STRATEGY,
                    random_state=SEED,
                )
                X_tr, y_tr = sm.fit_resample(X_train_orig, y_train_orig)
                smote_info = (f"SMOTE 후 train={X_tr.shape[0]:,} "
                              f"(fraud={y_tr.mean()*100:.2f}%)")
            else:
                X_tr, y_tr = X_train_orig, y_train_orig
                smote_info = ""

            # 모델 생성
            params = {
                "n_estimators": 100,
                "random_state": SEED,
                "n_jobs": -1,
                "verbosity": -1,
                "max_delta_step": mds,
            }
            if balanced:
                params["class_weight"] = "balanced"

            model = LGBMClassifier(**params)
            model.fit(X_tr, y_tr)

            y_proba = model.predict_proba(X_dev)[:, 1]
            y_pred = (y_proba >= 0.5).astype(int)

            scores = evaluate(y_dev, y_proba)
            mf1 = minority_f1(y_dev, y_pred)
            rec = recall_score(y_dev, y_pred, zero_division=0)
            prec = precision_score(y_dev, y_pred, zero_division=0)
            r_fpr_1 = recall_at_fpr(y_dev, y_proba, 0.01)
            r_fpr_01 = recall_at_fpr(y_dev, y_proba, 0.001)
            elapsed = time.time() - t0

            results.append({
                "max_delta_step": mds,
                "balanced": balanced,
                "smote": use_smote,
                "pr_auc": scores["pr_auc"],
                "roc_auc": scores["roc_auc"],
                "minority_f1": mf1,
                "recall@fpr1%": r_fpr_1,
                "recall@fpr0.1%": r_fpr_01,
                "recall": rec,
                "precision": prec,
                "elapsed_s": round(elapsed, 1),
            })

            print(f"  [{label}]  PR-AUC={scores['pr_auc']:.4f}  "
                  f"MinF1={mf1:.4f}  R@FPR1%={r_fpr_1:.4f}  "
                  f"Prec={prec:.4f}  ({elapsed:.1f}s)"
                  + (f"  {smote_info}" if smote_info else ""))

        except Exception as e:
            print(f"  [{label}]  FAILED: {e}")
            results.append({
                "max_delta_step": mds,
                "balanced": balanced,
                "smote": use_smote,
                "pr_auc": np.nan,
                "roc_auc": np.nan,
                "minority_f1": np.nan,
                "recall@fpr1%": np.nan,
                "recall@fpr0.1%": np.nan,
                "recall": np.nan,
                "precision": np.nan,
                "elapsed_s": np.nan,
            })

    return pd.DataFrame(results)


# ============================================================
# Entry point
# ============================================================
def main():
    parser = argparse.ArgumentParser(
        description="STEP 0 보조: LGBM 불균형 대응 조합 비교")
    parser.add_argument("--only", choices=["card", "transfer"])
    args = parser.parse_args()

    datasets = ["card", "transfer"] if args.only is None else [args.only]

    all_results = []
    for ds in datasets:
        df = run_dataset(ds)
        df.insert(0, "dataset", ds)
        all_results.append(df)

    combined = pd.concat(all_results, ignore_index=True)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "step0_lgbm_imbalance.csv"
    combined.to_csv(out_path, index=False)
    print(f"\n저장: {out_path}")

    # 요약
    print(f"\n{'='*70}")
    print("요약 (PR-AUC 기준)")
    print("=" * 70)
    for ds in datasets:
        sub = combined[combined["dataset"] == ds]
        best = sub.loc[sub["pr_auc"].idxmax()]
        worst = sub.loc[sub["pr_auc"].idxmin()]
        print(f"\n[{ds}]")
        print(f"  최고: mds={int(best['max_delta_step'])} "
              f"bal={best['balanced']} smote={best['smote']}  "
              f"PR-AUC={best['pr_auc']:.4f}  MinF1={best['minority_f1']:.4f}")
        print(f"  최저: mds={int(worst['max_delta_step'])} "
              f"bal={worst['balanced']} smote={worst['smote']}  "
              f"PR-AUC={worst['pr_auc']:.4f}  MinF1={worst['minority_f1']:.4f}")

        # 각 요소별 평균 효과
        print(f"\n  요소별 PR-AUC 평균 효과:")
        for col, vals in [("max_delta_step", [0, 1]),
                          ("balanced", [False, True]),
                          ("smote", [False, True])]:
            means = {v: sub[sub[col] == v]["pr_auc"].mean() for v in vals}
            labels = {0: "off", 1: "on", False: "off", True: "on"}
            diff = means[vals[1]] - means[vals[0]]
            print(f"    {col}: off={means[vals[0]]:.4f} → on={means[vals[1]]:.4f}  "
                  f"(차이: {diff:+.4f})")


if __name__ == "__main__":
    main()
