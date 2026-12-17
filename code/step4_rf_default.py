"""
STEP 4 준비: RF 공통 기본 설정 결정 — class_weight 비교 (거래금액 제외, 고액만 학습)
(보고서 5.5, 표 5-18 "RF base 기본 설정 0.462" = balanced 결과)

결정된 설정(n_estimators=300, class_weight="balanced")은 tune_highamount.py의
RF 고정 설정으로 사용.

B의 제안 반영:
  - 거래금액을 피처에서 제외 (실제 튜닝 조건에 맞춤)
  - 학습 데이터: 고액 구간(≥200만)만
  - n_estimators=300 (충분한 수 확보, 튜닝 후 수렴 확인 예정)
  - 비교: class_weight None vs balanced

실행:
    cd ml_project_eda
    python -u code/step4_rf_default.py

산출물:
    results/step4_rf_default.csv
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I 실행 대비

from common import (
    PROCESSED_DIR, RESULTS_DIR, SEED,
    load_split, evaluate,
    HIGH_AMOUNT_THRESHOLD,
)
from step2_split import prepare_features

from sklearn.ensemble import RandomForestClassifier



def remove_amount_feature(X, feature_names):
    """거래금액 컬럼을 피처에서 제거."""
    amount_idx = [i for i, n in enumerate(feature_names) if n == "거래금액"]
    if not amount_idx:
        print("  (거래금액 컬럼 없음, 그대로 사용)")
        return X, feature_names
    idx = amount_idx[0]
    keep = [i for i in range(X.shape[1]) if i != idx]
    new_names = [feature_names[i] for i in keep]
    if sparse.issparse(X):
        X_new = X[:, keep]
    else:
        X_new = X[:, keep]
    print(f"  거래금액 제거: {X.shape[1]}개 → {X_new.shape[1]}개 피처")
    return X_new, new_names


def run():
    print("데이터 로드")
    raw_path = PROCESSED_DIR / "transfer_raw.parquet"
    df = pd.read_parquet(raw_path)

    print("피처 준비")
    t0 = time.time()
    X, y, feature_names = prepare_features(df, "transfer")
    print(f"  {X.shape[1]}개 컬럼, {len(y):,}행 ({time.time()-t0:.1f}s)")

    X, feature_names = remove_amount_feature(X, feature_names)

    train_idx = load_split("transfer", "customer_time", "train")
    dev_idx = load_split("transfer", "customer_time", "dev")

    X_train_all, y_train_all = X[train_idx], y[train_idx]
    X_dev, y_dev = X[dev_idx], y[dev_idx]

    amounts_dev = df.loc[dev_idx, "거래금액"].values
    high_mask_dev = amounts_dev >= HIGH_AMOUNT_THRESHOLD

    amounts_train = df.loc[train_idx, "거래금액"].values
    high_mask_train = amounts_train >= HIGH_AMOUNT_THRESHOLD

    # 고액만 학습
    X_train = X_train_all[high_mask_train]
    y_train = y_train_all[high_mask_train]

    print(f"\ntrain 고액(≥200만): {len(y_train):,}건 "
          f"(fraud={y_train.sum():,}건, {y_train.mean()*100:.2f}%)")
    print(f"dev 전체: {len(dev_idx):,}건")
    print(f"dev 고액(≥200만): {high_mask_dev.sum():,}건 "
          f"(fraud={y_dev[high_mask_dev].sum():.0f}건)")

    conditions = [
        ("None",     None),
        ("balanced", "balanced"),
    ]

    results = []

    for name, cw in conditions:
        print(f"\n{'='*60}")
        print(f"[class_weight={name}]")
        print("=" * 60)

        model = RandomForestClassifier(
            n_estimators=300,
            random_state=SEED,
            n_jobs=-1,
            class_weight=cw,
        )

        t0 = time.time()
        model.fit(X_train, y_train)
        elapsed = time.time() - t0
        print(f"  학습 완료 ({elapsed:.1f}s)")

        y_proba = model.predict_proba(X_dev)[:, 1]

        # dev 전체 평가
        scores_full = evaluate(y_dev, y_proba)
        print(f"  [dev 전체]  PR-AUC={scores_full['pr_auc']:.4f}  "
              f"ROC-AUC={scores_full['roc_auc']:.4f}  "
              f"R@FPR10%={scores_full['recall@fpr10%']:.4f}  "
              f"R@FPR1%={scores_full['recall@fpr1%']:.4f}")

        results.append({
            "condition": name,
            "eval_scope": "전체",
            **scores_full,
            "elapsed_s": round(elapsed, 1),
        })

        # dev 고액 평가
        scores_high = evaluate(y_dev[high_mask_dev], y_proba[high_mask_dev])
        print(f"  [dev ≥200만] PR-AUC={scores_high['pr_auc']:.4f}  "
              f"ROC-AUC={scores_high['roc_auc']:.4f}  "
              f"R@FPR10%={scores_high['recall@fpr10%']:.4f}  "
              f"R@FPR1%={scores_high['recall@fpr1%']:.4f}")

        results.append({
            "condition": name,
            "eval_scope": "≥200만",
            **scores_high,
            "elapsed_s": 0.0,
        })

    result_df = pd.DataFrame(results)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "step4_rf_default.csv"
    result_df.to_csv(out_path, index=False)
    print(f"\n저장: {out_path}")

    print(f"\n{'='*60}")
    print("요약")
    print("=" * 60)
    for scope in ["전체", "≥200만"]:
        sub = result_df[result_df["eval_scope"] == scope]
        print(f"\n[평가: {scope}]")
        print(f"  {'class_weight':<15s}  PR-AUC   ROC-AUC  R@FPR10%  R@FPR1%")
        for _, r in sub.iterrows():
            print(f"  {r['condition']:<15s}  {r['pr_auc']:.4f}   {r['roc_auc']:.4f}   "
                  f"{r['recall@fpr10%']:.4f}    {r['recall@fpr1%']:.4f}")


if __name__ == "__main__":
    run()
