"""
STEP 2 재실행: 기준 모델(LGBM, max_delta_step=1)로 분할별 일반화 성능 검증
(보고서 5.3, 표 5-7 "보정 전" 열)

step2_split.py(모델 4종 비교)를 STEP 0에서 확정한 기준 모델로 다시 돌린 버전.

실험 설계:
    모델: LightGBM (max_delta_step=1, step0_lgbm_imbalance.py 확정)
    분할: official / customer / time / customer_time (4종)
    데이터: card, transfer
    평가: 전체 dev + 이체 고액 구간(≥200만) dev

    학습 8회 (2 데이터셋 × 4 분할)
    평가 12세트 (카드 4 + 이체 전체 4 + 이체 고액 4)

실행:
    cd ml_project_eda
    python -u code/step2_split_stable.py
    python -u code/step2_split_stable.py --only card

산출물:
    results/step2_split_stable.csv
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I 실행 대비

from common import (
    PROCESSED_DIR, RESULTS_DIR, SEED,
    load_split, evaluate, evaluate_by_amount_bin,
    recall_at_fpr, threshold_at_fpr,
    HIGH_AMOUNT_THRESHOLD,
)
from step2_split import prepare_features

from lightgbm import LGBMClassifier


SPLIT_METHODS = ["official", "customer", "time", "customer_time"]


def make_model():
    return LGBMClassifier(
        n_estimators=100, max_delta_step=1,
        random_state=SEED, n_jobs=-1, verbosity=-1,
    )


def run_dataset(dataset: str, df: pd.DataFrame,
                X: sparse.csr_matrix, y: np.ndarray) -> list[dict]:
    results = []

    for split in SPLIT_METHODS:
        print(f"\n  ── 분할: {split} ──")
        train_idx = load_split(dataset, split, "train")
        dev_idx = load_split(dataset, split, "dev")

        X_train, y_train = X[train_idx], y[train_idx]
        X_dev, y_dev = X[dev_idx], y[dev_idx]

        print(f"    train={len(train_idx):,} (fraud={y_train.mean()*100:.3f}%)  "
              f"dev={len(dev_idx):,} (fraud={y_dev.mean()*100:.3f}%)")

        t0 = time.time()
        model = make_model()
        model.fit(X_train, y_train)
        y_proba = model.predict_proba(X_dev)[:, 1]
        elapsed = time.time() - t0

        # 전체 평가
        scores = evaluate(y_dev, y_proba)
        row = {
            "dataset": dataset,
            "split": split,
            "scope": "전체",
            **scores,
            "elapsed_s": round(elapsed, 1),
        }
        results.append(row)

        print(f"    [전체]  PR-AUC={scores['pr_auc']:.4f}  "
              f"R@FPR1%={scores['recall@fpr1%']:.4f}  "
              f"R@FPR0.1%={scores['recall@fpr0.1%']:.4f}  ({elapsed:.1f}s)")

        # 이체: 고액 구간 평가 (추가 학습 없이 같은 모델로)
        if dataset == "transfer":
            amounts = df.loc[dev_idx, "거래금액"].values
            high_mask = amounts >= HIGH_AMOUNT_THRESHOLD

            if high_mask.sum() > 0:
                y_dev_h = y_dev[high_mask]
                y_proba_h = y_proba[high_mask]

                if y_dev_h.sum() > 0:
                    scores_h = evaluate(y_dev_h, y_proba_h)
                    row_h = {
                        "dataset": dataset,
                        "split": split,
                        "scope": f"≥{HIGH_AMOUNT_THRESHOLD:,}",
                        **scores_h,
                        "elapsed_s": 0.0,
                    }
                    results.append(row_h)

                    print(f"    [≥200만] PR-AUC={scores_h['pr_auc']:.4f}  "
                          f"R@FPR1%={scores_h['recall@fpr1%']:.4f}  "
                          f"R@FPR0.1%={scores_h['recall@fpr0.1%']:.4f}  "
                          f"(n={high_mask.sum():,}, fraud={int(y_dev_h.sum()):,})")

        # 구간별 평가 (이체만)
        if dataset == "transfer":
            amounts = df.loc[dev_idx, "거래금액"].values
            bin_df = evaluate_by_amount_bin(y_dev, y_proba, amounts)
            print(f"    [구간별]\n{bin_df.to_string(index=False)}")

    return results


def main():
    parser = argparse.ArgumentParser(
        description="STEP 2 재실행 (기준 LGBM, 분할별 일반화)")
    parser.add_argument("--only", choices=["card", "transfer"])
    args = parser.parse_args()

    datasets = ["card", "transfer"] if args.only is None else [args.only]
    all_results = []

    for ds in datasets:
        print(f"\n{'='*70}")
        print(f"[{ds}] 데이터 로드 및 피처 준비")
        print("=" * 70)

        raw_path = PROCESSED_DIR / f"{ds}_raw.parquet"
        df = pd.read_parquet(raw_path)

        t0 = time.time()
        X, y, feature_names = prepare_features(df, ds)
        print(f"  피처 준비: {X.shape[1]}개 컬럼, {len(y):,}행, "
              f"이상거래율 {y.mean()*100:.3f}% ({time.time()-t0:.1f}s)")

        rows = run_dataset(ds, df, X, y)
        all_results.extend(rows)

    # 결과 저장
    result_df = pd.DataFrame(all_results)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "step2_split_stable.csv"
    result_df.to_csv(out_path, index=False)
    print(f"\n저장: {out_path}")

    # 요약: 분할별 PR-AUC 비교
    print(f"\n{'='*70}")
    print("요약: 분할별 PR-AUC (전체 범위)")
    print("=" * 70)
    for ds in datasets:
        sub = result_df[(result_df["dataset"] == ds) & (result_df["scope"] == "전체")]
        print(f"\n[{ds}]")
        for _, r in sub.iterrows():
            print(f"  {r['split']:20s}  PR-AUC={r['pr_auc']:.4f}  "
                  f"R@FPR1%={r['recall@fpr1%']:.4f}")

        best = sub.loc[sub["pr_auc"].idxmax(), "split"]
        worst = sub.loc[sub["pr_auc"].idxmin(), "split"]
        gap = sub["pr_auc"].max() - sub["pr_auc"].min()
        print(f"  → 최고: {best}, 최저: {worst}, 격차: {gap:.4f}")

    # 이체 고액 구간 요약
    if "transfer" in datasets:
        print(f"\n[transfer 고액 ≥{HIGH_AMOUNT_THRESHOLD:,}]")
        sub_h = result_df[(result_df["dataset"] == "transfer") &
                          (result_df["scope"] != "전체")]
        for _, r in sub_h.iterrows():
            print(f"  {r['split']:20s}  PR-AUC={r['pr_auc']:.4f}  "
                  f"R@FPR1%={r['recall@fpr1%']:.4f}")


if __name__ == "__main__":
    main()
