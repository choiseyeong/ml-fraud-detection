"""
STEP 2: 일반화 성능 검증 (A의 할일 4)

연구 질문:
    학습 때 못 본 고객과 미래 거래에서는 모델 성능이 얼마나 떨어지는가?

실험 설계:
    전체 피처(원본의 거의 모든 컬럼) × 기준 모델 4종(LR, DT_shallow, RF, LGBM)을
    분할 4가지(공식/고객/시간/고객+시간)에 돌려 dev 성능 비교.
    2(데이터셋) × 4(분할) × 4(모델) = 32개 실험.

실행:
    python code/step0_baseline.py
    python code/step0_baseline.py --only card
    python code/step0_baseline.py --models LR,LGBM   # 특정 모델만

산출물:
    results/experiment_log.csv  (append)
    results/step2_split_comparison.csv  PR-AUC 매트릭스 (분할 × 모델)
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common import (
    PROCESSED_DIR, RESULTS_DIR,
    load_split, evaluate, log_experiment, get_baseline_models, SEED,
)


# ============================================================
# 피처 정의
# ============================================================
CARD_NUMERIC = [
    "승인시간대", "통합승인금액", "카드이용한도금액",
    "경과일수_최종이용일자", "할부가능개월수",
    "전월_매출건수", "전월_매출금액",
]
CARD_CATEGORICAL = [
    "연령", "남녀구분코드", "개인법인구분코드_회원", "국내해외여부",
    "가맹점광역시도코드", "승인거래코드", "승인발생경로코드",
    "개인법인구분코드_가맹점", "가맹점여부_신규", "인터넷판매여부",
    "가맹점누적매출금액_구간화", "가맹점상태코드", "가맹점형태구분코드",
    "로고구분코드", "일시불할부구분코드", "카드구분코드",
]

TRANSFER_NUMERIC = ["거래시간대", "거래금액"]
TRANSFER_CATEGORICAL = [
    "출금금융회사일련번호", "입금금융회사일련번호",
    "자금구분", "매체구분",
]


def prepare_features(df: pd.DataFrame, dataset: str) -> tuple[sparse.csr_matrix, np.ndarray, list]:
    """원본 DataFrame → 희소 피처 행렬 X, 라벨 y, 컬럼명 리스트.

    처리:
      - 날짜에서 month / day_of_week 추출
      - 수치: median 대치 + StandardScaler (LR용)
      - 범주: 'UNK' 대치 + OneHot (sparse)
      - 결과는 CSR 희소 행렬 (메모리 효율)

    주의:
      - 피처 인코딩은 전체 데이터 기준으로 한 번 fit.
        → 분할 간 피처 공간을 일치시키기 위함.
      - 이상거래유형/이상거래설명/카드KEY/가맹점KEY/source 등은 제외.
    """
    if dataset == "card":
        date_col = "승인일자"
        numeric_cols = CARD_NUMERIC.copy()
        categorical_cols = CARD_CATEGORICAL.copy()
    elif dataset == "transfer":
        date_col = "거래일자"
        numeric_cols = TRANSFER_NUMERIC.copy()
        categorical_cols = TRANSFER_CATEGORICAL.copy()
    else:
        raise ValueError(f"unknown dataset: {dataset}")

    # 날짜 파생 피처
    month = df[date_col].dt.month.astype("float32").values.reshape(-1, 1)
    dow = df[date_col].dt.dayofweek.astype("float32").values.reshape(-1, 1)

    # 수치 블록
    num_df = df[numeric_cols].apply(pd.to_numeric, errors="coerce")
    num_imputer = SimpleImputer(strategy="median")
    num_arr = num_imputer.fit_transform(num_df)
    num_arr = np.hstack([num_arr, month, dow])
    scaler = StandardScaler(with_mean=True)
    num_arr = scaler.fit_transform(num_arr).astype("float32")

    # 범주 블록
    cat_df = df[categorical_cols].fillna("UNK").astype(str)
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float32)
    cat_mat = ohe.fit_transform(cat_df)

    X = sparse.hstack([sparse.csr_matrix(num_arr), cat_mat], format="csr")
    y = df["이상거래여부"].astype(int).values

    # 컬럼명
    numeric_names = numeric_cols + ["month", "day_of_week"]
    cat_names = list(ohe.get_feature_names_out(categorical_cols))
    feature_names = numeric_names + cat_names

    return X, y, feature_names


# ============================================================
# 실험 실행
# ============================================================
SPLIT_METHODS = ["official", "customer", "time", "customer_time"]


def run_dataset(dataset: str, models_filter: list[str] | None = None) -> pd.DataFrame:
    """한 데이터셋에 대해 4분할 × N모델 실험.

    Returns:
        PR-AUC 매트릭스 DataFrame (index=분할, columns=모델)
    """
    print(f"\n{'='*70}")
    print(f"[{dataset}] 데이터 로드 및 피처 준비")
    print('='*70)

    raw_path = PROCESSED_DIR / f"{dataset}_raw.parquet"
    df = pd.read_parquet(raw_path)
    print(f"  데이터 로드: {len(df):,} 행")

    t0 = time.time()
    X, y, feature_names = prepare_features(df, dataset)
    print(f"  피처 준비 완료: X.shape={X.shape} ({time.time()-t0:.1f}s)")
    print(f"  수치+원핫: {len(feature_names)}개 컬럼, 이상거래율 {y.mean()*100:.3f}%")

    results = {}  # {(split, model_name): pr_auc}
    all_models = get_baseline_models(balanced=False)
    # DT_full은 너무 느려서 제외 (큰 데이터셋에서 비실용적)
    all_models.pop("DT_full", None)

    if models_filter:
        all_models = {k: v for k, v in all_models.items() if k in models_filter}

    for split in SPLIT_METHODS:
        print(f"\n  ── 분할: {split} ──")
        train_idx = load_split(dataset, split, "train")
        dev_idx = load_split(dataset, split, "dev")

        # DataFrame 인덱스와 split 인덱스는 0부터 번호가 같음
        # X는 numpy/sparse라 position으로 접근
        X_train = X[train_idx]
        y_train = y[train_idx]
        X_dev = X[dev_idx]
        y_dev = y[dev_idx]

        print(f"    train={len(train_idx):,} (fraud={y_train.mean()*100:.3f}%) "
              f"dev={len(dev_idx):,} (fraud={y_dev.mean()*100:.3f}%)")

        for name, model in all_models.items():
            t0 = time.time()
            try:
                # sklearn 모델은 sparse OK, LGBM도 OK
                model.fit(X_train, y_train)
                y_pred_proba = model.predict_proba(X_dev)[:, 1]
                scores = evaluate(y_dev, y_pred_proba)
                elapsed = time.time() - t0

                results[(split, name)] = scores["pr_auc"]

                print(f"    {name:12s} PR-AUC={scores['pr_auc']:.4f}  "
                      f"ROC-AUC={scores['roc_auc']:.4f}  "
                      f"Recall@Top1={scores['recall_top1']:.4f}  "
                      f"({elapsed:.1f}s)")

                log_experiment({
                    "who": "A",
                    "dataset": dataset,
                    "split": split,
                    "features": "all_v1",  # 이 스크립트의 피처 세트
                    "model": name,
                    "hyperparams": "default(balanced=False)",
                    **scores,
                    "notes": f"step0_baseline.py n_features={X.shape[1]}, elapsed={elapsed:.1f}s",
                })
            except Exception as e:
                print(f"    {name:12s} FAILED: {e}")
                results[(split, name)] = np.nan

    # 매트릭스로 정리
    model_names = list(all_models.keys())
    matrix = pd.DataFrame(
        {m: [results.get((s, m), np.nan) for s in SPLIT_METHODS] for m in model_names},
        index=SPLIT_METHODS,
    )
    matrix.index.name = "split"
    return matrix


# ============================================================
# Entry point
# ============================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="STEP 2: 분할 × 모델 성능 비교")
    parser.add_argument("--only", choices=["card", "transfer"], help="특정 데이터만")
    parser.add_argument("--models", type=str, default=None,
                        help="콤마구분 모델명 (예: LR,LGBM)")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    models_filter = args.models.split(",") if args.models else None

    datasets = ["card", "transfer"] if args.only is None else [args.only]

    all_matrices = {}
    for ds in datasets:
        mat = run_dataset(ds, models_filter=models_filter)
        all_matrices[ds] = mat

        print(f"\n[{ds}] PR-AUC 매트릭스 (분할 × 모델)")
        print(mat.round(4).to_string())

    # 비교표 저장
    comparison = pd.concat(all_matrices, names=["dataset"])
    comparison_path = RESULTS_DIR / "step2_split_comparison.csv"
    comparison.to_csv(comparison_path)
    print(f"\n저장: {comparison_path}")

    print("\n=== STEP 2 요약 ===")
    for ds, mat in all_matrices.items():
        best_pr_auc = mat.max().max()
        worst_pr_auc = mat.min().min()
        best_cell = mat.stack().idxmax()
        worst_cell = mat.stack().idxmin()
        print(f"[{ds}] 최고 PR-AUC={best_pr_auc:.4f} ({best_cell}),  "
              f"최저 PR-AUC={worst_pr_auc:.4f} ({worst_cell})")

        # 분할 간 격차 (가장 쉬운 - 가장 어려운)
        split_mean = mat.mean(axis=1)
        print(f"       분할별 평균 PR-AUC: " +
              ", ".join(f"{k}={v:.3f}" for k, v in split_mean.items()))


if __name__ == "__main__":
    main()
