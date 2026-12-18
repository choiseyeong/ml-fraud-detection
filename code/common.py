"""
공통 함수: 데이터 분할, 평가 지표, 실험 로그, 기준 모델

담당: A

구성:
    1. 분할 함수 4종
       - split_official           AI-Hub source 컬럼 기반
       - split_by_customer         sender 단위 (random, non-stratified)
       - split_by_time             시간 cutoff 기준
       - split_by_customer_and_time 둘의 교집합 (가장 보수적)
    1-b. 튜닝용 GroupKFold (고객 단위 5-fold)
    2. Dev/Holdout 분리 (stratified 50:50)
    3. 분할 인덱스 저장/로드
    4. 평가 지표 (PR-AUC 중심)
    5. 실험 로그 (results/experiment_log.csv)
    6. 기준 모델 (LR, RF, LGBM)
    7. 튜닝용 공통 모델 (RF, LGBM)
    7-b. 튜닝 탐색 범위 (RF, LGBM param_dist)
    7-c. 튜닝 스코어 함수 (고액 구간 PR-AUC)

사용 예:
    from common import (
        split_by_customer, split_dev_holdout, get_group_kfold,
        load_split_idx, evaluate, log_experiment,
        get_tuning_rf, get_tuning_lgbm,
        TUNING_RF_PARAM_DIST, TUNING_LGBM_PARAM_DIST,
        tuning_score,
    )
"""
from __future__ import annotations

import datetime as _dt
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, train_test_split
from sklearn.metrics import (
    average_precision_score, roc_auc_score,
    recall_score, precision_score,
    roc_curve,
)


# ============================================================
# 상수
# ============================================================
SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "processed"
SPLITS_DIR = PROCESSED_DIR / "splits"
RESULTS_DIR = PROJECT_ROOT / "results"
EXPERIMENT_LOG_PATH = RESULTS_DIR / "experiment_log.csv"


# ============================================================
# 1. 분할 함수
# ============================================================
def split_official(df: pd.DataFrame) -> tuple[pd.Index, pd.Index]:
    """AI-Hub 공식 분할 (source 컬럼 기반).

    Returns:
        (train_idx, test_idx)
    """
    if "source" not in df.columns:
        raise ValueError(
            "'source' 컬럼이 없음. split_official은 AI-Hub 원본에만 사용 가능. "
            "PaySim 등에는 split_by_customer / split_by_time 사용."
        )
    train_idx = df.index[df["source"] == "train"]
    test_idx = df.index[df["source"] == "val"]
    return train_idx, test_idx


def split_by_customer(df: pd.DataFrame,
                      customer_col: str,
                      test_size: float = 0.2,
                      seed: int = SEED) -> tuple[pd.Index, pd.Index]:
    """고객 단위 분할 (같은 고객 거래는 한쪽만).

    구현: sklearn GroupShuffleSplit.
    계층화 없음 (random). test의 이상거래 비율이 흔들릴 수 있으나
    '새 고객 일반화' 평가 목적상 의도적 선택.
    """
    if customer_col not in df.columns:
        raise ValueError(f"'{customer_col}' 컬럼이 없음")

    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    groups = df[customer_col].values
    train_pos, test_pos = next(splitter.split(df, groups=groups))
    return df.index[train_pos], df.index[test_pos]


def split_by_time(df: pd.DataFrame,
                  time_col: str = "time",
                  cutoff: str | pd.Timestamp | None = None,
                  test_size: float = 0.2) -> tuple[pd.Index, pd.Index]:
    """시간 기준 분할 (time < cutoff = train, time >= cutoff = test).

    cutoff가 None이면 시간 분위수로 자동 계산 (뒤에서 test_size만큼).
    """
    if time_col not in df.columns:
        raise ValueError(f"'{time_col}' 컬럼이 없음")

    times = df[time_col]
    if cutoff is None:
        sorted_times = times.sort_values().reset_index(drop=True)
        cutoff_pos = int(len(sorted_times) * (1 - test_size))
        cutoff = sorted_times.iloc[cutoff_pos]
    else:
        cutoff = pd.Timestamp(cutoff)

    train_idx = df.index[times < cutoff]
    test_idx = df.index[times >= cutoff]
    return train_idx, test_idx


def split_by_customer_and_time(df: pd.DataFrame,
                               customer_col: str,
                               time_col: str = "time",
                               cutoff: str | pd.Timestamp | None = None,
                               test_size: float = 0.2,
                               seed: int = SEED) -> tuple[pd.Index, pd.Index]:
    """고객 + 시간 복합 분할 (가장 보수적).

    - train = train 고객의 cutoff 이전 거래
    - test  = test 고객의 cutoff 이후 거래
    - 그 외 (train 고객의 cutoff 이후, test 고객의 cutoff 이전)는 버림

    이 분할은 "학습 때 못 본 고객이면서 미래 거래"만 평가함.
    데이터 손실이 있으니, 리포트에 train/test 크기를 명시할 것.
    """
    train_cust_idx, test_cust_idx = split_by_customer(df, customer_col, test_size, seed)
    train_time_idx, test_time_idx = split_by_time(df, time_col, cutoff, test_size)

    train_idx = train_cust_idx.intersection(train_time_idx)
    test_idx = test_cust_idx.intersection(test_time_idx)
    return train_idx, test_idx


# ============================================================
# 1-b. 튜닝용 GroupKFold (고객 단위)
# ============================================================
def get_group_kfold(
    df: pd.DataFrame,
    customer_col: str = "출금계좌일련번호",
    n_splits: int = 5,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """고객 단위 K-Fold 분할 (튜닝용).

    같은 고객의 거래는 반드시 같은 fold에 들어감.
    → 튜닝 중 고객 누수(data leakage) 방지.

    Args:
        df: train 데이터프레임 (test 제외한 상태로 넣을 것)
        customer_col: 고객 식별 컬럼 (기본: "출금계좌일련번호")
        n_splits: fold 수 (기본 5)

    Returns:
        [(train_idx, val_idx)] × n_splits
        인덱스는 df.iloc 기준 위치(positional), df.index 값이 아님.

    사용 예:
        folds = get_group_kfold(df_train)
        for fold_i, (train_idx, val_idx) in enumerate(folds):
            X_tr, y_tr = X[train_idx], y[train_idx]
            X_val, y_val = X[val_idx], y[val_idx]
            model.fit(X_tr, y_tr)
            scores.append(evaluate(y_val, model.predict_proba(X_val)[:, 1]))
    """
    if customer_col not in df.columns:
        raise ValueError(f"'{customer_col}' 컬럼이 없음")

    groups = df[customer_col].values
    gkf = GroupKFold(n_splits=n_splits)
    return list(gkf.split(df, groups=groups))


# ============================================================
# 2. Dev / Holdout 분리
# ============================================================
def split_dev_holdout(df: pd.DataFrame,
                      test_idx: pd.Index,
                      label_col: str,
                      seed: int = SEED) -> tuple[pd.Index, pd.Index]:
    """test를 Dev/Holdout 50:50으로 stratified 분할.

    Dev: 실험 중 반복 평가용
    Holdout: 모델 확정 후 **딱 한 번만** 평가 (절대 반복 사용 금지)

    label_col: 카드/이체 원본이면 '이상거래여부', 공통 형식이면 'label'
    """
    y = df.loc[test_idx, label_col]
    dev_idx, holdout_idx = train_test_split(
        test_idx,
        test_size=0.5,
        stratify=y,
        random_state=seed,
    )
    # train_test_split이 Index를 array로 반환하므로 pd.Index로 복원
    return pd.Index(dev_idx), pd.Index(holdout_idx)


# ============================================================
# 3. 분할 인덱스 저장/로드
# ============================================================
def save_split_idx(idx: pd.Index, path: Path) -> None:
    """인덱스를 1줄에 하나씩 저장 (plain text)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, np.asarray(idx), fmt="%d")


def load_split_idx(path: Path) -> pd.Index:
    """저장된 인덱스를 로드."""
    arr = np.loadtxt(path, dtype=int, ndmin=1)
    return pd.Index(arr)


def load_split(dataset: str, method: str, which: str) -> pd.Index:
    """편의 함수: processed/splits/{dataset}_{method}_{which}.idx 로드.

    예: load_split("card", "official", "train")
    """
    path = SPLITS_DIR / f"{dataset}_{method}_{which}.idx"
    return load_split_idx(path)


# ============================================================
# 4. 평가 지표
# ============================================================
def recall_at_fpr(y_true, y_pred_proba, target_fpr: float = 0.01) -> float:
    """오탐률(FPR)을 target_fpr로 고정했을 때의 재현율(TPR)."""
    fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
    idx = np.where(fpr <= target_fpr)[0]
    if len(idx) == 0:
        return 0.0
    return float(tpr[idx[-1]])


def threshold_at_fpr(y_true, y_pred_proba, target_fpr: float = 0.01) -> float:
    """오탐률(FPR)이 target_fpr 이하가 되는 판정 임계값을 반환."""
    fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
    idx = np.where(fpr <= target_fpr)[0]
    if len(idx) == 0:
        return 1.0
    return float(thresholds[idx[-1]])


def evaluate(y_true, y_pred_proba) -> dict:
    """주요 평가 지표 계산.

    주 지표: PR-AUC (average_precision_score)
    보조: ROC-AUC, Recall@FPR10%, Recall@FPR1%, Recall@FPR0.1%
    """
    y_true = np.asarray(y_true)
    y_pred_proba = np.asarray(y_pred_proba)
    return {
        "pr_auc":          float(average_precision_score(y_true, y_pred_proba)),
        "roc_auc":         float(roc_auc_score(y_true, y_pred_proba)),
        "recall@fpr10%":   float(recall_at_fpr(y_true, y_pred_proba, 0.10)),
        "recall@fpr1%":    float(recall_at_fpr(y_true, y_pred_proba, 0.01)),
        "recall@fpr0.1%":  float(recall_at_fpr(y_true, y_pred_proba, 0.001)),
    }


def evaluate_by_fraud_type(y_true, y_pred_proba, fraud_types,
                           threshold: float | str = 0.5) -> pd.DataFrame:
    """이상거래 유형별 Recall 리포트.

    fraud_types: 각 행의 이상거래 유형 코드 (정상거래는 NaN이어도 됨)
    threshold: 판정 임계값.
        - float: 고정 임계값 (기본 0.5)
        - "fpr10%": 오탐률 10%가 되는 점수를 자동 계산하여 사용
        - "fpr1%": 오탐률 1%가 되는 점수를 자동 계산하여 사용
    """
    y_true = np.asarray(y_true)
    y_pred_proba = np.asarray(y_pred_proba)

    if isinstance(threshold, str):
        fpr_map = {"fpr10%": 0.10, "fpr1%": 0.01}
        if threshold not in fpr_map:
            raise ValueError(f"threshold 문자열은 {list(fpr_map)} 중 하나")
        threshold = threshold_at_fpr(y_true, y_pred_proba, fpr_map[threshold])

    y_pred = (y_pred_proba >= threshold).astype(int)
    df = pd.DataFrame({
        "y_true": y_true,
        "y_pred": y_pred,
        "type": np.asarray(fraud_types),
    })
    df = df[df["y_true"] == 1]

    rows = []
    for t, g in df.groupby("type", dropna=False):
        tp = int((g["y_pred"] == 1).sum())
        fn = int((g["y_pred"] == 0).sum())
        rows.append({
            "type": t,
            "count": len(g),
            "detected": tp,
            "missed": fn,
            "recall": tp / (tp + fn) if (tp + fn) > 0 else 0.0,
        })
    return pd.DataFrame(rows).sort_values("count", ascending=False)


# ============================================================
# 4-b. 고액 거래 필터 & 구간별 평가
# ============================================================
HIGH_AMOUNT_THRESHOLD = 2_000_000


def filter_high_amount(df: pd.DataFrame,
                       amount_col: str = "거래금액",
                       threshold: int = HIGH_AMOUNT_THRESHOLD) -> pd.DataFrame:
    """거래금액 기준 고액 거래만 필터링."""
    return df[df[amount_col] >= threshold]


def evaluate_by_amount_bin(y_true, y_pred_proba, amounts,
                           bins=None, threshold: float = 0.5) -> pd.DataFrame:
    """거래금액 구간별 성능 평가.

    bins: 구간 경계 리스트 (기본: [0, 50만, 200만, ∞])
    """
    if bins is None:
        bins = [0, 500_000, HIGH_AMOUNT_THRESHOLD, float("inf")]

    y_true = np.asarray(y_true)
    y_pred_proba = np.asarray(y_pred_proba)
    amounts = np.asarray(amounts)
    y_pred = (y_pred_proba >= threshold).astype(int)

    rows = []
    for i in range(len(bins) - 1):
        lo, hi = bins[i], bins[i + 1]
        mask = (amounts >= lo) & (amounts < hi)
        yt, yp, yprob = y_true[mask], y_pred[mask], y_pred_proba[mask]

        n_fraud = int(yt.sum())
        label = f"{lo:,.0f}~{hi:,.0f}" if hi != float("inf") else f"{lo:,.0f}~"
        row = {"구간": label, "건수": int(mask.sum()), "이상거래": n_fraud}

        if n_fraud > 0 and len(yt) > 0:
            row["recall"] = float(recall_score(yt, yp, zero_division=0))
            row["precision"] = float(precision_score(yt, yp, zero_division=0))
            row["pr_auc"] = float(average_precision_score(yt, yprob))
        else:
            row["recall"] = 0.0
            row["precision"] = 0.0
            row["pr_auc"] = 0.0

        rows.append(row)

    return pd.DataFrame(rows)


# ============================================================
# 5. 실험 로그
# ============================================================
EXPERIMENT_LOG_COLUMNS = [
    "timestamp", "who", "dataset", "split", "features",
    "model", "hyperparams",
    "pr_auc", "roc_auc", "recall@fpr10%", "recall@fpr1%",
    "notes",
]


def log_experiment(row: dict, csv_path: Path = EXPERIMENT_LOG_PATH) -> None:
    """실험 결과 1줄을 CSV에 append.

    row 예:
        {
            "who": "A", "dataset": "card", "split": "official",
            "features": "all", "model": "RF",
            "hyperparams": "n_estimators=100",
            "pr_auc": 0.84, ..., "notes": "..."
        }
    timestamp은 자동으로 추가됨.
    """
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    row = {**row, "timestamp": _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
    for col in EXPERIMENT_LOG_COLUMNS:
        row.setdefault(col, "")

    df_new = pd.DataFrame([row], columns=EXPERIMENT_LOG_COLUMNS)
    if csv_path.exists():
        with open(csv_path, encoding="utf-8-sig") as f:
            same = f.readline().strip().split(",") == EXPERIMENT_LOG_COLUMNS
        if same:
            df_new.to_csv(csv_path, mode="a", header=False, index=False)
        else:                                      # 열 구성이 다른 예전 로그에는 열 이름을 맞춰 붙임
            pd.concat([pd.read_csv(csv_path), df_new]).to_csv(csv_path, index=False)
    else:
        df_new.to_csv(csv_path, mode="w", header=True, index=False)


# ============================================================
# 6. 기준 모델
# ============================================================
def get_baseline_models(balanced: bool = False) -> dict:
    """기준 모델 세트.

    balanced=True: class_weight='balanced' (불균형 처리)
    반환: {name: estimator} 딕셔너리
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier

    cw = "balanced" if balanced else None

    models = {
        "LR": LogisticRegression(
            max_iter=1000, class_weight=cw, random_state=SEED, n_jobs=-1,
        ),
        "RF": RandomForestClassifier(
            n_estimators=100, max_depth=15, class_weight=cw,
            n_jobs=-1, random_state=SEED,
        ),
    }

    # LightGBM은 선택적 (설치 안 돼 있어도 나머지는 작동)
    # balanced/SMOTE 불필요 — max_delta_step=1 단독이 최적 (실험 02 결론)
    try:
        from lightgbm import LGBMClassifier
        models["LGBM"] = LGBMClassifier(
            n_estimators=100, max_delta_step=1,
            random_state=SEED, n_jobs=-1, verbosity=-1,
        )
    except ImportError:
        pass

    return models


# ============================================================
# 7. 튜닝용 공통 모델 (실험 04 확정)
# ============================================================
def get_tuning_rf(**overrides):
    """튜닝용 RF 공통 모델.

    고정 설정 (실험 04-v2, 거래금액 제외 + 고액만 학습 조건):
        n_estimators=300  - 충분한 수 확보, 튜닝 후 수렴 확인 예정
        class_weight=balanced - None 대비 고액 PR-AUC +0.001 (미미하나 손해 없음)
        random_state=42, n_jobs=-1

    튜닝 대상 파라미터는 overrides로 전달:
        model = get_tuning_rf(max_depth=15, min_samples_leaf=5)
    """
    from sklearn.ensemble import RandomForestClassifier
    params = dict(
        n_estimators=300,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1,
    )
    params.update(overrides)
    return RandomForestClassifier(**params)


def get_tuning_lgbm(**overrides):
    """튜닝용 LGBM 공통 모델.

    고정 설정:
        max_delta_step=1 (실험 02 근거)
        random_state=42, n_jobs=-1, verbosity=-1

    n_estimators는 learning_rate와 함께 튜닝하는 것이 권장됨.
    기본값 100은 fallback이며, TUNING_LGBM_PARAM_DIST에서 탐색하며 이 DIST는 수정 가능.

    튜닝 대상 파라미터는 overrides로 전달:
        model = get_tuning_lgbm(n_estimators=300, max_depth=10)
    """
    from lightgbm import LGBMClassifier
    params = dict(
        n_estimators=100,
        max_delta_step=1,
        random_state=SEED,
        n_jobs=-1,
        verbosity=-1,
    )
    params.update(overrides)
    return LGBMClassifier(**params)


# ============================================================
# 7-b. 튜닝 탐색 범위
# ============================================================
TUNING_RF_PARAM_DIST: dict[str, list] = {
    "max_depth":        [5, 10, 15, 20, 30, None],
    "min_samples_leaf": [1, 2, 5, 10, 20, 50],
    "max_features":     ["sqrt", "log2", 0.3, 0.5, 0.7],
    "min_samples_split": [2, 5, 10, 20],
}

# LGBM의 튜닝 탐색 범위는 담당 튜닝자가 수정 가능.

TUNING_LGBM_PARAM_DIST: dict[str, list] = {
    "n_estimators":     [100, 200, 300, 500],
    "max_depth":        [3, 5, 7, 10, 15, -1],
    "num_leaves":       [15, 31, 63, 127, 255],
    "learning_rate":    [0.01, 0.05, 0.1, 0.2],
    "min_child_samples": [5, 10, 20, 50, 100],
    "subsample":        [0.6, 0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0],
    "reg_alpha":        [0, 0.01, 0.1, 1.0],
    "reg_lambda":       [0, 0.01, 0.1, 1.0],
}

# ============================================================
# 7-c. 튜닝 스코어 함수 (고액 구간 PR-AUC)
# ============================================================
def tuning_score(y_true, y_proba, amounts) -> float:
    """튜닝 목표 지표: 고액 구간(≥200만) PR-AUC.

    Args:
        y_true: 정답 라벨 (0/1)
        y_proba: 예측 확률 (양성 클래스)
        amounts: 거래금액 배열 (같은 길이)

    Returns:
        고액 거래만 필터링한 PR-AUC (float)
    """
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    amounts = np.asarray(amounts)
    mask = amounts >= HIGH_AMOUNT_THRESHOLD
    if mask.sum() == 0 or y_true[mask].sum() == 0:
        return 0.0
    return float(average_precision_score(y_true[mask], y_proba[mask]))


# ============================================================
# 8. 실행 도우미
# ============================================================
def out_dir(argv: list, default: str = "step3_explore", pos: int = 1) -> str:
    """출력 폴더: 실행 인자가 있으면 그 경로, 없으면 results/<default>. 없는 폴더는 만든다."""
    d = Path(argv[pos]) if len(argv) > pos else RESULTS_DIR / default
    d.mkdir(parents=True, exist_ok=True)
    return str(d)


def set_korean_font() -> None:
    """설치된 한글 글꼴을 matplotlib 기본 글꼴로 설정 (Windows·macOS·Linux)."""
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    names = {f.name for f in font_manager.fontManager.ttflist}
    for font in ["Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR"]:
        if font in names:
            plt.rcParams["font.family"] = font
            break
    plt.rcParams["axes.unicode_minus"] = False
