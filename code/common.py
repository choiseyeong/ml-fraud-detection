"""
공통 함수: 데이터 분할, 평가 지표, 기본 모델

담당: A

역할:
    1. 데이터 분할 함수 4종 (공식/고객 단위/시간/고객+시간)
    2. 분할별 개발용 검증 + 최종 평가 데이터 저장/로드
    3. 평가 지표 함수 (PR-AUC, ROC-AUC, Recall, Precision, F1)
    4. 기준 모델 파이프라인

실험에서 B, C, D 모두 이 모듈을 import해 사용.
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    average_precision_score, roc_auc_score,
    recall_score, precision_score, f1_score,
    classification_report, confusion_matrix,
)


SEED = 42


# ============================================================
# 1. 데이터 분할
# ============================================================
def split_stratified(df: pd.DataFrame, label_col: str = "label",
                     test_size: float = 0.2, seed: int = SEED):
    """무작위 층화 분할: 기존 분포에서의 성능 평가용."""
    # TODO: 구현
    raise NotImplementedError


def split_by_customer(df: pd.DataFrame, customer_col: str,
                      label_col: str = "label",
                      test_size: float = 0.2, seed: int = SEED):
    """고객(카드/계좌) 단위 분할: 새로운 고객에 대한 일반화 평가용."""
    # TODO: 구현 - 같은 customer_col 값이 train/test에 동시에 들어가면 안 됨
    raise NotImplementedError


def split_by_time(df: pd.DataFrame, time_col: str = "time",
                  cutoff: str = None, label_col: str = "label"):
    """시간 기준 분할: 미래 거래에 대한 일반화 평가용."""
    # TODO: 구현 - cutoff 이전은 train, 이후는 test
    raise NotImplementedError


def split_by_customer_and_time(df: pd.DataFrame, customer_col: str,
                               time_col: str = "time", cutoff: str = None,
                               label_col: str = "label"):
    """고객+시간 복합 분할: 가장 보수적인 일반화 평가용."""
    # TODO: 구현
    raise NotImplementedError


# ============================================================
# 2. 평가 지표
# ============================================================
def evaluate(y_true, y_pred_proba, y_pred=None, threshold: float = 0.5) -> dict:
    """주요 평가 지표 계산.

    주 지표: PR-AUC (average_precision_score)
    보조: ROC-AUC, Recall, Precision, F1
    """
    if y_pred is None:
        y_pred = (y_pred_proba >= threshold).astype(int)
    return {
        "pr_auc": average_precision_score(y_true, y_pred_proba),
        "roc_auc": roc_auc_score(y_true, y_pred_proba),
        "recall": recall_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }


def log_experiment(row: dict, csv_path: str = "results/experiment_log.csv"):
    """실험 결과를 1줄씩 csv에 추가.

    row 예: {'who': 'A', 'dataset': 'card', 'features': 'all',
             'split': 'customer', 'model': 'RF', 'pr_auc': 0.85, ...}
    """
    from pathlib import Path
    p = Path(csv_path)
    p.parent.mkdir(exist_ok=True)
    df_new = pd.DataFrame([row])
    if p.exists():
        df_old = pd.read_csv(p)
        df = pd.concat([df_old, df_new], ignore_index=True)
    else:
        df = df_new
    df.to_csv(p, index=False)


# ============================================================
# 3. 기준 모델 (B가 사용)
# ============================================================
# TODO: get_baseline_models() - LR, DT, RF, LightGBM 반환
