"""
STEP 1: 쉬운 피처 분석 — 질문 ①

담당: A

연구 질문:
    이상거래를 쉽게 가르는 피처는 무엇이고,
    이를 제거하면 성능이 얼마나 달라지는가?

실험 모델:
    M1: 거래금액만 (단일 변수 예측력)
    M2: 거래금액 기반 단순 if 규칙
    M3: 전체 피처 + 얕은 결정 트리 (depth=3)
    M4: 전체 피처 + Random Forest / LightGBM
    M5: 쉬운 피처 제거 + Random Forest / LightGBM

실행:
    python code/step1_shortcut.py

산출물:
    results/step1_shortcut_scores.csv  모델별 점수 비교
    results/step1_feature_importance.png
"""
from pathlib import Path
import pandas as pd
from common import evaluate, log_experiment, SEED


def run_m1_amount_only():
    """M1: 거래금액만으로 예측."""
    # TODO: 구현
    pass


def run_m2_simple_rule():
    """M2: 거래금액 임곗값 기반 if 규칙."""
    # TODO: 구현
    pass


def run_m3_shallow_tree():
    """M3: 전체 피처 + 얕은 결정 트리."""
    # TODO: 구현
    pass


def run_m4_full_model():
    """M4: 전체 피처 + Random Forest."""
    # TODO: 구현
    pass


def run_m5_without_easy_features():
    """M5: 쉬운 피처 제거 후 Random Forest."""
    # TODO: 구현
    pass


if __name__ == "__main__":
    # TODO: 모든 모델 실행 및 결과 저장
    print("step1_shortcut.py: 구현 필요")
