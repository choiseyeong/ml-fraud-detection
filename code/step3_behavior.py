"""
STEP 3: 행동(이력) 피처 추가 — 질문 ③

담당: C

연구 질문:
    거래 이력 피처를 추가하면 어떤 상황과 이상거래 유형에서
    탐지 성능이 개선되는가?

실험 조건:
    A: 전체 기본 피처 + 이력 피처 X
    B: 전체 기본 피처 + 이력 피처 O
    C: STEP 1의 쉬운 피처 제거 + 이력 피처 X
    D: STEP 1의 쉬운 피처 제거 + 이력 피처 O

실행:
    python code/step3_behavior.py

산출물:
    results/step3_behavior_comparison.csv
    results/step3_recall_by_fraud_type.png
"""
from pathlib import Path
import pandas as pd
from common import evaluate, log_experiment, SEED
from features import make_sender_features


if __name__ == "__main__":
    # TODO: C 구현
    print("step3_behavior.py: C가 구현")
