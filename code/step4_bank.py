"""
STEP 4 (확장): 이체(은행) 데이터 및 외부 데이터 일반화 — 질문 ④

담당: D

연구 질문:
    공통 거래 이력 피처로 학습한 모델이
    다른 금융거래 데이터(PaySim 등)에서도 유효한가?

실험:
    1. AI-Hub 이체 데이터와 PaySim의 변수 구조 비교
    2. 공통 피처(amount, 거래 간격, 받는 쪽 패턴 등)만으로 모델 학습
    3. 외부 데이터에서 성능 평가
    4. 성능 저하 원인 분석

실행:
    python code/step4_bank.py

산출물:
    results/step4_cross_dataset_comparison.csv
    results/step4_feature_distribution_compare.png
"""
from pathlib import Path
import pandas as pd
from common import evaluate, log_experiment, SEED
from features import make_receiver_features


if __name__ == "__main__":
    # TODO: D 구현
    print("step4_bank.py: D가 구현")
