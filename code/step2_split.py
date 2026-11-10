"""
STEP 2: 일반화 성능 검증 — 질문 ②

담당: B

연구 질문:
    학습 때 못 본 고객과 미래 거래에서는
    모델 성능이 얼마나 떨어지는가?

실험:
    - 공식(층화) 분할에서의 성능 측정
    - 고객 단위 분할에서의 성능 측정
    - 시간 기준 분할에서의 성능 측정
    - 세 조건에서 피처 중요도 비교
    - 오분류 사례 분석

실행:
    python code/step2_split.py

산출물:
    results/step2_split_comparison.csv  분할 방식별 점수
    results/step2_feature_importance_by_split.png
"""
from pathlib import Path
import pandas as pd
from common import (
    split_stratified, split_by_customer, split_by_time,
    evaluate, log_experiment, SEED,
)


if __name__ == "__main__":
    # TODO: B 구현
    print("step2_split.py: B가 구현")
