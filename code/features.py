"""
행동 피처: 과거 거래 이력 기반 피처 생성

담당: C (sender), D (receiver)

규칙:
    - 입력: 공통 형식 DataFrame (sender/receiver/time/amount/label/order)
    - 출력: 같은 index, 피처 열만 담은 DataFrame
    - "과거"는 time이 더 앞선 거래만. 카드는 같은 time이면 order가 작은 것만.
    - label은 피처 계산에 절대 사용 금지.

C는 sender(보내는 쪽) 관점 피처를 'snd_' 접두사로.
D는 receiver(받는 쪽) 관점 피처를 'rcv_' 접두사로.
"""
import pandas as pd
import numpy as np


# ============================================================
# C 담당: 보내는 쪽 과거 패턴
# ============================================================
def make_sender_features(df: pd.DataFrame) -> pd.DataFrame:
    """sender 기준 과거 행동 피처.

    예시 피처:
        snd_amount_ratio       평소 금액 대비 현재 금액 비율
        snd_is_new_receiver    처음 보내는 상대 여부 (0/1)
        snd_time_since_last    직전 거래와의 간격 (초/시간)
        snd_count_same_day     당일 앞선 거래 수
        snd_avg_amount_7d      최근 7일 평균 금액
        snd_std_amount_30d     최근 30일 금액 표준편차
    """
    # TODO: C 구현
    raise NotImplementedError("C: make_sender_features 구현 필요")


# ============================================================
# D 담당: 받는 쪽 과거 패턴
# ============================================================
def make_receiver_features(df: pd.DataFrame) -> pd.DataFrame:
    """receiver 기준 과거 행동 피처.

    예시 피처:
        rcv_n_past_received    과거 받은 횟수
        rcv_n_senders          서로 다른 송금자 수
        rcv_recent_sum_7d      최근 7일 입금 합계
        rcv_is_new_sender      처음 받는 송금자 여부
    """
    # TODO: D 구현
    raise NotImplementedError("D: make_receiver_features 구현 필요")
