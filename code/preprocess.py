"""
전처리: 카드·이체 원본 CSV → 공통 형식 parquet

담당: A

역할:
    1. data/Training, data/Validation의 분기별 CSV를 읽어 하나의 DataFrame으로 합치기
    2. 결측치 처리, 타입 변환, 시간순 정렬
    3. 공통 형식(sender/receiver/time/amount/label/order) 변환 함수 제공
    4. processed/*.parquet로 저장

실행:
    python code/preprocess.py

산출물:
    processed/card_raw.parquet         카드 원본 통합
    processed/transfer_raw.parquet     이체 원본 통합
    processed/card_common.parquet      카드 공통 형식
    processed/transfer_common.parquet  이체 공통 형식
"""
import pandas as pd
from pathlib import Path


DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PROCESSED_DIR = Path(__file__).resolve().parent.parent / "processed"


def to_common_format(df: pd.DataFrame, kind: str) -> pd.DataFrame:
    """원본 데이터를 공통 형식 (sender/receiver/time/amount/label/order)으로 변환.

    kind: 'card', 'transfer', 'paysim'
    반환 DataFrame의 index는 원본과 동일.
    """
    if kind == "card":
        date = pd.to_datetime(df["승인일자"], format="%Y%m%d")
        hour = pd.to_numeric(df["승인시간대"], errors="coerce").fillna(0).astype(int)
        out = pd.DataFrame({
            "sender": df["카드KEY"].astype(str),
            "receiver": df["가맹점KEY"].astype(str),
            "time": date + pd.to_timedelta(hour, unit="h"),
            "amount": pd.to_numeric(df["통합승인금액"], errors="coerce"),
            "label": pd.to_numeric(df["이상거래여부"], errors="coerce").fillna(0).astype(int),
            "order": pd.to_numeric(df["승인SEQ"], errors="coerce").fillna(0).astype(int),
        })
    elif kind == "transfer":
        date = pd.to_datetime(df["거래일자"], format="%Y%m%d")
        hour = pd.to_numeric(df["거래시간대"], errors="coerce").fillna(0).astype(int)
        out = pd.DataFrame({
            "sender": df["출금계좌일련번호"].astype(str),
            "receiver": df["입금계좌일련번호"].astype(str),
            "time": date + pd.to_timedelta(hour, unit="h"),
            "amount": pd.to_numeric(df["거래금액"], errors="coerce"),
            "label": pd.to_numeric(df["이상거래여부"], errors="coerce").fillna(0).astype(int),
            "order": 0,
        })
    elif kind == "paysim":
        base = pd.Timestamp("2000-01-01")
        step = pd.to_numeric(df["step"], errors="coerce").fillna(0).astype(int)
        out = pd.DataFrame({
            "sender": df["nameOrig"].astype(str),
            "receiver": df["nameDest"].astype(str),
            "time": base + pd.to_timedelta(step, unit="h"),
            "amount": pd.to_numeric(df["amount"], errors="coerce"),
            "label": pd.to_numeric(df["isFraud"], errors="coerce").fillna(0).astype(int),
            "order": 0,
        })
    else:
        raise ValueError("kind는 'card', 'transfer', 'paysim' 중 하나")

    out.index = df.index
    return out


def sort_for_history(common: pd.DataFrame) -> pd.DataFrame:
    """과거 패턴 계산 전 시간순 정렬 (원래 index 유지)."""
    return common.sort_values(["time", "order"], kind="mergesort")


# TODO: 카드/이체 데이터 로드 및 전처리 파이프라인 작성
# TODO: processed/ 폴더에 parquet로 저장


if __name__ == "__main__":
    PROCESSED_DIR.mkdir(exist_ok=True)
    # TODO: main 파이프라인 구현
    print("preprocess.py: 구현 필요")
