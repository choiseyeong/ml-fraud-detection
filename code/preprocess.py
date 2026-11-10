"""
전처리: 카드·이체 원본 CSV → 공통 형식 parquet

담당: A

파이프라인:
    1. load_*     : Training + Validation의 분기별 CSV 전체 로드 (source 컬럼 추가)
    2. clean_*    : 결측 처리, 타입 변환, 다중 키 시간순 정렬, 완전 중복 제거
    3. 저장       : processed/{card,transfer}_raw.parquet
    4. to_common_format + sort_for_history
    5. 저장       : processed/{card,transfer}_common.parquet

실행:
    python code/preprocess.py                # 기본: 이미 생성된 parquet는 skip
    python code/preprocess.py --force        # 강제 재실행
    python code/preprocess.py --only card    # 카드만

산출물:
    processed/card_raw.parquet         카드 원본 통합 (source 포함)
    processed/card_common.parquet      카드 공통 형식 (7컬럼)
    processed/transfer_raw.parquet     이체 원본 통합 (source 포함)
    processed/transfer_common.parquet  이체 공통 형식 (7컬럼)

결측·drop 정책:
    - 치명적 컬럼(이상거래여부/날짜/sender 식별자) 결측 또는 빈 문자열은 drop
    - 그 외 결측(연령, 지역 등)은 보존 → 모델링 단계에서 각자 전략 결정
    - 완전 동일한 행만 중복 제거 (drop_duplicates)

타입 정책:
    - 범주형 코드(연령, 지역, 업종, 코드류)는 str 유지 ('01', '02' 등 zero-pad 보존)
    - 수치형(금액, 한도, SEQ 등)만 int/float로 변환
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 경로 상수
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = PROJECT_ROOT / "processed"


# ============================================================
# 컬럼 정책
# ============================================================
# 카드: 수치형으로 변환할 컬럼
CARD_NUMERIC_COLS = [
    "승인SEQ", "통합승인금액", "카드이용한도금액", "이상거래여부",
    "경과일수_최종이용일자", "전월_매출건수", "전월_매출금액", "할부가능개월수",
]
# 카드: 결측 시 행을 drop해야 하는 필수 컬럼
CARD_REQUIRED_COLS = ["이상거래여부", "승인일자", "카드KEY"]

# 이체: 수치형으로 변환할 컬럼
TRANSFER_NUMERIC_COLS = ["거래금액", "이상거래여부", "거래시간대"]
# 이체: 필수 컬럼
TRANSFER_REQUIRED_COLS = ["이상거래여부", "거래일자", "출금계좌일련번호"]


# ============================================================
# 로드
# ============================================================
def _read_one_csv(path: str, source_label: str) -> pd.DataFrame:
    """단일 CSV 로드 (전부 str, BOM 제거, source 컬럼 부여)."""
    df = pd.read_csv(path, dtype=str, encoding="utf-8-sig", low_memory=False)
    df.columns = df.columns.str.strip()  # 혹시 모를 공백/BOM 제거
    df["source"] = source_label
    return df


def load_card(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """카드 전체 CSV 로드 (Training + Validation)."""
    frames = []
    for src, sub in [("train", "Training"), ("val", "Validation")]:
        files = sorted(glob.glob(str(data_dir / sub / "*카드데이터*.csv")))
        if not files:
            print(f"  [warn] {sub}에서 카드 CSV를 찾지 못함: {data_dir / sub}")
            continue
        for f in files:
            frames.append(_read_one_csv(f, src))
    if not frames:
        raise FileNotFoundError(f"카드 CSV를 찾을 수 없음: {data_dir}")
    return pd.concat(frames, ignore_index=True)


def load_transfer(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """이체 전체 CSV 로드 (Training + Validation)."""
    frames = []
    for src, sub in [("train", "Training"), ("val", "Validation")]:
        files = sorted(glob.glob(str(data_dir / sub / "*전자금융공동망*.csv")))
        if not files:
            print(f"  [warn] {sub}에서 이체 CSV를 찾지 못함: {data_dir / sub}")
            continue
        for f in files:
            frames.append(_read_one_csv(f, src))
    if not frames:
        raise FileNotFoundError(f"이체 CSV를 찾을 수 없음: {data_dir}")
    return pd.concat(frames, ignore_index=True)


# ============================================================
# 정리 (결측 처리 + 타입 변환 + 정렬)
# ============================================================
def _drop_missing_required(df: pd.DataFrame, required: list[str]) -> pd.DataFrame:
    """필수 컬럼이 NaN 또는 빈 문자열인 행 제거."""
    for col in required:
        if col not in df.columns:
            raise KeyError(f"필수 컬럼 '{col}'이 데이터에 없음")
        mask = df[col].notna() & (df[col].astype(str).str.strip() != "")
        df = df[mask]
    return df


def clean_card(df: pd.DataFrame) -> pd.DataFrame:
    """카드 정리: 필수결측 drop → 중복제거 → 타입변환 → 정렬."""
    n0 = len(df)

    # 1. 필수 컬럼 결측 제거
    df = _drop_missing_required(df, CARD_REQUIRED_COLS)
    n1 = len(df)

    # 2. 완전 중복 제거 (source 컬럼 제외하고 비교)
    cols_for_dup = [c for c in df.columns if c != "source"]
    df = df.drop_duplicates(subset=cols_for_dup)
    n2 = len(df)

    # 3. 타입 변환
    for col in CARD_NUMERIC_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["승인일자"] = pd.to_datetime(df["승인일자"], format="%Y%m%d", errors="coerce")
    df["승인시간대"] = pd.to_numeric(df["승인시간대"], errors="coerce").fillna(0).astype(int)

    # 4. 라벨(이상거래여부)이 유효한 행만 (0 또는 1)
    df = df[df["이상거래여부"].isin([0, 1])].copy()
    df["이상거래여부"] = df["이상거래여부"].astype(int)
    n3 = len(df)

    # 5. 다중 키 시간순 정렬 (날짜 → 시간대 → 승인SEQ)
    df = df.sort_values(
        ["승인일자", "승인시간대", "승인SEQ"], kind="mergesort"
    ).reset_index(drop=True)

    print(f"  clean_card: {n0:,} → 필수결측제거 {n1:,} → 중복제거 {n2:,} → 라벨검증 {n3:,}")
    return df


def clean_transfer(df: pd.DataFrame) -> pd.DataFrame:
    """이체 정리: 필수결측 drop → 중복제거 → 타입변환 → 정렬."""
    n0 = len(df)

    df = _drop_missing_required(df, TRANSFER_REQUIRED_COLS)
    n1 = len(df)

    cols_for_dup = [c for c in df.columns if c != "source"]
    df = df.drop_duplicates(subset=cols_for_dup)
    n2 = len(df)

    for col in TRANSFER_NUMERIC_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["거래일자"] = pd.to_datetime(df["거래일자"], format="%Y%m%d", errors="coerce")
    df["거래시간대"] = pd.to_numeric(df["거래시간대"], errors="coerce").fillna(0).astype(int)

    df = df[df["이상거래여부"].isin([0, 1])].copy()
    df["이상거래여부"] = df["이상거래여부"].astype(int)
    n3 = len(df)

    # 이체는 승인SEQ 상당 컬럼이 없어 (거래일자, 거래시간대)로만 정렬
    df = df.sort_values(
        ["거래일자", "거래시간대"], kind="mergesort"
    ).reset_index(drop=True)

    print(f"  clean_transfer: {n0:,} → 필수결측제거 {n1:,} → 중복제거 {n2:,} → 라벨검증 {n3:,}")
    return df


# ============================================================
# 공통 형식 변환
# ============================================================
def to_common_format(df: pd.DataFrame, kind: str) -> pd.DataFrame:
    """원본 → 공통 형식 (sender/receiver/time/amount/label/order[/source]).

    kind: 'card', 'transfer', 'paysim'
    - 입력에 'source' 컬럼이 있으면 그대로 복사 (카드/이체는 7컬럼, PaySim은 6컬럼)
    - 반환 DataFrame의 index는 입력과 동일 (원본에 join 가능)
    """
    if kind == "card":
        if pd.api.types.is_datetime64_any_dtype(df["승인일자"]):
            date = df["승인일자"]
        else:
            date = pd.to_datetime(df["승인일자"], format="%Y%m%d", errors="coerce")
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
        if pd.api.types.is_datetime64_any_dtype(df["거래일자"]):
            date = df["거래일자"]
        else:
            date = pd.to_datetime(df["거래일자"], format="%Y%m%d", errors="coerce")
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
        # PaySim은 실제 날짜가 없어 임의 기준일 사용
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

    # source 컬럼이 있으면 그대로 복사 (보조 컬럼)
    if "source" in df.columns:
        out["source"] = df["source"].values

    out.index = df.index
    return out


def floor_to_3h(common: pd.DataFrame) -> pd.DataFrame:
    """PaySim을 AI Hub 이체(3시간 단위)와 비교할 때 시간 해상도 맞춤."""
    out = common.copy()
    out["time"] = out["time"].dt.floor("3h")
    return out


def sort_for_history(common: pd.DataFrame) -> pd.DataFrame:
    """과거 패턴 계산 전 시간순 정렬 (원래 index 유지)."""
    return common.sort_values(["time", "order"], kind="mergesort")


# ============================================================
# 파이프라인
# ============================================================
def process_card(data_dir: Path = DATA_DIR,
                 processed_dir: Path = PROCESSED_DIR,
                 force: bool = False) -> None:
    raw_path = processed_dir / "card_raw.parquet"
    common_path = processed_dir / "card_common.parquet"

    if not force and raw_path.exists() and common_path.exists():
        print(f"[skip] 카드: {raw_path.name}, {common_path.name} 이미 존재 (--force로 재실행)")
        raw = pd.read_parquet(raw_path)
        common = pd.read_parquet(common_path)
        _print_summary("카드", raw, common, raw_path, common_path, time_col="승인일자")
        return

    print("[run] 카드 전처리 시작")
    df = load_card(data_dir)
    print(f"  load_card: {len(df):,} 행")

    df = clean_card(df)

    df.to_parquet(raw_path, index=False)
    print(f"  저장: {raw_path.name}")

    common = to_common_format(df, "card")
    common = sort_for_history(common)
    common.to_parquet(common_path, index=False)
    print(f"  저장: {common_path.name}")

    _print_summary("카드", df, common, raw_path, common_path, time_col="승인일자")


def process_transfer(data_dir: Path = DATA_DIR,
                     processed_dir: Path = PROCESSED_DIR,
                     force: bool = False) -> None:
    raw_path = processed_dir / "transfer_raw.parquet"
    common_path = processed_dir / "transfer_common.parquet"

    if not force and raw_path.exists() and common_path.exists():
        print(f"[skip] 이체: {raw_path.name}, {common_path.name} 이미 존재 (--force로 재실행)")
        raw = pd.read_parquet(raw_path)
        common = pd.read_parquet(common_path)
        _print_summary("이체", raw, common, raw_path, common_path, time_col="거래일자")
        return

    print("[run] 이체 전처리 시작")
    df = load_transfer(data_dir)
    print(f"  load_transfer: {len(df):,} 행")

    df = clean_transfer(df)

    df.to_parquet(raw_path, index=False)
    print(f"  저장: {raw_path.name}")

    common = to_common_format(df, "transfer")
    common = sort_for_history(common)
    common.to_parquet(common_path, index=False)
    print(f"  저장: {common_path.name}")

    _print_summary("이체", df, common, raw_path, common_path, time_col="거래일자")


# ============================================================
# 요약 리포트
# ============================================================
def _print_summary(name: str, raw: pd.DataFrame, common: pd.DataFrame,
                   raw_path: Path, common_path: Path, time_col: str) -> None:
    print(f"\n=== {name} 전처리 완료 ===")
    print(f"전체 행 수: {len(raw):,}")

    if "source" in raw.columns:
        for src, cnt in raw["source"].value_counts().sort_index().items():
            print(f"  {src}: {cnt:,}")

    fraud_rate = raw["이상거래여부"].mean() * 100
    print(f"이상거래 비율: {fraud_rate:.4f}% ({int(raw['이상거래여부'].sum()):,}건)")

    if time_col in raw.columns:
        print(f"시간 범위: {raw[time_col].min().date()} ~ {raw[time_col].max().date()}")

    missing = raw.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    if len(missing) > 0:
        print(f"결측치 있는 컬럼: {len(missing)}개")
        for col, cnt in missing.head(10).items():
            print(f"  {col}: {cnt:,} ({cnt/len(raw)*100:.2f}%)")
        if len(missing) > 10:
            print(f"  ...외 {len(missing) - 10}개")
    else:
        print("결측치 있는 컬럼: 없음")

    raw_size = raw_path.stat().st_size / 1024 / 1024
    common_size = common_path.stat().st_size / 1024 / 1024
    print(f"→ {raw_path.name} ({raw_size:.1f} MB, {len(raw.columns)}컬럼)")
    print(f"→ {common_path.name} ({common_size:.1f} MB, {len(common.columns)}컬럼)")
    print()


# ============================================================
# Entry point
# ============================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="금융거래 데이터 전처리")
    parser.add_argument("--force", action="store_true",
                        help="기존 parquet 있어도 강제 재실행")
    parser.add_argument("--only", choices=["card", "transfer"],
                        help="특정 데이터만 처리 (기본: 둘 다)")
    args = parser.parse_args()

    PROCESSED_DIR.mkdir(exist_ok=True)

    if args.only != "transfer":
        process_card(force=args.force)
    if args.only != "card":
        process_transfer(force=args.force)


if __name__ == "__main__":
    main()
