"""카드 이상거래 유형별 구간 분석 (담당: B)

카드 이상거래는 유형마다 생성 규칙이 다르다 (이상거래설명 기준).
  03 카드 위변조 : 최근 대비 금액 100만 원 이상 급증 + 신규 가맹점
  17 유사수신    : 고매출 가맹점에서 일정 금액 이상 결제 → 가맹점누적매출금액_구간화 = 3 (100%)
  09 할부 관련   : 일시불할부구분코드 = B (100%)
  05 허위매출    : 소액 일시불 (건수 2%라 구간을 따로 만들지 않음)
그래서 이체의 "200만 원 이상" 같은 구간 하나 대신, 유형별 규칙 구간을 따로 본다.

구간 정의 (SEGMENTS)
  seg17 : 가맹점누적매출금액_구간화 == 3
  seg09 : 일시불할부구분코드 == B   (정상 거래가 거의 없어 구간 안 실험은 하지 않고 표에만 넣음)
  seg03 : 통합승인금액 >= 1,000,000 (03번 이상거래의 99.6%가 이 안에 있음)
  구간끼리는 겹칠 수 있고, 구간 안에는 다른 유형의 이상거래도 섞여 있다.

단계 (--stages)
  segments : 구간별 행 수, 이상거래 비율(= 규칙만으로 "이상"이라고 했을 때 맞는 비율),
             유형 구성, 해당 유형이 구간에 들어가는 비율을 분할·train/dev별로 저장 (모델 학습 없음)

holdout은 열지 않는다 (train, dev만 읽음).

실행 (code 폴더에서):
  ..\\venv\\Scripts\\python.exe exp_by_type.py --stages segments
  ..\\venv\\Scripts\\python.exe exp_by_type.py --stages segments --splits official customer_time
결과: results/step1_segments_card.csv
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from common import PROCESSED_DIR, RESULTS_DIR, load_split

KIND = "card"
TYPES = ["03", "17", "09", "05"]                     # 이상거래 중 비율 순
NORMAL = "정상"
SEG03_MIN_AMOUNT = 1_000_000

# 이름: (대상 유형, 설명)
SEGMENTS = {
    "seg17": ("17", "가맹점누적매출금액_구간화 == 3"),
    "seg09": ("09", "일시불할부구분코드 == B"),
    "seg03": ("03", f"통합승인금액 >= {SEG03_MIN_AMOUNT:,}"),
}
RAW_COLS = ["이상거래여부", "이상거래유형", "가맹점누적매출금액_구간화",
            "일시불할부구분코드", "통합승인금액"]
SPLITS = ["official", "customer", "time", "customer_time"]
PARTS = ["train", "dev"]                              # holdout은 읽지 않음


# ---------------------------------------------------------------------------
# 데이터
# ---------------------------------------------------------------------------
def load_card() -> pd.DataFrame:
    """구간 정의와 유형 집계에 필요한 열만 읽는다. index = 분할 idx 파일과 같은 행 번호."""
    df = pd.read_parquet(PROCESSED_DIR / f"{KIND}_raw.parquet", columns=RAW_COLS)
    df["type"] = df["이상거래유형"].astype("string").fillna(NORMAL)
    df.loc[df["이상거래여부"] == 0, "type"] = NORMAL
    return df


def segment_masks(df: pd.DataFrame) -> dict[str, pd.Series]:
    """구간 이름 → 불리언 마스크 (df와 같은 index). 정답(label)은 쓰지 않는다."""
    return {
        "seg17": df["가맹점누적매출금액_구간화"].astype(str) == "3",
        "seg09": df["일시불할부구분코드"].astype(str) == "B",
        "seg03": pd.to_numeric(df["통합승인금액"], errors="coerce") >= SEG03_MIN_AMOUNT,
    }


# ---------------------------------------------------------------------------
# 단계: segments
# ---------------------------------------------------------------------------
def summarize_part(d: pd.DataFrame, masks: dict[str, pd.Series], split: str, part: str) -> list[dict]:
    """한 분할의 train 또는 dev에서 전체 + 구간별 요약 줄을 만든다."""
    total_by_type = d["type"].value_counts()
    rows = []
    for seg in ["all", *SEGMENTS]:
        if seg == "all":
            dd, target, rule = d, None, "전체"
        else:
            dd = d[masks[seg].loc[d.index].to_numpy()]
            target, rule = SEGMENTS[seg]
        n, n_fraud = len(dd), int(dd["이상거래여부"].sum())
        by_type = dd["type"].value_counts()
        row = {
            "split": split, "part": part, "segment": seg, "rule": rule, "target_type": target or "",
            "rows": n, "normal": int(by_type.get(NORMAL, 0)), "fraud": n_fraud,
            "fraud_rate": n_fraud / n if n else np.nan,
        }
        for t in TYPES:
            row[f"n_{t}"] = int(by_type.get(t, 0))
        if target:
            n_target = int(by_type.get(target, 0))
            # 구간 안 이상거래 중 대상 유형 비율 (나머지는 다른 유형이 섞여 들어온 것)
            row["target_share_in_seg_fraud"] = n_target / n_fraud if n_fraud else np.nan
            # 대상 유형 전체 중 이 구간에 들어온 비율 (규칙이 그 유형을 얼마나 덮는지)
            row["target_coverage"] = n_target / total_by_type.get(target, 0) if total_by_type.get(target, 0) else np.nan
        rows.append(row)
    return rows


def stage_segments(df: pd.DataFrame, splits: list[str]) -> pd.DataFrame:
    masks = segment_masks(df)
    rows = []
    for split in splits:
        for part in PARTS:
            idx = load_split(KIND, split, part)
            rows += summarize_part(df.loc[idx], masks, split, part)
    tab = pd.DataFrame(rows)
    out = RESULTS_DIR / f"step1_segments_{KIND}.csv"
    tab.to_csv(out, index=False, encoding="utf-8-sig")

    show = tab[["split", "part", "segment", "rows", "normal", "fraud", "fraud_rate",
                *[f"n_{t}" for t in TYPES], "target_share_in_seg_fraud", "target_coverage"]]
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(show.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\n저장: {out}")

    # 구간 안 실험이 가능한지 (dev 정상 거래 수) 경고
    small = tab[(tab["part"] == "dev") & (tab["segment"] != "all") & (tab["normal"] < 100)]
    for _, r in small.iterrows():
        print(f"[주의] {r['split']} dev {r['segment']}: 정상 거래 {r['normal']}건 → 구간 안 오탐률 평가 불가")
    return tab


# ---------------------------------------------------------------------------
STAGES = {"segments": stage_segments}


def parse_args():
    ap = argparse.ArgumentParser(description="카드 이상거래 유형별 구간 분석 (담당 B)")
    ap.add_argument("--stages", nargs="+", choices=list(STAGES), default=["segments"])
    ap.add_argument("--splits", nargs="+", choices=SPLITS, default=["official", "customer_time"])
    return ap.parse_args()


def main():
    args = parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_card()
    print(f"카드 {len(df):,}행, 이상거래 {int(df['이상거래여부'].sum()):,}건")
    for stage in args.stages:
        print(f"\n===== {stage} =====")
        STAGES[stage](df, args.splits)


if __name__ == "__main__":
    main()
