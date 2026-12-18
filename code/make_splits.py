"""
make_splits.py - 분할 인덱스 미리 생성 스크립트

담당: A

4가지 분할 × (train/dev/holdout) × (카드/이체) = 총 24개 인덱스 파일 생성.
B·C·D는 이 파일들을 load_split()으로 읽어서 바로 사용.

실행:
    python code/make_splits.py                    # 기본 (있으면 skip)
    python code/make_splits.py --force            # 강제 재실행
    python code/make_splits.py --only card        # 카드만

산출물:
    processed/splits/
      card_official_train.idx           official 분할 (AI-Hub train/val 그대로)
      card_official_dev.idx
      card_official_holdout.idx
      card_customer_train.idx            고객 단위 분할
      card_customer_dev.idx
      card_customer_holdout.idx
      card_time_train.idx                시간 분할
      card_time_dev.idx
      card_time_holdout.idx
      card_customer_time_train.idx       고객+시간 복합 분할
      card_customer_time_dev.idx
      card_customer_time_holdout.idx
      transfer_*_*.idx (12개)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from common import (
    SPLITS_DIR, PROCESSED_DIR, SEED,
    split_official, split_by_customer, split_by_time, split_by_customer_and_time,
    split_dev_holdout, save_split_idx,
)


SPLIT_METHODS = ["official", "customer", "time", "customer_time"]


def _report(name: str, df: pd.DataFrame, train_idx, dev_idx, holdout_idx,
            label_col: str) -> None:
    def fraud_pct(idx):
        if len(idx) == 0:
            return 0.0
        return df.loc[idx, label_col].mean() * 100

    print(f"  [{name:14s}] "
          f"train={len(train_idx):>10,} ({fraud_pct(train_idx):.3f}%)  "
          f"dev={len(dev_idx):>8,} ({fraud_pct(dev_idx):.3f}%)  "
          f"holdout={len(holdout_idx):>8,} ({fraud_pct(holdout_idx):.3f}%)")


def make_splits_for(dataset_name: str,
                    raw_path: Path,
                    customer_col: str,
                    time_col: str,
                    label_col: str,
                    force: bool = False) -> None:
    """한 데이터셋에 대해 4가지 분할 × (train/dev/holdout) 생성."""
    print(f"\n=== {dataset_name} 분할 생성 ===")

    if not raw_path.exists():
        print(f"  [error] {raw_path} 없음. 먼저 'python code/preprocess.py' 실행 필요.")
        return

    df = pd.read_parquet(raw_path)
    print(f"  로드: {len(df):,} 행")

    for method in SPLIT_METHODS:
        paths = {k: SPLITS_DIR / f"{dataset_name}_{method}_{k}.idx"
                 for k in ("train", "dev", "holdout")}

        if not force and all(p.exists() for p in paths.values()):
            # skip, but still report
            train_idx = pd.Index(pd.read_csv(paths["train"], header=None).iloc[:, 0].values)
            dev_idx = pd.Index(pd.read_csv(paths["dev"], header=None).iloc[:, 0].values)
            holdout_idx = pd.Index(pd.read_csv(paths["holdout"], header=None).iloc[:, 0].values)
            print(f"  [skip] {method}")
            _report(method, df, train_idx, dev_idx, holdout_idx, label_col)
            continue

        # 분할 계산
        if method == "official":
            train_idx, test_idx = split_official(df)
        elif method == "customer":
            train_idx, test_idx = split_by_customer(df, customer_col, seed=SEED)
        elif method == "time":
            train_idx, test_idx = split_by_time(df, time_col)
        elif method == "customer_time":
            train_idx, test_idx = split_by_customer_and_time(
                df, customer_col, time_col, seed=SEED,
            )

        # test를 dev/holdout으로
        dev_idx, holdout_idx = split_dev_holdout(df, test_idx, label_col, seed=SEED)

        # 저장
        save_split_idx(train_idx, paths["train"])
        save_split_idx(dev_idx, paths["dev"])
        save_split_idx(holdout_idx, paths["holdout"])

        _report(method, df, train_idx, dev_idx, holdout_idx, label_col)


def main() -> None:
    parser = argparse.ArgumentParser(description="분할 인덱스 미리 생성")
    parser.add_argument("--force", action="store_true",
                        help="기존 파일 있어도 재실행")
    parser.add_argument("--only", choices=["card", "transfer"],
                        help="특정 데이터만")
    args = parser.parse_args()

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    if args.only != "transfer":
        make_splits_for(
            dataset_name="card",
            raw_path=PROCESSED_DIR / "card_raw.parquet",
            customer_col="카드KEY",
            time_col="승인일자",
            label_col="이상거래여부",
            force=args.force,
        )

    if args.only != "card":
        make_splits_for(
            dataset_name="transfer",
            raw_path=PROCESSED_DIR / "transfer_raw.parquet",
            customer_col="출금계좌일련번호",
            time_col="거래일자",
            label_col="이상거래여부",
            force=args.force,
        )

    print(f"\n완료. 분할 파일 위치: {SPLITS_DIR}")
    print("사용 예:\n"
          "  from common import load_split\n"
          "  train_idx = load_split('card', 'official', 'train')\n"
          "  df_train = df.loc[train_idx]")


if __name__ == "__main__":
    main()
