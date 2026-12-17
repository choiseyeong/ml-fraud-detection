"""카드 이상거래 유형별 구간 분석 (담당: B)

카드 이상거래는 유형마다 생성 규칙이 다르다 (이상거래설명 기준).
  03 카드 위변조       : 설명 = 최근 대비 금액 100만 원 이상 급증 + 신규 가맹점
                         데이터에서 보이는 것 = 통합승인금액 약 110만~200만 원, 평소 대비 금액 비율이 큼
                         ("신규 가맹점"은 설명에만 있고, 가맹점여부_신규·snd_is_new_receiver에서는 정상과 차이가 거의 없음)
  17 유사수신          : 고매출 가맹점에서 일정 금액 이상 결제 → 가맹점누적매출금액_구간화 = 3 (100%)
  09 현금융통(카드깡)  : 전월 매출이 작은 가맹점에서 반복적인 일시불 결제
                         → 일시불할부구분코드 = B (100%). B는 할부로 추정 (설명서에 값의 의미 없음.
                           03번 설명과 비교하면 할부 설명의 89%가 B, 일시불 설명의 91%가 A)
  05 허위매출          : 법인 가맹점의 소액 일시불 (건수 2%라 구간을 따로 만들지 않음)
그래서 이체의 "200만 원 이상" 같은 구간 하나 대신, 유형별 규칙 구간을 따로 본다.

구간 정의 (SEGMENTS)
  seg17 : 가맹점누적매출금액_구간화 == 3
  seg09 : 일시불할부구분코드 == B (할부로 추정)   (정상 거래가 거의 없어 구간 안 실험은 하지 않고 표에만 넣음)
  seg03 : 통합승인금액 >= 1,000,000 (03번 이상거래의 99.6%가 이 안에 있음)
  seg17b: seg17 이면서 통합승인금액 >= 20,000. 17번 이상거래는 전부 2만 원 이상이라(설명의 "일정 금액 이상"),
          seg17 안에서도 금액이 쉬운 피처로 남아 있음 → 금액 조건까지 넣어 17번 규칙이 구간 안에서 완전히 쓸모없게 만든 구간
  구간끼리는 겹칠 수 있고, 구간 안에는 다른 유형의 이상거래도 섞여 있다.

조건 (step1_shortcut.py의 m4·m5·m6과 같은 이름)
  A       : 전체 피처, 이력 없음 (기준 모델)
  B       : 전체 피처 + 이력 ①②③
  C       : 쉬운 피처 4개 제외, 이력 없음
  D-ratio : 쉬운 피처 제외 + 이력 ①② (금액은 평소 대비 상대값만)
  D-amt   : 쉬운 피처 제외 + 이력 ① (금액 파생 이력 없음)
  (seg03에서만 추가) 금액이 있는 상태에서 어떤 이력이 03번을 더 잡는지 나눠 보는 조건
  A+①     : 전체 피처 + 이력 ① (금액 무관)
  A+②     : 전체 피처 + 이력 ② (평소 대비 비율, z-score)
  A+③     : 전체 피처 + 이력 ③ (최근 7일 평균 금액, 30일 표준편차)
  → 03번 설명이 "최근 대비 100만 원 이상 증가"(차이)라서, 금액 + 과거 평균(③)이 함께 있어야 잡히는지 확인
  쉬운 피처 = 통합승인금액, 일시불할부구분코드, 가맹점누적매출금액_구간화, 승인거래코드
  모델 = common.get_baseline_models()의 LGBM (n_estimators=100, max_delta_step=1, 불균형 처리 없음), 시드 42

단계 (--stages)
  segments    : 구간별 행 수, 이상거래 비율(= 규칙만으로 "이상"이라고 했을 때 맞는 비율),
                유형 구성, 해당 유형이 구간에 들어가는 비율 (모델 학습 없음)
                → results/step1_segments_card.csv
  type_recall : train 전체로 조건 A / C / D-ratio / D-amt 학습 → dev 전체 평가.
                임곗값은 dev 전체에서 오탐률 0.1%·1%가 되는 점수로 정하고, 이상거래를 유형 코드별로 나눠 재현율을 센다.
                → results/step1_type_recall_card.csv
  seg17       : seg17(가맹점누적 구간 3) 안에서의 성능. 이체 고액 실험(step1_highamount_train.py)과 같은 방식.
                학습 2가지(train 전체 / train 중 seg17만) × 조건 A / B / C / D-ratio / D-amt → dev 중 seg17만 평가.
                임곗값은 seg17 dev 안에서 정하고, 구간 안 이상거래(17번·03번 등)를 유형별로도 나눠 본다.
                → results/step1_seg17_card.csv, results/step1_seg17_type_card.csv
  seg17b      : seg17과 같은 실험을 seg17b(구간 3 + 금액 2만 원 이상) 안에서
                → results/step1_seg17b_card.csv, results/step1_seg17b_type_card.csv
  seg03       : seg17과 같은 실험을 seg03(통합승인금액 100만 원 이상) 안에서.
                03번의 금액 규칙이 쓸모없는 구간 안에서도 이력(평소 대비 금액)이 03번을 가르는지 확인
                → results/step1_seg03_card.csv, results/step1_seg03_type_card.csv
                (seg03 dev 정상 거래가 626건 / 287건뿐이라 오탐률 1%는 흔들림 → ROC와 오탐률 10%도 같이 봄)

holdout은 열지 않는다 (train, dev만 읽음). 공유 로그(experiment_log.csv)에는 쓰지 않는다.

실행 (code 폴더에서):
  ..\\venv\\Scripts\\python.exe step3_card_by_type.py --stages segments
  ..\\venv\\Scripts\\python.exe step3_card_by_type.py --stages type_recall seg17
  ..\\venv\\Scripts\\python.exe step3_card_by_type.py --stages seg17b
  ..\\venv\\Scripts\\python.exe step3_card_by_type.py --stages seg03
  ..\\venv\\Scripts\\python.exe step3_card_by_type.py --stages type_recall seg17 --sample-frac 0.05   (빠른 확인용, 최종 숫자에 쓰지 말 것)
"""
from __future__ import annotations

import argparse
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from common import (PROCESSED_DIR, RESULTS_DIR, evaluate_by_fraud_type, load_split,
                    recall_at_fpr, threshold_at_fpr)

KIND = "card"
TYPES = ["03", "17", "09", "05"]                     # 이상거래 중 비율 순
NORMAL = "정상"
SEG03_MIN_AMOUNT = 1_000_000
SEG17B_MIN_AMOUNT = 20_000
EASY = ["통합승인금액", "일시불할부구분코드", "가맹점누적매출금액_구간화", "승인거래코드"]
SEED = 42

# 이름: (대상 유형, 설명)
SEGMENTS = {
    "seg17": ("17", "가맹점누적매출금액_구간화 == 3"),
    "seg09": ("09", "일시불할부구분코드 == B"),
    "seg03": ("03", f"통합승인금액 >= {SEG03_MIN_AMOUNT:,}"),
    "seg17b": ("17", f"가맹점누적매출금액_구간화 == 3 & 통합승인금액 >= {SEG17B_MIN_AMOUNT:,}"),
}
RAW_COLS = ["이상거래여부", "이상거래유형", "가맹점누적매출금액_구간화",
            "일시불할부구분코드", "통합승인금액"]
SPLITS = ["official", "customer", "time", "customer_time"]
PARTS = ["train", "dev"]                              # holdout은 읽지 않음
FPR_LEVELS = [("fpr0.1%", 0.001), ("fpr1%", 0.01), ("fpr10%", 0.10)]   # 10%는 정상 거래가 적은 구간용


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
    amount = pd.to_numeric(df["통합승인금액"], errors="coerce")
    seg17 = df["가맹점누적매출금액_구간화"].astype(str) == "3"
    return {
        "seg17": seg17,
        "seg09": df["일시불할부구분코드"].astype(str) == "B",
        "seg03": amount >= SEG03_MIN_AMOUNT,
        "seg17b": seg17 & (amount >= SEG17B_MIN_AMOUNT),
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
# 모델 단계 공통
# ---------------------------------------------------------------------------
def conditions(exp, names: list[str]) -> list[tuple[str, tuple, list | None]]:
    """조건 이름 → (이름, 뺄 원래 열, 붙일 이력 피처). step1_shortcut.stage_m6과 같은 정의."""
    from step1_shortcut import AMOUNT_DERIVED, AMOUNT_LEVEL
    hist_all = exp.hist_names
    table = {
        "A": ((), None),
        "B": ((), hist_all),
        "C": (tuple(EASY), None),
        "D-ratio": (tuple(EASY), [h for h in hist_all if h not in AMOUNT_LEVEL]),
        "D-amt": (tuple(EASY), [h for h in hist_all if h not in AMOUNT_DERIVED]),
        "A+①": ((), [h for h in hist_all if h not in AMOUNT_DERIVED]),
        "A+②": ((), [h for h in hist_all if h in AMOUNT_DERIVED and h not in AMOUNT_LEVEL]),
        "A+③": ((), [h for h in hist_all if h in AMOUNT_LEVEL]),
    }
    return [(n, *table[n]) for n in names]


def overall_metrics(y, s) -> dict:
    return {
        "rows": len(y), "fraud": int(y.sum()),
        "pr_auc": float(average_precision_score(y, s)) if y.any() else np.nan,
        "roc_auc": float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else np.nan,
        **{f"recall@{name}": recall_at_fpr(y, s, fpr) for name, fpr in FPR_LEVELS},
    }


def type_rows(y, s, types, base: dict) -> list[dict]:
    """같은 점수에서 오탐률 0.1%·1%·10% 임곗값을 정하고, 이상거래를 유형 코드별로 나눠 재현율을 센다."""
    rows = []
    for name, fpr in FPR_LEVELS:
        rep = evaluate_by_fraud_type(y, s, types, threshold=threshold_at_fpr(y, s, fpr))
        for _, r in rep.iterrows():
            rows.append({**base, "threshold": name, "type": r["type"], "count": int(r["count"]),
                         "detected": int(r["detected"]), "recall": float(r["recall"])})
    return rows


# ---------------------------------------------------------------------------
# 단계: type_recall
# ---------------------------------------------------------------------------
TYPE_RECALL_CONDS = ["A", "C", "D-ratio", "D-amt"]


def stage_type_recall(exp, split: str, types_dv: np.ndarray, seg_masks: dict) -> tuple[list, list]:
    print(f"\n----- type_recall: {split} (train 전체 학습 → dev 전체 평가) -----")
    overall, by_type = [], []
    for cond, removed, hist in conditions(exp, TYPE_RECALL_CONDS):
        _, s, n_cols, sec = exp.fit_score("LGBM", removed, SEED, hist)
        m = overall_metrics(exp.ydv, s)
        base = {"split": split, "cond": cond}
        overall.append({**base, **m, "n_cols": n_cols})
        by_type += type_rows(exp.ydv, s, types_dv, base)
        print(f"  {cond:<8} PR-AUC={m['pr_auc']:.4f} ROC={m['roc_auc']:.4f} "
              f"R@0.1%={m['recall@fpr0.1%']:.3f} R@1%={m['recall@fpr1%']:.3f} ({sec:.0f}s)")
    return overall, by_type


# ---------------------------------------------------------------------------
# 단계: seg17, seg17b (구간 안 학습·평가)
# ---------------------------------------------------------------------------
SEG_CONDS = ["A", "B", "C", "D-ratio", "D-amt"]
SEG_EXTRA_CONDS = {"seg03": ["A+①", "A+②", "A+③"]}   # 구간별로 더 보는 조건
SEG_STAGES = ["seg17", "seg17b", "seg03"]           # 구간 안 실험을 하는 구간 (= 단계 이름)


def stage_segment(seg: str, exp, split: str, types_dv: np.ndarray, seg_masks: dict) -> tuple[list, list]:
    """구간 안에서 학습·평가. 이체 고액 실험처럼 '전체 학습'과 '구간만 학습'을 같은 평가 데이터로 비교."""
    seg_tr, seg_dv = seg_masks[seg]
    print(f"\n----- {seg}: {split} (dev 중 [{SEGMENTS[seg][1]}]만 평가) -----")
    full = (exp.Xtr, exp.ytr, exp.Htr, exp.Xdv, exp.ydv, exp.Hdv)
    ydv = exp.ydv[seg_dv]
    print(f"  train {seg} {seg_tr.sum():,}행 (이상 {exp.ytr[seg_tr].mean():.1%}) / "
          f"dev {seg} {seg_dv.sum():,}행 (이상 {ydv.mean():.1%}, 정상 {(ydv == 0).sum():,}건) "
          f"→ 무작위 수준 PR-AUC = {ydv.mean():.3f}")
    train_sets = {
        "전체 학습": (full[0], full[1], full[2]),
        "구간만 학습": (full[0][seg_tr], full[1][seg_tr], full[2][seg_tr]),
    }
    overall, by_type = [], []
    try:
        exp.Xdv, exp.ydv, exp.Hdv = full[3][seg_dv], ydv, full[5][seg_dv]   # 평가는 항상 dev 구간
        for mode, (Xtr, ytr, Htr) in train_sets.items():
            exp.Xtr, exp.ytr, exp.Htr = Xtr, ytr, Htr
            for cond, removed, hist in conditions(exp, SEG_CONDS + SEG_EXTRA_CONDS.get(seg, [])):
                _, s, n_cols, sec = exp.fit_score("LGBM", removed, SEED, hist)
                m = overall_metrics(ydv, s)
                base = {"split": split, "train": mode, "cond": cond}
                overall.append({**base, **m, "n_cols": n_cols})
                by_type += type_rows(ydv, s, types_dv[seg_dv], base)
                print(f"  [{mode}] {cond:<8} PR-AUC={m['pr_auc']:.3f} ROC={m['roc_auc']:.3f} "
                      f"R@1%={m['recall@fpr1%']:.3f} R@10%={m['recall@fpr10%']:.3f} ({sec:.0f}s)")
    finally:
        exp.Xtr, exp.ytr, exp.Htr, exp.Xdv, exp.ydv, exp.Hdv = full      # 다음 단계를 위해 원래대로
    return overall, by_type


# ---------------------------------------------------------------------------
# 결과 저장·출력
# ---------------------------------------------------------------------------
def save_and_print(name: str, overall: list, by_type: list, index_cols: list[str]):
    ov = pd.DataFrame(overall)
    bt = pd.DataFrame(by_type)
    out_ov = RESULTS_DIR / f"step1_{name}_{KIND}.csv"
    out_bt = RESULTS_DIR / f"step1_{name}_type_{KIND}.csv"
    ov.to_csv(out_ov, index=False, encoding="utf-8-sig")
    bt.to_csv(out_bt, index=False, encoding="utf-8-sig")

    fmt = lambda v: f"{v:.3f}"
    with pd.option_context("display.width", 220, "display.max_columns", 40):
        print(f"\n===== {name}: 전체 지표 =====")
        print(ov.to_string(index=False, float_format=fmt))
        for thr in [n for n, _ in FPR_LEVELS]:
            sub = bt[bt["threshold"] == thr]
            if sub.empty:
                continue
            piv = sub.pivot_table(index=index_cols, columns="type", values="recall", sort=False)
            cnt = sub.groupby("type")["count"].max()
            piv.columns = [f"{t} (n≈{cnt[t]:,})" for t in piv.columns]
            print(f"\n===== {name}: 유형별 재현율, 임곗값 = 오탐률 {thr[3:]} =====")
            print(piv.to_string(float_format=fmt))
    print(f"\n저장: {out_ov}\n저장: {out_bt}")


# ---------------------------------------------------------------------------
STAGES = ["segments", "type_recall", *SEG_STAGES]
MODEL_STAGES = {"type_recall": stage_type_recall,
                **{seg: (lambda seg: lambda *a: stage_segment(seg, *a))(seg) for seg in SEG_STAGES}}


def parse_args():
    ap = argparse.ArgumentParser(description="카드 이상거래 유형별 구간 분석 (담당 B)")
    ap.add_argument("--stages", nargs="+", choices=STAGES, default=["segments"])
    ap.add_argument("--splits", nargs="+", choices=SPLITS, default=["official", "customer_time"])
    ap.add_argument("--sample-frac", type=float, default=None,
                    help="모델 단계 빠른 확인용 표본 비율 (예: 0.05). 최종 숫자에는 쓰지 말 것")
    return ap.parse_args()


def model_inputs(split: str, sample_frac: float | None, df: pd.DataFrame):
    """Step1 준비 + Step1이 실제로 쓴 train/dev 행 위치에 맞춘 유형 코드·구간 마스크."""
    from step1_shortcut import Step1, stratified_subsample
    args = SimpleNamespace(split=split, stages=["m6"], seeds=[SEED], balanced=False,
                           sample_frac=sample_frac, easy=EASY, models=["LGBM"], topk=6,
                           ablation_model="LGBM", easy_single_ap=0.5, easy_drop=0.01)
    exp = Step1(KIND, args)
    tr = np.asarray(load_split(KIND, split, "train"))
    dv = np.asarray(load_split(KIND, split, "dev"))
    if sample_frac:                                   # Step1.__init__과 같은 방식으로 같은 행을 고름
        y = df["이상거래여부"].to_numpy()
        tr = stratified_subsample(tr, y, sample_frac, SEED)
        dv = stratified_subsample(dv, y, sample_frac, SEED + 1)
    if len(dv) != len(exp.ydv) or not np.array_equal(df["이상거래여부"].to_numpy()[dv], exp.ydv):
        raise ValueError("dev 행 위치가 Step1과 맞지 않습니다.")
    types = df["이상거래유형"].astype("string").to_numpy(dtype=object, na_value=np.nan)
    masks = {seg: m.to_numpy() for seg, m in segment_masks(df).items()}
    return exp, types[dv], {seg: (m[tr], m[dv]) for seg, m in masks.items()}


def main():
    args = parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_card()
    print(f"카드 {len(df):,}행, 이상거래 {int(df['이상거래여부'].sum()):,}건")

    if "segments" in args.stages:
        print("\n===== segments =====")
        stage_segments(df, args.splits)

    todo = [s for s in STAGES if s in MODEL_STAGES and s in args.stages]
    if not todo:
        return
    if args.sample_frac:
        print(f"\n[sample] 모델 단계는 {args.sample_frac:.0%} 표본으로 실행 (최종 숫자에 쓰지 말 것)")
    results = {s: ([], []) for s in todo}
    for split in args.splits:
        t = time.time()
        exp, types_dv, seg_masks = model_inputs(split, args.sample_frac, df)
        print(f"  준비 {time.time() - t:.0f}s")
        for stage in todo:
            ov, bt = MODEL_STAGES[stage](exp, split, types_dv, seg_masks)
            results[stage][0].extend(ov)
            results[stage][1].extend(bt)
        del exp

    suffix = "_sample" if args.sample_frac else ""
    if "type_recall" in results:
        save_and_print("type_recall" + suffix, *results["type_recall"], ["split", "cond"])
    for seg in SEG_STAGES:
        if seg in results:
            save_and_print(seg + suffix, *results[seg], ["split", "train", "cond"])


if __name__ == "__main__":
    main()
