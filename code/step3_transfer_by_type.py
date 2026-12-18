"""이체 고액 구간(>= 200만 원) 실험 + 유형별 재현율 (담당: B)

step1_highamount_train.py를 팀 확정 모델로 다시 돌리고, 같은 점수로 이상거래 유형별 재현율까지 낸다.
  - 이체 이상거래는 100% 거래금액 >= 200만 원 → 고액 구간 안에서는 "200만 원 이상이면 이상" 규칙이 아무것도 못 가름
  - 모델: common.get_baseline_models()의 LGBM (n_estimators=100, max_delta_step=1, 불균형 처리 없음), 시드 42
    (예전 step1_highamount*.py 결과는 balanced LGBM이라 이 파일 결과로 대체)

학습 2가지 (평가는 둘 다 dev 중 고액 구간만)
  전체 학습   : train 전체
  고액만 학습 : train 중 고액 구간만

조건 (이력 묶음은 step1_shortcut.py의 AMOUNT_DERIVED, AMOUNT_LEVEL 기준)
  A       : 전체 피처(금액 포함), 이력 없음 (기준 모델)
  B       : 전체 피처 + 이력 ①②③
  B''     : 전체 피처 + 이력 ① (금액 무관)
  C       : 거래금액 제외, 이력 없음
  D-ratio : 거래금액 제외 + 이력 ①② (금액은 평소 대비 상대값만)
  D-amt   : 거래금액 제외 + 이력 ① (금액 파생 이력 없음)
  ① 금액 무관 : snd_n_past, snd_is_new_receiver, snd_time_since_last, snd_count_same_day, snd_count_7d
  ② 금액 상대값: snd_amount_ratio, snd_amount_zscore
  ③ 금액 절대값: snd_avg_amount_7d, snd_std_amount_30d

유형별 재현율
  임곗값은 dev 고액 구간 안에서 오탐률 1%·10%가 되는 점수로 정하고, 이상거래를 유형 코드별로 나눠 센다.
  이체 유형: 1 갑작스러운 패턴 변화 / 2 신규 수신처 / 3 분할 거래 / 4 다중거래 동시 요청 /
             5 거액 입금 후 당일 인출 / 7 심야·새벽 대량
  이체 분할은 다시 만들지 않기로 해서, customer_time dev 고액 구간에는 4·7번이 없고 5번은 2건뿐이다.
  건수(count)가 작은 유형의 재현율은 참고만 한다.

holdout은 열지 않는다 (train, dev만 읽음). 공유 로그(experiment_log.csv)에는 쓰지 않는다.

실행 (code 폴더에서):
  ..\\venv\\Scripts\\python.exe step3_transfer_by_type.py
  ..\\venv\\Scripts\\python.exe step3_transfer_by_type.py --splits official
  ..\\venv\\Scripts\\python.exe step3_transfer_by_type.py --sample-frac 0.05   (빠른 확인용, 최종 숫자에 쓰지 말 것)
유형 구성 보정 (adjust)
  이체는 이상거래가 소수 계좌에 몰려 있어서, 고객 단위 분할(customer_time)의 dev는 유형 구성이 official과 다르다
  (고액 dev에서 3번 분할 10% → 23%, 4·7번 없음). 팀 결정대로 다시 분할하지 않고, 평가에서 구성 차이를 보정한다.
  - 공통 유형(ADJ_TYPES = 1·2·3번, 두 분할 모두 건수가 충분한 유형)만 남기고 나머지 유형의 이상거래는 뺀다
  - 기준 분할(official)의 유형 비율에 맞도록 이상거래에 가중치를 준다:
      w(t) = (기준 분할의 t 비율) / (이 분할의 t 비율), 정상 거래는 1
    이상거래 가중치 합은 이 분할의 이상거래 수와 같게 둬서, 이상거래 비율(PR-AUC 기준선)은 그대로다
  - 가중치를 넣어 PR-AUC, ROC, 오탐률 1%·10% 재현율을 다시 계산한다 (오탐률은 정상 거래만 보므로 임곗값은 그대로)
  결과의 version 열
    all      : 모든 유형 (보정 없음, 위 전체 지표와 같은 값)
    common   : 공통 유형만, 보정 없음
    adjusted : 공통 유형만, 기준 분할 유형 비율로 보정 (기준 분할 자신은 common과 같음)
  거래별 점수를 저장해 두므로, 학습 없이 보정만 다시 계산할 수 있다 (--adjust-only)

결과:
  results/step1_transfer_highamount.csv          조건·학습 방식별 고액 구간 전체 지표
  results/step1_transfer_highamount_type.csv     유형별 재현율
  results/step1_transfer_highamount_scores.csv   dev 고액 구간 거래별 점수 (보정 계산용)
  results/step1_transfer_highamount_adjusted.csv 유형 구성 보정 지표

  ..\\venv\\Scripts\\python.exe step3_transfer_by_type.py --adjust-only   (저장된 점수로 보정만 다시 계산)

튜닝 확인 (--tune-check)
  "이력 효과(C → D-amt 등)가 모델이 가벼워서(나무 100개 기본값) 생긴 결과가 아닌가"를 확인한다.
  - 고액만 학습 → dev 고액 구간 평가 (위 실험과 같음)
  - dev에서 설정을 고르지 않는다. 미리 정한 설정 5개(TUNE_CONFIGS)를 모든 조건에 똑같이 적용하고,
    설정마다 조건 간 차이(이력 효과)가 남는지만 본다. max_delta_step=1은 모든 설정에 고정
  - 결과: results/step1_transfer_tunecheck.csv (다른 결과 파일은 건드리지 않음)
  ..\\venv\\Scripts\\python.exe step3_transfer_by_type.py --tune-check
"""
from __future__ import annotations

import argparse
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd

from sklearn.metrics import average_precision_score, roc_auc_score

from common import (HIGH_AMOUNT_THRESHOLD, PROCESSED_DIR, RESULTS_DIR, evaluate_by_fraud_type,
                    load_split, recall_at_fpr, threshold_at_fpr)

KIND = "transfer"
EASY = ["거래금액"]
SEED = 42
SPLITS = ["official", "customer", "time", "customer_time"]
CONDS = ["A", "B", "B''", "C", "D-ratio", "D-amt"]
# 고액 구간 안 ROC가 0.7~0.8 수준이라 오탐률 0.1%에서는 거의 모든 조건이 0에 가까움 → 1%와 10%로 비교
FPR_LEVELS = [("fpr1%", 0.01), ("fpr10%", 0.10)]
ADJ_TYPES = ["1_패턴변화", "2_신규수신처", "3_분할"]      # 보정에 쓰는 공통 유형
ADJ_REF_SPLIT = "official"                               # 이 분할의 유형 비율에 맞춘다

# 튜닝 확인용 설정 (dev에서 고르지 않음. 모든 조건에 똑같이 적용)
TUNE_CONFIGS = {
    "base":       dict(n_estimators=100,  learning_rate=0.10, num_leaves=31,  min_child_samples=20),
    "more_trees": dict(n_estimators=500,  learning_rate=0.05, num_leaves=31,  min_child_samples=20),
    "deep":       dict(n_estimators=500,  learning_rate=0.05, num_leaves=127, min_child_samples=20),
    "shallow":    dict(n_estimators=500,  learning_rate=0.05, num_leaves=15,  min_child_samples=50),
    "slow":       dict(n_estimators=1000, learning_rate=0.02, num_leaves=63,  min_child_samples=20),
}
TUNE_CONDS = ["A", "B''", "C", "D-amt", "D-ratio"]
TUNE_GAPS = [("C", "D-amt"), ("C", "D-ratio"), ("A", "B''")]   # (이력 없음, 이력 있음)
TYPE_NAMES = {"1": "패턴변화", "2": "신규수신처", "3": "분할", "4": "동시요청", "5": "입금후당일인출", "7": "심야대량"}


def load_transfer_cols() -> pd.DataFrame:
    df = pd.read_parquet(PROCESSED_DIR / f"{KIND}_raw.parquet", columns=["이상거래여부", "이상거래유형", "거래금액"])
    # 유형 코드는 2.0 같은 실수로 저장돼 있어서 "2" 같은 문자열로 바꾼다 (정상은 NaN)
    code = pd.to_numeric(df["이상거래유형"], errors="coerce").astype("Int64").astype("string")
    df["type"] = code.map(lambda k: f"{k}_{TYPE_NAMES.get(k, '?')}", na_action="ignore")
    df["type"] = df["type"].where(df["이상거래여부"] == 1)       # 정상 거래는 NaN
    return df


def overall_metrics(y, s) -> dict:
    return {
        "rows": len(y), "fraud": int(y.sum()),
        "pr_auc": float(average_precision_score(y, s)),
        "roc_auc": float(roc_auc_score(y, s)),
        **{f"recall@{name}": recall_at_fpr(y, s, fpr) for name, fpr in FPR_LEVELS},
    }


def type_rows(y, s, types, base: dict) -> list[dict]:
    """같은 점수에서 구간 안 오탐률 1%·10% 임곗값을 정하고, 이상거래를 유형 코드별로 나눠 재현율을 센다."""
    rows = []
    for name, fpr in FPR_LEVELS:
        rep = evaluate_by_fraud_type(y, s, types, threshold=threshold_at_fpr(y, s, fpr))
        for _, r in rep.iterrows():
            rows.append({**base, "threshold": name, "type": r["type"], "count": int(r["count"]),
                         "detected": int(r["detected"]), "recall": float(r["recall"])})
    return rows


def conditions(exp) -> list[tuple[str, tuple, list | None]]:
    from step1_shortcut import AMOUNT_DERIVED, AMOUNT_LEVEL
    hist_all = exp.hist_names
    hist_ratio = [h for h in hist_all if h not in AMOUNT_LEVEL]       # ①②
    hist_none = [h for h in hist_all if h not in AMOUNT_DERIVED]      # ①
    table = {
        "A": ((), None),
        "B": ((), hist_all),
        "B''": ((), hist_none),
        "C": (tuple(EASY), None),
        "D-ratio": (tuple(EASY), hist_ratio),
        "D-amt": (tuple(EASY), hist_none),
    }
    return [(n, *table[n]) for n in CONDS]


def model_inputs(split: str, sample_frac: float | None, df: pd.DataFrame):
    """Step1 준비 + Step1이 실제로 쓴 train/dev 행 위치에 맞춘 유형 코드·고액 마스크."""
    from step1_shortcut import Step1, stratified_subsample
    args = SimpleNamespace(split=split, stages=["m5"], seeds=[SEED], balanced=False,
                           sample_frac=sample_frac, easy=EASY, models=["LGBM"], topk=6,
                           ablation_model="LGBM", easy_single_ap=0.5, easy_drop=0.01)
    exp = Step1(KIND, args)
    tr = np.asarray(load_split(KIND, split, "train"))
    dv = np.asarray(load_split(KIND, split, "dev"))
    y = df["이상거래여부"].to_numpy()
    if sample_frac:                                   # Step1.__init__과 같은 방식으로 같은 행을 고름
        tr = stratified_subsample(tr, y, sample_frac, SEED)
        dv = stratified_subsample(dv, y, sample_frac, SEED + 1)
    if len(dv) != len(exp.ydv) or not np.array_equal(y[dv], exp.ydv):
        raise ValueError("dev 행 위치가 Step1과 맞지 않습니다.")
    hi = (df["거래금액"].to_numpy() >= HIGH_AMOUNT_THRESHOLD)
    types = df["type"].to_numpy(dtype=object)
    return exp, types[dv], hi[tr], hi[dv], dv


def run_split(exp, split: str, types_dv, hi_tr, hi_dv, dv) -> tuple[list, list, list]:
    ytr_all, ydv_all = exp.ytr, exp.ydv
    print(f"\n----- {split}: dev 중 거래금액 >= {HIGH_AMOUNT_THRESHOLD:,}원만 평가 -----")
    print(f"  [확인] train 이상거래 중 고액 비율 {hi_tr[ytr_all == 1].mean():.3f} / "
          f"dev 이상거래 중 고액 비율 {hi_dv[ydv_all == 1].mean():.3f}")
    ydv = ydv_all[hi_dv]
    print(f"  train 고액 {hi_tr.sum():,}행 (이상 {ytr_all[hi_tr].mean():.1%}) / "
          f"dev 고액 {hi_dv.sum():,}행 (이상 {ydv.mean():.1%}, 정상 {(ydv == 0).sum():,}건) "
          f"→ 무작위 수준 PR-AUC = {ydv.mean():.3f}")
    vc = pd.Series(types_dv[hi_dv]).value_counts().sort_index()
    print("  dev 고액 구간 유형별 건수:", ", ".join(f"{k} {v}" for k, v in vc.items()))

    full = (exp.Xtr, exp.ytr, exp.Htr, exp.Xdv, exp.ydv, exp.Hdv)
    train_sets = {
        "전체 학습": (full[0], full[1], full[2]),
        "고액만 학습": (full[0][hi_tr], full[1][hi_tr], full[2][hi_tr]),
    }
    overall, by_type, scores = [], [], []
    try:
        exp.Xdv, exp.ydv, exp.Hdv = full[3][hi_dv], ydv, full[5][hi_dv]     # 평가는 항상 dev 고액 구간
        for mode, (Xtr, ytr, Htr) in train_sets.items():
            exp.Xtr, exp.ytr, exp.Htr = Xtr, ytr, Htr
            for cond, removed, hist in conditions(exp):
                _, s, n_cols, sec = exp.fit_score("LGBM", removed, SEED, hist)
                m = overall_metrics(ydv, s)
                base = {"split": split, "train": mode, "cond": cond}
                overall.append({**base, **m, "n_cols": n_cols})
                by_type += type_rows(ydv, s, types_dv[hi_dv], base)
                scores.append(pd.DataFrame({**base, "row": dv[hi_dv], "y": ydv,
                                            "type": types_dv[hi_dv], "score": s}))
                print(f"  [{mode}] {cond:<8} PR-AUC={m['pr_auc']:.3f} ROC={m['roc_auc']:.3f} "
                      f"R@1%={m['recall@fpr1%']:.3f} R@10%={m['recall@fpr10%']:.3f} ({sec:.0f}s)")
    finally:
        exp.Xtr, exp.ytr, exp.Htr, exp.Xdv, exp.ydv, exp.Hdv = full
    return overall, by_type, scores


# ---------------------------------------------------------------------------
# 유형 구성 보정
# ---------------------------------------------------------------------------
def weighted_metrics(y, s, w) -> dict:
    """가중치를 넣은 PR-AUC, ROC, 오탐률 기준 재현율."""
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(y, s, sample_weight=w)
    out = {
        "pr_auc": float(average_precision_score(y, s, sample_weight=w)),
        "roc_auc": float(roc_auc_score(y, s, sample_weight=w)),
    }
    for name, target in FPR_LEVELS:
        ok = np.where(fpr <= target)[0]
        out[f"recall@{name}"] = float(tpr[ok[-1]]) if len(ok) else 0.0
    return out


def adjust_type_mix(sc: pd.DataFrame) -> pd.DataFrame:
    """저장된 거래별 점수로 유형 구성 보정 지표를 계산한다."""
    ref = sc[(sc["split"] == ADJ_REF_SPLIT) & (sc["y"] == 1)].drop_duplicates("row")
    ref_share = ref["type"].value_counts(normalize=True).reindex(ADJ_TYPES).fillna(0)
    ref_share = ref_share / ref_share.sum()
    rows = []
    for (split, train, cond), g in sc.groupby(["split", "train", "cond"], sort=False):
        y, s = g["y"].to_numpy(), g["score"].to_numpy()
        rows.append({"split": split, "train": train, "cond": cond, "version": "all",
                     "fraud": int(y.sum()), **weighted_metrics(y, s, None)})
        keep = (g["y"] == 0) | g["type"].isin(ADJ_TYPES)
        g = g[keep]
        y, s, t = g["y"].to_numpy(), g["score"].to_numpy(), g["type"].to_numpy()
        rows.append({"split": split, "train": train, "cond": cond, "version": "common",
                     "fraud": int(y.sum()), **weighted_metrics(y, s, None)})
        own_share = pd.Series(t[y == 1]).value_counts(normalize=True)
        ratio = (ref_share / own_share.reindex(ADJ_TYPES)).replace([np.inf], 0).fillna(0)
        w = np.where(y == 1, pd.Series(t).map(ratio).fillna(0).to_numpy(), 1.0)
        fw = w[y == 1]
        w[y == 1] = fw * (len(fw) / fw.sum())          # 이상거래 가중치 합 = 이상거래 수
        rows.append({"split": split, "train": train, "cond": cond, "version": "adjusted",
                     "fraud": int(y.sum()), **weighted_metrics(y, s, w)})
    return pd.DataFrame(rows)


def print_adjusted(adj: pd.DataFrame, sc: pd.DataFrame):
    share = (sc[sc["y"] == 1].drop_duplicates(["split", "row"])
             .groupby("split")["type"].value_counts(normalize=True).unstack(0))
    fmt = lambda v: f"{v:.3f}"
    with pd.option_context("display.width", 220, "display.max_columns", 40):
        print(f"\n===== 유형 구성 보정 (기준 분할 = {ADJ_REF_SPLIT}, 공통 유형 = {', '.join(ADJ_TYPES)}) =====")
        print("dev 고액 구간 이상거래 유형 비율:")
        print(share.to_string(float_format=fmt))
        for metric in ["roc_auc", "pr_auc", "recall@fpr10%", "recall@fpr1%"]:
            piv = adj.pivot_table(index=["train", "cond"], columns=["split", "version"], values=metric, sort=False)
            print(f"\n--- {metric} ---")
            print(piv.to_string(float_format=fmt))
        # 이력 효과 (C → D-amt, A → B'') 를 version별로
        for a, b in [("C", "D-amt"), ("A", "B''")]:
            x = adj.set_index(["train", "split", "version", "cond"])
            for metric in ["roc_auc", "recall@fpr10%"]:
                d = (x.xs(b, level="cond")[metric] - x.xs(a, level="cond")[metric]).unstack(["split", "version"])
                print(f"\n--- 이력 효과 {a} → {b} ({metric} 차이) ---")
                print(d.to_string(float_format=lambda v: f"{v:+.3f}"))


def run_tune_check(exp, split: str, hi_tr, hi_dv) -> list[dict]:
    """고액만 학습 → dev 고액 구간 평가를 설정 5개 × 조건별로 돌린다."""
    from sklearn.base import clone
    full = (exp.Xtr, exp.ytr, exp.Htr, exp.Xdv, exp.ydv, exp.Hdv)
    base_lgbm = exp.models["LGBM"]
    ydv = exp.ydv[hi_dv]
    print(f"\n----- 튜닝 확인: {split} (고액만 학습, dev 고액 {hi_dv.sum():,}행) -----")
    rows = []
    try:
        exp.Xtr, exp.ytr, exp.Htr = full[0][hi_tr], full[1][hi_tr], full[2][hi_tr]
        exp.Xdv, exp.ydv, exp.Hdv = full[3][hi_dv], ydv, full[5][hi_dv]
        conds = {c: (r, h) for c, r, h in conditions(exp)}
        for cfg_name, params in TUNE_CONFIGS.items():
            exp.models["LGBM"] = clone(base_lgbm).set_params(**params)
            for cond in TUNE_CONDS:
                removed, hist = conds[cond]
                _, s, _, sec = exp.fit_score("LGBM", removed, SEED, hist)
                m = overall_metrics(ydv, s)
                rows.append({"split": split, "config": cfg_name, "cond": cond, **m})
                print(f"  [{cfg_name:<10}] {cond:<8} ROC={m['roc_auc']:.3f} PR-AUC={m['pr_auc']:.3f} "
                      f"R@10%={m['recall@fpr10%']:.3f} ({sec:.0f}s)")
    finally:
        exp.models["LGBM"] = base_lgbm
        exp.Xtr, exp.ytr, exp.Htr, exp.Xdv, exp.ydv, exp.Hdv = full
    return rows


def print_tune_check(tab: pd.DataFrame):
    fmt = lambda v: f"{v:.3f}"
    order = list(TUNE_CONFIGS)
    with pd.option_context("display.width", 220, "display.max_columns", 40):
        for metric in ["roc_auc", "recall@fpr10%"]:
            piv = tab.pivot_table(index=["split", "config"], columns="cond", values=metric, sort=False)
            piv = piv[TUNE_CONDS]
            print(f"\n===== 튜닝 확인: {metric} (고액만 학습, dev 고액 구간) =====")
            print(piv.to_string(float_format=fmt))
            gaps = pd.DataFrame({f"{a} → {b}": piv[b] - piv[a] for a, b in TUNE_GAPS})
            print(f"\n--- 이력 효과 ({metric} 차이, 설정마다) ---")
            print(gaps.to_string(float_format=lambda v: f"{v:+.3f}"))
            summ = gaps.groupby(level="split", sort=False).agg(["min", "max"])
            print(f"\n--- 이력 효과 범위 (설정 5개 중 최소 / 최대) ---")
            print(summ.to_string(float_format=lambda v: f"{v:+.3f}"))


def parse_args():
    ap = argparse.ArgumentParser(description="이체 고액 구간 실험 + 유형별 재현율 (담당 B)")
    ap.add_argument("--splits", nargs="+", choices=SPLITS, default=["official", "customer_time"])
    ap.add_argument("--sample-frac", type=float, default=None,
                    help="빠른 확인용 표본 비율 (예: 0.05). 최종 숫자에는 쓰지 말 것")
    ap.add_argument("--adjust-only", action="store_true",
                    help="학습 없이, 저장된 거래별 점수로 유형 구성 보정만 다시 계산")
    ap.add_argument("--tune-check", action="store_true",
                    help="설정 5개로 이력 효과가 유지되는지 확인 (다른 결과 파일은 건드리지 않음)")
    return ap.parse_args()


def main():
    args = parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_transfer_cols()
    print(f"이체 {len(df):,}행, 이상거래 {int(df['이상거래여부'].sum()):,}건")
    if args.sample_frac:
        print(f"[sample] {args.sample_frac:.0%} 표본으로 실행 (최종 숫자에 쓰지 말 것)")
    if args.tune_check:
        rows = []
        for split in args.splits:
            t = time.time()
            exp, _, hi_tr, hi_dv, _ = model_inputs(split, args.sample_frac, df)
            print(f"  준비 {time.time() - t:.0f}s")
            rows += run_tune_check(exp, split, hi_tr, hi_dv)
            del exp
        tab = pd.DataFrame(rows)
        out = RESULTS_DIR / ("step1_transfer_tunecheck" + ("_sample" if args.sample_frac else "") + ".csv")
        tab.to_csv(out, index=False, encoding="utf-8-sig")
        print_tune_check(tab)
        print(f"\n저장: {out}")
        return
    name = "transfer_highamount" + ("_sample" if args.sample_frac else "")
    out_sc = RESULTS_DIR / f"step1_{name}_scores.csv"
    if args.adjust_only:
        if not out_sc.exists():
            raise SystemExit(f"{out_sc.name}이 없습니다. 먼저 --adjust-only 없이 실행하세요.")
        sc = pd.read_csv(out_sc, dtype={"type": "string"})
    else:
        overall, by_type, scores = [], [], []
        for split in args.splits:
            t = time.time()
            exp, types_dv, hi_tr, hi_dv, dv = model_inputs(split, args.sample_frac, df)
            print(f"  준비 {time.time() - t:.0f}s")
            ov, bt, sc_split = run_split(exp, split, types_dv, hi_tr, hi_dv, dv)
            overall += ov
            by_type += bt
            scores += sc_split
            del exp
        save_transfer(name, overall, by_type)
        sc = pd.concat(scores, ignore_index=True)
        sc.to_csv(out_sc, index=False, encoding="utf-8-sig")
        print(f"저장: {out_sc}")
    if ADJ_REF_SPLIT not in set(sc["split"]):
        print(f"[건너뜀] 유형 구성 보정에는 기준 분할 {ADJ_REF_SPLIT} 결과가 필요합니다.")
        return
    adj = adjust_type_mix(sc)
    out_adj = RESULTS_DIR / f"step1_{name}_adjusted.csv"
    adj.to_csv(out_adj, index=False, encoding="utf-8-sig")
    print_adjusted(adj, sc)
    print(f"\n저장: {out_adj}")


def save_transfer(name: str, overall: list, by_type: list):
    ov, bt = pd.DataFrame(overall), pd.DataFrame(by_type)
    out_ov, out_bt = RESULTS_DIR / f"step1_{name}.csv", RESULTS_DIR / f"step1_{name}_type.csv"
    ov.to_csv(out_ov, index=False, encoding="utf-8-sig")
    bt.to_csv(out_bt, index=False, encoding="utf-8-sig")
    fmt = lambda v: f"{v:.3f}"
    with pd.option_context("display.width", 220, "display.max_columns", 40):
        print("\n===== 고액 구간 전체 지표 =====")
        print(ov.to_string(index=False, float_format=fmt))
        for thr in [n for n, _ in FPR_LEVELS]:
            sub = bt[bt["threshold"] == thr]
            if sub.empty:
                continue
            piv = sub.pivot_table(index=["split", "train", "cond"], columns="type", values="recall", sort=False)
            piv = piv[sorted(piv.columns)]
            cnt = sub.groupby(["split", "type"])["count"].max().unstack(0).fillna(0).astype(int)
            print(f"\n===== 유형별 재현율 (고액 구간 안 임곗값 = 오탐률 {thr[3:]}) =====")
            print(piv.to_string(float_format=fmt))
        print("\n===== dev 고액 구간 유형별 건수 (건수가 작으면 재현율은 참고만) =====")
        print(cnt.to_string())
    print(f"\n저장: {out_ov}\n저장: {out_bt}")


if __name__ == "__main__":
    main()
