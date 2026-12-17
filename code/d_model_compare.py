"""
최종 프로토콜에서 후보 모델 비교 (이체 고액 구간) — 담당: D

프로토콜 (tune_highamount.py와 같음, 11/25 팀 결정)
  데이터   : 이체, 거래금액 >= 200만 원 거래만 학습·평가 (피처는 전체 거래로 먼저 계산)
  조건     : base  = 이체 기본 피처에서 거래금액만 제외, 이력 없음
             hist8 = base + 보내는 쪽 이력 8개 (C의 선별 9개에서 snd_amount_ratio 제외)
  평가 1   : 고객 단위 5-fold CV — customer_time train 고액 구간 안에서 common.get_group_kfold()
             (그룹 = 출금계좌, 모든 모델·조건이 같은 폴드). 팀 튜닝의 선택 기준과 같은 지표(고액 PR-AUC)
  평가 2   : train 고액 전체로 학습 → dev 고액 구간 (official, customer_time). holdout은 열지 않음
  지표     : PR-AUC(기준선 = dev 이상 비율), ROC-AUC, 구간 내 오탐률 10%·1% 재현율, 유형별 재현율(오탐률 10%)
  유의성   : dev에서 LGBM 대비 PR-AUC 차이 paired bootstrap 500회

모델 (튜닝 없음 — 팀 고정 설정 또는 기본값. LGBM·RF 튜닝은 tune_highamount.py 담당)
  LR       : common.get_baseline_models()["LR"]. 이력 피처는 결측 -1 후 train 기준 표준화
  DT_shallow, DT_full : common.get_baseline_models()
  RF       : common.get_tuning_rf() (팀 고정: 300그루, class_weight=balanced)
  LGBM     : common.get_tuning_lgbm() (팀 고정: max_delta_step=1) + deterministic, force_col_wise
  CatBoost : 기본값 (iterations=1000), random_seed
  결측     : LGBM·CatBoost는 NaN 그대로, 나머지는 -1 (step1_shortcut.py·tune_highamount.py와 같음)
  seed     : 무작위성이 있는 RF·CatBoost는 seed 3개(42, 0, 1) 평균과 표준편차

실행 (code/ 에서):
    python d_model_compare.py
    python d_model_compare.py --models LGBM RF --skip-cv

산출물 (프로젝트 results/):
    d_model_compare_cv.csv        모델 × 조건 × 폴드 PR-AUC
    d_model_compare_dev.csv       모델 × 조건 × 분할 × seed 지표
    d_model_compare_dev_type.csv  유형별 재현율 (오탐률 10%)
    d_model_compare_boot.csv      LGBM 대비 PR-AUC 차이 (paired bootstrap)
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import clone
from sklearn.metrics import average_precision_score, roc_auc_score

from common import (HIGH_AMOUNT_THRESHOLD, PROCESSED_DIR, RESULTS_DIR, SEED, get_baseline_models, get_group_kfold,
                    get_tuning_lgbm, get_tuning_rf, load_split)
from step2_split import prepare_features

OUT = RESULTS_DIR
KIND = "transfer"
EASY = "거래금액"
GROUP_COL = "출금계좌일련번호"
HIST8 = [
    "snd_count_7d", "snd_n_past", "snd_time_since_last", "snd_is_new_receiver",   # ① 금액 무관
    "snd_hour_dev", "snd_count_ratio_7d_30d",                                       # C의 새 피처
    "snd_avg_amount_7d", "snd_std_amount_30d",                                      # ③ 과거 금액
]
CONDS = {"base": [], "hist8": HIST8}
SEEDS = [42, 0, 1]
STOCHASTIC = {"RF", "CatBoost"}
NAN_OK = {"LGBM", "CatBoost"}
N_BOOT = 500
FPRS = [(0.10, "r@fpr10"), (0.01, "r@fpr1")]


def make_model(name: str, seed: int, n_jobs: int):
    base = get_baseline_models()
    if name in ("LR", "DT_shallow", "DT_full"):
        m = clone(base[name])
        return m.set_params(n_jobs=n_jobs) if name == "LR" else m
    if name == "RF":
        return get_tuning_rf(random_state=seed, n_jobs=n_jobs)
    if name == "LGBM":
        return get_tuning_lgbm(deterministic=True, force_col_wise=True, n_jobs=n_jobs)
    if name == "CatBoost":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(random_seed=seed, verbose=0, thread_count=n_jobs, allow_writing_files=False)
    raise ValueError(name)


def thr_at_fpr(score_normal, fpr):
    s = np.sort(score_normal)[::-1]
    return s[min(int(np.floor(fpr * len(s))), len(s) - 1)]       # score > thr → FPR ≤ fpr


def metrics(y, p, typ=None):
    out = {"pr_auc": average_precision_score(y, p), "roc_auc": roc_auc_score(y, p), "base_rate": y.mean()}
    for f, nm in FPRS:
        thr = thr_at_fpr(p[y == 0], f)
        out[nm] = float((p[y == 1] > thr).mean())
        if typ is not None and nm == "r@fpr10":
            for t in sorted(set(typ[y == 1])):
                m = (y == 1) & (typ == t)
                out[f"{nm}_type{t}"] = float((p[m] > thr).mean())
                out[f"n_type{t}"] = int(m.sum())
    return out


class Data:
    def __init__(self):
        raw = pd.read_parquet(PROCESSED_DIR / f"{KIND}_raw.parquet")
        X, self.y, names = prepare_features(raw, KIND)
        keep = [j for j, n in enumerate(names) if n != EASY]          # 거래금액만 제외 (숫자 열 1개)
        assert len(keep) == len(names) - 1, "거래금액 열을 찾지 못함"
        self.Xb = X.tocsr()[:, keep]
        hist = pd.concat([pd.read_parquet(PROCESSED_DIR / f"{KIND}_snd_features.parquet"),
                          pd.read_parquet(PROCESSED_DIR / f"{KIND}_snd_extra.parquet")], axis=1)
        assert len(hist) == len(raw)
        self.H = hist[HIST8].to_numpy(np.float64)
        self.hi = raw[EASY].to_numpy() >= HIGH_AMOUNT_THRESHOLD
        self.group = raw[GROUP_COL].astype(str).to_numpy()
        t = raw["이상거래유형"].astype("string").str.replace(r"\.0$", "", regex=True).fillna("정상")
        t[raw["이상거래여부"] == 0] = "정상"
        self.typ = t.to_numpy()
        print(f"[data] {len(raw):,}행, 기본 피처 {self.Xb.shape[1]}열 (거래금액 제외), 고액 {self.hi.sum():,}행", flush=True)

    def rows(self, split, which):
        r = np.asarray(load_split(KIND, split, which))
        return r[self.hi[r]]

    def matrices(self, model, cond, tr, ev):
        """학습·평가 행렬. 이력 결측은 LGBM·CatBoost NaN, 나머지 -1. LR은 이력 열을 train 기준 표준화."""
        Xtr, Xev = self.Xb[tr], self.Xb[ev]
        cols = CONDS[cond]
        if cols:
            Htr, Hev = self.H[tr].copy(), self.H[ev].copy()
            if model not in NAN_OK:
                Htr, Hev = np.nan_to_num(Htr, nan=-1.0), np.nan_to_num(Hev, nan=-1.0)
            if model == "LR":
                mu, sd = Htr.mean(0), Htr.std(0)
                sd[sd == 0] = 1
                Htr, Hev = (Htr - mu) / sd, (Hev - mu) / sd
            Xtr = sparse.hstack([Xtr, sparse.csr_matrix(Htr)], format="csr")
            Xev = sparse.hstack([Xev, sparse.csr_matrix(Hev)], format="csr")
        if model == "CatBoost":
            return Xtr.toarray(), Xev.toarray()
        return Xtr, Xev


def fit_predict(D, model, cond, tr, ev, seed, n_jobs):
    Xtr, Xev = D.matrices(model, cond, tr, ev)
    m = make_model(model, seed, n_jobs).fit(Xtr, D.y[tr])
    return m.predict_proba(Xev)[:, 1]


def boot_diff(y, pa, pb, rng):
    d = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            d.append(average_precision_score(y[i], pb[i]) - average_precision_score(y[i], pa[i]))
    return np.mean(d), *np.percentile(d, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["LR", "DT_shallow", "DT_full", "RF", "LGBM", "CatBoost"])
    ap.add_argument("--splits", nargs="+", default=["official", "customer_time"])
    ap.add_argument("--cv-split", default="customer_time")
    ap.add_argument("--skip-cv", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=32)
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    D = Data()
    seeds_of = lambda m: SEEDS if m in STOCHASTIC else [SEED]

    # ---------- 평가 1: 고객 단위 5-fold CV (customer_time train 고액) ----------
    if not a.skip_cv:
        tr = D.rows(a.cv_split, "train")
        folds = get_group_kfold(pd.DataFrame({GROUP_COL: D.group[tr]}), customer_col=GROUP_COL)
        cv_rows = []
        for model in a.models:
            for cond in CONDS:
                t0 = time.time()
                sc = [average_precision_score(D.y[tr[b]], fit_predict(D, model, cond, tr[f], tr[b], SEED, a.n_jobs))
                      for f, b in folds]
                cv_rows += [{"model": model, "cond": cond, "fold": k, "pr_auc": s} for k, s in enumerate(sc)]
                print(f"[CV {a.cv_split}] {model:10s} {cond:5s} PR-AUC {np.mean(sc):.4f} ± {np.std(sc):.4f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
                pd.DataFrame(cv_rows).to_csv(OUT / "d_model_compare_cv.csv", index=False, encoding="utf-8-sig")

    # ---------- 평가 2: train 고액 → dev 고액 ----------
    dev_rows, type_rows, boot_rows = [], [], []
    rng = np.random.default_rng(SEED)
    for split in a.splits:
        tr, dv = D.rows(split, "train"), D.rows(split, "dev")
        ydv, tdv = D.y[dv], D.typ[dv]
        print(f"\n== dev {split}: train 고액 {len(tr):,} / dev 고액 {len(dv):,} (이상 {ydv.mean():.1%})", flush=True)
        preds = {}
        for model in a.models:
            for cond in CONDS:
                ps = []
                for s in seeds_of(model):
                    t0 = time.time()
                    p = fit_predict(D, model, cond, tr, dv, s, a.n_jobs)
                    ps.append(p)
                    m = metrics(ydv, p, tdv)
                    dev_rows.append({"split": split, "model": model, "cond": cond, "seed": s,
                                     **{k: v for k, v in m.items() if not k.startswith(("r@fpr10_type", "n_type"))},
                                     "sec": round(time.time() - t0, 1)})
                    type_rows += [{"split": split, "model": model, "cond": cond, "seed": s,
                                   "type": k.split("type")[1], "n": m[f"n_type{k.split('type')[1]}"], "recall": v}
                                  for k, v in m.items() if k.startswith("r@fpr10_type")]
                preds[(model, cond)] = np.mean(ps, axis=0)
                prs = [average_precision_score(ydv, p) for p in ps]
                last = dev_rows[-1]
                print(f"  {model:10s} {cond:5s} PR-AUC {np.mean(prs):.4f}"
                      + (f" ± {np.std(prs):.4f}" if len(prs) > 1 else "")
                      + f"  ROC {last['roc_auc']:.4f}  R@10% {last['r@fpr10']:.3f}  R@1% {last['r@fpr1']:.3f}", flush=True)
        if "LGBM" in a.models:
            for model in a.models:
                if model == "LGBM":
                    continue
                for cond in CONDS:
                    mean, lo, hi = boot_diff(ydv, preds[("LGBM", cond)], preds[(model, cond)], rng)
                    boot_rows.append({"split": split, "cond": cond, "model": model, "vs": "LGBM",
                                      "diff_mean": mean, "ci_lo": lo, "ci_hi": hi})
            for model in a.models:                          # 조건 효과 (base → hist8)
                mean, lo, hi = boot_diff(ydv, preds[(model, "base")], preds[(model, "hist8")], rng)
                boot_rows.append({"split": split, "cond": "hist8-base", "model": model, "vs": "base",
                                  "diff_mean": mean, "ci_lo": lo, "ci_hi": hi})
        pd.DataFrame(dev_rows).to_csv(OUT / "d_model_compare_dev.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(type_rows).to_csv(OUT / "d_model_compare_dev_type.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(boot_rows).to_csv(OUT / "d_model_compare_boot.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(boot_rows).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
