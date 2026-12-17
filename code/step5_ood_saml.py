"""
OOD 검증 (SAML-D): AI-Hub와 같은 절차로 '기본 vs 기본 + 이력 8개'를 다시 비교 — 담당: D

절차 (AI-Hub 최종 프로토콜과 맞춤, SAML-D에서는 아무것도 고르지 않음)
  분할   : common.split_by_customer_and_time (보내는 계좌 기준, 처음 보는 계좌의 미래 거래만 평가)
           고를 것이 없으므로 test 전체로 한 번 평가
  모델   : AI-Hub customer_time 튜닝 최고 설정을 그대로 사용 (SAML-D에서는 튜닝하지 않음)
           LGBM = common.get_tuning_lgbm() + step4_tune.py와 같은 고정값 + 최고 설정 (base 74번, hist8 50번). 범주·결측 그대로
           RF   = common.get_tuning_rf() + 최고 설정 (base 34번, hist8 53번). 결측 -1, 범주 원핫
  조건   : base  = SAML-D 기본 피처, 금액 제외
           hist8 = base + 이력 8개 (팀 함수로 계산, processed/saml_hist8_features.parquet)
           +금액 = 위 두 조건에 Amount 추가 (참고용, RF 설정은 짝 조건 것 사용)
  고액 필터 없음 : SAML-D에는 200만 원 같은 금액 경계가 없음
  제외   : Laundering_type(정답 누출), 계좌 번호, 날짜(시간 분할 기준)
  부트스트랩: step4_bootstrap.py와 같은 방식 (짝지은 비교, 2,000회, 거래 단위 + 계좌 단위, PR·ROC)
             test가 커서 sklearn 대신 '뽑힌 횟수 = 가중치'로 계산 (실행 때 sklearn 값과 일치 확인)

준비: SAML-D.csv(Kaggle "SAML-D")를 ood/ 에 둔다. 이력 파일이 없으면 처음 실행 때 만든다 (약 4분)

실행 (code/ 에서):
  python step5_ood_saml.py                 # 학습 + 평가 + 부트스트랩 (RF 포함 약 45분)
  python step5_ood_saml.py --models LGBM   # LGBM만 다시 학습 (저장된 RF 예측은 유지) + 부트스트랩
  python step5_ood_saml.py --boot-only     # 저장된 예측으로 부트스트랩만
산출물: processed/saml_hist8_features.parquet, processed/ood_saml_pred.parquet (거래별 예측, 깃 제외)
        results/ood_saml_{metrics,type,boot}.csv
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from common import (PROCESSED_DIR, PROJECT_ROOT, RESULTS_DIR, SEED, get_tuning_lgbm, get_tuning_rf,
                    split_by_customer_and_time)
from features import make_sender_features, make_sender_features_v2

CSV = PROJECT_ROOT / "ood" / "SAML-D.csv"
HIST_FILE = PROCESSED_DIR / "saml_hist8_features.parquet"
PRED_FILE = PROCESSED_DIR / "ood_saml_pred.parquet"
OUT = RESULTS_DIR
HIST8 = ["snd_count_7d", "snd_n_past", "snd_time_since_last", "snd_is_new_receiver",
         "snd_hour_dev", "snd_count_ratio_7d_30d", "snd_avg_amount_7d", "snd_std_amount_30d"]
CAT = ["Payment_type", "Payment_currency", "Received_currency", "Sender_bank_location", "Receiver_bank_location"]
NUM = ["hour", "day_of_week", "cross_border", "cross_currency"]
CONDS = {"base": [], "hist8": HIST8, "base+금액": ["Amount"], "hist8+금액": HIST8 + ["Amount"]}
# AI-Hub customer_time 튜닝 최고 설정 (results/tune_{lgbm,rf}_{base,hist8}_customer_time_dev.csv의 best_params)
LGBM_BEST = {"base": dict(num_leaves=31, max_depth=10, n_estimators=200, learning_rate=0.05,      # 74번 (B)
                          min_child_samples=5, subsample=0.7, colsample_bytree=0.9, reg_alpha=0.1, reg_lambda=0.1),
             "hist8": dict(num_leaves=63, max_depth=-1, n_estimators=100, learning_rate=0.1,      # 50번 (채윤)
                           min_child_samples=10, subsample=0.9, colsample_bytree=1.0, reg_alpha=0, reg_lambda=1.0)}
RF_BEST = {"base": dict(max_depth=30, max_features=0.5, min_samples_leaf=20, min_samples_split=20),
           "hist8": dict(max_depth=30, max_features=0.7, min_samples_leaf=10, min_samples_split=20)}
FPRS = [(0.10, "r@fpr10%"), (0.01, "r@fpr1%"), (0.001, "r@fpr0.1%")]
# SAML-D 유형 → AI-Hub 이체 유형 (대략적 대응, 나머지는 '기타')
AIHUB = {"Behavioural_Change_1": "1 패턴변화", "Behavioural_Change_2": "1 패턴변화",
         "Fan_Out": "2 신규수신처", "Layered_Fan_Out": "2 신규수신처",
         "Structuring": "3 분할", "Smurfing": "3 분할",
         "Deposit-Send": "5 입금후인출", "Cash_Withdrawal": "5 입금후인출"}
PAIRS = [("base", "hist8"), ("base+금액", "hist8+금액"), ("hist8", "hist8+금액")]
N_BOOT = 2000
N_JOBS = 32


# ---------------------------------------------------------------------------
# 데이터
# ---------------------------------------------------------------------------
def build_hist8(df: pd.DataFrame) -> pd.DataFrame:
    """팀 이력 함수를 그대로 적용. 이체와 같은 규칙(같은 시각은 과거 아님)이라 order=0."""
    c = pd.DataFrame({"sender": df["Sender_account"].astype(str), "receiver": df["Receiver_account"].astype(str),
                      "time": df["time"], "amount": df["Amount"].astype(float), "order": 0})
    f1, f2 = make_sender_features(c), make_sender_features_v2(c)
    H = pd.concat([f1, f2[[x for x in f2.columns if x not in f1.columns]]], axis=1)[HIST8]
    HIST_FILE.parent.mkdir(parents=True, exist_ok=True)
    H.to_parquet(HIST_FILE)
    print(f"[이력] {HIST_FILE.name} 생성", flush=True)
    return H


def load(csv: Path) -> pd.DataFrame:
    df = pd.read_csv(csv)
    df["time"] = pd.to_datetime(df["Date"] + " " + df["Time"])
    df["hour"], df["day_of_week"] = df["time"].dt.hour, df["time"].dt.dayofweek
    df["cross_border"] = (df["Sender_bank_location"] != df["Receiver_bank_location"]).astype(int)
    df["cross_currency"] = (df["Payment_currency"] != df["Received_currency"]).astype(int)
    for c in CAT:
        df[c] = df[c].astype("category")
    H = pd.read_parquet(HIST_FILE) if HIST_FILE.exists() else build_hist8(df)
    assert len(H) == len(df), "이력 파일 행 수가 SAML-D와 다름"
    return pd.concat([df, H], axis=1)


def fit_predict(model, cond, df, tr, te, y):
    """LGBM: 범주형 그대로 + NaN 그대로 / RF: 범주 원핫 + NaN -1."""
    cols = CAT + NUM + CONDS[cond]
    key = cond.replace("+금액", "")                       # +금액 조건은 짝 조건의 설정 사용
    if model == "LGBM":
        if LGBM_BEST[key] is None:
            raise SystemExit(f"LGBM {key} 튜닝 최고 설정이 아직 없습니다 (LGBM_BEST 채우기).")
        m = get_tuning_lgbm(deterministic=True, force_col_wise=True, subsample_freq=1, n_jobs=N_JOBS,
                            **LGBM_BEST[key])
        return m.fit(df.loc[tr, cols], y[tr]).predict_proba(df.loc[te, cols])[:, 1]
    X = pd.get_dummies(df[cols], columns=CAT, dtype=np.float32).astype(np.float32).fillna(-1)
    m = get_tuning_rf(n_jobs=N_JOBS, **RF_BEST[key])
    return m.fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]


# ---------------------------------------------------------------------------
# 지표
# ---------------------------------------------------------------------------
def thr_at_fpr(neg, fpr):
    s = np.sort(neg)[::-1]
    return s[min(int(np.floor(fpr * len(s))), len(s) - 1)]     # score > thr → 오탐률 ≤ fpr


def metrics(y, p):
    out = {"pr_auc": average_precision_score(y, p), "roc_auc": roc_auc_score(y, p), "base_rate": y.mean()}
    for f, nm in FPRS:
        out[nm] = float((p[y == 1] > thr_at_fpr(p[y == 0], f)).mean())
    return out


class Ranked:
    """점수를 한 번만 정렬해 두고, 거래별 가중치(복원추출에서 뽑힌 횟수)로 PR-AUC·ROC-AUC를 계산."""

    def __init__(self, y, s):
        o = np.argsort(-s, kind="mergesort")
        self.o, self.y = o, y[o].astype(float)
        self.cut = np.r_[np.flatnonzero(np.diff(s[o])), len(s) - 1]   # 같은 점수 묶음의 끝 위치

    def __call__(self, w):
        w = w[self.o]
        tp, fp = np.cumsum(w * self.y)[self.cut], np.cumsum(w * (1 - self.y))[self.cut]
        rec, fpr = tp / tp[-1], fp / fp[-1]
        prec = tp / np.maximum(tp + fp, 1e-12)
        pr = float(np.sum(np.diff(np.r_[0, rec]) * prec))            # sklearn average_precision과 같은 식
        roc = float(np.trapz(np.r_[0, rec], np.r_[0, fpr]))
        return pr, roc


def bootstrap(y, acct, P, pairs, n_boot, seed):
    """step4_bootstrap.py와 같은 방식: 짝지은 비교, 거래 단위·계좌 단위, 95% 구간 = 2.5·97.5% 분위수."""
    R = {k: Ranked(y, s) for k, s in P.items()}
    for k, r in R.items():                                          # sklearn 값과 일치 확인
        pr, roc = r(np.ones(len(y)))
        assert np.isclose(pr, average_precision_score(y, P[k])) and np.isclose(roc, roc_auc_score(y, P[k])), k
    codes, n_acct = pd.factorize(acct)[0], acct.nunique() if hasattr(acct, "nunique") else len(np.unique(acct))
    rows = []
    for unit in ["row", "account"]:
        rng = np.random.default_rng(seed)
        D = {(a, b): [] for a, b in pairs}
        for _ in range(n_boot):
            if unit == "row":
                w = np.bincount(rng.integers(0, len(y), len(y)), minlength=len(y)).astype(float)
            else:
                w = np.bincount(rng.integers(0, n_acct, n_acct), minlength=n_acct)[codes].astype(float)
            if w[y == 1].sum() == 0 or w[y == 0].sum() == 0:          # 한쪽 클래스만 뽑히면 건너뜀
                continue
            v = {k: R[k](w) for k in {c for p in pairs for c in p}}
            for a, b in pairs:
                D[(a, b)].append((v[b][0] - v[a][0], v[b][1] - v[a][1]))
        for (a, b), d in D.items():
            d = np.array(d)
            for j, m in enumerate(["pr_auc", "roc_auc"]):
                rows.append({"from": a, "to": b, "metric": m, "unit": unit, "n_valid": len(d),
                             "ci_low": np.percentile(d[:, j], 2.5), "ci_high": np.percentile(d[:, j], 97.5),
                             "share_le0": float((d[:, j] <= 0).mean())})
    out = pd.DataFrame(rows).pivot_table(index=["from", "to", "metric"], columns="unit",
                                         values=["ci_low", "ci_high", "share_le0", "n_valid"], sort=False)
    out.columns = [f"{u}_{v}" for v, u in out.columns]
    out = out.reset_index()
    fn = {"pr_auc": average_precision_score, "roc_auc": roc_auc_score}
    out.insert(3, "a", [fn[m](y, P[a]) for a, m in zip(out["from"], out["metric"])])
    out.insert(4, "b", [fn[m](y, P[b]) for b, m in zip(out["to"], out["metric"])])
    out.insert(5, "diff", out["b"] - out["a"])
    return out


# ---------------------------------------------------------------------------
# 실행
# ---------------------------------------------------------------------------
def train_and_predict(a) -> pd.DataFrame:
    t0 = time.time()
    df = load(a.csv)
    y = df["Is_laundering"].to_numpy()
    tr, te = split_by_customer_and_time(df, "Sender_account", "time", seed=SEED)
    tr, te = np.asarray(tr), np.asarray(te)
    print(f"[data] {len(df):,}행 ({time.time() - t0:.0f}s) | train {len(tr):,} (의심 {y[tr].mean():.4%}) | "
          f"test {len(te):,} (의심 {y[te].sum():,}건, {y[te].mean():.4%})", flush=True)
    pred = pd.DataFrame({"row": te, "account": df["Sender_account"].astype(str).to_numpy()[te], "y": y[te],
                         "type": df["Laundering_type"].map(AIHUB).fillna("기타").to_numpy()[te]})
    if PRED_FILE.exists():                                # 이번에 안 돌리는 모델의 예측은 그대로 유지
        old = pd.read_parquet(PRED_FILE)
        if np.array_equal(old["row"].to_numpy(), te):
            keep = [c for c in old.columns if "|" in c and c.split("|")[0] not in a.models]
            pred[keep] = old[keep].to_numpy()
    for model in a.models:
        for cond in CONDS:
            t1 = time.time()
            pred[f"{model}|{cond}"] = fit_predict(model, cond, df, tr, te, y)
            print(f"  {model:4s} {cond:10s} 학습·예측 {time.time() - t1:.0f}s", flush=True)
    PRED_FILE.parent.mkdir(parents=True, exist_ok=True)
    pred.to_parquet(PRED_FILE)
    print(f"  예측 저장: {PRED_FILE.name}", flush=True)
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=CSV)
    ap.add_argument("--models", nargs="+", default=["LGBM", "RF"], choices=["LGBM", "RF"])
    ap.add_argument("--boot-only", action="store_true", help="저장된 예측(processed/ood_saml_pred.parquet)으로 평가만")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    a = ap.parse_args()
    t0 = time.time()
    pred = pd.read_parquet(PRED_FILE) if a.boot_only else train_and_predict(a)
    yte, typ = pred["y"].to_numpy(), pred["type"].to_numpy()
    models = [m for m in ["LGBM", "RF"] if f"{m}|base" in pred]       # 저장된 모델 모두 평가

    rows, type_rows, boots = [], [], []
    for model in models:
        P = {c: pred[f"{model}|{c}"].to_numpy() for c in CONDS}
        for cond, p in P.items():
            r = {"model": model, "cond": cond, **metrics(yte, p)}
            rows.append(r)
            print(f"  {model:4s} {cond:10s} PR {r['pr_auc']:.4f} ROC {r['roc_auc']:.4f} R@10% {r['r@fpr10%']:.3f} "
                  f"R@1% {r['r@fpr1%']:.3f} R@0.1% {r['r@fpr0.1%']:.3f}", flush=True)
            thr = thr_at_fpr(p[yte == 0], 0.01)                       # 유형별 재현율 (오탐률 1%)
            for t in sorted(set(typ[yte == 1])):
                k = (yte == 1) & (typ == t)
                type_rows.append({"model": model, "cond": cond, "type": t, "n": int(k.sum()),
                                  "recall@fpr1%": float((p[k] > thr).mean())})
        t1 = time.time()
        b = bootstrap(yte, pred["account"], P, PAIRS, a.n_boot, SEED)
        b.insert(0, "model", model)
        boots.append(b)
        print(f"  {model} 부트스트랩 {a.n_boot:,}회 × 2단위 ({time.time() - t1:.0f}s)", flush=True)

    OUT.mkdir(exist_ok=True)
    res, tt, bt = pd.DataFrame(rows), pd.DataFrame(type_rows), pd.concat(boots, ignore_index=True)
    res.to_csv(OUT / "ood_saml_metrics.csv", index=False, encoding="utf-8-sig")
    tt.to_csv(OUT / "ood_saml_type.csv", index=False, encoding="utf-8-sig")
    bt.to_csv(OUT / "ood_saml_boot.csv", index=False, encoding="utf-8-sig")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print("\n== 전체\n" + res.round(4).to_string(index=False))
        piv = tt.pivot_table(index="type", columns=["model", "cond"], values="recall@fpr1%", sort=False)
        piv[("건수", "n")] = tt.groupby("type")["n"].first()
        print("\n== 유형별 재현율 (오탐률 1%)\n" + piv.round(3).to_string())
        print(f"\n== 차이 95% 구간 (부트스트랩 {a.n_boot:,}회, 거래 단위 / 계좌 단위)\n" + bt.round(4).to_string(index=False))
    print(f"\n저장: {OUT / 'ood_saml_*.csv'} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
