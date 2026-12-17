"""
SAML-D 이력 효과의 생성 신호 통제 실험 — 담당: D

step5_ood_saml_rulecheck.py에서 값 하나로 결정되는 규칙은 없었지만, SAML-D 생성기가 자금세탁 계좌를
"새 수신처로 보내고, 활동량이 적게" 만들어 이력에 유리하였다. 오른 성능이 이력 피처 자체의 효과인지 확인한다.

  A. 계좌 안 판별 : 자금세탁이 있는 test 계좌만 모아, 같은 계좌 안에서 자금세탁 거래와 정상 거래를
                    base·hist8 점수가 얼마나 가르는지 (계좌별 ROC-AUC 평균, 계좌 단위 부트스트랩)
                    → 계좌 집단 차이를 지운 상태의 판별력. 저장된 예측(ood_saml_pred.parquet) 사용, 재학습 없음
  B. 새 수신처 구간 : 가장 강한 생성 신호(snd_is_new_receiver = 1)만 남겨 학습·평가 (AI-Hub 고액 구간과 같은 논리)
                    base vs hist7(hist8에서 snd_is_new_receiver 제외), 설정은 AI-Hub 최고 설정 그대로
SAML-D에서 고르는 것은 없음.

실행 (code/ 에서): python step5_ood_saml_control.py      # 약 15분
산출물: results/ood_saml_control_{within,segment,segment_boot}.csv
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import RESULTS_DIR, SEED, get_tuning_lgbm, get_tuning_rf, split_by_customer_and_time
from step5_ood_saml import CAT, CSV, HIST8, LGBM_BEST, NUM, PRED_FILE, RF_BEST, bootstrap, load, metrics

N_JOBS = 32
N_BOOT = 2000
HIST7 = [h for h in HIST8 if h != "snd_is_new_receiver"]


# ---------------------------------------------------------------------------
# A. 계좌 안 판별
# ---------------------------------------------------------------------------
def within_account():
    pred = pd.read_parquet(PRED_FILE)
    g = pred.groupby("account")["y"].agg(["size", "sum"])
    acc = g[(g["sum"] > 0) & (g["sum"] < g["size"])].index           # 자금세탁·정상 거래가 모두 있는 계좌
    sub = pred[pred["account"].isin(acc)]
    print(f"[A] test 계좌 중 자금세탁·정상 모두 있는 계좌 {len(acc)}개, 거래 {len(sub):,}건 "
          f"(자금세탁 {int(sub['y'].sum())}건 = test 자금세탁의 {sub['y'].sum() / pred['y'].sum():.0%})", flush=True)
    rows, per = [], {}
    for model in ["LGBM", "RF"]:
        for cond in ["base", "hist8"]:
            col = f"{model}|{cond}"
            per[col] = sub.groupby("account").apply(lambda d: roc_auc_score(d["y"], d[col])).to_numpy()
    rng = np.random.default_rng(SEED)
    n = len(acc)
    idx = [rng.integers(0, n, n) for _ in range(N_BOOT)]
    for model in ["LGBM", "RF"]:
        a, b = per[f"{model}|base"], per[f"{model}|hist8"]
        d = np.array([b[i].mean() - a[i].mean() for i in idx])
        rows.append({"model": model, "n_accounts": n, "base_mean_auc": a.mean(), "hist8_mean_auc": b.mean(),
                     "diff": b.mean() - a.mean(), "ci_low": np.percentile(d, 2.5), "ci_high": np.percentile(d, 97.5),
                     "share_le0": float((d <= 0).mean()),
                     "base_pooled_auc": roc_auc_score(sub["y"], sub[f"{model}|base"]),
                     "hist8_pooled_auc": roc_auc_score(sub["y"], sub[f"{model}|hist8"])})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# B. 새 수신처 구간
# ---------------------------------------------------------------------------
def fit_predict(model, cols, key, df, tr, te, y):
    if model == "LGBM":
        m = get_tuning_lgbm(deterministic=True, force_col_wise=True, subsample_freq=1, n_jobs=N_JOBS, **LGBM_BEST[key])
        return m.fit(df.loc[tr, cols], y[tr]).predict_proba(df.loc[te, cols])[:, 1]
    X = pd.get_dummies(df[cols], columns=CAT, dtype=np.float32).astype(np.float32).fillna(-1)
    m = get_tuning_rf(n_jobs=N_JOBS, **RF_BEST[key])
    return m.fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]


def segment():
    t0 = time.time()
    df = load(CSV)
    y = df["Is_laundering"].to_numpy()
    tr, te = split_by_customer_and_time(df, "Sender_account", "time", seed=SEED)
    seg = df["snd_is_new_receiver"].to_numpy() == 1
    tr = np.asarray(tr)[seg[np.asarray(tr)]]
    te = np.asarray(te)[seg[np.asarray(te)]]
    print(f"[B] 새 수신처 구간: train {len(tr):,} (자금세탁 {y[tr].mean():.3%}) / test {len(te):,} "
          f"(자금세탁 {int(y[te].sum())}건, {y[te].mean():.3%}) ({time.time() - t0:.0f}s)", flush=True)
    rows, boots = [], []
    for model in ["LGBM", "RF"]:
        P = {"base": fit_predict(model, CAT + NUM, "base", df, tr, te, y),
             "hist7": fit_predict(model, CAT + NUM + HIST7, "hist8", df, tr, te, y)}
        for cond, p in P.items():
            rows.append({"model": model, "cond": cond, "n_test": len(te), **metrics(y[te], p)})
        b = bootstrap(y[te], df["Sender_account"].astype(str).iloc[te].reset_index(drop=True), P,
                      [("base", "hist7")], N_BOOT, SEED)
        b.insert(0, "model", model)
        boots.append(b)
        print(f"  {model} 완료 ({time.time() - t0:.0f}s)", flush=True)
    return pd.DataFrame(rows), pd.concat(boots, ignore_index=True)


def main():
    a = within_account()
    s, sb = segment()
    for nm, x in [("within", a), ("segment", s), ("segment_boot", sb)]:
        x.to_csv(RESULTS_DIR / f"ood_saml_control_{nm}.csv", index=False, encoding="utf-8-sig")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print("\n== A. 계좌 안 판별 (계좌별 ROC-AUC 평균, 계좌 단위 부트스트랩)\n" + a.round(4).to_string(index=False))
        print("\n== B. 새 수신처 구간\n" + s.round(4).to_string(index=False))
        print("\n== B. 차이 95% 구간\n" + sb.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
