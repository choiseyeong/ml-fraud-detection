"""
OOD 전이 실험 (AI-Hub → SAML-D): AI-Hub에서 학습한 모델이 SAML-D에서 학습 없이 통하는가 — 담당: D

step5_ood_saml.py(방법 재현: SAML-D에서 새로 학습)와 달리, 여기서는 SAML-D로 아무것도 학습·선택하지 않는다.
  피처   : 두 데이터에서 같은 팀 함수로 계산되는 이력 6개 (hist8에서 금액 2개 제외: 원/파운드 단위가 달라서)
           SAML-D 시각은 AI-Hub(거래시간대 3시간 단위)에 맞춰 3시간 단위로 내린 뒤 이력을 다시 계산
  학습   : AI-Hub transfer customer_time train 고액 구간 (25,680행)
  설정   : AI-Hub에서만 고름 — step4_tune.py와 같은 후보 100개, 같은 계좌 단위 5-fold, 같은 점수
  평가   : SAML-D test (step5_ood_saml.py와 같은 행, 376,814행)에서 한 번만
  비교   : 무작위 (ROC 0.5, PR = 이상 비율)
           직접 학습 = 같은 피처·같은 설정으로 SAML-D train에서 학습 (SAML-D 안에서 얻을 수 있는 수준)
           AI-Hub dev 고액 (같은 모델의 원래 데이터 성능)
  유형   : SAML-D 유형을 AI-Hub 유형에 대응시켜 재현율 (오탐률 1%)
  부트스트랩: step5_ood_saml.bootstrap (짝지은 비교, 2,000회, 거래·계좌 단위)

실행 (code/ 에서):  python step5_ood_transfer.py          # 약 30분 (RF 튜닝 + SAML-D 직접 학습)
                    python step5_ood_transfer.py --boot-only
산출물: processed/saml_hist6_3h.parquet, processed/ood_transfer_pred.parquet (깃 제외)
        results/ood_transfer_{params,trials,metrics,type,boot,shift}.csv

--krw (확인용): 금액 이력 2개도 넣은 이력 8개. SAML-D 금액(95.7%가 파운드)을 1파운드 = 1,600원으로 환산해 계산
        산출물 이름에 _krw가 붙음 (processed/saml_hist8krw_3h.parquet, results/ood_transfer_krw_*.csv)
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from common import (HIGH_AMOUNT_THRESHOLD, PROCESSED_DIR, RESULTS_DIR, SEED, get_group_kfold, load_split,
                    split_by_customer_and_time, tuning_score)
from step5_ood_saml import AIHUB, CSV, bootstrap, metrics, thr_at_fpr
from step3_transfer_by_type import load_transfer_cols
from features import make_sender_features, make_sender_features_v2
from step4_tune import base_model, candidates

HIST6 = ["snd_count_7d", "snd_n_past", "snd_time_since_last", "snd_is_new_receiver",
         "snd_hour_dev", "snd_count_ratio_7d_30d"]
HIST8 = HIST6 + ["snd_avg_amount_7d", "snd_std_amount_30d"]
GBP_KRW = 1600                                             # 2022-10 ~ 2023-08 평균 환율 근사
FEATS, KRW, TAG = HIST6, 1.0, ""                           # main()에서 --krw면 바꿈
SAML_HIST = PROCESSED_DIR / "saml_hist6_3h.parquet"
PRED_FILE = PROCESSED_DIR / "ood_transfer_pred.parquet"
OOD_PRED = PROCESSED_DIR / "ood_saml_pred.parquet"          # 같은 test 행인지 확인용
GROUP_COL = "출금계좌일련번호"
N_ITER = 100
N_JOBS = 32
PAIRS = [("무작위", "전이"), ("전이", "직접")]


# ---------------------------------------------------------------------------
# 데이터
# ---------------------------------------------------------------------------
def load_aihub():
    """AI-Hub train·dev 고액 구간의 이력 (FEATS, 이력은 전체 거래로 계산된 팀 파일)."""
    df = load_transfer_cols()
    g = pd.read_parquet(PROCESSED_DIR / "transfer_raw.parquet", columns=[GROUP_COL])[GROUP_COL].astype(str)
    H = pd.concat([pd.read_parquet(PROCESSED_DIR / "transfer_snd_features.parquet"),
                   pd.read_parquet(PROCESSED_DIR / "transfer_sndv2_features.parquet")[["snd_hour_dev",
                                                                                     "snd_count_ratio_7d_30d"]]],
                  axis=1)[FEATS]
    assert H.index.equals(df.index)
    hi = df["거래금액"].to_numpy() >= HIGH_AMOUNT_THRESHOLD
    out = {}
    for part in ["train", "dev"]:
        idx = np.asarray(load_split("transfer", "customer_time", part))
        idx = idx[hi[idx]]
        out[part] = dict(X=H.iloc[idx].reset_index(drop=True), y=df["이상거래여부"].to_numpy()[idx],
                         g=g.to_numpy()[idx], amt=df["거래금액"].to_numpy()[idx],
                         type=df["type"].to_numpy(dtype=object)[idx])
    print(f"[AI-Hub] train 고액 {len(out['train']['y']):,}행 / dev 고액 {len(out['dev']['y']):,}행", flush=True)
    return out


def load_saml():
    """SAML-D 전체 + 3시간 단위 시각으로 계산한 이력 6개. 분할은 step5_ood_saml.py와 같게 원래 시각으로."""
    df = pd.read_csv(CSV, usecols=["Date", "Time", "Sender_account", "Receiver_account", "Amount",
                                   "Is_laundering", "Laundering_type"])
    df["time"] = pd.to_datetime(df["Date"] + " " + df["Time"])
    if SAML_HIST.exists():
        H = pd.read_parquet(SAML_HIST)
    else:
        t0 = time.time()
        c = pd.DataFrame({"sender": df["Sender_account"].astype(str), "receiver": df["Receiver_account"].astype(str),
                          "time": df["time"].dt.floor("3h"), "amount": df["Amount"].astype(float) * KRW, "order": 0})
        f1, f2 = make_sender_features(c), make_sender_features_v2(c)
        H = pd.concat([f1, f2[[x for x in f2.columns if x not in f1.columns]]], axis=1)[FEATS]
        H.to_parquet(SAML_HIST)
        print(f"[SAML-D] {SAML_HIST.name} 생성 ({time.time() - t0:.0f}s)", flush=True)
    assert len(H) == len(df)
    tr, te = split_by_customer_and_time(df, "Sender_account", "time", seed=SEED)
    tr, te = np.asarray(tr), np.asarray(te)
    if OOD_PRED.exists():
        assert np.array_equal(pd.read_parquet(OOD_PRED, columns=["row"])["row"].to_numpy(), te), "test 행이 다름"
    y = df["Is_laundering"].to_numpy()
    print(f"[SAML-D] train {len(tr):,} / test {len(te):,} (의심 {y[te].sum():,}건)", flush=True)
    return dict(H=H, y=y, tr=tr, te=te, acct=df["Sender_account"].astype(str).to_numpy(),
                type=df["Laundering_type"].map(AIHUB).fillna("기타").to_numpy())


def prep(model, X):
    X = X.to_numpy(np.float32)
    return X if model == "lgbm" else np.nan_to_num(X, nan=-1.0)     # RF는 결측 -1 (팀 규칙)


def fit(model, params, X, y):
    extra = {"n_jobs": N_JOBS}
    return base_model(model, {**params, **extra}).fit(prep(model, X), y)


# ---------------------------------------------------------------------------
# AI-Hub에서만 설정 고르기
# ---------------------------------------------------------------------------
def tune(model, tr):
    folds = get_group_kfold(pd.DataFrame({GROUP_COL: tr["g"]}), customer_col=GROUP_COL)
    best, rows = None, []
    for i, p in enumerate(candidates(model, N_ITER)):
        sc = []
        for a, b in folds:
            m = fit(model, p, tr["X"].iloc[a], tr["y"][a])
            sc.append(tuning_score(tr["y"][b], m.predict_proba(prep(model, tr["X"].iloc[b]))[:, 1], tr["amt"][b]))
        rows.append({"model": model, "cand": i, "cv_mean": np.mean(sc), "cv_std": np.std(sc), "params": str(p)})
        if best is None or np.mean(sc) > best[1]:
            best = (i, np.mean(sc), p)
    print(f"  {model} 튜닝: 최고 {best[0]}번 CV {best[1]:.4f} {best[2]}", flush=True)
    return best, pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 실행
# ---------------------------------------------------------------------------
def run(a):
    t0 = time.time()
    ah, sd = load_aihub(), load_saml()
    Xs_tr, Xs_te = sd["H"].iloc[sd["tr"]], sd["H"].iloc[sd["te"]]
    pred = pd.DataFrame({"row": sd["te"], "account": sd["acct"][sd["te"]], "y": sd["y"][sd["te"]],
                         "type": sd["type"][sd["te"]]})
    dev = pd.DataFrame({"y": ah["dev"]["y"], "type": ah["dev"]["type"]})
    params, trials = [], []
    for model in ["lgbm", "rf"]:
        (ci, cv, p), tr_df = tune(model, ah["train"])
        trials.append(tr_df)
        params.append({"model": model, "cand": ci, "cv_pr_auc": cv, "params": str(p)})
        m = fit(model, p, ah["train"]["X"], ah["train"]["y"])
        dev[model] = m.predict_proba(prep(model, ah["dev"]["X"]))[:, 1]
        pred[f"{model}|전이"] = m.predict_proba(prep(model, Xs_te))[:, 1]
        t1 = time.time()
        m = fit(model, p, Xs_tr, sd["y"][sd["tr"]])                          # 비교용: SAML-D에서 직접 학습
        pred[f"{model}|직접"] = m.predict_proba(prep(model, Xs_te))[:, 1]
        print(f"  {model} SAML-D 직접 학습 ({time.time() - t1:.0f}s)", flush=True)
    pred.to_parquet(PRED_FILE)
    dev.to_parquet(PRED_FILE.with_name(f"ood_transfer{TAG}_aihub_dev.parquet"))
    pd.DataFrame(params).to_csv(RESULTS_DIR / f"ood_transfer{TAG}_params.csv", index=False, encoding="utf-8-sig")
    pd.concat(trials).to_csv(RESULTS_DIR / f"ood_transfer{TAG}_trials.csv", index=False, encoding="utf-8-sig")

    # 피처 분포 차이 (해석용): 중앙값·결측 비율
    sh = []
    for nm, X in [("AI-Hub train 고액", ah["train"]["X"]), ("SAML-D test", Xs_te)]:
        for c in FEATS:
            sh.append({"data": nm, "feature": c, "median": X[c].median(), "p90": X[c].quantile(0.9),
                       "nan_share": X[c].isna().mean()})
    pd.DataFrame(sh).to_csv(RESULTS_DIR / f"ood_transfer{TAG}_shift.csv", index=False, encoding="utf-8-sig")
    print(f"  예측 저장 ({time.time() - t0:.0f}s)", flush=True)


def evaluate(n_boot):
    pred = pd.read_parquet(PRED_FILE)
    dev = pd.read_parquet(PRED_FILE.with_name(f"ood_transfer{TAG}_aihub_dev.parquet"))
    y, typ = pred["y"].to_numpy(), pred["type"].to_numpy()
    rows, type_rows, boots = [], [], []
    for model in ["lgbm", "rf"]:
        rows.append({"model": model, "data": "AI-Hub dev 고액", "how": "원래 데이터",
                     **metrics(dev["y"].to_numpy(), dev[model].to_numpy())})
        P = {"무작위": np.zeros(len(y)), "전이": pred[f"{model}|전이"].to_numpy(),
             "직접": pred[f"{model}|직접"].to_numpy()}
        for how, p in P.items():
            rows.append({"model": model, "data": "SAML-D test", "how": how, **metrics(y, p)})
            if how == "무작위":
                continue
            thr = thr_at_fpr(p[y == 0], 0.01)
            for t in sorted(set(typ[y == 1])):
                k = (y == 1) & (typ == t)
                type_rows.append({"model": model, "data": "SAML-D", "how": how, "type": t, "n": int(k.sum()),
                                  "recall@fpr1%": float((p[k] > thr).mean())})
        d, ps = dev["y"].to_numpy(), dev[model].to_numpy()                  # AI-Hub dev 유형별 (같은 기준)
        thr = thr_at_fpr(ps[d == 0], 0.01)
        for t in sorted(set(dev["type"][d == 1].dropna())):
            k = (d == 1) & (dev["type"].to_numpy() == t)
            type_rows.append({"model": model, "data": "AI-Hub dev", "how": "원래 데이터", "type": t,
                              "n": int(k.sum()), "recall@fpr1%": float((ps[k] > thr).mean())})
        t1 = time.time()
        b = bootstrap(y, pred["account"], P, PAIRS, n_boot, SEED)
        b.insert(0, "model", model)
        boots.append(b)
        print(f"  {model} 부트스트랩 {n_boot:,}회 ({time.time() - t1:.0f}s)", flush=True)
    res, tt, bt = pd.DataFrame(rows), pd.DataFrame(type_rows), pd.concat(boots, ignore_index=True)
    for nm, x in [("metrics", res), ("type", tt), ("boot", bt)]:
        x.to_csv(RESULTS_DIR / f"ood_transfer{TAG}_{nm}.csv", index=False, encoding="utf-8-sig")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print("\n== 전체\n" + res.round(4).to_string(index=False))
        print("\n== 유형별 재현율 (오탐률 1%)\n" + tt.round(3).to_string(index=False))
        print("\n== 차이 95% 구간\n" + bt.round(4).to_string(index=False))
        print("\n== 피처 분포\n" + pd.read_csv(RESULTS_DIR / f"ood_transfer{TAG}_shift.csv").round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot-only", action="store_true")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--krw", action="store_true", help="금액 이력 포함 8개 (SAML-D 금액 원화 환산)")
    a = ap.parse_args()
    global FEATS, KRW, TAG, SAML_HIST, PRED_FILE
    if a.krw:
        FEATS, KRW, TAG = HIST8, GBP_KRW, "_krw"
        SAML_HIST = PROCESSED_DIR / "saml_hist8krw_3h.parquet"
        PRED_FILE = PROCESSED_DIR / "ood_transfer_krw_pred.parquet"
    if not a.boot_only:
        run(a)
    evaluate(a.n_boot)


if __name__ == "__main__":
    main()
