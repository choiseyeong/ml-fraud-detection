"""
SAML-D 이력 8개의 규칙 의존 점검 — 담당: D

step5_ood_saml.py(방법 재현)에서 오른 성능이 "이력 피처가 SAML-D 생성 규칙을 다시 담아서"인지 확인한다.
AI-Hub에서 쓴 판정 기준(보고서 4.3)을 그대로 적용한다.
  ① 단독 판별력 : 피처 하나의 ROC-AUC (방향 무관), 전체와 자금세탁 유형(Laundering_type)별   — train
  ③ 값 순도     : 20개 분위 구간(+결측) 중 자금세탁 비율이 90% 이상이거나 0%인 구간이 있는가     — train
  분해          : 단일 피처(M1) → 깊이 3 트리(M3) → hist8 전체(M4),
                  피처 하나씩 제거 / 단독 판별력 순으로 누적 제거했을 때 PR-AUC                 — test (선택 없이 진단만)
모델 설정은 step5_ood_saml.py와 같음 (AI-Hub hist8 최고 설정 50번). SAML-D에서 고르는 것은 없음.

실행 (code/ 에서): python step5_ood_saml_rulecheck.py     # 약 15분
산출물: results/ood_saml_rulecheck_{single,purity,type,decomp}.csv
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.tree import DecisionTreeClassifier

from common import RESULTS_DIR, SEED, get_tuning_lgbm, split_by_customer_and_time
from step5_ood_saml import CAT, CSV, HIST8, LGBM_BEST, NUM, load

N_JOBS = 32
N_BINS = 20


def auc_any(y, x):
    """방향 무관 단독 ROC-AUC (결측은 -1로 두어 하나의 값으로 취급)."""
    a = roc_auc_score(y, np.nan_to_num(x, nan=-1.0))
    return max(a, 1 - a)


def purity(y, x):
    """분위 구간별 자금세탁 비율. 결측은 따로 한 구간."""
    s = pd.Series(x)
    b = pd.qcut(s, N_BINS, duplicates="drop").astype(str).where(s.notna(), "결측")
    g = pd.DataFrame({"b": b, "y": y}).groupby("b")["y"].agg(["size", "sum", "mean"])
    return g


def lgbm(cols, df, tr, te, y):
    m = get_tuning_lgbm(deterministic=True, force_col_wise=True, subsample_freq=1, n_jobs=N_JOBS,
                        **LGBM_BEST["hist8"])
    return m.fit(df.loc[tr, cols], y[tr]).predict_proba(df.loc[te, cols])[:, 1]


def main():
    t0 = time.time()
    df = load(CSV)
    y = df["Is_laundering"].to_numpy()
    tr, te = split_by_customer_and_time(df, "Sender_account", "time", seed=SEED)
    tr, te = np.asarray(tr), np.asarray(te)
    ytr, yte = y[tr], y[te]
    typ = df["Laundering_type"].to_numpy()
    print(f"[data] train {len(tr):,} (의심 {ytr.sum():,}) / test {len(te):,} (의심 {yte.sum():,}) "
          f"({time.time() - t0:.0f}s)", flush=True)

    # ① 단독 판별력 + ③ 값 순도 (train)
    single, pur = [], []
    for f in HIST8:
        x = df[f].to_numpy(float)[tr]
        g = purity(ytr, x)
        big = g[g["size"] >= 1000]                                  # 너무 작은 구간은 순도 판단에서 제외
        single.append({"feature": f, "auc_train": auc_any(ytr, x),
                       "max_bin_rate": g["mean"].max(), "max_bin_rows": int(g.loc[g["mean"].idxmax(), "size"]),
                       "max_bin_share_of_pos": g.loc[g["mean"].idxmax(), "sum"] / ytr.sum(),
                       "n_zero_bins(>=1000행)": int((big["sum"] == 0).sum()),
                       "zero_bin_rows": int(big.loc[big["sum"] == 0, "size"].sum()),
                       "nan_share": float(np.isnan(x).mean())})
        for b, r in g.iterrows():
            pur.append({"feature": f, "bin": b, "rows": int(r["size"]), "pos": int(r["sum"]), "rate": r["mean"]})
    single = pd.DataFrame(single).sort_values("auc_train", ascending=False)

    # 유형별 단독 판별력 (그 유형의 자금세탁 vs 정상, train)
    trow = []
    neg = ytr == 0
    for t in sorted(pd.unique(typ[tr][ytr == 1])):
        pos = (ytr == 1) & (typ[tr] == t)
        if pos.sum() < 20:
            continue
        k = pos | neg
        r = {"type": t, "n_pos": int(pos.sum())}
        for f in HIST8:
            r[f] = auc_any(pos[k].astype(int), df[f].to_numpy(float)[tr][k])
        trow.append(r)
    tt = pd.DataFrame(trow)
    tt["max_auc"] = tt[HIST8].max(axis=1)
    tt["best_feature"] = tt[HIST8].idxmax(axis=1)

    # 분해 (test, 진단만)
    dec = []
    base_cols = CAT + NUM
    full = lgbm(base_cols + HIST8, df, tr, te, y)
    dec.append({"step": "M4 base+hist8 (LGBM 50번)", "pr_auc": average_precision_score(yte, full),
                "roc_auc": roc_auc_score(yte, full)})
    hist_only = lgbm(HIST8, df, tr, te, y)
    dec.append({"step": "hist8만 (LGBM 50번)", "pr_auc": average_precision_score(yte, hist_only),
                "roc_auc": roc_auc_score(yte, hist_only)})
    X = df[HIST8].fillna(-1)
    dt = DecisionTreeClassifier(max_depth=3, random_state=SEED).fit(X.iloc[tr], ytr)
    p = dt.predict_proba(X.iloc[te])[:, 1]
    dec.append({"step": "M3 깊이 3 트리 (hist8만)", "pr_auc": average_precision_score(yte, p),
                "roc_auc": roc_auc_score(yte, p)})
    for f in single["feature"][:3]:                                  # M1: 단독 판별력 상위 3개
        x = df[f].to_numpy(float)[te]
        x = np.nan_to_num(x, nan=-1.0)
        a = roc_auc_score(yte, x)
        x = x if a >= 0.5 else -x
        dec.append({"step": f"M1 단일 피처 {f}", "pr_auc": average_precision_score(yte, x),
                    "roc_auc": roc_auc_score(yte, x)})
    print(f"  분해 기본 완료 ({time.time() - t0:.0f}s)", flush=True)
    for f in HIST8:                                                  # 하나씩 제거
        p = lgbm(base_cols + [h for h in HIST8 if h != f], df, tr, te, y)
        dec.append({"step": f"제거 1개: -{f}", "pr_auc": average_precision_score(yte, p),
                    "roc_auc": roc_auc_score(yte, p)})
    removed = []
    for f in single["feature"][:4]:                                  # 단독 판별력 순 누적 제거
        removed.append(f)
        p = lgbm(base_cols + [h for h in HIST8 if h not in removed], df, tr, te, y)
        dec.append({"step": "누적 제거: -" + ", -".join(removed), "pr_auc": average_precision_score(yte, p),
                    "roc_auc": roc_auc_score(yte, p)})
    dec = pd.DataFrame(dec)
    dec["base_rate"] = yte.mean()

    for nm, x in [("single", single), ("purity", pd.DataFrame(pur)), ("type", tt), ("decomp", dec)]:
        x.to_csv(RESULTS_DIR / f"ood_saml_rulecheck_{nm}.csv", index=False, encoding="utf-8-sig")
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 60):
        print("\n== ① 단독 판별력 + ③ 값 순도 (train)\n" + single.round(4).to_string(index=False))
        print("\n== 유형별 단독 ROC-AUC (train, 최고 피처)\n"
              + tt[["type", "n_pos", "max_auc", "best_feature"]].round(3).to_string(index=False))
        print("\n== 분해 (test)\n" + dec.round(4).to_string(index=False))
    print(f"\n완료 ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
