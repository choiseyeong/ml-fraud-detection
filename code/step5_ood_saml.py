"""
SAML-D 방법론 재현 (최종판) - AI-Hub와 같은 판정 논리로 규칙 의존 기본 피처·이력 피처를 정하고 최종 모델을 평가 - 담당: D

절차 (보고서 4.8.5, 5.7.4~5.7.8, 부록 A)
  - 피처 선정과 최종 평가를 분리: train을 다시 고객+시간으로 나눠(선정용 학습 fit / 선정용 검증 val)
    M1~M5, 피처 빼기, 이력 판정은 fit→val에서만, test는 최종 평가에만 사용
  - 기본 피처와 이력 피처에 같은 판정 기준(아래)을 적용
  - M4와 피처 빼기 LGBM의 입력을 같게(범주 원핫 + 숫자 표준화, step1_shortcut.py와 같음)
  - 모델 설정은 AI-Hub 튜닝 최고 설정 그대로 (SAML-D에서 튜닝하지 않음)
준비: SAML-D.csv(Kaggle "SAML-D")를 ood/ 에 둔다. 이력 파일이 없으면 처음 실행 때 만든다 (약 4분)

판정 기준 (보고서 4.3의 조건 A·B를 SAML-D에 맞춰 수치화, 결과를 보기 전에 고정)
  조건 A (값 순도)  : train에서 어떤 값/구간이 사실상 정답을 결정
                      구간 = 범주형·값 30개 이하 숫자형은 값 하나, 연속형은 20분위 구간 + 결측 + 정상 거래 범위 밖(최솟값 미만·최댓값 초과)
                      A+ : 자금세탁 비율 ≥ 90% 이고 자금세탁 30건 이상
                      A0 : 자금세탁 0건 이고 기대 건수(구간 행 수 × 전체 비율) 30건 이상
                      (AI-Hub는 "1,000행 이상 구간에서 90% 이상 또는 0%". SAML-D는 자금세탁 비율이 0.1%라 1,000행 구간의
                       기대 건수가 1건이어서, 행 수 대신 판단에 필요한 자금세탁 건수로 표본 조건을 바꿈)
  조건 B (누적 제거 + 생성 조건)
                      B-성능 : 누적 제거에서 그 피처를 뺀 단계의 PR-AUC 하락 ≥ 0.1 × (전체 피처 PR-AUC - 기준선)
                               (AI-Hub STEP 1의 0.01은 전체 PR-AUC가 0.1 안팎일 때의 값 → 같은 비율로 환산)
                      B-생성 : 어떤 자금세탁 유형(Laundering_type)의 train 거래 90% 이상이, 정상 거래는 10% 이하만 있는
                               값 영역(범주: 값 하나 / 연속: 정상 10분위 미만·90분위 초과 / 결측)에 몰려 있음
                               정상 비율이 10% 초과 15% 이하이면 '경계'로 표시하고 보수적으로 연결로 간주
                               (생성 코드가 공개되어 있지 않아 데이터에 기록된 유형별 분포로 간접 확인)
                      B = B-성능 그리고 B-생성
  최종 판정 : A 또는 B → 규칙 의존 피처로 제거

실행 (code/ 에서)
  python step5_ood_saml.py                                  # 전체: select → final → report
  python step5_ood_saml.py --stage select                   # 기본 피처 STEP 1 + 이력 판정 (fit→val, 약 15분)
  python step5_ood_saml.py --stage rejudge                  # 저장 결과로 생성 조건 연결·판정만 다시 계산
  python step5_ood_saml.py --stage final --models LGBM      # 최종 모델 test 평가 (이미 저장된 예측은 건너뜀)
  python step5_ood_saml.py --stage final --models RF --conds base hist8 ...   # RF는 나눠서 실행 가능
  python step5_ood_saml.py --stage report                   # 최종 지표·부트스트랩·유형별·통제 실험
산출물: results/ood_saml_repro_*.csv, processed/ood_saml_repro_pred_{LGBM,RF}_*.parquet
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.tree import DecisionTreeClassifier, export_text

from common import (PROCESSED_DIR, PROJECT_ROOT, RESULTS_DIR, SEED, get_baseline_models, get_tuning_lgbm, get_tuning_rf,
                    split_by_customer_and_time)
from features import make_sender_features, make_sender_features_v2

CSV = PROJECT_ROOT / "ood" / "SAML-D.csv"
HIST_FILE = PROCESSED_DIR / "saml_hist8_features.parquet"
HIST8 = ["snd_count_7d", "snd_n_past", "snd_time_since_last", "snd_is_new_receiver",
         "snd_hour_dev", "snd_count_ratio_7d_30d", "snd_avg_amount_7d", "snd_std_amount_30d"]
CAT = ["Payment_type", "Payment_currency", "Received_currency", "Sender_bank_location", "Receiver_bank_location"]
NUM = ["hour", "day_of_week", "cross_border", "cross_currency"]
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
N_JOBS = 32
N_BOOT = 2000
FEATS10 = CAT + NUM + ["Amount"]
OUT = RESULTS_DIR
TAG = "ood_saml_repro"
JUDGE = OUT / f"{TAG}_judgement.json"
MIN_POS, MIN_EXP, PURE = 30, 30, 0.90
B_FRAC = 0.10
G_TYPE, G_NORMAL, G_BORDER = 0.90, 0.10, 0.15
t0 = time.time()


def log(msg):
    print(f"{msg} ({time.time() - t0:.0f}s)", flush=True)


def save(df, name):
    df.to_csv(OUT / f"{TAG}_{name}.csv", index=False, encoding="utf-8-sig")


def pr(y, p):
    return average_precision_score(y, p)


# ---------------------------------------------------------------------------
# 데이터·분할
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


def data():
    df = load(CSV)
    y = df["Is_laundering"].to_numpy()
    tr, te = map(np.asarray, split_by_customer_and_time(df, "Sender_account", "time", seed=SEED))
    fit, val = map(np.asarray, split_by_customer_and_time(df.loc[tr], "Sender_account", "time", seed=SEED))
    log(f"[data] train {len(tr):,} (자금세탁 {y[tr].sum():,}) → 선정용 fit {len(fit):,} ({y[fit].sum():,}) / "
        f"val {len(val):,} ({y[val].sum():,}) | test {len(te):,} ({y[te].sum():,})")
    return df, y, tr, te, fit, val


def discrete(x):
    return x.dtype.name == "category" or x.dtype == object or x.nunique(dropna=True) <= 30


# ---------------------------------------------------------------------------
# 판정 재료: M1 위험도, 값 순도(A), 생성 조건(B-생성)
# ---------------------------------------------------------------------------
def risk_score(x_fit, x_val, y_fit, disc, n_bins=100, m=20):
    """step1_shortcut.single_transform과 같은 방식 (fit에서 값/100분위 구간별 이상 비율, 건수 적은 값은 전체 쪽으로)."""
    if disc:
        a, b = x_fit.astype(str).to_numpy(), x_val.astype(str).to_numpy()
    else:
        a = np.nan_to_num(x_fit.to_numpy(float), nan=-1e18)
        b = np.nan_to_num(x_val.to_numpy(float), nan=-1e18)
        edges = np.unique(np.quantile(a, np.linspace(0, 1, n_bins + 1)[1:-1]))
        a, b = np.digitize(a, edges), np.digitize(b, edges)
    prior = y_fit.mean()
    g = pd.DataFrame({"k": a, "y": y_fit}).groupby("k")["y"].agg(["sum", "count"])
    table = (g["sum"] + prior * m) / (g["count"] + m)
    return (pd.Series(a).map(table).fillna(prior).to_numpy(float), pd.Series(b).map(table).fillna(prior).to_numpy(float))


def regions(x: pd.Series, y: np.ndarray):
    """값 순도용 구간. 반환: (구간 이름 배열)과 정상 범위 밖 마스크 목록."""
    if discrete(x):
        lab = x.astype(str).where(x.notna(), "결측").to_numpy()
        return lab, []
    v = x.to_numpy(float)
    lab = pd.qcut(x, 20, duplicates="drop").astype(str).where(x.notna(), "결측").to_numpy()
    lo, hi = np.nanmin(v[y == 0]), np.nanmax(v[y == 0])
    extra = [(f"정상 범위 밖: < {lo:,.4g}", v < lo), (f"정상 범위 밖: > {hi:,.4g}", v > hi)]
    return lab, extra


def purity(df, y, tr, feats):
    rate = y[tr].mean()
    rows = []
    for f in feats:
        x, yy = df[f].iloc[tr].reset_index(drop=True), y[tr]
        lab, extra = regions(x, yy)
        g = pd.DataFrame({"b": lab, "y": yy}).groupby("b")["y"].agg(["size", "sum"])
        items = [(b, int(r["size"]), int(r["sum"])) for b, r in g.iterrows()]
        items += [(nm, int(m.sum()), int(yy[m].sum())) for nm, m in extra]
        for b, n, p in items:
            exp = n * rate
            rows.append({"feature": f, "region": b, "rows": n, "pos": p, "rate": p / n if n else np.nan,
                         "lift": (p / n) / rate if n else np.nan, "expected_pos": exp,
                         "A+": bool(n and p / n >= PURE and p >= MIN_POS), "A0": bool(p == 0 and exp >= MIN_EXP)})
    return pd.DataFrame(rows)


def generation_link(df, y, tr, feats):
    """유형별 분포로 본 생성 조건 연결 (B-생성). train."""
    typ = df["Laundering_type"].to_numpy()[tr]
    yy = y[tr]
    types = [t for t in pd.unique(typ[yy == 1]) if ((typ == t) & (yy == 1)).sum() >= 20]
    rows = []
    for f in feats:
        x = df[f].iloc[tr].reset_index(drop=True)
        neg = yy == 0
        masks = []
        if discrete(x):
            s = x.astype(str).where(x.notna(), "결측").to_numpy()
            share = pd.Series(s[neg]).value_counts(normalize=True)
            for v in pd.unique(s):
                if share.get(v, 0.0) <= G_BORDER:
                    masks.append((f"= {v}", s == v, share.get(v, 0.0)))
        else:
            v = x.to_numpy(float)
            nv = v[neg & ~np.isnan(v)]
            p10, p90 = np.quantile(nv, 0.10), np.quantile(nv, 0.90)
            for nm, m in [(f"< {p10:,.4g} (정상 10분위 미만)", v < p10), (f"> {p90:,.4g} (정상 90분위 초과)", v > p90),
                          ("결측", np.isnan(v))]:
                ns = m[neg].mean()
                if ns <= G_BORDER:
                    masks.append((nm, m, ns))
        for t in types:
            k = (typ == t) & (yy == 1)
            for nm, m, ns in masks:
                ts = m[k].mean()
                if ts >= G_TYPE:
                    rows.append({"feature": f, "type": t, "n_type": int(k.sum()), "region": nm,
                                 "type_share": ts, "normal_share": ns, "border": ns > G_NORMAL})
    return pd.DataFrame(rows, columns=["feature", "type", "n_type", "region", "type_share", "normal_share", "border"])


def leaf_stats(tree, Xv, yv, names):
    """트리 잎별 val 거래 수·자금세탁 수·정밀도·재현율."""
    leaf = tree.apply(Xv)
    g = pd.DataFrame({"leaf": leaf, "y": yv}).groupby("leaf")["y"].agg(["size", "sum"])
    g["precision"] = g["sum"] / g["size"]
    g["recall"] = g["sum"] / yv.sum()
    return g.reset_index().sort_values("precision", ascending=False)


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
# 모델
# ---------------------------------------------------------------------------
def onehot(df, feats, fit):
    num = [c for c in feats if c not in CAT]
    mu, sd = df[num].iloc[fit].mean(), df[num].iloc[fit].std().replace(0, 1)
    Z = pd.concat([((df[num] - mu) / sd).astype(np.float32),
                   pd.get_dummies(df[[c for c in feats if c in CAT]], dtype=np.float32)], axis=1)
    group = {c: [z for z in Z.columns if z == c or z.startswith(c + "_")] for c in feats}
    return Z, group


def baseline(name):
    m = get_baseline_models()[name]
    if name in ("RF", "LGBM", "LR"):
        m.set_params(n_jobs=N_JOBS)
    if name == "LGBM":
        m.set_params(deterministic=True, force_col_wise=True)
    return m


def fit_base_model(name, Z, cols, a, b, y):
    X = Z[cols]
    m = baseline(name).fit(X.iloc[a].to_numpy(), y[a])
    return m.predict_proba(X.iloc[b].to_numpy())[:, 1]


def tuned(model, key, df, cols, a, b, y):
    """AI-Hub 튜닝 최고 설정 (LGBM 범주 그대로, RF 원핫 + 결측 -1)."""
    if model == "LGBM":
        m = get_tuning_lgbm(deterministic=True, force_col_wise=True, subsample_freq=1, n_jobs=N_JOBS, **LGBM_BEST[key])
        return m.fit(df.loc[a, cols], y[a]).predict_proba(df.loc[b, cols])[:, 1]
    cat = [c for c in CAT if c in cols]
    X = pd.get_dummies(df[cols], columns=cat, dtype=np.float32).astype(np.float32).fillna(-1)
    m = get_tuning_rf(n_jobs=N_JOBS, **RF_BEST[key])
    return m.fit(X.iloc[a], y[a]).predict_proba(X.iloc[b])[:, 1]


# ---------------------------------------------------------------------------
# 판정 공통: 개별·누적 제거 → 조건 B-성능
# ---------------------------------------------------------------------------
def ablation(score_fn, feats, order, keep, yv, label):
    """score_fn(cols) → val 점수. feats 전체, order 순 누적 제거 (keep은 항상 유지)."""
    base_rate = yv.mean()
    p_all = pr(yv, score_fn(keep + feats))
    rows = [{"set": label, "mode": "전체", "removed": "", "pr_auc": p_all, "delta": 0.0, "step_drop": np.nan}]
    for f in feats:
        p = pr(yv, score_fn(keep + [c for c in feats if c != f]))
        rows.append({"set": label, "mode": "개별 제거", "removed": f, "pr_auc": p, "delta": p - p_all, "step_drop": np.nan})
        log(f"  [{label}] 개별 -{f}: PR {p:.4f} ({p - p_all:+.4f})")
    prev, removed = p_all, []
    for f in order[:-1] if not keep else order:                    # 피처가 하나는 남도록
        removed.append(f)
        rest = [c for c in feats if c not in removed]
        p = pr(yv, score_fn(keep + rest)) if (keep + rest) else base_rate
        rows.append({"set": label, "mode": "누적 제거", "removed": f, "pr_auc": p, "delta": p - p_all,
                     "step_drop": prev - p})
        log(f"  [{label}] 누적 -{'+'.join(removed)}: PR {p:.4f} (이번 단계 {prev - p:+.4f})")
        prev = p
    out = pd.DataFrame(rows)
    thr = B_FRAC * (p_all - base_rate)
    return out, thr


def judge(feats, single, pur, gen, abl, thr):
    rows = []
    cum = abl[abl["mode"] == "누적 제거"].set_index("removed")["step_drop"]
    one = abl[abl["mode"] == "개별 제거"].set_index("removed")["delta"]
    for f in feats:
        p = pur[pur["feature"] == f]
        a_pos, a_zero = p[p["A+"]], p[p["A0"]]
        g = gen[gen["feature"] == f]
        b_perf = bool(cum.get(f, 0) >= thr)
        rows.append({"feature": f, "single_pr_auc_val": single.get(f, np.nan),
                     "drop_one_delta": one.get(f, np.nan), "cumulative_step_drop": cum.get(f, np.nan),
                     "B_threshold": thr, "B_perf": b_perf, "B_gen": len(g) > 0,
                     "B_gen_border_only": bool(len(g) > 0 and g["border"].all()),
                     "B_gen_types": "; ".join(f"{r.type}({r.type_share:.0%} {r.region}, 정상 {r.normal_share:.1%}{', 경계' if r.border else ''})"
                                              for r in g.itertuples()),
                     "A_pos": len(a_pos) > 0, "A_zero": len(a_zero) > 0,
                     "A_regions": "; ".join(f"{r.region}: {r.pos}/{r.rows} (기대 {r.expected_pos:.0f})"
                                            for r in pd.concat([a_pos, a_zero]).itertuples()),
                     })
    j = pd.DataFrame(rows)
    j["A"] = j["A_pos"] | j["A_zero"]
    j["B"] = j["B_perf"] & j["B_gen"]
    j["rule_dependent"] = j["A"] | j["B"]
    return j


# ---------------------------------------------------------------------------
# STAGE select
# ---------------------------------------------------------------------------
def stage_select():
    df, y, tr, te, fit, val = data()
    yf, yv = y[fit], y[val]

    # ===== 기본 피처 STEP 1 =====
    single, risk = [], {}
    for f in FEATS10:
        a, b = risk_score(df[f].iloc[fit], df[f].iloc[val], yf, discrete(df[f]))
        risk[f] = (a, b)
        single.append({"feature": f, "pr_auc": pr(yv, b), "roc_auc": roc_auc_score(yv, b), "lift": pr(yv, b) / yv.mean()})
    single = pd.DataFrame(single).sort_values("pr_auc", ascending=False).reset_index(drop=True)
    save(single, "base_m1")
    order = single["feature"].tolist()
    log("[기본 M1]\n" + single.round(4).to_string(index=False))

    m23, lines = [], []
    for depth, used in [(1, order[:1]), (2, order[:2])]:
        Zf = np.column_stack([risk[c][0] for c in used])
        Zv = np.column_stack([risk[c][1] for c in used])
        t = DecisionTreeClassifier(max_depth=depth, random_state=SEED).fit(Zf, yf)
        p = t.predict_proba(Zv)[:, 1]
        m23.append({"stage": f"M2 깊이 {depth}", "features": "+".join(used), "pr_auc": pr(yv, p), "roc_auc": roc_auc_score(yv, p)})
        lines.append(f"## M2 깊이 {depth} ({' + '.join(used)}의 fit 기준 위험도)\n"
                     + export_text(t, feature_names=[f"{c}_위험도" for c in used], decimals=5))
        for c in used:                                              # 위험도 → 실제 값 대응
            k = pd.DataFrame({"v": df[c].iloc[fit].astype(str).to_numpy(), "r": risk[c][0]}).groupby("v")["r"].first()
            if len(k) <= 30:
                lines.append(f"  {c} 값별 위험도: " + ", ".join(f"{i}={v:.5f}" for i, v in k.sort_values(ascending=False).items()))
        ls = leaf_stats(t, Zv, yv, used)
        lines.append("  val 잎별 거래·자금세탁·정밀도·재현율\n" + ls.round(5).to_string(index=False) + "\n")
    Z, group = onehot(df, FEATS10, fit)
    cols_all = [z for c in FEATS10 for z in group[c]]
    t3 = DecisionTreeClassifier(max_depth=3, random_state=SEED).fit(Z.iloc[fit][cols_all].to_numpy(), yf)
    p = t3.predict_proba(Z.iloc[val][cols_all].to_numpy())[:, 1]
    m23.append({"stage": "M3 깊이 3 트리", "features": "기본 10개", "pr_auc": pr(yv, p), "roc_auc": roc_auc_score(yv, p)})
    lines.append("## M3 깊이 3 트리 (숫자는 fit 기준 표준화 값)\n" + export_text(t3, feature_names=cols_all, decimals=4))
    lines.append("  val 잎별\n" + leaf_stats(t3, Z.iloc[val][cols_all].to_numpy(), yv, cols_all).round(5).to_string(index=False))
    save(pd.DataFrame(m23), "base_m23")
    (OUT / f"{TAG}_base_rules.txt").write_text("\n".join(lines), encoding="utf-8")
    log("[기본 M2·M3]\n" + pd.DataFrame(m23).round(4).to_string(index=False))

    m45 = []
    for nm in ["LR", "RF", "LGBM"]:
        p = fit_base_model(nm, Z, cols_all, fit, val, y)
        m45.append({"stage": "M4", "model": nm, "removed": "", **metrics(yv, p)})
        log(f"  M4 {nm} PR {m45[-1]['pr_auc']:.4f}")

    def score_base(cols):
        return fit_base_model("LGBM", Z, [z for c in cols for z in group[c]], fit, val, y)

    abl_b, thr_b = ablation(score_base, FEATS10, order, [], yv, "기본")
    pur_b = purity(df, y, tr, FEATS10)
    gen_b = generation_link(df, y, tr, FEATS10)
    j_b = judge(FEATS10, dict(zip(single["feature"], single["pr_auc"])), pur_b, gen_b, abl_b, thr_b)
    easy = j_b.loc[j_b["rule_dependent"], "feature"].tolist()
    base_final = [f for f in FEATS10 if f not in easy]
    log(f"[기본 판정] B 기준 {thr_b:.4f} → 규칙 의존: {easy}\n" + j_b.drop(columns=["B_gen_types", "A_regions"]).round(4).to_string(index=False))
    for nm in ["RF", "LGBM"]:
        p = fit_base_model(nm, Z, [z for c in base_final for z in group[c]], fit, val, y)
        m45.append({"stage": "M5", "model": nm, "removed": "+".join(easy), **metrics(yv, p)})
    save(pd.DataFrame(m45), "base_m45")

    # 조합 규칙: 지급 방식별 '그 지급 방식 정상 거래의 최대 금액 초과' (fit 기준)
    combo = []
    f_mask = np.zeros(len(df), bool)
    f_mask[fit] = True
    for v in df["Payment_type"].cat.categories:
        k = f_mask & (df["Payment_type"].to_numpy() == v) & (y == 0)
        mx = df["Amount"].to_numpy()[k].max()
        for part, idx in [("val", val), ("test", te)]:
            sub = df.iloc[idx]
            m = (sub["Payment_type"].to_numpy() == v) & (sub["Amount"].to_numpy() > mx)
            combo.append({"rule": f"Payment_type = {v} & Amount > {mx:,.2f} (fit 정상 최대)", "part": part,
                          "rows": int(m.sum()), "pos": int(y[idx][m].sum()),
                          "precision": y[idx][m].mean() if m.any() else np.nan, "recall": y[idx][m].sum() / y[idx].sum()})
    mx_all = df["Amount"].to_numpy()[tr][y[tr] == 0].max()
    for part, idx in [("train", tr), ("val", val), ("test", te)]:
        m = df["Amount"].to_numpy()[idx] > mx_all
        combo.append({"rule": f"Amount > {mx_all:,.2f} (train 정상 최대)", "part": part, "rows": int(m.sum()),
                      "pos": int(y[idx][m].sum()), "precision": y[idx][m].mean() if m.any() else np.nan,
                      "recall": y[idx][m].sum() / y[idx].sum()})
    save(pd.DataFrame(combo), "base_combo")
    for nm, x in [("base_ablation", abl_b), ("base_purity", pur_b), ("base_genlink", gen_b), ("base_judgement", j_b)]:
        save(x, nm)
    del Z

    # ===== 이력 피처 =====
    hs, hrisk = [], {}
    for f in HIST8:
        a, b = risk_score(df[f].iloc[fit], df[f].iloc[val], yf, discrete(df[f]))
        x = np.nan_to_num(df[f].to_numpy(float)[tr], nan=-1.0)
        auc_tr = roc_auc_score(y[tr], x)
        hs.append({"feature": f, "pr_auc": pr(yv, b), "roc_auc": roc_auc_score(yv, b), "lift": pr(yv, b) / yv.mean(),
                   "auc_train_raw": max(auc_tr, 1 - auc_tr)})
    hs = pd.DataFrame(hs).sort_values("pr_auc", ascending=False).reset_index(drop=True)
    save(hs, "hist_m1")
    horder = hs["feature"].tolist()
    log("[이력 M1]\n" + hs.round(4).to_string(index=False))

    simp = []
    x = df["snd_is_new_receiver"].to_numpy(float)[val]
    simp.append({"model": "새 수신처 여부만", "pr_auc": pr(yv, x), "roc_auc": roc_auc_score(yv, x)})
    for nm, cols in [("이력만 깊이 3 트리", HIST8), ("base + 이력 깊이 3 트리", base_final + HIST8)]:
        Xh = pd.get_dummies(df[cols], columns=[c for c in CAT if c in cols], dtype=np.float32).fillna(-1)
        t = DecisionTreeClassifier(max_depth=3, random_state=SEED).fit(Xh.iloc[fit], yf)
        p = t.predict_proba(Xh.iloc[val])[:, 1]
        simp.append({"model": nm, "pr_auc": pr(yv, p), "roc_auc": roc_auc_score(yv, p)})
        if nm == "이력만 깊이 3 트리":
            (OUT / f"{TAG}_hist_rules.txt").write_text(
                export_text(t, feature_names=list(Xh.columns), decimals=4) + "\n  val 잎별\n"
                + leaf_stats(t, Xh.iloc[val], yv, list(Xh.columns)).round(5).to_string(index=False), encoding="utf-8")
        del Xh
    p_b = tuned("LGBM", "base", df, base_final, fit, val, y)
    simp.append({"model": "base만 (LGBM 74번)", "pr_auc": pr(yv, p_b), "roc_auc": roc_auc_score(yv, p_b)})

    def score_hist(cols):
        return tuned("LGBM", "hist8", df, cols, fit, val, y)

    abl_h, thr_h = ablation(score_hist, HIST8, horder, base_final, yv, "이력")
    simp.append({"model": "base + hist8 (LGBM 50번)", "pr_auc": abl_h.iloc[0]["pr_auc"], "roc_auc": np.nan})
    save(pd.DataFrame(simp), "hist_simple")
    pur_h = purity(df, y, tr, HIST8)
    gen_h = generation_link(df, y, tr, HIST8)
    j_h = judge(HIST8, dict(zip(hs["feature"], hs["pr_auc"])), pur_h, gen_h, abl_h, thr_h)
    rd = j_h.loc[j_h["rule_dependent"], "feature"].tolist()
    hist_final = [f for f in HIST8 if f not in rd]
    log(f"[이력 판정] B 기준 {thr_h:.4f} → 규칙 의존: {rd}\n" + j_h.drop(columns=["B_gen_types", "A_regions"]).round(4).to_string(index=False))
    for nm, x in [("hist_ablation", abl_h), ("hist_purity", pur_h), ("hist_genlink", gen_h), ("hist_judgement", j_h)]:
        save(x, nm)

    # 이력 유형별 분포 (보고서 생성 조건 설명용, train)
    typ = df["Laundering_type"].to_numpy()[tr]
    desc = df[HIST8].iloc[tr].assign(type=typ, y=y[tr]).groupby(["y", "type"]).agg(
        n=("snd_n_past", "size"), new_receiver=("snd_is_new_receiver", "mean"), count_7d_median=("snd_count_7d", "median"),
        time_since_last_median=("snd_time_since_last", "median"), avg_amount_7d_median=("snd_avg_amount_7d", "median"),
        count_ratio_median=("snd_count_ratio_7d_30d", "median")).reset_index()
    save(desc, "hist_by_type")
    J = {"base_rule_dependent": easy, "base_final": base_final, "hist_rule_dependent": rd, "hist_final": hist_final}
    if not JUDGE.exists() or json.loads(JUDGE.read_text(encoding="utf-8")) != J:      # 피처가 바뀌면 예전 예측은 버림
        for f in PROCESSED_DIR.glob(f"{TAG}_pred_*.parquet"):
            f.unlink()
    JUDGE.write_text(json.dumps(J, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"판정 저장: {JUDGE.name} → base {base_final} / 이력 {hist_final}")


# ---------------------------------------------------------------------------
# STAGE final (test)
# ---------------------------------------------------------------------------
def conditions(J):
    b, hf = J["base_final"], J["hist_final"]
    h = lambda drop: b + [c for c in HIST8 if c not in drop]
    return {"all10": (FEATS10, "base"), "base": (b, "base"), "hist8": (h([]), "hist8"),
            "histF": (b + hf, "hist8"), "hist7A": (h(["snd_is_new_receiver"]), "hist8"),
            "hist7B": (h(["snd_count_7d"]), "hist8"), "hist6": (h(["snd_is_new_receiver", "snd_count_7d"]), "hist8"),
            "base@hist8설정": (b, "hist8"), "hist8@base설정": (h([]), "base")}


def stage_final(models, conds):
    J = json.loads(JUDGE.read_text(encoding="utf-8"))
    df, y, tr, te, fit, val = data()
    C = conditions(J)
    first = {}                                                      # 피처·설정이 같은 조건은 한 번만 학습
    for c, (cols, key) in C.items():
        first.setdefault((tuple(sorted(cols)), key), c)
    for model in models:
        for c in conds or C:
            f = PROCESSED_DIR / f"{TAG}_pred_{model}_{c}.parquet"
            if f.exists():
                continue
            cols, key = C[c]
            src = PROCESSED_DIR / f"{TAG}_pred_{model}_{first[(tuple(sorted(cols)), key)]}.parquet"
            if src != f and src.exists():
                pd.read_parquet(src).to_parquet(f)
                log(f"  {model} {c} = {src.name} 복사")
                continue
            p = tuned(model, key, df, cols, tr, te, y)
            pd.DataFrame({"row": te, "p": p}).to_parquet(f)
            log(f"  {model} {c} ({len(cols)}개) PR {pr(y[te], p):.4f} ROC {roc_auc_score(y[te], p):.4f}")


# ---------------------------------------------------------------------------
# STAGE report: 지표·부트스트랩·유형별·통제 실험
# ---------------------------------------------------------------------------
def stage_report():
    J = json.loads(JUDGE.read_text(encoding="utf-8"))
    df, y, tr, te, fit, val = data()
    C = conditions(J)
    yte = y[te]
    acct = df["Sender_account"].astype(str).iloc[te].reset_index(drop=True)
    typ = df["Laundering_type"].map(AIHUB).fillna("기타").to_numpy()[te]
    pairs = [("base", "hist8"), ("base", "histF"), ("base", "hist7A"), ("base", "hist7B"), ("base", "hist6"),
             ("all10", "base"), ("base@hist8설정", "hist8"), ("base", "hist8@base설정")]
    res, boots, trows, P_all = [], [], [], {}
    for model in ["LGBM", "RF"]:
        P = {}
        for c in C:
            f = PROCESSED_DIR / f"{TAG}_pred_{model}_{c}.parquet"
            if f.exists():
                P[c] = pd.read_parquet(f)["p"].to_numpy()
        if not P:
            continue
        P_all[model] = P
        for c, p in P.items():
            res.append({"model": model, "cond": c, "n_feats": len(C[c][0]), "config": C[c][1], **metrics(yte, p)})
            if c in ("base", "hist8", "histF", "all10"):
                for fpr, nm in [(0.10, "recall@fpr10%"), (0.01, "recall@fpr1%")]:
                    thr = thr_at_fpr(p[yte == 0], fpr)
                    for t in sorted(set(typ[yte == 1])):
                        k = (yte == 1) & (typ == t)
                        trows.append({"model": model, "cond": c, "fpr": nm, "type": t, "n": int(k.sum()),
                                      "recall": float((p[k] > thr).mean())})
        pp = [(a, b) for a, b in pairs if a in P and b in P and not (b == "histF" and J["hist_final"] == HIST8)]
        b = bootstrap(yte, acct, P, pp, N_BOOT, SEED)
        b.insert(0, "model", model)
        boots.append(b)
        log(f"  {model} 부트스트랩")
    save(pd.DataFrame(res), "final_metrics")
    save(pd.concat(boots, ignore_index=True), "final_boot")
    save(pd.DataFrame(trows), "final_type")

    # 통제 실험 1: 계좌 안 판별 (test, 자금세탁·정상 모두 있는 계좌)
    g = pd.DataFrame({"a": acct, "y": yte}).groupby("a")["y"].agg(["size", "sum"])
    acc = g[(g["sum"] > 0) & (g["sum"] < g["size"])].index
    k = acct.isin(acc).to_numpy()
    rng = np.random.default_rng(SEED)
    rows = []
    for model, P in P_all.items():
        per = {}
        for c in ("base", "hist8", "histF"):
            if c in P:
                d = pd.DataFrame({"a": acct[k].to_numpy(), "y": yte[k], "p": P[c][k]})
                per[c] = d.groupby("a").apply(lambda x: roc_auc_score(x["y"], x["p"]), include_groups=False).to_numpy()
        n = len(acc)
        idx = [rng.integers(0, n, n) for _ in range(N_BOOT)]
        for c in ("hist8", "histF"):
            if c in per and not (c == "histF" and J["hist_final"] == HIST8):
                dd = np.array([per[c][i].mean() - per["base"][i].mean() for i in idx])
                rows.append({"model": model, "to": c, "n_accounts": n, "base_mean_auc": per["base"].mean(),
                             "to_mean_auc": per[c].mean(), "diff": per[c].mean() - per["base"].mean(),
                             "ci_low": np.percentile(dd, 2.5), "ci_high": np.percentile(dd, 97.5)})
    save(pd.DataFrame(rows), "control_within")
    log("[계좌 안 판별]\n" + pd.DataFrame(rows).round(4).to_string(index=False))

    # 통제 실험 2: 새 수신처 거래만 (base vs 새 수신처 여부를 뺀 이력)
    seg = df["snd_is_new_receiver"].to_numpy() == 1
    a, b2 = tr[seg[tr]], te[seg[te]]
    b_cols = J["base_final"]
    hists = {"hist7A": [c for c in HIST8 if c != "snd_is_new_receiver"],
             "histF": [c for c in J["hist_final"] if c != "snd_is_new_receiver"]}
    srows, sboots = [], []
    acct_s = df["Sender_account"].astype(str).iloc[b2].reset_index(drop=True)
    for model in ["LGBM", "RF"]:
        P = {"base": tuned(model, "base", df, b_cols, a, b2, y)}
        for c, hcols in hists.items():
            if c == "histF" and (sorted(hcols) == sorted(hists["hist7A"]) or not hcols):
                continue
            P[c] = tuned(model, "hist8", df, b_cols + hcols, a, b2, y)
        for c, p in P.items():
            srows.append({"model": model, "cond": c, "n_test": len(b2), **metrics(y[b2], p)})
        bb = bootstrap(y[b2], acct_s, P, [("base", c) for c in P if c != "base"], N_BOOT, SEED)
        bb.insert(0, "model", model)
        sboots.append(bb)
        log(f"  새 수신처 구간 {model}")
    save(pd.DataFrame(srows), "control_segment")
    save(pd.concat(sboots, ignore_index=True), "control_segment_boot")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print("\n== 최종 지표\n" + pd.DataFrame(res).round(4).to_string(index=False))
        print("\n== 부트스트랩\n" + pd.concat(boots).round(4).to_string(index=False))
        print("\n== 새 수신처 구간\n" + pd.DataFrame(srows).round(4).to_string(index=False))


def stage_rejudge():
    """select의 저장 결과(M1·피처 빼기·값 순도)로 생성 조건 연결과 판정만 다시 계산 (모델 학습 없음)."""
    df, y, tr, te, fit, val = data()
    out = {}
    for kind, feats in [("base", FEATS10), ("hist", HIST8)]:
        m1 = pd.read_csv(OUT / f"{TAG}_{kind}_m1.csv")
        abl = pd.read_csv(OUT / f"{TAG}_{kind}_ablation.csv").fillna({"removed": ""})
        pur = pd.read_csv(OUT / f"{TAG}_{kind}_purity.csv")
        gen = generation_link(df, y, tr, feats)
        p_all = abl.loc[abl["mode"] == "전체", "pr_auc"].iloc[0]
        thr = B_FRAC * (p_all - y[val].mean())
        j = judge(feats, dict(zip(m1["feature"], m1["pr_auc"])), pur, gen, abl, thr)
        save(gen, f"{kind}_genlink")
        save(j, f"{kind}_judgement")
        out[kind] = j.loc[j["rule_dependent"], "feature"].tolist()
        log(f"[{kind} 판정] B 기준 {thr:.4f} → 규칙 의존: {out[kind]}\n"
            + j.drop(columns=["B_gen_types", "A_regions"]).round(4).to_string(index=False))
    base_final = [f for f in FEATS10 if f not in out["base"]]
    hist_final = [f for f in HIST8 if f not in out["hist"]]
    JUDGE.write_text(json.dumps({"base_rule_dependent": out["base"], "base_final": base_final,
                                 "hist_rule_dependent": out["hist"], "hist_final": hist_final}, ensure_ascii=False, indent=1),
                     encoding="utf-8")
    log(f"판정 저장 → base {base_final} / 이력 {hist_final}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["all", "select", "rejudge", "final", "report"])
    ap.add_argument("--models", nargs="+", default=["LGBM", "RF"], choices=["LGBM", "RF"])
    ap.add_argument("--conds", nargs="+", default=None)
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    steps = {"select": stage_select, "rejudge": stage_rejudge, "final": lambda: stage_final(a.models, a.conds),
             "report": stage_report}
    for s in (["select", "final", "report"] if a.stage == "all" else [a.stage]):
        steps[s]()
