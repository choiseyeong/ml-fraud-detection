"""C 실험 (로컬 전용, experiment_log 기록 안 함). holdout은 읽지 않는다.

이체: 거래금액 >= 200만 (common.filter_high_amount) 안에서 학습·평가.
카드: B의 구간(step3_card_by_type.segment_masks: seg17, seg09, seg03) 안에서 학습·평가.
피처는 전체 데이터로 먼저 계산(step3_feature_cache 캐시)한 뒤 구간으로 자른다.
모델: common.get_baseline_models()["LGBM"] (n_estimators=100, max_delta_step=1).
지표: PR-AUC, ROC-AUC, recall@FPR1%(구간 전체), 유형별 recall@구간 안 FPR10%/5%
      (임계값 = 구간 dev 정상 거래 점수 기준), 조건 차이는 paired bootstrap 500.
"""
from __future__ import annotations
import argparse, json
import numpy as np, pandas as pd
from scipy import sparse
from sklearn.base import clone
from sklearn.metrics import average_precision_score, roc_auc_score
from common import PROCESSED_DIR, HIGH_AMOUNT_THRESHOLD, filter_high_amount, get_baseline_models, load_split, recall_at_fpr
from step0_baseline import prepare_features, TRANSFER_NUMERIC, TRANSFER_CATEGORICAL, CARD_NUMERIC, CARD_CATEGORICAL
import step3_feature_cache

SPLITS = ["official", "customer_time"]
FPRS = [(0.10, "r@fpr10"), (0.05, "r@fpr5")]
RCV7 = ["rcv_n_past", "rcv_n_senders", "rcv_is_new_sender", "rcv_time_since_last",
        "rcv_count_same_day", "rcv_count_7d", "rcv_sender_share_7d"]
N_BOOT = 500


def thr_at_fpr(score_normal, fpr):
    s = np.sort(score_normal)[::-1]
    k = int(np.floor(fpr * len(s)))
    return s[min(k, len(s) - 1)]                     # score > thr → FPR ≤ fpr


def metrics(y, p, typ, types):
    out = {"pr_auc": average_precision_score(y, p), "roc_auc": roc_auc_score(y, p),
           "r@fpr1_all": recall_at_fpr(y, p, 0.01)}
    for f, name in FPRS:
        thr = thr_at_fpr(p[y == 0], f)
        out[f"{name}_all"] = float((p[y == 1] > thr).mean())
        for t in types:
            m = typ == t
            out[f"{name}_t{t}"] = float((p[m] > thr).mean()) if m.any() else np.nan
    return out


class Data:
    def __init__(self, kind):
        self.kind = kind
        raw = pd.read_parquet(PROCESSED_DIR / f"{kind}_raw.parquet")
        X, y, names = prepare_features(raw, kind)
        self.X, self.y, self.base_names = X.tocsr(), y, names
        num, cat = (TRANSFER_NUMERIC, TRANSFER_CATEGORICAL) if kind == "transfer" else (CARD_NUMERIC, CARD_CATEGORICAL)
        self.groups = {}
        for j, nm in enumerate(names):
            g = nm if nm in num + ["month", "day_of_week"] else max((c for c in cat if nm.startswith(c + "_")), key=len)
            self.groups.setdefault(g, []).append(j)
        t = raw["이상거래유형"].astype("string")
        if kind == "transfer":
            t = t.str.replace(r"\.0$", "", regex=True)
        t = t.fillna("정상"); t[raw["이상거래여부"] == 0] = "정상"
        self.typ = t.to_numpy()
        self.raw = raw
        self.extra = {nm: step3_feature_cache.get(kind, nm, raw=raw) for nm in
                      (["snd", "sndv2", "rcv", "flow"] if kind == "transfer" else ["snd", "sndv2"])}

    def matrix(self, rows, base_drop=(), extra_cols=()):
        keep = [j for g, js in self.groups.items() if g not in base_drop for j in js]
        Xb = self.X[rows][:, keep]
        if not extra_cols:
            return Xb
        E = np.column_stack([self.extra[src][c].to_numpy(np.float32)[rows] for src, c in extra_cols])
        return sparse.hstack([Xb, sparse.csr_matrix(np.nan_to_num(E, nan=np.nan))], format="csr")


def fit_predict(D, tr, dv, base_drop=(), extra=()):
    m = clone(get_baseline_models()["LGBM"])
    Xtr, Xdv = D.matrix(tr, base_drop, extra), D.matrix(dv, base_drop, extra)
    m.fit(Xtr, D.y[tr])
    return m, m.predict_proba(Xdv)[:, 1]


def boot_delta(y, typ, types, pa, pb, seed=0):
    """paired bootstrap: (B - A) 지표 차이 평균, 95% CI, P(delta>0)."""
    rng = np.random.default_rng(seed)
    n = len(y); res = []
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        if y[i].sum() == 0 or (y[i] == 0).sum() == 0: continue
        ma, mb = metrics(y[i], pa[i], typ[i], types), metrics(y[i], pb[i], typ[i], types)
        res.append({k: mb[k] - ma[k] for k in ma})
    R = pd.DataFrame(res)
    return pd.DataFrame({"mean": R.mean(), "lo": R.quantile(.025), "hi": R.quantile(.975), "p_gt0": (R > 0).mean()})
