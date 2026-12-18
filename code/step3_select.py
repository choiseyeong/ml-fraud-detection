"""할 일 1 마무리: 보내는 쪽 이력 피처 고르기 (이체 200만 원 이상, 기본 8개 고정). 로컬 전용.
중요도와 세트 선택은 train 안에서만 (gain: train 전체 학습, 선택: train 안 고객 단위 3-fold 교차검증).
고른 세트 규칙: 중요도 순으로 하나씩 더하며, 교차검증 PR-AUC가 19개 전부의 교차검증 값 - 0.005 이상이 되는 가장 작은 개수.
"""
import sys
import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from common import HIGH_AMOUNT_THRESHOLD, get_baseline_models, load_split, out_dir
from features import V2_COLS
import step3_exp_common as E

OUT = out_dir(sys.argv); TOL = 0.005
D = E.Data("transfer"); raw = D.raw
hi = raw["거래금액"].to_numpy() >= HIGH_AMOUNT_THRESHOLD
acct = raw["출금계좌일련번호"].astype(str).to_numpy()
ALL = [("snd", c) for c in D.extra["snd"].columns] + [("sndv2", c) for c in V2_COLS]
NAME = {f: f[1] for f in ALL}
BEH = ["snd_n_past", "snd_is_new_receiver", "snd_time_since_last", "snd_count_same_day", "snd_count_7d"]
PAT = ["snd_hour_dev", "snd_count_ratio_7d_30d"]
pick = lambda names: [f for f in ALL if f[1] in names]
TY = ["1", "2", "3", "4", "5"]

def gain_rank(tr):
    m = clone(get_baseline_models()["LGBM"]); m.fit(D.matrix(tr, extra_cols=ALL), D.y[tr])
    g = m.booster_.feature_importance("gain")[-len(ALL):]
    return [ALL[i][1] for i in np.argsort(-g)], dict(zip([f[1] for f in ALL], g / g.sum()))

def cv_score(tr, feats):
    sc = []
    for a, b in GroupKFold(3).split(tr, groups=acct[tr]):
        _, p = E.fit_predict(D, tr[a], tr[b], extra=feats)
        sc.append(average_precision_score(D.y[tr[b]], p))
    return float(np.mean(sc))

nh = np.ones(len(raw), bool)
for sp in ["official", "customer", "time", "customer_time"]: nh[load_split("transfer", sp, "holdout").to_numpy()] = False
pool = np.flatnonzero(hi & nh)
splits = []
for sp in ["official", "customer_time"]:
    tr = load_split("transfer", sp, "train").to_numpy(); dv = load_split("transfer", sp, "dev").to_numpy()
    splits.append((sp, tr[hi[tr]], dv[hi[dv]]))
for s in range(5):
    a, b = next(GroupShuffleSplit(1, test_size=0.2, random_state=s).split(pool, groups=acct[pool]))
    splits.append((f"resplit{s}", pool[a], pool[b]))

rows, sel_rows, imp_rows, bs = [], [], [], []
for sp, tr, dv in splits:
    rank, share = gain_rank(tr)
    imp_rows += [{"split": sp, "rank": i + 1, "feature": f, "gain_share": share[f]} for i, f in enumerate(rank)]
    cv = {k: cv_score(tr, pick(rank[:k])) for k in range(1, len(ALL) + 1)}
    cv[0] = cv_score(tr, [])
    kstar = min(k for k in range(1, 20) if cv[k] >= cv[19] - TOL)
    sel_rows += [{"split": sp, "k": k, "cv_pr_auc": v, "added": rank[k - 1] if k else ""} for k, v in sorted(cv.items())]
    sets = {"기본 8개만": [], "상위 3개": pick(rank[:3]), "상위 5개": pick(rank[:5]), "행동 5개": pick(BEH),
            "행동 5개 + 패턴 변화 2개": pick(BEH + PAT), f"고른 세트": pick(rank[:kstar]), "19개 전부": ALL}
    y, ty = D.y[dv], D.typ[dv]; P = {}
    for c, ex in sets.items():
        _, P[c] = E.fit_predict(D, tr, dv, extra=ex)
        rows.append({"split": sp, "set": c, "n_feat": len(ex), "features": ",".join(f[1] for f in ex), **E.metrics(y, P[c], ty, TY)})
    if not sp.startswith("resplit"):
        for c in sets:
            if c == "19개 전부": continue
            d = E.boot_delta(y, ty, TY, P["19개 전부"], P[c]); d.insert(0, "metric", d.index); d.insert(0, "pair", f"{c} - 19개 전부"); d.insert(0, "split", sp); bs.append(d)
    print(f"  {sp} done: 고른 세트 {kstar}개 = {rank[:kstar]}", flush=True)

R = pd.DataFrame(rows); R.to_csv(f"{OUT}/select_conditions.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(sel_rows).to_csv(f"{OUT}/select_forward_cv.csv", index=False, encoding="utf-8-sig")
I = pd.DataFrame(imp_rows); I.to_csv(f"{OUT}/select_train_importance.csv", index=False, encoding="utf-8-sig")
B = pd.concat(bs); B.to_csv(f"{OUT}/select_bootstrap.csv", index=False, encoding="utf-8-sig")
f3 = lambda v: f"{v:.3f}"
print(R[~R.split.str.startswith("resplit")][["split", "set", "n_feat", "pr_auc", "r@fpr10_all"] + [f"r@fpr10_t{t}" for t in TY]].to_string(index=False, float_format=f3))
print(R[~R.split.str.startswith("resplit")][["split", "set", "features"]].to_string(index=False))
rs = R[R.split.str.startswith("resplit")]
piv = rs.set_index(["split", "set"])["pr_auc"].unstack()
for c in piv.columns:
    d = piv[c] - piv["19개 전부"]
    print(f"  반복5회 {c}: PR-AUC {piv[c].mean():.3f}±{piv[c].std():.3f}, 19개 대비 {d.mean():+.4f}±{d.std():.4f}, n={rs[rs.set==c].n_feat.tolist()}")
print(rs[rs.set == "고른 세트"][["split", "n_feat", "features"]].to_string(index=False))
print(I.groupby("feature").agg(mean_rank=("rank", "mean"), mean_share=("gain_share", "mean")).sort_values("mean_rank").round(3).to_string())
print(B[B.metric.isin(["pr_auc", "r@fpr10_all"])].to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
