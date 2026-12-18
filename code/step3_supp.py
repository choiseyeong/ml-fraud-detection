"""C 보완 실험 (로컬 전용): auc / ablation / variance. holdout은 어떤 분할의 것이든 쓰지 않는다."""
import sys, time
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from common import HIGH_AMOUNT_THRESHOLD, load_split, out_dir
from features import V2_COLS
from step3_card_by_type import segment_masks
import step3_exp_common as E

OUT, STAGES = out_dir(sys.argv), sys.argv[2:] or ["auc", "ablation", "variance"]
SPLITS_ALL = ["official", "customer", "time", "customer_time"]
f3 = lambda v: f"{v:.3f}"
GROUPS = {"split": ["snd_pair_n_24h", "snd_pair_sum_24h", "snd_pair_n_72h", "snd_pair_sum_72h", "snd_n_24h", "snd_n_similar_amt_24h"],
          "pattern": ["snd_hour_dev", "snd_count_ratio_7d_30d"], "amount": ["snd_exceeds_past_max", "snd_amount_pctile"]}

def no_holdout(kind, n):
    m = np.ones(n, bool)
    for sp in SPLITS_ALL:
        m[load_split(kind, sp, "holdout").to_numpy()] = False
    return m

def single_auc(D, rows, types, feats, scope):
    out = []
    for src, c in feats:
        x = D.extra[src][c].to_numpy(float)[rows]
        x = np.where(np.isnan(x), np.nanmin(x) - 1 if np.isfinite(np.nanmin(x)) else -1, x)   # NaN = 가장 낮은 값
        typ = D.typ[rows]
        for t in types:
            m = (typ == t) | (typ == "정상")
            if (typ == t).sum() < 5: continue
            auc = roc_auc_score((typ[m] == t).astype(int), x[m])
            out.append({"scope": scope, "feature": c, "group": src, "type": t, "n_type": int((typ == t).sum()),
                        "auc": auc, "auc_sep": max(auc, 1 - auc)})
    return out

if "auc" in STAGES:
    rows = []
    D = E.Data("transfer"); hi = D.raw["거래금액"].to_numpy() >= HIGH_AMOUNT_THRESHOLD
    pool = np.flatnonzero(hi & no_holdout("transfer", len(D.y)))
    feats = [("snd", c) for c in D.extra["snd"].columns] + [("sndv2", c) for c in V2_COLS] + \
            [("rcv", c) for c in E.RCV7] + [("flow", c) for c in D.extra["flow"].columns]
    rows += single_auc(D, pool, ["1", "2", "3", "4", "5", "7"], feats, "transfer>=200만")
    Dc = E.Data("card"); masks = {k: v.to_numpy() for k, v in segment_masks(Dc.raw).items()}
    nh = no_holdout("card", len(Dc.y))
    fc = [("snd", c) for c in Dc.extra["snd"].columns] + [("sndv2", c) for c in V2_COLS]
    for seg in ["seg03", "seg17"]:
        rows += single_auc(Dc, np.flatnonzero(masks[seg] & nh), ["03", "17", "09", "05"], fc, f"card {seg}")
    A = pd.DataFrame(rows); A["flag"] = np.where(A.auc_sep >= .99, ">=0.99", np.where(A.auc_sep >= .95, ">=0.95", ""))
    A.to_csv(f"{OUT}/supp_single_feature_auc.csv", index=False, encoding="utf-8-sig")
    print(A[A.flag != ""].sort_values("auc_sep", ascending=False).to_string(index=False, float_format=f3))
    piv = A[A.scope == "transfer>=200만"].pivot(index="feature", columns="type", values="auc_sep")
    print(piv.to_string(float_format=f3))
    for seg in ["card seg03", "card seg17"]:
        print(seg); print(A[A.scope == seg].pivot(index="feature", columns="type", values="auc_sep").to_string(float_format=f3))

if "ablation" in STAGES:
    D = E.Data("transfer"); hi = D.raw["거래금액"].to_numpy() >= HIGH_AMOUNT_THRESHOLD
    TYPES = ["1", "2", "3", "4", "5", "7"]
    SND9 = [("snd", c) for c in D.extra["snd"].columns]; NEW = [("sndv2", c) for c in V2_COLS]
    conds = {"C+snd9": SND9, **{f"C+snd9+{g}": SND9 + [("sndv2", c) for c in cs] for g, cs in GROUPS.items()}, "C+snd9+new": SND9 + NEW}
    rows, bs, drop, imp = [], [], [], []
    for sp in ["official", "customer_time"]:
        tr = load_split("transfer", sp, "train").to_numpy(); dv = load_split("transfer", sp, "dev").to_numpy()
        tr, dv = tr[hi[tr]], dv[hi[dv]]; y, typ = D.y[dv], D.typ[dv]; P = {}
        for c, ex in conds.items():
            m, P[c] = E.fit_predict(D, tr, dv, extra=ex)
            rows.append({"split": sp, "cond": c, **E.metrics(y, P[c], typ, TYPES)})
            if c == "C+snd9+new":
                names = [g for g, js in D.groups.items() for _ in js] + [x for _, x in ex]
                g = pd.Series(m.booster_.feature_importance("gain"), index=names).groupby(level=0).sum()
                imp.append(pd.DataFrame({"split": sp, "feature": g.index, "gain_share": g.values / g.sum()}))
        for c in conds:
            if c == "C+snd9": continue
            d = E.boot_delta(y, typ, TYPES, P["C+snd9"], P[c]); d.insert(0, "metric", d.index)
            d.insert(0, "pair", f"{c} - C+snd9"); d.insert(0, "split", sp); bs.append(d)
        m0 = E.metrics(y, P["C+snd9+new"], typ, TYPES)
        for f in V2_COLS:
            _, p = E.fit_predict(D, tr, dv, extra=[x for x in SND9 + NEW if x[1] != f])
            mm = E.metrics(y, p, typ, TYPES)
            drop.append({"split": sp, "dropped": f, **{k: mm[k] - m0[k] for k in m0}})
        print(f"  ablation {sp} done", flush=True)
    R, B, Dr, I = pd.DataFrame(rows), pd.concat(bs), pd.DataFrame(drop), pd.concat(imp)
    R.to_csv(f"{OUT}/supp_group_ablation.csv", index=False, encoding="utf-8-sig")
    B.to_csv(f"{OUT}/supp_group_ablation_bootstrap.csv", index=False, encoding="utf-8-sig")
    Dr.to_csv(f"{OUT}/supp_new_drop_one.csv", index=False, encoding="utf-8-sig")
    I.sort_values(["split", "gain_share"], ascending=[True, False]).to_csv(f"{OUT}/supp_gain_C+snd9+new.csv", index=False, encoding="utf-8-sig")
    print(R[["split", "cond", "pr_auc", "r@fpr10_all"] + [f"r@fpr10_t{t}" for t in TYPES[:5]]].to_string(index=False, float_format=f3))
    print(B[B.metric.isin(["pr_auc", "r@fpr10_all", "r@fpr10_t1", "r@fpr10_t2", "r@fpr10_t3", "r@fpr10_t4"])].to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
    print(Dr[["split", "dropped", "pr_auc", "r@fpr10_all"] + [f"r@fpr10_t{t}" for t in TYPES[:4]]].sort_values(["split", "pr_auc"]).to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
    for sp in ["official", "customer_time"]:
        print(sp); print(I[I.split == sp].sort_values("gain_share", ascending=False).head(15).to_string(index=False, float_format=f3))

def resplits(kind, rows_ok, group_col, n=5):
    pool = np.flatnonzero(rows_ok)
    for s in range(n):
        gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=s)
        a, b = next(gss.split(pool, groups=group_col[pool]))
        yield f"resplit{s}", pool[a], pool[b]

if "variance" in STAGES:
    D = E.Data("transfer"); hi = D.raw["거래금액"].to_numpy() >= HIGH_AMOUNT_THRESHOLD
    TYPES = ["1", "2", "3", "4", "5", "7"]
    SND9 = [("snd", c) for c in D.extra["snd"].columns]; NEW = [("sndv2", c) for c in V2_COLS]
    RCV7 = [("rcv", c) for c in E.RCV7]; FLOW = [("flow", c) for c in D.extra["flow"].columns]
    conds = {"C": [], "C+snd9": SND9, "C+snd9+new": SND9 + NEW, "C+rcv7": RCV7,
             "C+snd9+new+rcv7": SND9 + NEW + RCV7, "C+snd9+new+rcv7+flow": SND9 + NEW + RCV7 + FLOW}
    # (a) seed: 이 LGBM 설정(subsample=1, colsample=1)은 seed와 무관한지 확인
    tr = load_split("transfer", "official", "train").to_numpy(); dv = load_split("transfer", "official", "dev").to_numpy()
    tr, dv = tr[hi[tr]], dv[hi[dv]]
    ps = []
    for sd in [42, 0, 1, 2, 3]:
        from sklearn.base import clone
        from common import get_baseline_models
        m = clone(get_baseline_models()["LGBM"]).set_params(random_state=sd)
        m.fit(D.matrix(tr, extra_cols=SND9 + NEW), D.y[tr]); ps.append(m.predict_proba(D.matrix(dv, extra_cols=SND9 + NEW))[:, 1])
    seed_diff = max(np.abs(p - ps[0]).max() for p in ps)
    print(f"seed 42,0,1,2,3 예측 최대 차이: {seed_diff:.2e}")
    # (b) 고정 분할 3개 + 반복 고객 분할 5회 (holdout 전부 제외한 풀)
    rows = []
    def run(label, tr, dv):
        y, typ = D.y[dv], D.typ[dv]
        for c, ex in conds.items():
            _, p = E.fit_predict(D, tr, dv, extra=ex)
            rows.append({"split": label, "cond": c, "n_dev": len(dv), **{f"n_t{t}": int((typ == t).sum()) for t in TYPES}, **E.metrics(y, p, typ, TYPES)})
    for sp in ["official", "customer", "customer_time"]:
        tr = load_split("transfer", sp, "train").to_numpy(); dv = load_split("transfer", sp, "dev").to_numpy()
        run(sp, tr[hi[tr]], dv[hi[dv]]); print(f"  {sp} done", flush=True)
    snd_acct = D.raw["출금계좌일련번호"].astype(str).to_numpy()
    for lab, tr, dv in resplits("transfer", hi & no_holdout("transfer", len(D.y)), snd_acct):
        run(lab, tr, dv); print(f"  {lab} done", flush=True)
    R = pd.DataFrame(rows); R.to_csv(f"{OUT}/supp_variance_transfer.csv", index=False, encoding="utf-8-sig")
    cols = ["pr_auc", "r@fpr10_all"] + [f"r@fpr10_t{t}" for t in TYPES[:5]]
    rs = R[R.split.str.startswith("resplit")]
    agg = rs.groupby("cond", sort=False)[cols].agg(["mean", "std"])
    agg.to_csv(f"{OUT}/supp_variance_transfer_summary.csv", encoding="utf-8-sig")
    print(R[~R.split.str.startswith("resplit")][["split", "cond"] + cols].to_string(index=False, float_format=f3))
    print(rs.groupby("cond", sort=False)[[f"n_t{t}" for t in TYPES]].mean().iloc[0].to_string())
    print(pd.DataFrame({c: agg[c]["mean"].map(f3) + "±" + agg[c]["std"].map(f3) for c in cols}).to_string())
    # 반복 분할에서 짝 차이 (같은 분할 안 B - A) 평균±std, 양수 비율
    piv = rs.set_index(["split", "cond"])["pr_auc"].unstack()
    for a, b in [("C", "C+snd9"), ("C+snd9", "C+snd9+new"), ("C", "C+rcv7"), ("C+snd9+new", "C+snd9+new+rcv7"), ("C+snd9+new+rcv7", "C+snd9+new+rcv7+flow")]:
        d = piv[b] - piv[a]; print(f"  PR-AUC {b} - {a}: {d.mean():+.3f} ± {d.std():.3f} (양수 {int((d > 0).sum())}/5)")
    # 카드 seg03
    Dc = E.Data("card"); seg = segment_masks(Dc.raw)["seg03"].to_numpy()
    S9 = [("snd", c) for c in Dc.extra["snd"].columns]; N2 = [("sndv2", c) for c in V2_COLS]
    cc = {"card_base": [], "+snd9": S9, "+snd9+new": S9 + N2}; rows = []
    def runc(label, tr, dv):
        y, typ = Dc.y[dv], Dc.typ[dv]
        for c, ex in cc.items():
            _, p = E.fit_predict(Dc, tr, dv, extra=ex)
            rows.append({"split": label, "cond": c, "n_dev_normal": int((y == 0).sum()), **E.metrics(y, p, typ, ["03", "17", "09"])})
    for sp in ["official", "customer", "customer_time"]:
        tr = load_split("card", sp, "train").to_numpy(); dv = load_split("card", sp, "dev").to_numpy()
        runc(sp, tr[seg[tr]], dv[seg[dv]])
    for lab, tr, dv in resplits("card", seg & no_holdout("card", len(Dc.y)), Dc.raw["카드KEY"].astype(str).to_numpy()):
        runc(lab, tr, dv)
    C = pd.DataFrame(rows); C.to_csv(f"{OUT}/supp_variance_card_seg03.csv", index=False, encoding="utf-8-sig")
    cc_cols = ["pr_auc", "r@fpr10_all", "r@fpr10_t03"]
    print(C[~C.split.str.startswith("resplit")][["split", "cond", "n_dev_normal"] + cc_cols].to_string(index=False, float_format=f3))
    ag = C[C.split.str.startswith("resplit")].groupby("cond", sort=False)[cc_cols].agg(["mean", "std"])
    ag.to_csv(f"{OUT}/supp_variance_card_seg03_summary.csv", encoding="utf-8-sig")
    print(pd.DataFrame({c: ag[c]["mean"].map(f3) + "±" + ag[c]["std"].map(f3) for c in cc_cols}).to_string())
