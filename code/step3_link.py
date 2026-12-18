"""lnk_ 피처: 계산(고액 행) + 느린 참조 검증 + 분포·단독 AUC + 고액 구간 실험 + 반복 분할."""
import sys, time
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from common import HIGH_AMOUNT_THRESHOLD, PROCESSED_DIR, load_split, out_dir
from preprocess import to_common_format
from features import V2_COLS
from step3_link_features import make_link_features, LNK_COLS
import step3_exp_common as E

OUT = out_dir(sys.argv); STAGES = sys.argv[2:] or ["verify", "dist", "exp"]
cache = PROCESSED_DIR / "transfer_lnk_features.parquet"
raw = pd.read_parquet(PROCESSED_DIR / "transfer_raw.parquet")
hi = raw["거래금액"].to_numpy() >= HIGH_AMOUNT_THRESHOLD
if "compute" in STAGES or not cache.exists():
    c = to_common_format(raw, "transfer"); t0 = time.time()
    L = make_link_features(c, np.flatnonzero(hi)); L.to_parquet(cache)
    print(f"계산 {hi.sum():,}행 {time.time()-t0:.0f}s", flush=True)
L = pd.read_parquet(cache)

if "verify" in STAGES:
    c = to_common_format(raw, "transfer")
    rng = np.random.default_rng(1); smp = rng.choice(np.flatnonzero(hi), 300, replace=False)
    # B가 송금자로 등장하는 행을 일부러 섞음
    sset = set(c["sender"]); bs = np.flatnonzero(hi & c["receiver"].isin(sset).to_numpy())
    smp = np.unique(np.r_[smp, rng.choice(bs, min(100, len(bs)), replace=False)])
    bad = dict.fromkeys(LNK_COLS, 0)
    for i in smp:
        a, b, ti = c.at[i, "sender"], c.at[i, "receiver"], c.at[i, "time"]
        P = c[c["time"] < ti]
        bo, bi = P[P["sender"] == b], P[P["receiver"] == b]
        ao, ai = P[P["sender"] == a], P[P["receiver"] == a]
        w = lambda d, s: d[d["time"] >= ti - pd.Timedelta(seconds=s)]
        in24 = w(bi, 86400)["amount"].sum()
        NA = (set(ao["receiver"]) | set(ai["sender"])) - {a, b}; NB = (set(bo["receiver"]) | set(bi["sender"])) - {a, b}
        SB = set(w(bi, 30 * 86400)["sender"]) - {a}; RA = set(w(ao, 30 * 86400)["receiver"]) - {b}
        sRA = set(w(P[P["receiver"].isin(RA)], 30 * 86400)["sender"])
        ref = [len(bo), len(w(bo, 86400)), w(bo, 86400)["amount"].sum() / in24 if in24 > 0 else np.nan,
               int((bo["receiver"] == a).sum()), bo.loc[bo["receiver"] == a, "amount"].sum(), len(NA & NB),
               len(set(w(bi, 7 * 86400)["sender"]) - {a}), len(SB & sRA)]
        for col, x in zip(LNK_COLS, ref):
            y = L.at[i, col]
            if not ((np.isnan(x) and np.isnan(y)) or np.isclose(x, y)): bad[col] += 1
    print(f"참조 비교 {len(smp)}행 불일치:", bad)

typ = raw["이상거래유형"].astype("string").str.replace(r"\.0$", "", regex=True).fillna("정상"); typ[raw["이상거래여부"] == 0] = "정상"
nh = np.ones(len(raw), bool)
for sp in ["official", "customer", "time", "customer_time"]: nh[load_split("transfer", sp, "holdout").to_numpy()] = False
pool = np.flatnonzero(hi & nh)

if "dist" in STAGES:
    rows = []
    for col in LNK_COLS:
        x = L[col].to_numpy()[pool]; ty = typ.to_numpy()[pool]
        r = {"feature": col, "0인 비율(정상)": np.mean(x[ty == "정상"] == 0), "NaN 비율": np.mean(np.isnan(x))}
        for tt in ["1", "2", "3", "4", "5"]:
            r[f"0인 비율({tt})"] = np.mean(x[ty == tt] == 0)
            m = (ty == tt) | (ty == "정상"); xx = np.nan_to_num(x[m], nan=-1)
            auc = roc_auc_score((ty[m] == tt).astype(int), xx) if len(np.unique(xx)) > 1 else 0.5
            r[f"AUC({tt})"] = max(auc, 1 - auc)
        rows.append(r)
    D = pd.DataFrame(rows); D.to_csv(f"{OUT}/link_dist_auc.csv", index=False, encoding="utf-8-sig")
    print(D.round(3).to_string(index=False))

if "exp" in STAGES:
    Dd = E.Data("transfer"); Dd.extra["lnk"] = L
    S = [("snd", c) for c in Dd.extra["snd"].columns] + [("sndv2", c) for c in V2_COLS]
    R = [("rcv", c) for c in E.RCV7]
    L12 = [("lnk", c) for c in LNK_COLS[:5]]; L3 = [("lnk", "lnk_common_cp")]; L3b = [("lnk", c) for c in LNK_COLS[6:]]
    conds = {"둘 다(snd19+rcv7)": S + R, "+ ①② B재송금·상호": S + R + L12, "+ ③ 공통거래처": S + R + L3,
             "+ ③' 바꾼 버전": S + R + L3b, "+ lnk 전부": S + R + L12 + L3 + L3b, "C만(기본)": [], "C + lnk 전부": L12 + L3 + L3b}
    TY = ["1", "2", "3", "4", "5"]; rows, bs = [], []
    def run(label, tr, dv):
        y, ty = Dd.y[dv], Dd.typ[dv]; P = {}
        for c, ex in conds.items():
            _, P[c] = E.fit_predict(Dd, tr, dv, extra=ex)
            rows.append({"split": label, "cond": c, **E.metrics(y, P[c], ty, TY)})
        return y, ty, P
    for sp in ["official", "customer_time"]:
        tr = load_split("transfer", sp, "train").to_numpy(); dv = load_split("transfer", sp, "dev").to_numpy()
        y, ty, P = run(sp, tr[hi[tr]], dv[hi[dv]])
        for a, b in [("둘 다(snd19+rcv7)", "+ lnk 전부"), ("둘 다(snd19+rcv7)", "+ ③' 바꾼 버전"), ("C만(기본)", "C + lnk 전부")]:
            d = E.boot_delta(y, ty, TY, P[a], P[b]); d.insert(0, "metric", d.index); d.insert(0, "pair", f"{b} - {a}"); d.insert(0, "split", sp); bs.append(d)
        print(f"  {sp} done", flush=True)
    from sklearn.model_selection import GroupShuffleSplit
    acct = raw["출금계좌일련번호"].astype(str).to_numpy()
    for s in range(5):
        a_, b_ = next(GroupShuffleSplit(1, test_size=0.2, random_state=s).split(pool, groups=acct[pool]))
        run(f"resplit{s}", pool[a_], pool[b_]); print(f"  resplit{s} done", flush=True)
    Rr = pd.DataFrame(rows); Rr.to_csv(f"{OUT}/link_conditions.csv", index=False, encoding="utf-8-sig")
    B = pd.concat(bs); B.to_csv(f"{OUT}/link_bootstrap.csv", index=False, encoding="utf-8-sig")
    cols = ["pr_auc", "r@fpr10_all"] + [f"r@fpr10_t{t}" for t in TY]
    print(Rr[~Rr.split.str.startswith("resplit")][["split", "cond"] + cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    rs = Rr[Rr.split.str.startswith("resplit")]
    piv = rs.set_index(["split", "cond"])["pr_auc"].unstack()
    for a, b in [("둘 다(snd19+rcv7)", c) for c in list(conds)[1:5]] + [("C만(기본)", "C + lnk 전부")]:
        d = piv[b] - piv[a]; print(f"  반복5회 PR-AUC {b} - {a}: {d.mean():+.4f} ± {d.std():.4f} (양수 {int((d>0).sum())}/5)")
    print(B[B.metric.isin(["pr_auc", "r@fpr10_all"])].to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
