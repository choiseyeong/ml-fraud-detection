"""받는 쪽 확장(rcvx_) 19개: 보내는 쪽 19개(make_sender_features 9 + v2 10)를 받는 계좌 기준으로.
구현: 공통 형식에서 sender ↔ receiver를 바꿔 같은 (검증된) 함수에 넣음. 이체만, 로컬 전용.
같은 쌍(A,B) 피처(pair_*)는 보내는 쪽 것과 값이 같음(같은 쌍을 셈) → 표시만 하고 그대로 둠."""
import sys, time
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from common import HIGH_AMOUNT_THRESHOLD, PROCESSED_DIR, load_split, out_dir
from preprocess import to_common_format
from features import make_sender_features, make_sender_features_v2
import step3_exp_common as E
OUT = out_dir(sys.argv); ST = sys.argv[2:] or ["verify", "auc", "exp"]
cache = PROCESSED_DIR / "transfer_rcvx_features.parquet"
raw = pd.read_parquet(PROCESSED_DIR / "transfer_raw.parquet")
hi = raw["거래금액"].to_numpy() >= HIGH_AMOUNT_THRESHOLD
if "compute" in ST or not cache.exists():
    c = to_common_format(raw, "transfer"); sw = c.rename(columns={"sender": "receiver", "receiver": "sender"})
    t0 = time.time(); X = pd.concat([make_sender_features(sw), make_sender_features_v2(sw)], axis=1)
    X.columns = ["rcvx_" + k[4:] for k in X.columns]; X.to_parquet(cache); print(f"계산 {time.time()-t0:.0f}s", X.columns.tolist())
X = pd.read_parquet(cache)
if "verify" in ST:
    c = to_common_format(raw, "transfer"); rng = np.random.default_rng(3); smp = rng.choice(np.flatnonzero(hi), 300, replace=False)
    bad = dict.fromkeys(["n_past", "is_new_sender", "count_7d", "avg_amount_7d", "hour_dev", "amount_pctile", "n_24h"], 0)
    byr = {r: g for r, g in c[c["receiver"].isin(c["receiver"].iloc[smp])].groupby("receiver")}
    for i in smp:
        r = c.iloc[i]; g = byr[r["receiver"]]; t, a = r["time"], r["amount"]; P = g[g["time"] < t]
        w = lambda h: P[P["time"] >= t - pd.Timedelta(hours=h)]
        w7 = w(24 * 7)
        ang = P["time"].dt.hour / 24 * 2 * np.pi
        mh = (np.arctan2(np.sin(ang).sum(), np.cos(ang).sum()) % (2 * np.pi)) / (2 * np.pi) * 24 if len(P) else np.nan
        d = abs(t.hour - mh) if len(P) else np.nan
        ref = {"n_past": len(P), "is_new_sender": float((P["sender"] == r["sender"]).sum() == 0), "count_7d": len(w7),
               "avg_amount_7d": w7["amount"].mean() if len(w7) else np.nan, "hour_dev": min(d, 24 - d) if len(P) else np.nan,
               "amount_pctile": ((P["amount"] < a).sum() + 0.5 * (P["amount"] == a).sum()) / len(P) if len(P) else np.nan, "n_24h": len(w(24))}
        col = {"n_past": "rcvx_n_past", "is_new_sender": "rcvx_is_new_receiver", "count_7d": "rcvx_count_7d", "avg_amount_7d": "rcvx_avg_amount_7d",
               "hour_dev": "rcvx_hour_dev", "amount_pctile": "rcvx_amount_pctile", "n_24h": "rcvx_n_24h"}
        for k, v in ref.items():
            y = X.iloc[i][col[k]]
            if not ((np.isnan(v) and np.isnan(y)) or np.isclose(v, y)): bad[k] += 1
    print("참조 비교 300행 불일치:", bad)
    S = pd.read_parquet(PROCESSED_DIR / "transfer_snd_features.parquet")
    q = lambda s: {"중앙값": s.median(), "25%": s.quantile(.25), "75%": s.quantile(.75), "90%": s.quantile(.9), "이력 0 비율": (s == 0).mean()}
    dist = pd.DataFrame({"받는 계좌 과거 수신 수": q(X["rcvx_n_past"][hi]), "보내는 계좌 과거 송금 수": q(S["snd_n_past"][hi])}).T
    typ = raw["이상거래여부"].to_numpy()[hi]
    for lab, m in [("정상", typ == 0), ("이상", typ == 1)]:
        dist.loc[f"받는 계좌 ({lab})"] = list(q(X["rcvx_n_past"][hi][m]).values())
    dist.to_csv(f"{OUT}/rcvx_history_dist.csv", encoding="utf-8-sig"); print(dist.round(3).to_string())
typ = raw["이상거래유형"].astype("string").str.replace(r"\.0$", "", regex=True).fillna("정상"); typ[raw["이상거래여부"] == 0] = "정상"
nh = np.ones(len(raw), bool)
for sp in ["official", "customer", "time", "customer_time"]: nh[load_split("transfer", sp, "holdout").to_numpy()] = False
pool = np.flatnonzero(hi & nh)
if "auc" in ST:
    rows = []; ty = typ.to_numpy()[pool]
    for col in X.columns:
        x = X[col].to_numpy()[pool]; x = np.where(np.isnan(x), np.nanmin(x) - 1, x); r = {"feature": col}
        for t in ["1", "2", "3", "4", "5", "7"]:
            m = (ty == t) | (ty == "정상"); a = roc_auc_score((ty[m] == t).astype(int), x[m]); r[t] = max(a, 1 - a)
        rows.append(r)
    A = pd.DataFrame(rows); A["max"] = A[["1", "2", "3", "4", "5", "7"]].max(axis=1); A.to_csv(f"{OUT}/rcvx_single_auc.csv", index=False, encoding="utf-8-sig")
    print(A.sort_values("max", ascending=False).round(3).to_string(index=False))
if "exp" in ST:
    D = E.Data("transfer"); D.extra["rcvx"] = X
    SEL = ["snd_count_7d", "snd_std_amount_30d", "snd_count_ratio_7d_30d", "snd_hour_dev", "snd_n_past", "snd_time_since_last", "snd_avg_amount_7d", "snd_amount_ratio", "snd_is_new_receiver"]
    S9 = [("snd" if c in D.extra["snd"].columns else "sndv2", c) for c in SEL]
    R7 = [("rcv", c) for c in E.RCV7]; RX = [("rcvx", c) for c in X.columns]
    conds = {"(1) 기본 8개": [], "(2) + 받는 쪽 7개(D)": R7, "(3) + 받는 쪽 확장 19개": RX, "(4) + 보내는 쪽 고른 9개": S9,
             "(5) + 고른 9개 + 받는 쪽 확장 19개": S9 + RX}
    pairs = [("(1) 기본 8개", "(2) + 받는 쪽 7개(D)"), ("(1) 기본 8개", "(3) + 받는 쪽 확장 19개"), ("(2) + 받는 쪽 7개(D)", "(3) + 받는 쪽 확장 19개"),
             ("(4) + 보내는 쪽 고른 9개", "(5) + 고른 9개 + 받는 쪽 확장 19개")]
    TY = ["1", "2", "3", "4", "5"]; acct = raw["출금계좌일련번호"].astype(str).to_numpy(); rows, bs = [], []
    sps = []
    for sp in ["official", "customer_time"]:
        tr = load_split("transfer", sp, "train").to_numpy(); dv = load_split("transfer", sp, "dev").to_numpy(); sps.append((sp, tr[hi[tr]], dv[hi[dv]]))
    for s in range(5):
        a, b = next(GroupShuffleSplit(1, test_size=0.2, random_state=s).split(pool, groups=acct[pool])); sps.append((f"resplit{s}", pool[a], pool[b]))
    for sp, tr, dv in sps:
        y, ty = D.y[dv], D.typ[dv]; P = {}
        for c, ex in conds.items():
            _, P[c] = E.fit_predict(D, tr, dv, extra=ex); rows.append({"split": sp, "cond": c, **E.metrics(y, P[c], ty, TY)})
        if not sp.startswith("resplit"):
            for a_, b_ in pairs:
                d = E.boot_delta(y, ty, TY, P[a_], P[b_]); d.insert(0, "metric", d.index); d.insert(0, "pair", f"{b_} - {a_}"); d.insert(0, "split", sp); bs.append(d)
        print(f"  {sp} done", flush=True)
    R = pd.DataFrame(rows); B = pd.concat(bs)
    R.to_csv(f"{OUT}/rcvx_conditions.csv", index=False, encoding="utf-8-sig"); B.to_csv(f"{OUT}/rcvx_bootstrap.csv", index=False, encoding="utf-8-sig")
    f3 = lambda v: f"{v:.3f}"
    print(R[~R.split.str.startswith("resplit")][["split", "cond", "pr_auc", "r@fpr10_all"] + [f"r@fpr10_t{t}" for t in TY]].to_string(index=False, float_format=f3))
    rs = R[R.split.str.startswith("resplit")]; piv = rs.set_index(["split", "cond"])["pr_auc"].unstack()
    print(pd.DataFrame({"mean": piv.mean(), "std": piv.std()}).round(3).to_string())
    for a_, b_ in pairs:
        d = piv[b_] - piv[a_]; print(f"  반복 {b_} - {a_}: {d.mean():+.4f} ± {d.std():.4f} ({int((d>0).sum())}/5)")
    for t in TY:
        pv = rs.set_index(["split", "cond"])[f"r@fpr10_t{t}"].unstack(); print(f"유형{t}", pv.mean().round(2).to_dict())
    print(B[B.metric == "pr_auc"].to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
