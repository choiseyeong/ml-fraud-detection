"""이력을 (A) 이체 전체로 계산 vs (B) 200만 원 이상 거래만으로 계산 비교. 로컬 전용.
판정 대상·분할·모델은 같고, 이력 피처만 다름."""
import sys, time
import numpy as np, pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from common import HIGH_AMOUNT_THRESHOLD, PROCESSED_DIR, load_split, out_dir
from preprocess import to_common_format
from features import make_sender_features, make_sender_features_v2, V2_COLS
import step3_exp_common as E
OUT = out_dir(sys.argv)
D = E.Data("transfer"); raw = D.raw
hi = raw["거래금액"].to_numpy() >= HIGH_AMOUNT_THRESHOLD
cache = PROCESSED_DIR / "transfer_sndhi_features.parquet"
if not cache.exists():
    c = to_common_format(raw, "transfer").loc[hi]; t0 = time.time()
    H = pd.concat([make_sender_features(c), make_sender_features_v2(c)], axis=1).reindex(raw.index)
    H.to_parquet(cache); print(f"고액만 이력 계산 {time.time()-t0:.0f}s")
H = pd.read_parquet(cache)
full = pd.concat([D.extra["snd"], D.extra["sndv2"]], axis=1)
D.extra["hi"] = H; D.extra["full"] = full
# 이력 길이·값 차이
idx = np.flatnonzero(hi); fr = raw["이상거래여부"].to_numpy()[idx]
q = lambda s: {"중앙값": s.median(), "25%": s.quantile(.25), "75%": s.quantile(.75), "이력 0 비율": (s == 0).mean()}
dist = pd.DataFrame({"전체로 계산": q(full["snd_n_past"].iloc[idx]), "고액만으로 계산": q(H["snd_n_past"].iloc[idx])}).T
print(dist.round(3).to_string()); dist.to_csv(f"{OUT}/hionly_history_dist.csv", encoding="utf-8-sig")
rows = []
for col in ["snd_is_new_receiver", "snd_exceeds_past_max"]:
    a, b = full[col].iloc[idx].to_numpy(), H[col].iloc[idx].to_numpy()
    rows.append({"feature": col, "값이 다른 비율": np.mean(a != b), "정상": np.mean((a != b)[fr == 0]), "이상": np.mean((a != b)[fr == 1]),
                 "전체 계산 시 1 비율": a.mean(), "고액만 계산 시 1 비율": b.mean()})
for col in ["snd_count_7d", "snd_time_since_last", "snd_avg_amount_7d", "snd_amount_ratio", "snd_hour_dev", "snd_count_ratio_7d_30d"]:
    a, b = full[col].iloc[idx].to_numpy(), H[col].iloc[idx].to_numpy()
    diff = ~((np.isnan(a) & np.isnan(b)) | np.isclose(a, b))
    rows.append({"feature": col, "값이 다른 비율": diff.mean(), "정상": diff[fr == 0].mean(), "이상": diff[fr == 1].mean(),
                 "전체 계산 NaN 비율": np.isnan(a).mean(), "고액만 NaN 비율": np.isnan(b).mean()})
V = pd.DataFrame(rows); V.to_csv(f"{OUT}/hionly_value_change.csv", index=False, encoding="utf-8-sig"); print(V.round(3).to_string(index=False))
SND9 = list(D.extra["snd"].columns)
SEL = ["snd_count_7d", "snd_std_amount_30d", "snd_count_ratio_7d_30d", "snd_hour_dev", "snd_n_past", "snd_time_since_last", "snd_avg_amount_7d", "snd_amount_ratio", "snd_is_new_receiver"]
conds = {"(1) 기본 8개": [],
         "(2) + 기존 9개 [전체로 계산]": [("full", c) for c in SND9], "(2) + 기존 9개 [고액만]": [("hi", c) for c in SND9],
         "(3) + 고른 9개 [전체로 계산]": [("full", c) for c in SEL], "(3) + 고른 9개 [고액만]": [("hi", c) for c in SEL]}
pairs = [("(2) + 기존 9개 [고액만]", "(2) + 기존 9개 [전체로 계산]"), ("(3) + 고른 9개 [고액만]", "(3) + 고른 9개 [전체로 계산]"),
         ("(1) 기본 8개", "(2) + 기존 9개 [고액만]"), ("(1) 기본 8개", "(3) + 고른 9개 [고액만]")]
TY = ["1", "2", "3", "4", "5"]; acct = raw["출금계좌일련번호"].astype(str).to_numpy()
nh = np.ones(len(raw), bool)
for sp in ["official", "customer", "time", "customer_time"]: nh[load_split("transfer", sp, "holdout").to_numpy()] = False
pool = np.flatnonzero(hi & nh); sps = []
for sp in ["official", "customer_time"]:
    tr = load_split("transfer", sp, "train").to_numpy(); dv = load_split("transfer", sp, "dev").to_numpy(); sps.append((sp, tr[hi[tr]], dv[hi[dv]]))
for s in range(5):
    a, b = next(GroupShuffleSplit(1, test_size=0.2, random_state=s).split(pool, groups=acct[pool])); sps.append((f"resplit{s}", pool[a], pool[b]))
R, B = [], []
for sp, tr, dv in sps:
    y, ty = D.y[dv], D.typ[dv]; P = {}
    for c, ex in conds.items():
        _, P[c] = E.fit_predict(D, tr, dv, extra=ex); R.append({"split": sp, "cond": c, **E.metrics(y, P[c], ty, TY)})
    if not sp.startswith("resplit"):
        for a_, b_ in pairs:
            d = E.boot_delta(y, ty, TY, P[a_], P[b_]); d.insert(0, "metric", d.index); d.insert(0, "pair", f"{b_} - {a_}"); d.insert(0, "split", sp); B.append(d)
    print(f"  {sp} done", flush=True)
R = pd.DataFrame(R); B = pd.concat(B)
R.to_csv(f"{OUT}/hionly_conditions.csv", index=False, encoding="utf-8-sig"); B.to_csv(f"{OUT}/hionly_bootstrap.csv", index=False, encoding="utf-8-sig")
f3 = lambda v: f"{v:.3f}"
print(R[~R.split.str.startswith("resplit")][["split", "cond", "pr_auc", "r@fpr10_all"] + [f"r@fpr10_t{t}" for t in TY]].to_string(index=False, float_format=f3))
rs = R[R.split.str.startswith("resplit")]; piv = rs.set_index(["split", "cond"])["pr_auc"].unstack()
print(pd.DataFrame({"mean": piv.mean(), "std": piv.std()}).round(3).to_string())
for a_, b_ in pairs:
    d = piv[b_] - piv[a_]; print(f"  반복 {b_} - {a_}: {d.mean():+.4f} ± {d.std():.4f} ({int((d>0).sum())}/5)")
for t in ["1", "2", "3"]:
    pv = rs.set_index(["split", "cond"])[f"r@fpr10_t{t}"].unstack(); print(f"유형{t}", pv.mean().round(2).to_dict())
print(B[B.metric.isin(["pr_auc", "r@fpr10_all"])].to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
