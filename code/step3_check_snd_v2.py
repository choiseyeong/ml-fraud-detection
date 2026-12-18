"""make_sender_features_v2 검증 (로컬 전용): 느린 참조 구현과 ~4000행 비교 + 정상/유형별 분포표."""
from __future__ import annotations
import sys
import numpy as np, pandas as pd
from common import PROCESSED_DIR, out_dir
import step3_feature_cache
from preprocess import to_common_format
from features import V2_COLS

kind = sys.argv[1] if len(sys.argv) > 1 else "transfer"
outdir = out_dir(sys.argv, pos=2)
raw = pd.read_parquet(PROCESSED_DIR / f"{kind}_raw.parquet")
c = to_common_format(raw, kind)
v2 = step3_feature_cache.get(kind, "sndv2", raw=raw)

rng = np.random.default_rng(0)
amt_col = "거래금액" if kind == "transfer" else "통합승인금액"
hi = np.flatnonzero(raw[amt_col].to_numpy() >= 2_000_000)
sample = np.unique(np.r_[rng.choice(len(c), 3000, replace=False), rng.choice(hi, 1000, replace=False)])
by_s = {s: g for s, g in c[c["sender"].isin(c["sender"].iloc[sample].unique())].groupby("sender")}

def ref(i):
    r = c.iloc[i]; g = by_s[r["sender"]]; t, a = r["time"], r["amount"]
    past = g[g["time"] < t]                                                    # window용 (규칙 7)
    cum = g[(g["time"] < t) | ((g["time"] == t) & (g["order"] < r["order"]))]  # 누적용 (규칙 3)
    def win(h, d=past): return d[d["time"] >= t - pd.Timedelta(hours=h)]
    pr = past[past["receiver"] == r["receiver"]]
    w24 = win(24)
    out = {"snd_pair_n_24h": len(win(24, pr)), "snd_pair_sum_24h": win(24, pr)["amount"].sum(),
           "snd_pair_n_72h": len(win(72, pr)), "snd_pair_sum_72h": win(72, pr)["amount"].sum(),
           "snd_n_24h": len(w24),
           "snd_n_similar_amt_24h": int(((w24["amount"] >= 0.9 * a) & (w24["amount"] <= 1.1 * a)).sum())}
    n7, n30 = len(win(24 * 7)), len(win(24 * 30))
    out["snd_count_ratio_7d_30d"] = n7 / (n30 / 4) if n30 else np.nan
    if len(cum):
        ang = cum["time"].dt.hour / 24 * 2 * np.pi
        mh = (np.arctan2(np.sin(ang).sum(), np.cos(ang).sum()) % (2 * np.pi)) / (2 * np.pi) * 24
        d = abs(t.hour - mh); out["snd_hour_dev"] = min(d, 24 - d)
        out["snd_exceeds_past_max"] = float(a > cum["amount"].max())
        out["snd_amount_pctile"] = ((cum["amount"] < a).sum() + 0.5 * (cum["amount"] == a).sum()) / len(cum)
    else:
        out.update(snd_hour_dev=np.nan, snd_exceeds_past_max=1.0, snd_amount_pctile=np.nan)
    return out

R = pd.DataFrame([ref(i) for i in sample], index=c.index[sample])[V2_COLS]
F = v2.loc[R.index, V2_COLS]
bad = {}
for col in V2_COLS:
    x, y = R[col].to_numpy(float), F[col].to_numpy(float)
    ok = (np.isnan(x) & np.isnan(y)) | np.isclose(x, y, rtol=1e-6, atol=1e-6)
    bad[col] = int((~ok).sum())
print(f"[{kind}] 참조 비교 {len(sample)}행 - 불일치 수:", bad)

# 정상 vs 유형별 분포 (전체 데이터 기준, 200만 이상만도 따로)
typ = raw["이상거래유형"].astype("string").fillna("정상").str.replace(".0", "", regex=False)
typ[raw["이상거래여부"] == 0] = "정상"
rows = []
for scope, m in [("all", np.ones(len(raw), bool)), (">=200만", raw[amt_col].to_numpy() >= 2_000_000)]:
    for col in V2_COLS:
        s = v2[col][m]
        for t_, g in s.groupby(typ[m]):
            rows.append({"scope": scope, "feature": col, "type": t_, "n": len(g), "nan_rate": g.isna().mean(),
                         "zero_rate": (g == 0).mean(), "min": g.min(), "p10": g.quantile(.1), "median": g.median(),
                         "p90": g.quantile(.9), "max": g.max(), "mean": g.mean()})
tab = pd.DataFrame(rows)
tab.to_csv(f"{outdir}/task2_{kind}_v2_dist_by_type.csv", index=False, encoding="utf-8-sig")
# 완전 분리 의심: 정상과 유형의 [min,max] 범위가 겹치지 않음 (또는 거의)
flags = []
for (scope, col), g in tab.groupby(["scope", "feature"]):
    nr = g[g["type"] == "정상"].iloc[0]
    for _, r in g[g["type"] != "정상"].iterrows():
        if r["n"] < 20: continue
        if r["min"] > nr["max"] or r["max"] < nr["min"]:
            flags.append((scope, col, r["type"], "range 비겹침"))
print("완전 분리 의심:", flags or "없음")
pd.DataFrame(flags, columns=["scope", "feature", "type", "why"]).to_csv(f"{outdir}/task2_{kind}_v2_separation_flags.csv", index=False, encoding="utf-8-sig")
