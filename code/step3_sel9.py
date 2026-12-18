"""고른 9개(할 일 1 마무리)를 뒤 단계에 반영해 다시 (로컬 전용). 보내는 쪽 19개 자리에 고른 9개.
combo: 이체 고액 C+D / card: 카드 seg03 / lnk: 양쪽 계좌 피처. 기존·시간+고객 분할(부트스트랩 500) + 반복 고객 분할 5회."""
import sys
import numpy as np, pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from common import HIGH_AMOUNT_THRESHOLD, load_split, out_dir, PROCESSED_DIR
from step3_card_by_type import segment_masks
import step3_exp_common as E

OUT = out_dir(sys.argv)
SEL = ["snd_count_7d", "snd_std_amount_30d", "snd_count_ratio_7d_30d", "snd_hour_dev", "snd_n_past",
       "snd_time_since_last", "snd_avg_amount_7d", "snd_amount_ratio", "snd_is_new_receiver"]
def sel9(D): return [("snd" if c in D.extra["snd"].columns else "sndv2", c) for c in SEL]

def run_block(name, D, mask, conds, pairs, types, group_col):
    nh = np.ones(len(D.y), bool)
    for sp in ["official", "customer", "time", "customer_time"]: nh[load_split(D.kind, sp, "holdout").to_numpy()] = False
    pool = np.flatnonzero(mask & nh)
    sps = []
    for sp in ["official", "customer_time"]:
        tr = load_split(D.kind, sp, "train").to_numpy(); dv = load_split(D.kind, sp, "dev").to_numpy()
        sps.append((sp, tr[mask[tr]], dv[mask[dv]]))
    for s in range(5):
        a, b = next(GroupShuffleSplit(1, test_size=0.2, random_state=s).split(pool, groups=group_col[pool]))
        sps.append((f"resplit{s}", pool[a], pool[b]))
    rows, bs = [], []
    for sp, tr, dv in sps:
        y, ty = D.y[dv], D.typ[dv]; P = {}
        for c, ex in conds.items():
            _, P[c] = E.fit_predict(D, tr, dv, extra=ex)
            rows.append({"block": name, "split": sp, "cond": c, **E.metrics(y, P[c], ty, types)})
        if not sp.startswith("resplit"):
            for a_, b_ in pairs:
                d = E.boot_delta(y, ty, types, P[a_], P[b_]); d.insert(0, "metric", d.index)
                d.insert(0, "pair", f"{b_} - {a_}"); d.insert(0, "split", sp); d.insert(0, "block", name); bs.append(d)
        print(f"  {name} {sp} done", flush=True)
    return pd.DataFrame(rows), pd.concat(bs)

allR, allB = [], []
# 이체 고액: C+D, lnk
D = E.Data("transfer"); hi = D.raw["거래금액"].to_numpy() >= HIGH_AMOUNT_THRESHOLD
lnk = PROCESSED_DIR / "transfer_lnk_features.parquet"
if not lnk.exists():                                          # step3_link.py와 같은 계산
    from preprocess import to_common_format
    from step3_link_features import make_link_features
    make_link_features(to_common_format(D.raw, "transfer"), np.flatnonzero(hi)).to_parquet(lnk)
D.extra["lnk"] = pd.read_parquet(lnk)
acct = D.raw["출금계좌일련번호"].astype(str).to_numpy()
S9 = sel9(D); R7 = [("rcv", c) for c in E.RCV7]; FL = [("flow", c) for c in D.extra["flow"].columns]
LNK = [("lnk", c) for c in D.extra["lnk"].columns]
TY = ["1", "2", "3", "4", "5"]
conds = {"기본 8개": [], "+ 받는 쪽만": R7, "+ 보내는 쪽(고른 9)": S9, "+ 둘 다(고른 9 + rcv7)": S9 + R7,
         "+ 전부(고른 9 + rcv7 + flow)": S9 + R7 + FL, "+ 둘 다 + lnk 8개": S9 + R7 + LNK}
pairs = [("기본 8개", "+ 받는 쪽만"), ("기본 8개", "+ 보내는 쪽(고른 9)"), ("+ 보내는 쪽(고른 9)", "+ 둘 다(고른 9 + rcv7)"),
         ("+ 둘 다(고른 9 + rcv7)", "+ 전부(고른 9 + rcv7 + flow)"), ("+ 둘 다(고른 9 + rcv7)", "+ 둘 다 + lnk 8개")]
r, b = run_block("transfer", D, hi, conds, pairs, TY, acct); allR.append(r); allB.append(b)
# 카드 seg03
Dc = E.Data("card"); seg = segment_masks(Dc.raw)["seg03"].to_numpy()
condc = {"카드 기본": [], "+ 기존 9개": [("snd", c) for c in Dc.extra["snd"].columns], "+ 고른 9개": sel9(Dc)}
r, b = run_block("card_seg03", Dc, seg, condc, [("카드 기본", "+ 고른 9개"), ("+ 기존 9개", "+ 고른 9개")],
                 ["03", "17", "09"], Dc.raw["카드KEY"].astype(str).to_numpy()); allR.append(r); allB.append(b)
R = pd.concat(allR); B = pd.concat(allB)
R.to_csv(f"{OUT}/sel9_conditions.csv", index=False, encoding="utf-8-sig"); B.to_csv(f"{OUT}/sel9_bootstrap.csv", index=False, encoding="utf-8-sig")
f3 = lambda v: f"{v:.3f}"
for blk, cols in [("transfer", ["pr_auc", "r@fpr1_all", "r@fpr10_all"] + [f"r@fpr10_t{t}" for t in TY]), ("card_seg03", ["pr_auc", "r@fpr10_all", "r@fpr10_t03"])]:
    x = R[(R.block == blk) & ~R.split.str.startswith("resplit")]
    print(x[["split", "cond"] + cols].to_string(index=False, float_format=f3))
    rs = R[(R.block == blk) & R.split.str.startswith("resplit")]
    piv = rs.set_index(["split", "cond"])["pr_auc"].unstack()
    print(pd.DataFrame({"mean": piv.mean(), "std": piv.std()}).round(3).to_string())
    for a_, b_ in (pairs if blk == "transfer" else [("카드 기본", "+ 고른 9개"), ("+ 기존 9개", "+ 고른 9개")]):
        d = piv[b_] - piv[a_]; print(f"   반복5회 {b_} - {a_}: {d.mean():+.4f} ± {d.std():.4f} ({int((d>0).sum())}/5)")
    if blk == "card_seg03":
        piv3 = rs.set_index(["split", "cond"])["r@fpr10_t03"].unstack(); print(piv3.mean().round(3).to_string())
    else:
        for t in ["1", "2", "3", "5"]:
            pv = rs.set_index(["split", "cond"])[f"r@fpr10_t{t}"].unstack(); print(f"유형{t} 반복평균", pv.mean().round(2).to_dict())
print(B[B.metric.isin(["pr_auc", "r@fpr10_all"])].to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
