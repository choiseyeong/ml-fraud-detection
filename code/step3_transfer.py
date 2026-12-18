"""C 이체 실험: 기준 재현, Task1(중요도·하나씩 빼기), Task3(조건 비교). 로컬 전용."""
from __future__ import annotations
import sys, time
import numpy as np, pandas as pd
from common import HIGH_AMOUNT_THRESHOLD, load_split, out_dir
from features import V2_COLS
import step3_exp_common as E

OUT = out_dir(sys.argv)
STAGES = sys.argv[2:] or ["repro", "task1", "task3"]
TYPES = ["1", "2", "3", "4", "5", "7"]
D = E.Data("transfer")
SND9 = [("snd", c) for c in D.extra["snd"].columns]
NEW = [("sndv2", c) for c in V2_COLS]
FLOW = [("flow", c) for c in D.extra["flow"].columns]
RCV7 = [("rcv", c) for c in E.RCV7 if c in D.extra["rcv"].columns]
hi = D.raw["거래금액"].to_numpy() >= HIGH_AMOUNT_THRESHOLD        # = common.filter_high_amount 와 같은 조건
assert hi.sum() == len(E.filter_high_amount(D.raw))

def seg_rows(split, part):
    idx = load_split("transfer", split, part).to_numpy()
    return idx[hi[idx]]

def size_info():
    rows = []
    for sp in E.SPLITS:
        for part in ["train", "dev"]:
            r = seg_rows(sp, part)
            vc = pd.Series(D.typ[r]).value_counts()
            rows.append({"split": sp, "part": part, "rows": len(r), **vc.to_dict()})
    return pd.DataFrame(rows).fillna(0)

CONDS = {
    "C": [],
    "C+snd9": SND9,
    "C+snd9+new": SND9 + NEW,
    "C+snd9+new+flow": SND9 + NEW + FLOW,
    "C+snd9+rcv7": SND9 + RCV7,
}
PAIRS = [("C", "C+snd9"), ("C+snd9", "C+snd9+new"), ("C+snd9+new", "C+snd9+new+flow"), ("C+snd9", "C+snd9+rcv7")]

def run_conds(names):
    preds, rows = {}, []
    for sp in E.SPLITS:
        tr, dv = seg_rows(sp, "train"), seg_rows(sp, "dev")
        y, typ = D.y[dv], D.typ[dv]
        for c in names:
            t = time.time()
            _, p = E.fit_predict(D, tr, dv, extra=CONDS[c])
            preds[(sp, c)] = p
            rows.append({"split": sp, "cond": c, **E.metrics(y, p, typ, TYPES)})
            print(f"  {sp:14s} {c:18s} pr_auc={rows[-1]['pr_auc']:.3f} {time.time()-t:.0f}s", flush=True)
    return preds, pd.DataFrame(rows)

def fmt(df, cols):
    return df[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}")

if "repro" in STAGES:
    si = size_info(); si.to_csv(f"{OUT}/transfer_seg_sizes.csv", index=False, encoding="utf-8-sig"); print(si.to_string(index=False))
    _, r = run_conds(["C"])
    r.to_csv(f"{OUT}/repro_C_base.csv", index=False, encoding="utf-8-sig")
    print(fmt(r, ["split", "pr_auc", "roc_auc", "r@fpr1_all", "r@fpr10_all"] + [f"r@fpr10_t{t}" for t in TYPES]))

if "task1" in STAGES:
    rows, imp = [], []
    for sp in E.SPLITS:
        tr, dv = seg_rows(sp, "train"), seg_rows(sp, "dev")
        y, typ = D.y[dv], D.typ[dv]
        m, p0 = E.fit_predict(D, tr, dv, extra=SND9)
        m0 = E.metrics(y, p0, typ, TYPES)
        gain = m.booster_.feature_importance("gain")
        names = [nm for g, js in D.groups.items() for nm in [g] * len(js)] + [c for _, c in SND9]
        g = pd.Series(gain, index=names).groupby(level=0).sum()
        imp.append(pd.DataFrame({"split": sp, "feature": g.index, "gain": g.values, "gain_share": g.values / g.sum()}))
        feats = [("base", g_) for g_ in D.groups] + [("snd", c) for _, c in SND9]
        for src, f in feats:
            if src == "base":
                _, p = E.fit_predict(D, tr, dv, base_drop=(f,), extra=SND9)
            else:
                _, p = E.fit_predict(D, tr, dv, extra=[x for x in SND9 if x[1] != f])
            mm = E.metrics(y, p, typ, TYPES)
            rows.append({"split": sp, "dropped": f, **{k: mm[k] - m0[k] for k in m0}})
        rows.append({"split": sp, "dropped": "(none: C+snd9 값)", **m0})
        print(f"  task1 {sp} done", flush=True)
    imp = pd.concat(imp).sort_values(["split", "gain"], ascending=[True, False])
    imp.to_csv(f"{OUT}/task1_gain_C+snd9.csv", index=False, encoding="utf-8-sig")
    dr = pd.DataFrame(rows); dr.to_csv(f"{OUT}/task1_drop_one_delta.csv", index=False, encoding="utf-8-sig")
    for sp in E.SPLITS:
        print(f"\n[{sp}] gain top"); print(imp[imp.split == sp].head(17).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        print(f"[{sp}] drop-one delta"); print(fmt(dr[dr.split == sp].sort_values("pr_auc"), ["dropped", "pr_auc"] + [f"r@fpr10_t{t}" for t in TYPES]))

if "task3" in STAGES:
    preds, r = run_conds(list(CONDS))
    r.to_csv(f"{OUT}/task3_conditions.csv", index=False, encoding="utf-8-sig")
    print(fmt(r, ["split", "cond", "pr_auc", "roc_auc", "r@fpr1_all"] + [f"r@fpr10_t{t}" for t in TYPES]))
    print(fmt(r, ["split", "cond"] + [f"r@fpr5_t{t}" for t in TYPES]))
    bs = []
    for sp in E.SPLITS:
        dv = seg_rows(sp, "dev")
        for a, b in PAIRS:
            d = E.boot_delta(D.y[dv], D.typ[dv], TYPES, preds[(sp, a)], preds[(sp, b)])
            d.insert(0, "metric", d.index); d.insert(0, "pair", f"{b} - {a}"); d.insert(0, "split", sp)
            bs.append(d)
    bs = pd.concat(bs); bs.to_csv(f"{OUT}/task3_bootstrap_delta.csv", index=False, encoding="utf-8-sig")
    keep = ["pr_auc", "r@fpr10_all"] + [f"r@fpr10_t{t}" for t in TYPES]
    print(bs[bs.metric.isin(keep)].to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
    np.savez(f"{OUT}/task3_dev_scores.npz", **{f"{k[0]}|{k[1]}": v for k, v in preds.items()})
