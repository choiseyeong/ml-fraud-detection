"""C Task4: 카드 B 구간(seg17, seg09, seg03) 안에서 기본 vs +snd9 vs +snd9+new. 로컬 전용."""
from __future__ import annotations
import sys
import numpy as np, pandas as pd
from common import load_split, out_dir
from features import V2_COLS
from step3_card_by_type import segment_masks
import step3_exp_common as E

OUT = out_dir(sys.argv)
TYPES = ["03", "17", "09", "05"]
D = E.Data("card")
masks = {k: v.to_numpy() for k, v in segment_masks(D.raw).items()}
SND9 = [("snd", c) for c in D.extra["snd"].columns]
NEW = [("sndv2", c) for c in V2_COLS]
CONDS = {"card_base": [], "+snd9": SND9, "+snd9+new": SND9 + NEW}
rows, sizes, bs = [], [], []
for seg, m in masks.items():
    for sp in E.SPLITS:
        tr = load_split("card", sp, "train").to_numpy(); dv = load_split("card", sp, "dev").to_numpy()
        tr, dv = tr[m[tr]], dv[m[dv]]
        y, typ = D.y[dv], D.typ[dv]
        sizes.append({"segment": seg, "split": sp, "train_rows": len(tr), "train_fraud": int(D.y[tr].sum()),
                      "dev_rows": len(dv), "dev_normal": int((y == 0).sum()),
                      **{f"dev_t{t}": int((typ == t).sum()) for t in TYPES}})
        if (y == 0).sum() < 100 or D.y[tr].min() == D.y[tr].max():
            print(f"[skip] {seg} {sp}: dev 정상 {(y==0).sum()}건 → 구간 안 FPR 평가 불가"); continue
        preds = {}
        for c, ex in CONDS.items():
            _, p = E.fit_predict(D, tr, dv, extra=ex); preds[c] = p
            rows.append({"segment": seg, "split": sp, "cond": c, **E.metrics(y, p, typ, TYPES)})
        for a, b in [("card_base", "+snd9"), ("+snd9", "+snd9+new")]:
            d = E.boot_delta(y, typ, TYPES, preds[a], preds[b])
            d.insert(0, "metric", d.index); d.insert(0, "pair", f"{b} - {a}"); d.insert(0, "split", sp); d.insert(0, "segment", seg)
            bs.append(d)
        print(f"  {seg} {sp} done", flush=True)
S = pd.DataFrame(sizes); R = pd.DataFrame(rows); B = pd.concat(bs)
S.to_csv(f"{OUT}/task4_card_seg_sizes.csv", index=False, encoding="utf-8-sig")
R.to_csv(f"{OUT}/task4_card_conditions.csv", index=False, encoding="utf-8-sig")
B.to_csv(f"{OUT}/task4_card_bootstrap_delta.csv", index=False, encoding="utf-8-sig")
print(S.to_string(index=False))
f = lambda v: f"{v:.3f}"
print(R[["segment", "split", "cond", "pr_auc", "roc_auc", "r@fpr10_all"] + [f"r@fpr10_t{t}" for t in TYPES]].to_string(index=False, float_format=f))
print(R[["segment", "split", "cond"] + [f"r@fpr5_t{t}" for t in TYPES]].to_string(index=False, float_format=f))
print(B[B.metric.isin(["pr_auc", "r@fpr10_all", "r@fpr10_t03", "r@fpr10_t17", "r@fpr10_t09"])].to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
