"""지난 정리(이체 전체 / 카드 전체, RF·balanced LGBM) 실험을 팀 확정 LGBM으로 다시 (로컬 전용).
실험 1: 전체 피처 vs + 기존 9개 / 실험 2: 쉬운 피처 빼고 조합 ①~⑤ (지난 정리 정의 그대로)
  ① 행동 5개  ② 과거 금액 2개(avg_7d, std_30d)  ③ ①+②  ④ 평소 대비 2개(ratio, zscore)  ⑤ 9개 전부
카드: 카드 전체(구간 없음), 쉬운 피처 = 통합승인금액·일시불할부구분코드·가맹점누적매출금액_구간화 (지난 정리와 같음)
이체: 200만 원 이상만, 쉬운 피처 = 거래금액
"""
import sys
import numpy as np, pandas as pd
from common import HIGH_AMOUNT_THRESHOLD, load_split, out_dir
import step3_exp_common as E
OUT = out_dir(sys.argv)
BEH = ["snd_n_past", "snd_is_new_receiver", "snd_time_since_last", "snd_count_same_day", "snd_count_7d"]
PAMT = ["snd_avg_amount_7d", "snd_std_amount_30d"]; REL = ["snd_amount_ratio", "snd_amount_zscore"]
s = lambda cs: [("snd", c) for c in cs]
rows, bs = [], []
for kind, easy, types in [("card", ("통합승인금액", "일시불할부구분코드", "가맹점누적매출금액_구간화"), ["03", "17", "09", "05"]),
                          ("transfer", ("거래금액",), ["1", "2", "3", "4", "5"])]:
    D = E.Data(kind)
    mask = (D.raw["거래금액"].to_numpy() >= HIGH_AMOUNT_THRESHOLD) if kind == "transfer" else np.ones(len(D.y), bool)
    conds = {"실험1 전체 피처": ((), []), "실험1 + 기존 9개": ((), s(BEH + PAMT + REL)),
             "실험2 추가 없음": (easy, []), "실험2 ① 행동": (easy, s(BEH)), "실험2 ② 과거 금액": (easy, s(PAMT)),
             "실험2 ③ 행동+과거 금액": (easy, s(BEH + PAMT)), "실험2 ④ 평소 대비": (easy, s(REL)), "실험2 ⑤ 9개 전부": (easy, s(BEH + PAMT + REL))}
    for sp in E.SPLITS:
        tr = load_split(kind, sp, "train").to_numpy(); dv = load_split(kind, sp, "dev").to_numpy()
        tr, dv = tr[mask[tr]], dv[mask[dv]]; y, ty = D.y[dv], D.typ[dv]; P = {}
        for c, (bd, ex) in conds.items():
            _, P[c] = E.fit_predict(D, tr, dv, base_drop=bd, extra=ex)
            m = E.metrics(y, P[c], ty, types)
            rows.append({"kind": kind, "split": sp, "cond": c, **m})
        for a, b in [("실험1 전체 피처", "실험1 + 기존 9개")] + [("실험2 추가 없음", c) for c in list(conds)[3:]]:
            d = E.boot_delta(y, ty, types, P[a], P[b]); d.insert(0, "metric", d.index); d.insert(0, "pair", f"{b} - {a}")
            d.insert(0, "split", sp); d.insert(0, "kind", kind); bs.append(d)
        print(f"  {kind} {sp} done", flush=True)
R = pd.DataFrame(rows); R.to_csv(f"{OUT}/redo_conditions.csv", index=False, encoding="utf-8-sig")
B = pd.concat(bs); B.to_csv(f"{OUT}/redo_bootstrap.csv", index=False, encoding="utf-8-sig")
f = lambda v: f"{v:.3f}"
for kind, types in [("card", ["03", "17", "09", "05"]), ("transfer", ["1", "2", "3", "4", "5"])]:
    print(f"\n### {kind}")
    print(R[R.kind == kind].pivot(index="cond", columns="split", values="pr_auc").to_string(float_format=f))
    print(R[R.kind == kind].pivot(index="cond", columns="split", values="r@fpr1_all").to_string(float_format=f))
    for t in types:
        print(f"유형{t} r@fpr10 / r@fpr1(카드)"); 
        print(R[R.kind == kind].pivot(index="cond", columns="split", values=f"r@fpr10_t{t}").to_string(float_format=f))
print(B[B.metric == "pr_auc"].to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
