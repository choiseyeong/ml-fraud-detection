"""B 보고서(카드 유형·구간, 이체 고액) 독립 재현 (로컬 전용, holdout 안 씀)."""
import sys
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from common import HIGH_AMOUNT_THRESHOLD, load_split, recall_at_fpr, out_dir
from step3_card_by_type import segment_masks
import step3_exp_common as E

OUT, STAGES = out_dir(sys.argv), sys.argv[2:] or ["cardfacts", "card", "transfer"]
H1 = ["snd_n_past", "snd_is_new_receiver", "snd_time_since_last", "snd_count_same_day", "snd_count_7d"]
H2 = ["snd_amount_ratio", "snd_amount_zscore"]
H3 = ["snd_avg_amount_7d", "snd_std_amount_30d"]
f3 = lambda v: f"{v:.3f}"

def ev(y, p, typ, types, fprs=(0.001, 0.01, 0.10), w=None):
    out = {"pr_auc": average_precision_score(y, p, sample_weight=w), "roc": roc_auc_score(y, p, sample_weight=w)}
    for f in fprs:
        thr = E.thr_at_fpr(p[y == 0], f)
        ww = np.ones(len(y)) if w is None else w
        pos = (y == 1)
        out[f"r{f:g}"] = float((ww[pos] * (p[pos] > thr)).sum() / ww[pos].sum())
        for t in types:
            m = typ == t
            out[f"r{f:g}_t{t}"] = float((p[m] > thr).mean()) if m.any() else np.nan
    return out

def conds(easy):
    s = lambda cs: [("snd", c) for c in cs]
    return {"A": ((), []), "B": ((), s(H1 + H2 + H3)), "B''": ((), s(H1)), "C": (easy, []),
            "D-ratio": (easy, s(H1 + H2)), "D-amt": (easy, s(H1)),
            "A+1": ((), s(H1)), "A+2": ((), s(H2)), "A+3": ((), s(H3))}

if "cardfacts" in STAGES:
    from preprocess import to_common_format
    raw = pd.read_parquet("../processed/card_raw.parquet")
    snd = E.step3_feature_cache.get("card", "snd", raw=raw)
    t = raw["이상거래유형"].astype("string"); fr = raw["이상거래여부"] == 1
    print("유형 건수:", t[fr].value_counts().to_dict(), "정상 중 유형 비어있음:", t[~fr].isna().mean())
    print("09 → 일시불할부구분코드:", raw.loc[t == "09", "일시불할부구분코드"].value_counts(normalize=True).round(3).to_dict())
    b = raw["일시불할부구분코드"].astype(str) == "B"; print("B 중 이상거래 비율:", round(fr[b].mean(), 3))
    print("17 → 가맹점누적=3:", (raw.loc[t == "17", "가맹점누적매출금액_구간화"].astype(str) == "3").mean(),
          " 금액>=2만:", (raw.loc[t == "17", "통합승인금액"] >= 20000).mean())
    for c in ["카드구분코드", "개인법인구분코드_회원", "가맹점형태구분코드", "인터넷판매여부", "국내해외여부"]:
        print(f"  17 → {c}:", raw.loc[t == "17", c].astype(str).value_counts(normalize=True).round(3).to_dict())
    a3 = raw.loc[t == "03", "통합승인금액"]; print("03 금액>=100만:", round((a3 >= 1e6).mean(), 4), " 분위:", a3.quantile([.01, .5, .99]).to_dict())
    d = raw.loc[t == "03", "이상거래설명"].astype(str)
    kind = np.where(d.str.contains("할부"), "할부 설명", np.where(d.str.contains("일시불"), "일시불 설명", "기타"))
    print(pd.crosstab(kind, raw.loc[t == "03", "일시불할부구분코드"].fillna("_").astype(str)))
    print("가맹점여부_신규=1 비율 03/정상:", raw.loc[t == "03", "가맹점여부_신규"].astype(str).eq("1").mean().round(3),
          raw.loc[~fr, "가맹점여부_신규"].astype(str).eq("1").mean().round(3))
    print("snd_is_new_receiver 03/정상:", snd.loc[t == "03", "snd_is_new_receiver"].mean().round(3), snd.loc[~fr, "snd_is_new_receiver"].mean().round(3))
    big = raw["통합승인금액"] >= 1e6
    print("100만↑ snd_amount_ratio 중앙값 03/정상:", snd.loc[big & (t == "03"), "snd_amount_ratio"].median().round(2), snd.loc[big & ~fr, "snd_amount_ratio"].median().round(2))
    print("05 개인법인구분코드_가맹점:", raw.loc[t == "05", "개인법인구분코드_가맹점"].astype(str).value_counts(normalize=True).to_dict())

if "card" in STAGES:
    D = E.Data("card"); TY = ["03", "17", "09", "05"]
    EASY = ("통합승인금액", "일시불할부구분코드", "가맹점누적매출금액_구간화", "승인거래코드")
    CD = conds(EASY); M = {k: v.to_numpy() for k, v in segment_masks(D.raw).items()}
    M["seg17b"] = M["seg17"] & (D.raw["통합승인금액"].to_numpy() >= 20000)
    rows = []
    for sp in E.SPLITS:
        tr = load_split("card", sp, "train").to_numpy(); dv = load_split("card", sp, "dev").to_numpy()
        # 3절: 전체 학습·전체 평가
        for c in ["A", "C", "D-ratio", "D-amt"]:
            bd, ex = CD[c]; _, p = E.fit_predict(D, tr, dv, base_drop=bd, extra=ex)
            rows.append({"sec": "3 전체", "split": sp, "cond": c, **ev(D.y[dv], p, D.typ[dv], TY)})
        # 4절: seg17, seg17b (전체 학습 / 구간만 학습), 4-2: seg03 구간만
        for seg, cl in [("seg17", ["A", "B", "C", "D-ratio", "D-amt"]), ("seg17b", ["A", "B", "C", "D-ratio", "D-amt"]),
                        ("seg03", ["C", "D-amt", "D-ratio", "A", "A+1", "A+2", "A+3", "B"])]:
            dvs = dv[M[seg][dv]]
            for mode in (["전체학습", "구간학습"] if seg != "seg03" else ["구간학습"]):
                trs = tr if mode == "전체학습" else tr[M[seg][tr]]
                for c in cl:
                    bd, ex = CD[c]; _, p = E.fit_predict(D, trs, dvs, base_drop=bd, extra=ex)
                    rows.append({"sec": f"{seg} {mode}", "split": sp, "cond": c, **ev(D.y[dvs], p, D.typ[dvs], TY)})
        print(f"  card {sp} done", flush=True)
    R = pd.DataFrame(rows); R.to_csv(f"{OUT}/verifyB_card.csv", index=False, encoding="utf-8-sig")
    show = lambda sec, cols: print(f"\n[{sec}]\n" + R[R.sec == sec].pivot(index="cond", columns="split", values=cols).round(3).to_string())
    for sec in ["3 전체"]:
        show(sec, ["pr_auc", "roc", "r0.001", "r0.01", "r0.01_t03", "r0.01_t17", "r0.01_t09", "r0.01_t05"])
    for sec in ["seg17 전체학습", "seg17 구간학습", "seg17b 전체학습", "seg17b 구간학습"]:
        show(sec, ["r0.01", "r0.01_t17", "r0.01_t03"])
    show("seg03 구간학습", ["r0.1_t03", "r0.01_t03"])

if "transfer" in STAGES:
    D = E.Data("transfer"); TY = ["1", "2", "3", "4", "5", "7"]; CD = conds(("거래금액",))
    hi = D.raw["거래금액"].to_numpy() >= HIGH_AMOUNT_THRESHOLD
    rows, P = [], {}
    for sp in E.SPLITS + ["customer"]:
        tr = load_split("transfer", sp, "train").to_numpy(); dv = load_split("transfer", sp, "dev").to_numpy(); dvs = dv[hi[dv]]
        for c in ["A", "B", "B''", "C", "D-ratio", "D-amt"]:
            bd, ex = CD[c]
            for mode, trs in [("전체학습", tr), ("고액학습", tr[hi[tr]])]:
                if mode == "전체학습" and sp == "customer": continue
                _, p = E.fit_predict(D, trs, dvs, base_drop=bd, extra=ex)
                rows.append({"mode": mode, "split": sp, "cond": c, "n_dev": len(dvs), **ev(D.y[dvs], p, D.typ[dvs], TY)})
                if mode == "고액학습": P[(sp, c)] = p
        print(f"  transfer {sp} done", flush=True)
    R = pd.DataFrame(rows); R.to_csv(f"{OUT}/verifyB_transfer.csv", index=False, encoding="utf-8-sig")
    print(R.pivot_table(index="cond", columns=["mode", "split"], values="roc").round(3).to_string())
    g = R[R["mode"] == "고액학습"]
    print(g.pivot(index="cond", columns="split", values="pr_auc").round(3).to_string())
    print(g.pivot(index="cond", columns="split", values="r0.1").round(3).to_string())
    for t in ["2", "1", "4", "3"]:
        print(f"유형{t}"); print(g.pivot(index="cond", columns="split", values=f"r0.1_t{t}").round(2).to_string())
    # 7절: 유형 구성 보정 (공통 유형 1·2·3만, 이상거래 가중치 = official 비율 / 대상 분할 비율)
    out = []
    dvo = load_split("transfer", "official", "dev").to_numpy(); dvo = dvo[hi[dvo]]
    to = D.typ[dvo]; keep_o = np.isin(to, ["정상", "1", "2", "3"])
    share_o = pd.Series(to[keep_o & (to != "정상")]).value_counts(normalize=True)
    for sp in ["official", "customer_time", "customer"]:
        dv = load_split("transfer", sp, "dev").to_numpy(); dv = dv[hi[dv]]; ty = D.typ[dv]
        k = np.isin(ty, ["정상", "1", "2", "3"]); ty, y = ty[k], D.y[dv][k]
        share = pd.Series(ty[ty != "정상"]).value_counts(normalize=True)
        w = np.ones(len(y)); fm = ty != "정상"
        w[fm] = (share_o / share).reindex(ty[fm]).to_numpy(); w[fm] *= fm.sum() / w[fm].sum()
        for c in ["A", "C", "D-amt", "B"]:
            p = P[(sp, c)][k]
            raw_ = ev(y, p, ty, []); adj = ev(y, p, ty, [], w=w)
            out.append({"split": sp, "cond": c, "mix": share.round(2).to_dict(), "roc_raw": raw_["roc"], "roc_adj": adj["roc"],
                        "r10_raw": raw_["r0.1"], "r10_adj": adj["r0.1"]})
    O = pd.DataFrame(out); O.to_csv(f"{OUT}/verifyB_transfer_typemix.csv", index=False, encoding="utf-8-sig")
    print(O.to_string(index=False, float_format=f3))
