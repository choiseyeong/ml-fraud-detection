"""양쪽 계좌(A=보내는 계좌, B=받는 계좌)를 같이 보는 피처 (C, 로컬 실험용). 접두사 lnk_.

과거 = time이 더 이른 거래만 (같은 3시간 칸 제외), 기간 피처는 [t - w, t). label 안 씀.
계산량 때문에 rows(예: 200만 원 이상 거래)에 대해서만 값을 채우고 나머지는 NaN.
과거 이력 자체는 이체 전체 데이터로 본다.

1. B가 받은 뒤 다시 보내는지
   lnk_b_out_n_past       B가 과거에 보낸 횟수
   lnk_b_out_n_24h        B가 최근 24시간 보낸 횟수
   lnk_b_passthrough_24h  B의 최근 24시간 보낸 금액 ÷ 받은 금액 (받은 게 없으면 NaN)
2. A와 B가 서로 주고받은 적
   lnk_rev_n_past         B → A 과거 송금 횟수
   lnk_rev_sum_past       B → A 과거 송금 금액 합
3. 같은 거래처 (문자 그대로)
   lnk_common_cp          A·B 각각의 과거 거래 상대(보낸 상대 + 받은 상대) 중 공통인 계좌 수 (A·B 자신 제외)
3'. 바꾼 버전
   lnk_b_n_senders_7d     B에게 최근 7일 보낸 서로 다른 송금자 수 (A 제외)
   lnk_peer_overlap_30d   최근 30일 B에게 보낸 다른 송금자 중, A의 최근 30일 수취인에게도 보낸 송금자 수
"""
from __future__ import annotations
import numpy as np, pandas as pd

LNK_COLS = ["lnk_b_out_n_past", "lnk_b_out_n_24h", "lnk_b_passthrough_24h", "lnk_rev_n_past", "lnk_rev_sum_past",
            "lnk_common_cp", "lnk_b_n_senders_7d", "lnk_peer_overlap_30d"]
H24, D7, D30 = 24 * 3600, 7 * 86400, 30 * 86400


def _index(keys, t, other, amt):
    """계좌별 (time 정렬) 배열 사전."""
    o = np.lexsort((t, keys))
    k, t, other, amt = keys[o], t[o], other[o], amt[o]
    starts = np.flatnonzero(np.r_[True, k[1:] != k[:-1]])
    ends = np.r_[starts[1:], len(k)]
    return {k[s]: (t[s:e], other[s:e], np.r_[0.0, np.cumsum(amt[s:e])]) for s, e in zip(starts, ends)}


def make_link_features(df: pd.DataFrame, rows: np.ndarray) -> pd.DataFrame:
    snd, rcv = pd.factorize(pd.concat([df["sender"].astype(str), df["receiver"].astype(str)], ignore_index=True))[0].reshape(2, -1)
    t = df["time"].values.astype("datetime64[s]").astype(np.int64)
    amt = df["amount"].to_numpy(float)
    OUT = _index(snd, t, rcv, amt)   # 계좌 → 보낸 거래 (시각, 받은 계좌, 누적 금액)
    IN = _index(rcv, t, snd, amt)    # 계좌 → 받은 거래 (시각, 보낸 계좌, 누적 금액)
    E = (np.array([], dtype=np.int64), np.array([], dtype=np.int64), np.array([0.0]))
    res = np.full((len(df), len(LNK_COLS)), np.nan)
    for i in rows:
        a, b, ti = snd[i], rcv[i], t[i]
        ao_t, ao_o, _ = OUT.get(a, E); ai_t, ai_o, _ = IN.get(a, E)
        bo_t, bo_o, bo_c = OUT.get(b, E); bi_t, bi_o, bi_c = IN.get(b, E)
        # 1. B의 출금
        nbo = np.searchsorted(bo_t, ti, "left"); lo = np.searchsorted(bo_t, ti - H24, "left")
        nbi = np.searchsorted(bi_t, ti, "left"); lo_i = np.searchsorted(bi_t, ti - H24, "left")
        out24, in24 = bo_c[nbo] - bo_c[lo], bi_c[nbi] - bi_c[lo_i]
        # 2. B → A
        rev = bo_o[:nbo] == a
        rev_sum = float(np.sum(np.diff(bo_c[: nbo + 1])[rev])) if nbo else 0.0
        # 3. 공통 거래처 (과거 전체, 보낸 상대 + 받은 상대)
        nao, nai = np.searchsorted(ao_t, ti, "left"), np.searchsorted(ai_t, ti, "left")
        NA = np.union1d(ao_o[:nao], ai_o[:nai]); NB = np.union1d(bo_o[:nbo], bi_o[:nbi])
        common = np.setdiff1d(np.intersect1d(NA, NB, assume_unique=True), [a, b]).size
        # 3'. B에게 최근 7일 보낸 서로 다른 송금자 수 (A 제외)
        lo7 = np.searchsorted(bi_t, ti - D7, "left")
        s7 = np.unique(bi_o[lo7:nbi]); s7 = s7[s7 != a].size
        # 3'. peer overlap (30일)
        lo30b = np.searchsorted(bi_t, ti - D30, "left"); SB = np.unique(bi_o[lo30b:nbi]); SB = SB[SB != a]
        lo30a = np.searchsorted(ao_t, ti - D30, "left"); RA = np.unique(ao_o[lo30a:nao]); RA = RA[RA != b]
        peer = 0
        if SB.size and RA.size:
            senders_of_RA = []
            for r in RA:
                rt, ro, _ = IN.get(r, E)
                hi_ = np.searchsorted(rt, ti, "left"); lo_ = np.searchsorted(rt, ti - D30, "left")
                senders_of_RA.append(ro[lo_:hi_])
            peer = np.intersect1d(SB, np.unique(np.concatenate(senders_of_RA))).size
        res[i] = [nbo, nbo - lo, out24 / in24 if in24 > 0 else np.nan, int(rev.sum()), rev_sum, common, s7, peer]
    return pd.DataFrame(res, index=df.index, columns=LNK_COLS)
