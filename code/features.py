"""
행동 피처: 과거 거래 이력 기반 피처 생성

담당: C (sender), D (receiver)

규칙 (C·D 합의):
    1. 입력: preprocess의 *_common.parquet (공통 형식 df:
       sender/receiver/time/amount/label/order[/source])
    2. 출력: 입력과 같은 index, 피처 열만. 정렬은 함수 안에서 하고 원래 순서로 돌려서 반환.
       열 이름은 C는 'snd_', D는 'rcv_' 접두사.
    3. 과거 = time이 더 이른 거래만.
       카드는 같은 time이면 order가 작은 것만 과거, 이체·PaySim은 같은 time이면 과거 아님.
    4. label은 피처 계산에 절대 사용 금지. 분할 전 전체 데이터로 계산.
    5. 이력이 없으면 NaN, 개수 피처는 0 (처음 거래 상대 여부 같은 0/1 피처는 1).
    6. 시간 간격은 시간(hour) 단위 float.
    7. 7일·30일 window는 현재 시각 제외.
    8. features.py는 각자 브랜치에서 자기 함수만 수정.
    (+) inf는 NaN으로 바꿔서 반환.
"""
import pandas as pd
import numpy as np


# ============================================================
# C 담당: 보내는 쪽 과거 패턴
# ============================================================
def make_sender_features(df: pd.DataFrame) -> pd.DataFrame:
    """sender 기준 과거 행동 피처.

    피처:
        snd_n_past             과거 거래 수
        snd_amount_ratio       과거 평균 금액 대비 현재 금액 비율
        snd_amount_zscore      과거 평균/표준편차 기준 현재 금액 z-score
        snd_is_new_receiver    처음 보내는 상대 여부 (0/1)
        snd_time_since_last    직전 거래와의 간격 (시간)
        snd_count_same_day     당일 앞선 거래 수
        snd_count_7d           최근 7일 거래 수
        snd_avg_amount_7d      최근 7일 평균 금액
        snd_std_amount_30d     최근 30일 금액 표준편차

    구현: (sender, time, order)가 같은 거래를 한 '블록'으로 묶고, 블록 단위 누적값에서
    현재 블록을 뺀다 → 같은 블록(이체의 같은 time)끼리는 서로를 보지 못함.
    카드는 order가 거래마다 달라서 같은 time이어도 order가 작은 거래는 과거로 잡힌다.
    단, 7일·30일 window는 현재 time과 같은 시각을 통째로 제외(closed='left')하는 보수적 방식.
    """
    d = df[["sender", "receiver", "time", "amount", "order"]].copy()
    d["amount"] = d["amount"].astype(float)
    d["amount2"] = d["amount"] ** 2
    d["_row"] = np.arange(len(d))          # 원래 순서 복원용
    d = d.sort_values(["sender", "time", "order"], kind="mergesort")

    # ---------- 1) sender 블록 단위 누적 통계 ----------
    blk = (d.groupby(["sender", "time", "order"], sort=False)
             .agg(n=("amount", "size"), s=("amount", "sum"), ss=("amount2", "sum"))
             .reset_index())
    g = blk.groupby("sender", sort=False)
    for c in ["n", "s", "ss"]:
        blk["past_" + c] = g[c].cumsum() - blk[c]          # 현재 블록 제외 누적
    blk["prev_time"] = g["time"].shift(1)                  # 직전 블록 시각

    # 당일 앞선 거래 수
    blk["date"] = blk["time"].dt.normalize()
    blk["same_day_past"] = blk.groupby(["sender", "date"], sort=False)["n"].cumsum() - blk["n"]

    # 최근 7일/30일 (현재 time과 같은 시각 제외 = closed='left')
    bt = blk.set_index("time")
    for w in ["7D", "30D"]:
        r = (bt.groupby("sender", sort=False)[["n", "s", "ss"]]
               .rolling(w, closed="left").sum()
               .reset_index(drop=True))        # groupby 순서 = blk 순서 (sender로 정렬돼 있음)
        for c in ["n", "s", "ss"]:
            blk[f"{c}_{w}"] = r[c].fillna(0).values

    d = d.merge(blk.drop(columns=["n", "s", "ss", "date"]),
                on=["sender", "time", "order"], how="left")

    # ---------- 2) (sender, receiver) 처음 거래 여부 ----------
    pair = (d.groupby(["sender", "receiver", "time", "order"], sort=False)
              .size().rename("pn").reset_index())
    pair["pair_past_n"] = (pair.groupby(["sender", "receiver"], sort=False)["pn"].cumsum()
                           - pair["pn"])
    d = d.merge(pair.drop(columns="pn"),
                on=["sender", "receiver", "time", "order"], how="left")

    # ---------- 3) 피처 계산 ----------
    def _mean_std(n, s, ss):
        n = n.astype(float).replace(0, np.nan)
        mean = s / n
        var = ss / n - mean ** 2
        # 큰 금액에서 부동소수 오차로 생기는 미세한 분산은 0으로 처리
        # (mask: 조건이 NaN이면 값 유지 → 이력 없음은 NaN 그대로)
        var = var.mask(var < 1e-9 * mean ** 2, 0.0)
        return mean, np.sqrt(var)

    mean_all, std_all = _mean_std(d["past_n"], d["past_s"], d["past_ss"])
    mean_7, _ = _mean_std(d["n_7D"], d["s_7D"], d["ss_7D"])
    _, std_30 = _mean_std(d["n_30D"], d["s_30D"], d["ss_30D"])

    out = pd.DataFrame({
        "snd_n_past":          d["past_n"].astype(int),
        "snd_amount_ratio":    d["amount"] / mean_all,
        "snd_amount_zscore":   (d["amount"] - mean_all) / std_all.replace(0, np.nan),
        "snd_is_new_receiver": (d["pair_past_n"] == 0).astype(int),
        "snd_time_since_last": (d["time"] - d["prev_time"]).dt.total_seconds() / 3600,
        "snd_count_same_day":  d["same_day_past"].astype(int),
        "snd_count_7d":        d["n_7D"].astype(int),
        "snd_avg_amount_7d":   mean_7,
        "snd_std_amount_30d":  std_30,
    })
    out = out.replace([np.inf, -np.inf], np.nan)
    out["_row"] = d["_row"].values
    out = out.sort_values("_row").drop(columns="_row")
    out.index = df.index                                     # 입력과 같은 index
    return out


V2_COLS = [
    "snd_pair_n_24h", "snd_pair_sum_24h", "snd_pair_n_72h", "snd_pair_sum_72h",
    "snd_n_24h", "snd_n_similar_amt_24h",
    "snd_hour_dev", "snd_count_ratio_7d_30d",
    "snd_exceeds_past_max", "snd_amount_pctile",
]


def _sorted_key(code: np.ndarray, t: np.ndarray, T: int) -> np.ndarray:
    return code.astype(np.int64) * T + t


def make_sender_features_v2(df: pd.DataFrame) -> pd.DataFrame:
    """sender 기준 추가 피처 (C 담당, v2). label 사용 안 함.
    과거 (C·D 규칙 3): time이 더 이른 거래 + 카드는 같은 time이어도 order가 작은 거래 (이체는 order=0이라 같은 time 제외).
    window 피처(24h·72h·7d·30d)는 규칙 7대로 [t - w, t) - 현재 time과 같은 시각은 통째로 제외.

    피처:
        쪼개기 송금
          snd_pair_n_24h / snd_pair_sum_24h   최근 24시간 같은 receiver로 보낸 횟수 / 금액 합
          snd_pair_n_72h / snd_pair_sum_72h   최근 72시간 같은 receiver로 보낸 횟수 / 금액 합
          snd_n_24h                           최근 24시간 전체 송금 횟수
          snd_n_similar_amt_24h               최근 24시간 중 금액이 현재의 ±10% 안인 거래 수
        패턴 변화
          snd_hour_dev            현재 시각과 과거 평균 시각(원형 평균)의 차이 (시간, 0~12)
          snd_count_ratio_7d_30d  최근 7일 횟수 / (최근 30일 횟수 / 4)   (30일 이력 없으면 NaN)
        금액
          snd_exceeds_past_max    과거 최대 금액보다 큰지 (0/1, 이력 없으면 1 = 규칙 5)
          snd_amount_pctile       과거 금액 중 현재보다 작은 비율 (같은 값은 0.5로 셈, 이력 없으면 NaN)
    """
    n = len(df)
    s_code, _ = pd.factorize(df["sender"].astype(str))
    p_code, _ = pd.factorize(df["sender"].astype(str) + "\x1f" + df["receiver"].astype(str))
    W = {"24h": 24 * 3600, "72h": 72 * 3600, "7d": 7 * 86400, "30d": 30 * 86400}
    tt = df["time"].values.astype("datetime64[s]").astype(np.int64)
    tt = tt - tt.min() + max(W.values()) + 1           # t - w 가 항상 양수
    T = int(tt.max()) + 1
    amt = df["amount"].to_numpy(float)
    hour = df["time"].dt.hour.to_numpy(float)
    out = {}

    # ---------- sender 순서 ----------
    order = df["order"].to_numpy(np.int64)
    o = np.lexsort((order, tt, s_code))
    K = _sorted_key(s_code[o], tt[o], T)
    a = amt[o]
    s0 = np.searchsorted(K, s_code[o].astype(np.int64) * T, "left")     # sender 시작
    bs = np.searchsorted(K, K, "left")                                 # 현재 time 블록 시작 = window 과거 끝
    so, oo = s_code[o], order[o]
    new_blk = np.r_[True, (so[1:] != so[:-1]) | (K[1:] != K[:-1]) | (oo[1:] != oo[:-1])]
    bc = np.maximum.accumulate(np.where(new_blk, np.arange(n), 0))      # (sender,time,order) 블록 시작 = 누적 과거 끝
    n_past = bc - s0
    cnt = {w: bs - np.searchsorted(K, K - W[w], "left") for w in ["24h", "7d", "30d"]}
    res = {}
    res["snd_n_24h"] = cnt["24h"]
    with np.errstate(divide="ignore", invalid="ignore"):
        res["snd_count_ratio_7d_30d"] = np.where(cnt["30d"] > 0, cnt["7d"] / (cnt["30d"] / 4.0), np.nan)
    # 원형 평균 시각
    ang = hour[o] / 24.0 * 2 * np.pi
    cs_sin = np.concatenate([[0.0], np.cumsum(np.sin(ang))])
    cs_cos = np.concatenate([[0.0], np.cumsum(np.cos(ang))])
    ms, mc = cs_sin[bc] - cs_sin[s0], cs_cos[bc] - cs_cos[s0]
    mean_h = (np.arctan2(ms, mc) % (2 * np.pi)) / (2 * np.pi) * 24
    dh = np.abs(hour[o] - mean_h)
    res["snd_hour_dev"] = np.where(n_past > 0, np.minimum(dh, 24 - dh), np.nan)
    # 과거 최대
    cm = pd.Series(a).groupby(s_code[o]).cummax().to_numpy()
    past_max = np.where(n_past > 0, cm[np.maximum(bc - 1, 0)], np.nan)
    res["snd_exceeds_past_max"] = np.where(n_past > 0, (a > past_max).astype(float), 1.0)
    # 과거 금액 백분위 + 24시간 비슷한 금액 수 (sender별 블록 계산)
    lo24 = bs - cnt["24h"]
    pct = np.full(n, np.nan)
    sim = np.zeros(n, dtype=np.int64)
    starts = np.flatnonzero(np.r_[True, s_code[o][1:] != s_code[o][:-1]])
    ends = np.r_[starts[1:], n]
    B = 256
    for g0, g1 in zip(starts, ends):
        aa, pb, pw, l24 = a[g0:g1], bc[g0:g1] - g0, bs[g0:g1] - g0, lo24[g0:g1] - g0
        m = g1 - g0
        less = np.zeros(m)
        for c0 in range(0, m, B):
            c1 = min(c0 + B, m)
            # 이 구간 행들의 과거 끝 pb는 c0 이상 c1 이하가 아닐 수 있으므로 pb 기준으로 처리
            q = np.arange(c0, c1)
            p = pb[q]                                        # 과거 = [0, p)
            base = (p // B) * B                              # [0, base)는 정렬 배열, [base, p)는 직접 비교
            for bval in np.unique(base):
                qq = q[base == bval]
                if bval > 0:
                    srt = np.sort(aa[:bval])
                    less[qq] += (np.searchsorted(srt, aa[qq], "left")
                                 + 0.5 * (np.searchsorted(srt, aa[qq], "right")
                                          - np.searchsorted(srt, aa[qq], "left")))
                hi = int(p[base == bval].max())
                if hi > bval:
                    seg = aa[bval:hi]
                    j = np.arange(bval, hi)
                    msk = j[None, :] < p[base == bval][:, None]
                    x = aa[qq][:, None]
                    less[qq] += ((seg[None, :] < x) & msk).sum(1) + 0.5 * ((seg[None, :] == x) & msk).sum(1)
            # 24시간 비슷한 금액
            L, H = l24[q], pw[q]
            lo_, hi_ = int(L.min()), int(H.max())
            if hi_ > lo_:
                seg = aa[lo_:hi_]
                j = np.arange(lo_, hi_)
                x = aa[q][:, None]
                msk = (j[None, :] >= L[:, None]) & (j[None, :] < H[:, None])
                sim[g0 + q] = (msk & (seg[None, :] >= 0.9 * x) & (seg[None, :] <= 1.1 * x)).sum(1)
        np_ = pb
        pct[g0:g1] = np.where(np_ > 0, less / np.maximum(np_, 1), np.nan)
    res["snd_amount_pctile"] = pct
    res["snd_n_similar_amt_24h"] = sim
    for k, v in res.items():
        col = np.empty(n, dtype=float)
        col[o] = v
        out[k] = col

    # ---------- (sender, receiver) 순서 ----------
    o2 = np.lexsort((tt, p_code))
    K2 = _sorted_key(p_code[o2], tt[o2], T)
    cs = np.concatenate([[0.0], np.cumsum(amt[o2])])
    bs2 = np.searchsorted(K2, K2, "left")
    for w in ["24h", "72h"]:
        lo = np.searchsorted(K2, K2 - W[w], "left")
        cn, sm = np.empty(n), np.empty(n)
        cn[o2], sm[o2] = bs2 - lo, cs[bs2] - cs[lo]
        out[f"snd_pair_n_{w}"], out[f"snd_pair_sum_{w}"] = cn, sm

    res = pd.DataFrame(out, index=df.index)[V2_COLS]
    return res.replace([np.inf, -np.inf], np.nan)


# ============================================================
# D 담당: 받는 쪽 과거 패턴
# ============================================================
def _group_id(df: pd.DataFrame, cols: list) -> np.ndarray:
    """행 순서대로 cols 값이 바뀔 때마다 1씩 증가하는 그룹 번호 (df는 cols로 정렬돼 있어야 함)."""
    changed = np.zeros(len(df), dtype=bool)
    if len(df):
        changed[0] = True
    for c in cols:
        v = df[c].values
        changed[1:] |= v[1:] != v[:-1]
    return np.cumsum(changed) - 1


def _window_sum(gid: np.ndarray, time: pd.Series, cols: list, window: str = "7D") -> list:
    """같은 그룹 안에서 [t - window, t) 구간의 합 (현재 시각 제외 = rolling closed='left').

    (그룹 번호, 초 단위 시각)을 정수 key 하나로 합친 뒤, 정렬된 key에서 구간의 시작·끝을
    np.searchsorted로 찾고 누적합의 차이로 구간 합을 구한다.
    입력은 (그룹, 시각) 순으로 정렬돼 있어야 한다.
    """
    if len(gid) == 0:
        return [np.zeros(0) for _ in cols]
    w = pd.Timedelta(window) // pd.Timedelta("1s")
    t = time.values.astype("datetime64[s]").astype(np.int64)
    t = t - t.min() + w + 1                     # 모든 t - w > 0 → 이전 그룹 범위로 넘어가지 않음
    key = gid.astype(np.int64) * (int(t.max()) + 1) + t
    if np.any(np.diff(key) < 0):
        raise ValueError("_window_sum: 입력이 (그룹, 시각) 순으로 정렬돼 있지 않음")
    lo = np.searchsorted(key, key - w, side="left")   # t - w 이상 (포함)
    hi = np.searchsorted(key, key, side="left")       # t 미만 (현재 시각 제외)
    out = []
    for v in cols:
        cs = np.concatenate([[0], np.cumsum(v, dtype=float)])
        out.append(cs[hi] - cs[lo])
    return out


def make_receiver_features(df: pd.DataFrame) -> pd.DataFrame:
    """receiver 기준 과거 행동 피처.

    피처:
        rcv_n_past             과거 받은 횟수
        rcv_n_senders          과거에 보낸 적 있는 서로 다른 송금자 수
        rcv_is_new_sender      이 송금자에게서 처음 받는지 여부 (0/1)
        rcv_amount_ratio       과거 평균 수취 금액 대비 현재 금액 비율
        rcv_time_since_last    직전 수취와의 간격 (시간)
        rcv_count_same_day     당일 앞선 수취 수
        rcv_count_7d           최근 7일 수취 수
        rcv_sum_7d             최근 7일 수취 금액 합계
        rcv_sender_share_7d    최근 7일 수취 중 이 송금자 비중 (낮을수록 여러 곳에서 받는 중)

    receiver 의미: 카드 = 가맹점, 이체 = 입금계좌, PaySim = nameDest.

    구현: make_sender_features와 같은 블록 방식. (receiver, time, order)가 같은 거래를
    한 블록으로 묶고 현재 블록을 뺀 누적값을 쓴다 (C·D 규칙 3).
    7일 window는 현재 time과 같은 시각을 통째로 제외(closed='left').
    """
    d = df[["sender", "receiver", "time", "amount", "order"]].copy()
    d["amount"] = d["amount"].astype(float)
    d["_row"] = np.arange(len(d))          # 원래 순서 복원용
    d = d.sort_values(["receiver", "time", "order"], kind="mergesort")
    keys = ["receiver", "time", "order"]

    # ---------- 1) (receiver, sender) 쌍: 처음 거래 여부 ----------
    pair = (d.groupby(["receiver", "sender", "time", "order"], sort=False)
              .size().rename("pn").reset_index()
              .sort_values(["receiver", "sender", "time", "order"], kind="mergesort")
              .reset_index(drop=True))             # 쌍별로 연속 → 아래 rolling 순서와 일치
    pair["pair_past_n"] = (pair.groupby(["receiver", "sender"], sort=False)["pn"].cumsum()
                           - pair["pn"])
    pair["pair_first"] = (pair["pair_past_n"] == 0).astype(int)   # 이 블록에서 처음 등장한 송금자

    # ---------- 2) receiver 블록 단위 누적 통계 ----------
    blk = (d.groupby(keys, sort=False)
             .agg(n=("amount", "size"), s=("amount", "sum"))
             .reset_index())
    new_snd = pair.groupby(keys, sort=False)["pair_first"].sum().rename("new_snd").reset_index()
    blk = blk.merge(new_snd, on=keys, how="left")

    g = blk.groupby("receiver", sort=False)
    for c in ["n", "s", "new_snd"]:
        blk["past_" + c] = g[c].cumsum() - blk[c]          # 현재 블록 제외 누적
    blk["prev_time"] = g["time"].shift(1)                  # 직전 블록 시각

    blk["date"] = blk["time"].dt.normalize()
    blk["same_day_past"] = blk.groupby(["receiver", "date"], sort=False)["n"].cumsum() - blk["n"]

    n_7d, s_7d = _window_sum(_group_id(blk, ["receiver"]), blk["time"],
                             [blk["n"].values, blk["s"].values])
    blk["n_7D"] = n_7d
    blk["s_7D"] = s_7d

    # ---------- 3) (receiver, sender) 쌍의 최근 7일 수 ----------
    (pair["pair_n_7D"],) = _window_sum(_group_id(pair, ["receiver", "sender"]), pair["time"],
                                       [pair["pn"].values])

    d = d.merge(blk.drop(columns=["n", "s", "new_snd", "date"]), on=keys, how="left")
    d = d.merge(pair[["receiver", "sender", "time", "order", "pair_past_n", "pair_n_7D"]],
                on=["receiver", "sender", "time", "order"], how="left")

    # ---------- 4) 피처 계산 ----------
    past_n = d["past_n"].astype(float).replace(0, np.nan)
    n_7d = d["n_7D"].astype(float).replace(0, np.nan)

    out = pd.DataFrame({
        "rcv_n_past":          d["past_n"].astype(int),
        "rcv_n_senders":       d["past_new_snd"].astype(int),
        "rcv_is_new_sender":   (d["pair_past_n"] == 0).astype(int),
        "rcv_amount_ratio":    d["amount"] / (d["past_s"] / past_n),
        "rcv_time_since_last": (d["time"] - d["prev_time"]).dt.total_seconds() / 3600,
        "rcv_count_same_day":  d["same_day_past"].astype(int),
        "rcv_count_7d":        d["n_7D"].astype(int),
        "rcv_sum_7d":          d["s_7D"],
        "rcv_sender_share_7d": d["pair_n_7D"] / n_7d,
    })
    out = out.replace([np.inf, -np.inf], np.nan)
    out["_row"] = d["_row"].values
    out = out.sort_values("_row").drop(columns="_row")
    out.index = df.index                                     # 입력과 같은 index
    return out


def make_flow_features(df: pd.DataFrame, window: str = "24h") -> pd.DataFrame:
    """송금자 계좌로 '앞서 들어온 돈' 피처 (D 담당, 5번 유형 "거액 입금 후 당일 인출" 대응).

    현재 거래의 sender 계좌가 과거에 receiver로 등장한(= 입금받은) 거래를 본다.
    sender·receiver 값이 같은 계좌 번호 체계일 때만 의미 있음 (이체: 출금·입금계좌일련번호).

    피처:
        flow_in_n_past          과거 입금 받은 횟수 (전체 기간)
        flow_in_n_same_day      당일 앞서 입금 받은 횟수
        flow_in_sum_same_day    당일 앞서 입금 받은 금액 합계
        flow_in_sum_24h         최근 24시간 [t-24h, t) 입금 금액 합계
        flow_out_in_ratio_24h   현재 출금 금액 / 최근 24시간 입금 합계 (입금 없으면 NaN)
        flow_time_since_last_in 직전 입금 이후 경과 시간 (시간, 입금 이력 없으면 NaN)

    과거 = time이 더 이른 거래만 (같은 time은 제외, 카드 order 규칙은 적용하지 않는 보수적 방식).
    입금이 없으면 개수·합계는 0, 비율·간격은 NaN (C·D 규칙 5).
    """
    n = len(df)
    if n == 0:
        return pd.DataFrame(index=df.index, columns=[
            "flow_in_n_past", "flow_in_n_same_day", "flow_in_sum_same_day",
            "flow_in_sum_24h", "flow_out_in_ratio_24h", "flow_time_since_last_in"], dtype=float)
    codes, _ = pd.factorize(pd.concat([df["receiver"].astype(str), df["sender"].astype(str)],
                                      ignore_index=True))
    rc, sc = codes[:n].astype(np.int64), codes[n:].astype(np.int64)
    w = pd.Timedelta(window) // pd.Timedelta("1s")
    tt = df["time"].values.astype("datetime64[s]").astype(np.int64)
    td = df["time"].dt.normalize().values.astype("datetime64[s]").astype(np.int64)
    base = td.min() - w - 1                          # t - w, 당일 0시 모두 양수 → 다른 계좌로 넘어가지 않음
    tt, td = tt - base, td - base
    T = int(tt.max()) + 1

    # 입금 이벤트 (계좌 = receiver) 를 (계좌, 시각) 순으로 정렬
    in_key = rc * T + tt
    o = np.argsort(in_key, kind="mergesort")
    in_key, in_t, in_amt = in_key[o], tt[o], df["amount"].to_numpy(float)[o]
    cs = np.concatenate([[0.0], np.cumsum(in_amt)])

    # 질의 (계좌 = sender, 현재 시각)
    acct0 = sc * T
    lo_all = np.searchsorted(in_key, acct0, side="left")
    hi = np.searchsorted(in_key, acct0 + tt, side="left")          # time < t
    lo_day = np.searchsorted(in_key, acct0 + td, side="left")       # 당일 0시 이상
    lo_w = np.searchsorted(in_key, acct0 + tt - w, side="left")     # t - window 이상

    n_past = hi - lo_all
    sum_w = cs[hi] - cs[lo_w]
    last_t = np.where(n_past > 0, in_t[np.maximum(hi - 1, 0)], 0)
    amount = df["amount"].to_numpy(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = pd.DataFrame({
            "flow_in_n_past":          n_past,
            "flow_in_n_same_day":      hi - lo_day,
            "flow_in_sum_same_day":    cs[hi] - cs[lo_day],
            "flow_in_sum_24h":         sum_w,
            "flow_out_in_ratio_24h":   np.where(sum_w > 0, amount / sum_w, np.nan),
            "flow_time_since_last_in": np.where(n_past > 0, (tt - last_t) / 3600.0, np.nan),
        }, index=df.index)
    return out.replace([np.inf, -np.inf], np.nan)
