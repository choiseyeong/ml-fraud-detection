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
