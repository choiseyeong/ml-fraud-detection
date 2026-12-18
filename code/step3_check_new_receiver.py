"""snd_is_new_receiver 제거 점검 (B)

이체 2번(신규수신처)의 상승이 '처음 보내는 상대' 피처 하나에서만 나오는지 확인한다.
step4_tune.py와 같은 데이터·모델(고액 구간, customer_time, LGBM 기본 설정)에서
이력 묶음만 바꿔 dev 고액 구간 지표와 유형별 재현율(오탐률 10%)을 비교한다.
holdout은 열지 않는다. 결과 파일은 쓰지 않고 화면에만 출력한다.

실행 (code 폴더에서)
  ..\\venv\\Scripts\\python.exe step3_check_new_receiver.py
  ..\\venv\\Scripts\\python.exe step3_check_new_receiver.py --hist8   # C의 새 피처 2개 파일이 있을 때
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import HIGH_AMOUNT_THRESHOLD, PROCESSED_DIR, load_split          # noqa: E402
from step3_transfer_by_type import load_transfer_cols, overall_metrics, type_rows  # noqa: E402
import step4_tune as th                                                  # noqa: E402

NEW = "snd_is_new_receiver"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hist8", action="store_true", help="C의 새 피처 2개까지 포함한 hist8 기준으로 점검")
    a = p.parse_args()

    from step1_shortcut import Step1
    args = SimpleNamespace(split="customer_time", stages=["m5"], seeds=[th.SEED], balanced=False,
                           sample_frac=None, easy=th.EASY, models=["LGBM"], topk=6,
                           ablation_model="LGBM", easy_single_ap=0.5, easy_drop=0.01)
    exp = Step1("transfer", args)
    df = load_transfer_cols()
    tr = np.asarray(load_split("transfer", "customer_time", "train"))
    dv = np.asarray(load_split("transfer", "customer_time", "dev"))
    exp.tr_pos, exp.dv_pos = tr, dv

    hi = df["거래금액"].to_numpy() >= HIGH_AMOUNT_THRESHOLD
    hi_tr, hi_dv = hi[tr], hi[dv]
    cols = exp.cols_without(set(th.EASY))
    Xtr0, Xdv0 = exp.Xtr[hi_tr][:, cols], exp.Xdv[hi_dv][:, cols]
    ytr, ydv = exp.ytr[hi_tr], exp.ydv[hi_dv]
    types_dv = df["type"].to_numpy(dtype=object)[dv][hi_dv]

    if a.hist8:
        Htr, Hdv, names = th.load_hist(exp, Path(PROCESSED_DIR / "transfer_sndv2_features.parquet"))
        full = list(th.HIST8)
    else:
        names = list(exp.hist_names)
        Htr, Hdv = exp.Htr, exp.Hdv
        full = [h for h in th.HIST8 if h not in th.NEW_FEATURES]       # 이 컴퓨터에 있는 6개
    Htr, Hdv = Htr[hi_tr], Hdv[hi_dv]

    conds = {
        "base": [],
        f"hist{len(full)}": full,
        f"hist{len(full)} - {NEW}": [h for h in full if h != NEW],
        f"base + {NEW}": [NEW],
    }
    print(f"\n  dev 고액 {len(ydv):,}행, 이상 {ydv.mean():.3f}")
    rows, trows = [], []
    for name, hist in conds.items():
        Xtr, Xdv = Xtr0, Xdv0
        if hist:
            idx = [names.index(h) for h in hist]
            Xtr = sparse.hstack([Xtr, sparse.csr_matrix(Htr[:, idx])], format="csr")
            Xdv = sparse.hstack([Xdv, sparse.csr_matrix(Hdv[:, idx])], format="csr")
        s = th.fit_predict("lgbm", {}, Xtr, ytr, Xdv)
        m = overall_metrics(ydv, s)
        rows.append({"cond": name, **m})
        t = pd.DataFrame(type_rows(ydv, s, types_dv, {"cond": name}))
        trows.append(t[t["threshold"] == "fpr10%"][["cond", "type", "count", "recall"]])
        print(f"  {name:<32} PR-AUC={m['pr_auc']:.4f} ROC={m['roc_auc']:.4f} R@10%={m['recall@fpr10%']:.3f}")

    print("\n전체 (dev 고액 구간)")
    print(pd.DataFrame(rows)[["cond", "pr_auc", "roc_auc", "recall@fpr10%", "recall@fpr1%"]].round(4).to_string(index=False))
    print("\n유형별 재현율 (오탐률 10%)")
    tt = pd.concat(trows).pivot(index="type", columns="cond", values="recall")[list(conds)]
    print(tt.round(3).to_string())


if __name__ == "__main__":
    main()
