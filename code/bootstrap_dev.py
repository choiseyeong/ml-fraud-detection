"""dev 부트스트랩 — 두 조건의 차이에 95% 구간 붙이기 (작성: B, 12/15)

tune_highamount.py가 저장한 거래별 예측 파일 두 개(예: base, hist8)를 읽어,
같은 dev 거래를 복원추출로 다시 뽑아 지표 차이(조건 B − 조건 A)를 반복 계산한다.
모델은 다시 학습하지 않는다(예측 점수 고정). 재학습·분할 변동은 반복 고객 분할로 따로 본다.

  거래 단위: dev 거래 n건에서 n건을 복원추출
  계좌 단위: dev 계좌 k개에서 k개를 복원추출하고, 뽑힌 계좌의 dev 거래를 모두 넣음 (대표로 보고)
             같은 계좌의 거래는 서로 비슷해서, 거래 단위는 구간이 실제보다 좁게 나올 수 있음
  두 조건은 매 회 같은 표본으로 계산한다(짝지은 비교). 95% 구간 = 2.5%·97.5% 분위수

실행 (code 폴더에서)
  # 1) 발표 숫자 0.584 → 0.703 (기본 설정): 예측 파일 만들기
  ..\\venv\\Scripts\\python.exe tune_highamount.py --model lgbm --cond base --check
  ..\\venv\\Scripts\\python.exe tune_highamount.py --model lgbm --cond hist8 --check
  # 2) 부트스트랩
  ..\\venv\\Scripts\\python.exe bootstrap_dev.py ^
      ..\\results\\tune_lgbm_base_customer_time_check_dev_pred.csv ^
      ..\\results\\tune_lgbm_hist8_customer_time_check_dev_pred.csv
  # 튜닝 후 비교는 _dev_pred.csv 두 개를 주면 된다

결과: 화면 출력 + results/bootstrap_{A이름}__vs__{B이름}.csv (지표별 점추정·95% 구간·0 이하 비율)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS_DIR  # noqa: E402

METRICS = {"pr_auc": average_precision_score, "roc_auc": roc_auc_score}


def load_pair(path_a: Path, path_b: Path) -> pd.DataFrame:
    a = pd.read_csv(path_a, encoding="utf-8-sig")
    b = pd.read_csv(path_b, encoding="utf-8-sig")
    if len(a) != len(b) or not np.array_equal(a["row"].to_numpy(), b["row"].to_numpy()):
        raise ValueError("두 예측 파일의 dev 거래(row)가 다릅니다. 같은 분할·같은 구간에서 만든 파일인지 확인하세요.")
    if not np.array_equal(a["y"].to_numpy(), b["y"].to_numpy()):
        raise ValueError("두 예측 파일의 정답(y)이 다릅니다.")
    return pd.DataFrame({"account": a["account"].astype(str), "y": a["y"].to_numpy(),
                         "sa": a["score"].to_numpy(), "sb": b["score"].to_numpy()})


def diffs(d: pd.DataFrame, idx: np.ndarray) -> dict:
    y = d["y"].to_numpy()[idx]
    if y.min() == y.max():                       # 한쪽 클래스만 뽑히면 지표 계산 불가 → 건너뜀
        return {}
    sa, sb = d["sa"].to_numpy()[idx], d["sb"].to_numpy()[idx]
    return {k: f(y, sb) - f(y, sa) for k, f in METRICS.items()}


def bootstrap(d: pd.DataFrame, unit: str, n_boot: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    if unit == "row":
        n = len(d)
        for _ in range(n_boot):
            r = diffs(d, rng.integers(0, n, n))
            if r:
                rows.append(r)
    else:
        groups = d.groupby("account").indices          # 계좌 → 그 계좌의 dev 거래 위치
        accts = np.array(list(groups))
        for _ in range(n_boot):
            pick = rng.choice(accts, size=len(accts), replace=True)
            r = diffs(d, np.concatenate([groups[a] for a in pick]))
            if r:
                rows.append(r)
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("pred_a", help="비교 기준 조건의 예측 파일 (예: base)")
    p.add_argument("pred_b", help="비교 대상 조건의 예측 파일 (예: hist8). 차이 = B − A")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    path_a, path_b = Path(a.pred_a), Path(a.pred_b)
    d = load_pair(path_a, path_b)
    y = d["y"].to_numpy()
    print(f"dev {len(d):,}건 (이상 {y.mean():.3f}), 계좌 {d['account'].nunique():,}개, 반복 {a.n_boot:,}회, 시드 {a.seed}")

    out = []
    for k, f in METRICS.items():
        va, vb = f(y, d["sa"]), f(y, d["sb"])
        print(f"  {k}: A {va:.4f} → B {vb:.4f} (차이 {vb - va:+.4f})")
        out.append({"metric": k, "a": va, "b": vb, "diff": vb - va})
    res = pd.DataFrame(out).set_index("metric")

    for unit in ["row", "account"]:
        bs = bootstrap(d, unit, a.n_boot, a.seed)
        for k in METRICS:
            lo, hi = np.percentile(bs[k], [2.5, 97.5])
            res.loc[k, f"{unit}_ci_low"], res.loc[k, f"{unit}_ci_high"] = lo, hi
            res.loc[k, f"{unit}_share_le0"] = float((bs[k] <= 0).mean())
            res.loc[k, f"{unit}_n_valid"] = len(bs)
            print(f"  [{'거래' if unit == 'row' else '계좌'} 단위] {k} 차이 95% 구간 {lo:+.3f} ~ {hi:+.3f}, "
                  f"0 이하 {(bs[k] <= 0).mean():.1%} (유효 {len(bs):,}회)")

    name = f"bootstrap_{path_a.stem.replace('_dev_pred', '')}__vs__{path_b.stem.replace('_dev_pred', '')}.csv"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    res.reset_index().to_csv(RESULTS_DIR / name, index=False, encoding="utf-8-sig")
    print(f"  저장: {name}")


if __name__ == "__main__":
    main()
