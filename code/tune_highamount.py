"""이체 고액 구간 하이퍼파라미터 튜닝 — 팀 공통 코드 (작성: B)

4개 조합을 이 파일 하나로, 옵션만 바꿔서 돌린다. 같은 쌍(base ↔ hist8)은 같은 사람이 같은 컴퓨터에서 돌린다.

             LGBM (시현)        RF (세영)
  base       --model lgbm --cond base     --model rf --cond base
  hist8      --model lgbm --cond hist8    --model rf --cond hist8

조건
  base  : 이체 기본 피처에서 거래금액만 제외, 이력 없음
  hist8 : base + 보내는 쪽 이력 8개 (HIST8)

네 조합 모두 똑같이 고정 (코드 안 상수라 손으로 바꾸지 않는다)
  데이터     : 이체, 거래금액 >= 200만 원 거래만 학습·평가 (11/25 팀 결정, 4개 조합 모두 같음)
               A의 RF 실험(11/24)은 이체 전체 학습이었지만, 거래금액을 뺀 base·hist8은 전체로 학습하면
               LGBM의 고액 구간 ROC가 0.54(customer_time)로 무너지고(고액만 학습 0.69),
               A의 표에서도 고액 구간 평가는 고액만 학습이 같거나 조금 높아서(0.4888 vs 0.4824) 고액만 학습으로 통일
  분할       : --split (customer_time 기본, official도 같은 방식). holdout은 열지 않음
  교차 검증  : train 고액 구간 안에서 A의 common.get_group_kfold() (그룹 = 보내는 계좌, 5-fold)
               → 같은 계좌의 거래가 학습 폴드와 검증 폴드에 나뉘지 않음
               → 폴드는 피처와 무관하게 정해져서 네 조합이 모두 같은 고객 묶음으로 평가됨
  탐색       : Random Search. 탐색 범위는 A의 common.TUNING_{RF,LGBM}_PARAM_DIST.
               후보는 ParameterSampler(random_state=SEED)로 N_POOL개를 한 번에 뽑아 앞에서부터 쓰므로
               같은 모델이면 base와 hist8이 "완전히 같은 후보 목록"을 시험하고, --n-iter를 늘려도 앞 후보는 그대로
  고르는 기준: 폴드별 common.tuning_score() (고액 구간 PR-AUC)의 평균 (하나로 고정)
  최종 평가  : 고른 설정으로 train 고액 구간 전체 재학습 → dev 고액 구간에서 한 번
  보고 지표  : PR-AUC(이상거래 비율 함께), ROC-AUC, 오탐률 10%·1% 재현율, 유형별 재현율(오탐률 10%·1%)

모델별 고정 설정 (튜닝하지 않음) — A의 common.get_tuning_lgbm() / get_tuning_rf()
  LGBM : max_delta_step=1, 불균형 처리 없음, random_state=42, n_jobs=-1
         + 이 파일에서 추가: deterministic=True, force_col_wise=True (같은 컴퓨터에서 결과가 매번 같게)
         + subsample_freq=1 (LightGBM은 이 값이 0이면 subsample을 무시해서, 탐색 범위의 subsample이 실제로 쓰이게 함)
  RF   : n_estimators=100, class_weight="balanced", random_state=42, n_jobs=-1 (A의 실험 04 결과)
  결측 : 기본 피처는 A의 prepare_features()가 중앙값으로 채움.
         이력 피처의 결측(과거 거래 없음)은 LGBM은 그대로 두고, RF는 -1로 채움 (step1_shortcut.py와 같은 방식)

hist8 피처 준비
  processed/transfer_snd_features.parquet(C의 기존 이력 9개)에서 6개를 쓰고,
  C의 새 피처 2개(snd_hour_dev, snd_count_ratio_7d_30d)는
    (1) 위 parquet에 이미 들어 있으면 그대로 쓰고
    (2) 없으면 --extra-features 파일(기본 processed/transfer_snd_extra.parquet)에서 읽는다.
  extra 파일 조건: transfer_raw.parquet과 행 수·index가 같고, 두 열이 들어 있을 것

실행 (code 폴더에서, 팀 venv)
  # 사전 조건: 세영의 common.py(get_group_kfold, get_tuning_* 등이 들어간 버전)를 pull 해 둘 것
  # 0) 동작·시간 확인: 기본 설정 1회 학습 → dev 점수 출력 (두 사람이 같은 숫자가 나오는지 맞춰 볼 때도 사용)
  ..\\venv\\Scripts\\python.exe tune_highamount.py --model lgbm --cond base --check
  # 1) 후보 1개를 교차 검증까지 돌려 1회 시간 측정
  ..\\venv\\Scripts\\python.exe tune_highamount.py --model lgbm --cond base --n-iter 1
  # 2) 파일럿 (발표 전): 후보 앞 10개
  ..\\venv\\Scripts\\python.exe tune_highamount.py --model lgbm --cond base --n-iter 10
  ..\\venv\\Scripts\\python.exe tune_highamount.py --model lgbm --cond hist8 --n-iter 10
  # 3) 본 튜닝 (발표 후): 같은 명령에 --n-iter만 늘림. 이미 끝난 후보는 건너뛰고 이어서 돌림
  ..\\venv\\Scripts\\python.exe tune_highamount.py --model lgbm --cond base --n-iter 30

  --sample-frac 0.05 : 코드 확인용 축소 실행 (결과 파일 이름에 _sample이 붙음, 최종 숫자에 쓰지 말 것)

결과 (results/, 조합·분할마다 따로 저장해서 서로 덮어쓰지 않음)
  tune_{model}_{cond}_{split}_trials.csv  후보별 하이퍼파라미터, 폴드별 PR-AUC, 평균·표준편차, 시간
  tune_{model}_{cond}_{split}_dev.csv     고른 설정의 dev 고액 구간 지표 + 실행 환경(라이브러리 버전, git 커밋)
  tune_{model}_{cond}_{split}_dev_type.csv 유형별 재현율
  tune_{model}_{cond}_{split}_dev_pred.csv 고른 설정의 dev 고액 구간 거래별 예측 점수 (12/15 추가, 부트스트랩용)
  tune_{model}_{cond}_{split}_check_dev_pred.csv  --check(기본 설정)의 거래별 예측 점수 (12/15 추가)
    열: row(transfer_raw.parquet 행 번호), account(보내는 계좌), y(정답), type(이상거래 유형), score(예측 점수)
    → bootstrap_dev.py로 두 조건(예: base vs hist8)의 차이에 95% 구간을 붙인다
공유 로그(experiment_log.csv)에는 쓰지 않는다.

이미 튜닝을 끝낸 조합에 예측 파일만 추가하려면 (12/15)
  처음과 같은 명령(같은 --n-iter)을 다시 실행한다. 끝난 후보는 _trials.csv에서 건너뛰고,
  최고 후보로 최종 모델 1회만 다시 학습해 _dev.csv(같은 값으로 덮어씀)·_dev_type.csv·_dev_pred.csv를 쓴다.
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import loguniform, randint
from sklearn.model_selection import ParameterSampler

from common import HIGH_AMOUNT_THRESHOLD, PROCESSED_DIR, RESULTS_DIR, load_split

try:                                                   # 세영(A)의 튜닝 공통 함수 (common.py 최신본 필요)
    from common import (TUNING_LGBM_PARAM_DIST, TUNING_RF_PARAM_DIST, get_group_kfold,
                        get_tuning_lgbm, get_tuning_rf, tuning_score)
except ImportError as e:
    raise ImportError("common.py에 튜닝 공통 함수(get_group_kfold, get_tuning_rf 등)가 없습니다. "
                      "세영의 common.py 최신본을 pull 한 뒤 다시 실행하세요.") from e
from exp_transfer_by_type import load_transfer_cols, overall_metrics, type_rows

KIND = "transfer"
EASY = ["거래금액"]
SEED = 42
N_POOL = 100                          # 후보를 한 번에 뽑는 개수 (--n-iter는 이 안에서 앞에서부터)
GROUP_COL = "출금계좌일련번호"          # 보내는 계좌 = 고객 단위

HIST8 = [
    "snd_count_7d", "snd_n_past", "snd_time_since_last", "snd_is_new_receiver",   # ① 금액 무관
    "snd_hour_dev", "snd_count_ratio_7d_30d",                                       # C의 새 피처
    "snd_avg_amount_7d", "snd_std_amount_30d",                                      # ③ 과거 금액
]
NEW_FEATURES = ["snd_hour_dev", "snd_count_ratio_7d_30d"]
CONDS = {"base": None, "hist8": HIST8}

# 탐색 범위 = A의 common.py (같은 모델이면 base·hist8 공통). 바꾸려면 팀에서 정하고 두 조건 함께 다시 돌린다
SPACES = {"lgbm": TUNING_LGBM_PARAM_DIST, "rf": TUNING_RF_PARAM_DIST}


# ---------------------------------------------------------------------------
# 모델
# ---------------------------------------------------------------------------
def base_model(model: str, params: dict):
    if model == "lgbm":
        return get_tuning_lgbm(**{"deterministic": True, "force_col_wise": True, "subsample_freq": 1, **params})
    if model == "rf":
        return get_tuning_rf(**params)
    raise ValueError(model)


def candidates(model: str, n_iter: int) -> list[dict]:
    """같은 모델이면 조건과 관계없이 항상 같은 순서의 같은 후보 목록."""
    if n_iter > N_POOL:
        raise ValueError(f"--n-iter는 {N_POOL} 이하로 주세요.")
    out = []
    for p in list(ParameterSampler(SPACES[model], n_iter=N_POOL, random_state=SEED))[:n_iter]:
        out.append({k: (v.item() if isinstance(v, np.generic) else v) for k, v in p.items()})
    return out


# ---------------------------------------------------------------------------
# 데이터
# ---------------------------------------------------------------------------
def load_hist(exp, extra_path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Step1이 읽은 기존 이력 + (필요하면) C의 새 피처 파일을 합쳐 HIST8 순서로 돌려준다."""
    names = list(exp.hist_names)
    Htr, Hdv = exp.Htr, exp.Hdv
    need = [h for h in NEW_FEATURES if h not in names]
    if need:
        if not extra_path.exists():
            raise FileNotFoundError(
                f"hist8에 필요한 C의 새 피처 {need}가 {KIND}_snd_features.parquet에 없고 "
                f"{extra_path}도 없습니다. C에게 파일을 받아 processed/에 넣거나 --extra-features로 경로를 주세요.")
        extra = pd.read_parquet(extra_path)
        raw_index = pd.read_parquet(PROCESSED_DIR / f"{KIND}_raw.parquet", columns=["이상거래여부"]).index
        if len(extra) != len(raw_index) or not extra.index.equals(raw_index):
            raise ValueError(f"{extra_path.name}의 행 수·index가 {KIND}_raw.parquet과 다릅니다.")
        missing = [h for h in need if h not in extra.columns]
        if missing:
            raise ValueError(f"{extra_path.name}에 {missing} 열이 없습니다.")
        E = extra[need].to_numpy(np.float32)
        Htr = np.hstack([Htr, E[exp.tr_pos]])
        Hdv = np.hstack([Hdv, E[exp.dv_pos]])
        names = names + need
        print(f"  C의 새 피처: {extra_path.name}에서 {need} 읽음")
    missing = [h for h in HIST8 if h not in names]
    if missing:
        raise ValueError(f"이력 피처를 찾을 수 없습니다: {missing}")
    idx = [names.index(h) for h in HIST8]
    return Htr[:, idx], Hdv[:, idx], HIST8


def prepare(split: str, cond: str, model: str, sample_frac: float | None, extra_path):
    from step1_shortcut import Step1, stratified_subsample
    args = SimpleNamespace(split=split, stages=["m6"], seeds=[SEED], balanced=False,
                           sample_frac=sample_frac, easy=EASY, models=["LGBM"], topk=6,
                           ablation_model="LGBM", easy_single_ap=0.5, easy_drop=0.01)
    exp = Step1(KIND, args)

    df = load_transfer_cols()
    groups_all = pd.read_parquet(PROCESSED_DIR / f"{KIND}_raw.parquet", columns=[GROUP_COL])[GROUP_COL]
    groups_all = groups_all.astype(str).to_numpy()
    y_all = df["이상거래여부"].to_numpy()
    tr = np.asarray(load_split(KIND, split, "train"))
    dv = np.asarray(load_split(KIND, split, "dev"))
    if sample_frac:                                     # Step1.__init__과 같은 방식으로 같은 행을 고름
        tr = stratified_subsample(tr, y_all, sample_frac, SEED)
        dv = stratified_subsample(dv, y_all, sample_frac, SEED + 1)
    if not (np.array_equal(y_all[tr], exp.ytr) and np.array_equal(y_all[dv], exp.ydv)):
        raise ValueError("train/dev 행 위치가 Step1과 맞지 않습니다.")
    exp.tr_pos, exp.dv_pos = tr, dv

    hi = df["거래금액"].to_numpy() >= HIGH_AMOUNT_THRESHOLD
    hi_tr, hi_dv = hi[tr], hi[dv]

    cols = exp.cols_without(set(EASY))                  # 거래금액만 제외
    Xtr, Xdv = exp.Xtr[hi_tr][:, cols], exp.Xdv[hi_dv][:, cols]
    hist = CONDS[cond]
    if hist:
        Htr, Hdv, _ = load_hist(exp, extra_path)
        Htr, Hdv = Htr[hi_tr], Hdv[hi_dv]
        if model != "lgbm":                             # RF는 결측을 -1로 (step1_shortcut.py와 같음)
            Htr, Hdv = np.nan_to_num(Htr, nan=-1.0), np.nan_to_num(Hdv, nan=-1.0)
        Xtr = sparse.hstack([Xtr, sparse.csr_matrix(Htr)], format="csr")
        Xdv = sparse.hstack([Xdv, sparse.csr_matrix(Hdv)], format="csr")

    data = SimpleNamespace(
        Xtr=Xtr, ytr=exp.ytr[hi_tr], gtr=groups_all[tr][hi_tr], amt_tr=df["거래금액"].to_numpy()[tr][hi_tr],
        Xdv=Xdv, ydv=exp.ydv[hi_dv], types_dv=df["type"].to_numpy(dtype=object)[dv][hi_dv],
        rows_dv=dv[hi_dv], gdv=groups_all[dv][hi_dv],        # 예측 파일용: 원본 행 번호, 보내는 계좌
        n_cols=Xtr.shape[1],
    )
    print(f"  train 고액 {len(data.ytr):,}행 (이상 {data.ytr.mean():.1%}, 계좌 {len(np.unique(data.gtr)):,}개) / "
          f"dev 고액 {len(data.ydv):,}행 (이상 {data.ydv.mean():.1%}, 정상 {(data.ydv == 0).sum():,}건)")
    print(f"  조건 {cond}: 입력 {data.n_cols}열" + (f" (이력 {len(hist)}개 포함)" if hist else " (이력 없음)"))
    return data


def make_folds(y, groups) -> list[tuple[np.ndarray, np.ndarray]]:
    """A의 get_group_kfold(). 피처와 무관하게 계좌만으로 정해지므로 네 조합 모두 같은 폴드가 나온다."""
    folds = get_group_kfold(pd.DataFrame({GROUP_COL: groups}), customer_col=GROUP_COL)
    for k, (a, b) in enumerate(folds):
        assert not set(groups[a]) & set(groups[b]), "같은 계좌가 학습·검증 폴드에 겹침"
        print(f"  폴드 {k}: 학습 {len(a):,}행 / 검증 {len(b):,}행 (이상 {y[b].mean():.1%}, 계좌 {len(np.unique(groups[b])):,}개)")
    return folds


# ---------------------------------------------------------------------------
# 실행
# ---------------------------------------------------------------------------
def env_info() -> dict:
    import lightgbm
    import sklearn
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                text=True, timeout=10).stdout.strip() or "unknown"
    except Exception:
        commit = "unknown"
    return {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__,
            "sklearn": sklearn.__version__, "lightgbm": lightgbm.__version__,
            "git_commit": commit, "machine": platform.node()}


def fit_predict(model: str, params: dict, Xtr, ytr, Xev):
    clf = base_model(model, params)
    clf.fit(Xtr, ytr)
    return clf.predict_proba(Xev)[:, 1]


def cv_score(model, params, data, folds) -> tuple[list[float], float]:
    t = time.time()
    scores = []
    for a, b in folds:
        s = fit_predict(model, params, data.Xtr[a], data.ytr[a], data.Xtr[b])
        scores.append(tuning_score(data.ytr[b], s, data.amt_tr[b]))     # 고액 구간 PR-AUC
    return scores, time.time() - t


def evaluate_dev(model, params, data, base: dict, name: str):
    t = time.time()
    s = fit_predict(model, params, data.Xtr, data.ytr, data.Xdv)
    m = overall_metrics(data.ydv, s)
    m["dev_fraud_rate"] = float(data.ydv.mean())          # PR-AUC 기준선 (무작위 수준)
    print(f"  [{name}] dev 고액 PR-AUC={m['pr_auc']:.4f} (기준선 {m['dev_fraud_rate']:.3f}) "
          f"ROC={m['roc_auc']:.4f} R@10%={m['recall@fpr10%']:.3f} R@1%={m['recall@fpr1%']:.3f} "
          f"({time.time() - t:.0f}s)")
    types = pd.DataFrame(type_rows(data.ydv, s, data.types_dv, base))
    return m, types, s


def save_pred(data, s, path):
    """dev 고액 구간 거래별 예측 점수. 행 번호로 다른 조건의 예측 파일과 짝지어 비교할 수 있다."""
    pd.DataFrame({"row": data.rows_dv, "account": data.gdv, "y": data.ydv,
                  "type": data.types_dv, "score": s}).to_csv(path, index=False, encoding="utf-8-sig")
    print(f"  예측 저장: {path.name} ({len(s):,}행)")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=list(SPACES))
    p.add_argument("--cond", required=True, choices=list(CONDS))
    p.add_argument("--split", default="customer_time", choices=["official", "customer_time"])
    p.add_argument("--n-iter", type=int, default=10, help="시험할 후보 수 (앞에서부터 n개, 이미 끝난 후보는 건너뜀)")
    p.add_argument("--check", action="store_true",
                   help="튜닝 없이 기본 설정 1회 → dev 점수 출력 + 거래별 예측만 _check_dev_pred.csv로 저장")
    p.add_argument("--sample-frac", type=float, default=None, help="코드 확인용 축소 실행")
    p.add_argument("--extra-features", default=str(PROCESSED_DIR / f"{KIND}_snd_extra.parquet"),
                   help="C의 새 피처 2개가 든 parquet (기존 이력 파일에 없을 때만 사용)")
    return p.parse_args()


def main():
    a = parse_args()
    from pathlib import Path
    tag = f"{a.model}_{a.cond}_{a.split}" + ("_sample" if a.sample_frac else "")
    print(f"===== 튜닝: {tag} =====")
    env = env_info()
    print("  환경:", ", ".join(f"{k}={v}" for k, v in env.items()))
    data = prepare(a.split, a.cond, a.model, a.sample_frac, Path(a.extra_features))
    base = {"model": a.model, "cond": a.cond, "split": a.split}

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if a.check:
        _, _, s = evaluate_dev(a.model, {}, data, base, "기본 설정")
        save_pred(data, s, RESULTS_DIR / f"tune_{tag}_check_dev_pred.csv")
        return

    folds = make_folds(data.ytr, data.gtr)
    trials_path = RESULTS_DIR / f"tune_{tag}_trials.csv"
    done = pd.read_csv(trials_path) if trials_path.exists() else pd.DataFrame()
    done_ids = set(done["trial"]) if len(done) else set()
    if done_ids:
        print(f"  이전 기록 {len(done_ids)}개 있음 → 이어서 실행 ({trials_path.name})")

    rows = done.to_dict("records") if len(done) else []
    for i, params in enumerate(candidates(a.model, a.n_iter)):
        if i in done_ids:
            continue
        scores, sec = cv_score(a.model, params, data, folds)
        row = {"trial": i, "params": json.dumps(params, ensure_ascii=False),
               **{f"fold{k}_pr_auc": v for k, v in enumerate(scores)},
               "cv_pr_auc_mean": float(np.mean(scores)), "cv_pr_auc_std": float(np.std(scores)), "sec": sec}
        rows.append(row)
        pd.DataFrame(rows).sort_values("trial").to_csv(trials_path, index=False, encoding="utf-8-sig")  # 매 후보마다 저장
        print(f"  후보 {i:>3}: CV PR-AUC {row['cv_pr_auc_mean']:.4f} ± {row['cv_pr_auc_std']:.4f} "
              f"({sec:.0f}s) {params}")

    trials = pd.DataFrame(rows)
    trials = trials[trials["trial"] < a.n_iter]           # 이번 --n-iter 범위 안에서만 고름
    best = trials.loc[trials["cv_pr_auc_mean"].idxmax()]
    best_params = json.loads(best["params"])
    print(f"\n  최고 후보 {int(best['trial'])} (총 {len(trials)}개 중): CV PR-AUC {best['cv_pr_auc_mean']:.4f} "
          f"± {best['cv_pr_auc_std']:.4f} → {best_params}")
    for k, v in best_params.items():                       # 범위 끝에 몰렸는지 확인용
        sp = SPACES[a.model][k]
        if hasattr(sp, "support"):
            lo, hi = sp.support()
            if v in (lo, hi) or (isinstance(v, float) and (v < lo * 1.1 or v > hi * 0.9)):
                print(f"  [참고] {k}={v}가 탐색 범위 끝 근처입니다. 범위를 넓힐지 팀에서 논의 (base·hist8 함께)")

    m, types, s = evaluate_dev(a.model, best_params, data, base, f"최고 후보 {int(best['trial'])}")
    dev_row = {**base, "n_iter": len(trials), "best_trial": int(best["trial"]), "best_params": best["params"],
               "cv_pr_auc_mean": best["cv_pr_auc_mean"], "cv_pr_auc_std": best["cv_pr_auc_std"],
               "n_cols": data.n_cols, "n_folds": len(folds), "seed": SEED, **m, **env,
               "command": " ".join(sys.argv)}
    pd.DataFrame([dev_row]).to_csv(RESULTS_DIR / f"tune_{tag}_dev.csv", index=False, encoding="utf-8-sig")
    types.to_csv(RESULTS_DIR / f"tune_{tag}_dev_type.csv", index=False, encoding="utf-8-sig")
    save_pred(data, s, RESULTS_DIR / f"tune_{tag}_dev_pred.csv")
    show = types[types["threshold"] == "fpr10%"][["type", "count", "detected", "recall"]]
    print("  유형별 재현율 (오탐률 10%):")
    print(show.to_string(index=False))
    print(f"  저장: {trials_path.name}, tune_{tag}_dev.csv, tune_{tag}_dev_type.csv, tune_{tag}_dev_pred.csv")


if __name__ == "__main__":
    main()
