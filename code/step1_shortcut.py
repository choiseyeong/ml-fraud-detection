"""
STEP 1: 쉬운 피처 분석 - 질문 ① (담당: B)

이상거래를 쉽게 가르는 피처는 무엇이고, 빼면 성능이 얼마나 달라지는지 확인한다.
  m1: 피처 하나씩의 구분 능력 순위    m2: 단순 if 규칙 (depth 1·2)
  m3: 기준 모델 3개 (LR, RF, LGBM)    ablation: 상위 피처 빼기
  m4: 쉬운 피처 제외 + RF, LGBM
  m5: 보내는 쪽 이력 피처(C의 make_sender_features) 추가 - 전체+이력 / 쉬운 피처 제외+이력
      / 쉬운 피처 제외+이력(금액은 상대값만) / 쉬운 피처 제외+이력(금액 파생 이력 제외)

입력·모델은 A와 동일: step0_baseline.prepare_features, common.get_baseline_models, load_split
실행: python code/step1_shortcut.py --kind both --split official   (옵션은 --help)
결과: results/step1_*
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import clone
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from common import (PROCESSED_DIR, RESULTS_DIR, evaluate, get_baseline_models,
                    load_split, log_experiment)
from step0_baseline import (CARD_CATEGORICAL, CARD_NUMERIC, TRANSFER_CATEGORICAL,
                         TRANSFER_NUMERIC, prepare_features)

WHO = "B"
FEATURE_SET = "all_v1"                       # A의 step0_baseline.py와 같은 피처 세트 이름
STAGES = ["m1", "m2", "m3", "ablation", "m4", "m5"]
# 쉬운 피처(금액)를 뺀 조건에서 금액 정보가 이력 피처로 다시 들어오는지 보기 위한 목록
AMOUNT_DERIVED = ["snd_amount_ratio", "snd_amount_zscore", "snd_avg_amount_7d", "snd_std_amount_30d"]
# 금액 파생 중 절대값(이것과 상대값이 함께 있으면 현재 금액을 거의 다시 계산할 수 있음)
AMOUNT_LEVEL = ["snd_avg_amount_7d", "snd_std_amount_30d"]
MODEL_ORDER = ["LR", "RF", "LGBM"]
SEED_DEPENDENT = {"RF", "LGBM"}
FPR_TARGETS = [(0.001, "recall_fpr0.1"), (0.01, "recall_fpr1")]   # 이상거래 비율과 무관한 보조 지표
SPEC = {
    "card": ("승인일자", CARD_NUMERIC, CARD_CATEGORICAL),
    "transfer": ("거래일자", TRANSFER_NUMERIC, TRANSFER_CATEGORICAL),
}


# ---------------------------------------------------------------------------
# 데이터
# ---------------------------------------------------------------------------
def base_table(df: pd.DataFrame, kind: str):
    """A의 prepare_features와 같은 원본 열 단위 표 (M1·M2 규칙 분석용, 인코딩 전 값)."""
    date_col, num_cols, cat_cols = SPEC[kind]
    base = pd.DataFrame(index=df.index)
    for c in num_cols:
        base[c] = pd.to_numeric(df[c], errors="coerce")
    base["month"] = df[date_col].dt.month.astype(float)
    base["day_of_week"] = df[date_col].dt.dayofweek.astype(float)
    for c in cat_cols:
        base[c] = df[c].fillna("UNK").astype(str)
    return base, num_cols + ["month", "day_of_week"], list(cat_cols)


def column_groups(feature_names, num_names, cat_cols):
    """원-핫 열 → 원래 열 이름. 예: '승인거래코드_01' → '승인거래코드'."""
    groups = {}
    for j, name in enumerate(feature_names):
        if name in num_names:
            g = name
        else:
            g = max((c for c in cat_cols if name.startswith(c + "_")), key=len)
        groups.setdefault(g, []).append(j)
    return groups


def recall_at_fpr(y_true, y_score):
    """오탐률(정상거래를 이상으로 잘못 고르는 비율)이 목표 이하일 때 잡을 수 있는 최대 재현율."""
    fpr, tpr, _ = roc_curve(y_true, y_score)
    return {name: float(tpr[fpr <= t].max()) if (fpr <= t).any() else 0.0 for t, name in FPR_TARGETS}


def load_sender_features(df: pd.DataFrame, kind: str) -> pd.DataFrame:
    """C의 make_sender_features 결과. 처음 한 번 계산해 processed/에 저장(index 포함)하고 재사용.

    processed/{kind}_common.parquet은 정렬 후 index 없이 저장돼 원본에 다시 붙일 수 없어서,
    원본(raw)에서 공통 형식을 직접 만들어 계산한다.
    """
    cache = PROCESSED_DIR / f"{kind}_snd_features.parquet"
    if cache.exists():
        snd = pd.read_parquet(cache)
        if len(snd) == len(df) and snd.index.equals(df.index):
            print(f"  이력 피처: 저장본 사용 ({cache.name})")
            return snd
    from features import make_sender_features
    from preprocess import to_common_format
    t = time.time()
    snd = make_sender_features(to_common_format(df, kind))
    if not snd.index.equals(df.index):
        raise ValueError("make_sender_features 출력 index가 입력과 다릅니다.")
    snd.to_parquet(cache)
    print(f"  이력 피처: 새로 계산 후 저장 ({cache.name}, {time.time() - t:.0f}s)")
    return snd


def stratified_subsample(pos, y, frac, seed):
    rng = np.random.default_rng(seed)
    keep = [rng.choice(pos[y[pos] == k], size=max(1, int(round((y[pos] == k).sum() * frac))), replace=False)
            for k in (0, 1) if (y[pos] == k).any()]
    return np.sort(np.concatenate(keep))


# ---------------------------------------------------------------------------
# M2 단순 규칙 (if 규칙의 임계값 찾기)
# ---------------------------------------------------------------------------
def best_cut(Z, y):
    """이상·정상을 가장 잘 나누는 (열, 임계값). 기준 = 양쪽 지니 불순도의 가중합이 최소. 나눌 수 없으면 None."""
    best, n, total = None, len(y), y.sum()
    if total == 0 or total == n:
        return None
    for j in range(Z.shape[1]):
        v, inv = np.unique(Z[:, j], return_inverse=True)
        if len(v) < 2:
            continue
        nl = np.cumsum(np.bincount(inv))[:-1].astype(float)                    # 임계값 이하 행 수
        pl = np.cumsum(np.bincount(inv, weights=y))[:-1]                       # 그중 이상거래 수
        nr, pr = n - nl, total - pl
        imp = 2 * (pl * (nl - pl) / nl + pr * (nr - pr) / nr)
        k = int(np.argmin(imp))
        if best is None or imp[k] < best[2]:
            best = (j, (v[k] + v[k + 1]) / 2, imp[k])
    return best


def fit_rule(Ztr, ytr, Zdv, names, depth, indent=""):
    """depth 단계 if 규칙. dev 점수 = 규칙으로 나뉜 칸의 학습셋 이상거래 비율. 반환: (점수, 규칙 설명)."""
    cut = best_cut(Ztr, ytr) if depth else None
    if cut is None:
        return np.full(len(Zdv), ytr.mean()), [f"{indent}이상거래 비율 {ytr.mean():.4f} ({len(ytr):,}행)"]
    j, thr, _ = cut
    s, lines = np.empty(len(Zdv)), []
    for sign, tr, dv in [("<=", Ztr[:, j] <= thr, Zdv[:, j] <= thr), (">", Ztr[:, j] > thr, Zdv[:, j] > thr)]:
        s[dv], sub = fit_rule(Ztr[tr], ytr[tr], Zdv[dv], names, depth - 1, indent + "    ")
        lines += [f"{indent}{names[j]} {sign} {thr:.4f} 이면"] + sub
    return s, lines


# ---------------------------------------------------------------------------
# 실험 묶음
# ---------------------------------------------------------------------------
class Step1:
    def __init__(self, kind, args):
        self.kind, self.args, self.rows = kind, args, []
        print(f"\n===== {kind} / split={args.split} =====")
        df = pd.read_parquet(PROCESSED_DIR / f"{kind}_raw.parquet")

        t = time.time()
        X, y, names = prepare_features(df, kind)                     # A와 같은 입력
        base, self.num_names, self.cat_cols = base_table(df, kind)
        self.groups = column_groups(names, self.num_names, self.cat_cols)
        self.feature_names = names
        print(f"  피처 준비: 원래 열 {len(self.groups)}개 → 인코딩 후 {X.shape[1]}열 ({time.time() - t:.0f}s)")

        tr = np.asarray(load_split(kind, args.split, "train"))
        dv = np.asarray(load_split(kind, args.split, "dev"))       # holdout은 열지 않음
        if args.sample_frac:
            tr = stratified_subsample(tr, y, args.sample_frac, args.seeds[0])
            dv = stratified_subsample(dv, y, args.sample_frac, args.seeds[0] + 1)
            print(f"  [sample] {args.sample_frac:.0%}만 사용 (최종 점수에는 쓰지 말 것)")
        self.Xtr, self.Xdv, self.ytr, self.ydv = X[tr], X[dv], y[tr], y[dv]
        self.btr, self.bdv = base.iloc[tr].reset_index(drop=True), base.iloc[dv].reset_index(drop=True)
        self.hist_names = None
        if "m5" in args.stages:
            snd = load_sender_features(df, kind)
            self.hist_names = list(snd.columns)
            H = snd.to_numpy(np.float32)
            self.Htr, self.Hdv = H[tr], H[dv]
        print(f"  학습 {len(tr):,}행 (이상 {self.ytr.mean():.3%}) / 개발 {len(dv):,}행 (이상 {self.ydv.mean():.3%})")

        self.models = get_baseline_models(balanced=args.balanced)
        missing = [m for m in MODEL_ORDER if m not in self.models]
        if missing:
            print(f"  [warn] 사용할 수 없는 모델: {missing} (lightgbm 설치 확인)")
        self.ranking, self.single_ap, self.easy = None, {}, None
        if args.easy:
            unknown = [c for c in args.easy if c not in self.groups]
            if unknown:
                print(f"  [warn] --easy 중 {kind}에 없는 피처는 무시: {unknown}")
        self.importance, self.base_score = None, {}

    # ---- 기록 ----
    def record(self, stage, model, features, seed, y_score, n_cols, fit_sec, note=""):
        m = {**evaluate(self.ydv, y_score), **recall_at_fpr(self.ydv, y_score)}
        hp = f"balanced={self.args.balanced}; stage={stage}; seed={seed}; n_cols={n_cols}"
        log_experiment({"who": WHO, "dataset": self.kind, "split": self.args.split,
                        "features": features, "model": model, "hyperparams": hp, **m,
                        "notes": f"step1_shortcut.py {note} elapsed={fit_sec:.1f}s".strip()})
        self.rows.append({"dataset": self.kind, "split": self.args.split, "stage": stage, "model": model,
                          "features": features, "note": note, "seed": seed, **m})
        print(f"  [{stage:8}] {model:<14} {features:<30.30} seed={seed!s:<3} "
              f"PR-AUC={m['pr_auc']:.4f} ROC={m['roc_auc']:.4f} R@FPR1%={m['recall_fpr1']:.3f} ({fit_sec:.0f}s)")
        return m

    def cols_without(self, removed):
        return np.sort(np.concatenate([idx for g, idx in self.groups.items() if g not in removed]))

    def fit_score(self, name, removed=(), seed=42, hist=None):
        """hist: 붙일 이력 피처 이름 목록 (None이면 이력 피처 없음)."""
        t = time.time()
        clf = clone(self.models[name])
        if "random_state" in clf.get_params():
            clf.set_params(random_state=seed)
        cols = self.cols_without(set(removed))
        Xtr, Xdv = self.Xtr[:, cols], self.Xdv[:, cols]
        if hist:
            idx = [self.hist_names.index(h) for h in hist]
            Htr, Hdv = self.Htr[:, idx], self.Hdv[:, idx]
            if name != "LGBM":                       # 이력이 없는 거래(NaN)는 LGBM만 결측으로 직접 처리
                Htr, Hdv = np.nan_to_num(Htr, nan=-1.0), np.nan_to_num(Hdv, nan=-1.0)
            Xtr = sparse.hstack([Xtr, sparse.csr_matrix(Htr)], format="csr")
            Xdv = sparse.hstack([Xdv, sparse.csr_matrix(Hdv)], format="csr")
        clf.fit(Xtr, self.ytr)
        s = clf.predict_proba(Xdv)[:, 1]
        return clf, s, len(cols) + (len(hist) if hist else 0), time.time() - t

    # ---- M1: 피처 하나씩 ----
    def single_transform(self, c, n_bins=100, max_unique=255, m=20):
        """학습셋에서 값(숫자는 분위 구간)별 이상거래 비율을 만들어 점수로 씀. 개발셋 정답은 안 씀."""
        if c in self.cat_cols:                       # 범주는 구간으로 묶지 않음
            tr, dv, binned = self.btr[c].to_numpy(), self.bdv[c].to_numpy(), False
        else:
            tr = np.nan_to_num(self.btr[c].to_numpy(float), nan=-1e18)
            dv = np.nan_to_num(self.bdv[c].to_numpy(float), nan=-1e18)
            binned = len(np.unique(tr)) > max_unique
            if binned:
                edges = np.unique(np.quantile(tr, np.linspace(0, 1, n_bins + 1)[1:-1]))
                tr, dv = np.digitize(tr, edges), np.digitize(dv, edges)
        prior = self.ytr.mean()
        g = pd.DataFrame({"k": tr, "y": self.ytr}).groupby("k")["y"].agg(["sum", "count"])
        table = (g["sum"] + prior * m) / (g["count"] + m)   # 건수가 적은 값은 전체 비율 쪽으로 당김
        s_tr = pd.Series(tr).map(table).fillna(prior).to_numpy(float)
        s_dv = pd.Series(dv).map(table).fillna(prior).to_numpy(float)
        return s_tr, s_dv, table, binned

    def stage_m1(self):
        rows = []
        for c in self.groups:
            _, s_dv, table, binned = self.single_transform(c)
            rows.append({"feature": c, "pr_auc": average_precision_score(self.ydv, s_dv),
                         "roc_auc": roc_auc_score(self.ydv, s_dv), "n_values_train": len(table),
                         "binned": binned, "categorical": c in self.cat_cols})
        tab = pd.DataFrame(rows).sort_values("pr_auc", ascending=False).reset_index(drop=True)
        tab.to_csv(RESULTS_DIR / f"step1_single_feature_{self.kind}_{self.args.split}.csv",
                   index=False, encoding="utf-8-sig")
        self.ranking = tab["feature"].tolist()
        self.single_ap = dict(zip(tab["feature"], tab["pr_auc"]))
        print(f"  피처별 구분 능력 상위 10 (기준선 = 이상거래 비율 {self.ydv.mean():.4f})")
        print(tab.head(10).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        _, s_dv, _, _ = self.single_transform(self.ranking[0])
        self.record("M1", "single_feature", self.ranking[0], "-", s_dv, 1, 0.0, "학습셋 값별 이상거래 비율")

    def _need_ranking(self):
        if self.ranking is None:
            self.stage_m1()

    # ---- M2: 단순 규칙 ----
    def stage_m2(self):
        """1단계: 상위 피처 1개의 위험도 임계값 하나. 2단계: 상위 2개로 나눈 뒤 양쪽을 한 번 더 나눔."""
        self._need_ranking()
        top = self.ranking[:2]
        trans = {c: self.single_transform(c) for c in top}
        lines = [f"# {self.kind}/{self.args.split} M2 단순 규칙 (입력 = 학습셋 기준 값별 이상거래 비율 '위험도')\n"]
        for depth, used in [(1, top[:1]), (2, top[:2])]:
            Ztr = np.column_stack([trans[c][0] for c in used])
            Zdv = np.column_stack([trans[c][1] for c in used])
            t = time.time()
            s_dv, rules = fit_rule(Ztr, self.ytr, Zdv, [f"{c}_위험도" for c in used], depth)
            self.record("M2", f"rule_step{depth}", "+".join(used), "-", s_dv, len(used), time.time() - t)
            lines.append(f"## {depth}단계 규칙: {used}")
            lines += rules + [""]
            if depth == 1:
                c = used[0]
                cut = best_cut(Ztr, self.ytr)
                if cut is None:
                    continue
                thr = cut[1]
                _, _, table, binned = trans[c]
                if not binned:
                    vals = ["결측" if k == -1e18 else k for k in table[table > thr].index]
                    lines.append(f"→ 규칙: {c} ∈ {vals[:30]}{' …' if len(vals) > 30 else ''} 이면 이상거래\n")
                else:
                    raw = self.btr[c][trans[c][0] > thr]
                    lines.append(f"→ 규칙: 위험 쪽 {len(raw):,}행의 {c} 값 범위 {raw.min():,.0f} ~ {raw.max():,.0f} "
                                 f"(구간이 여러 개면 범위 안에 정상 구간도 섞일 수 있음)\n")
        (RESULTS_DIR / f"step1_rules_{self.kind}_{self.args.split}.txt").write_text("\n".join(lines), encoding="utf-8")

    # ---- M3: 기준 모델 3개 (A와 동일) ----
    def stage_m3(self):
        for name in [m for m in MODEL_ORDER if m in self.models and m in self.args.models]:
            seeds = self.args.seeds if name in SEED_DEPENDENT else ["-"]
            for seed in seeds:
                clf, s, n, sec = self.fit_score(name, seed=42 if seed == "-" else seed)
                m = self.record("M3", name, FEATURE_SET, seed, s, n, sec)
                self.base_score[(name, seed)] = m["pr_auc"]
                if name == "RF" and self.importance is None:
                    imp = clf.feature_importances_
                    self.importance = pd.Series({g: imp[idx].sum() for g, idx in self.groups.items()})

    # ---- 피처 빼기 ----
    def stage_ablation(self):
        self._need_ranking()
        name, seed = self.args.ablation_model, self.args.seeds[0]
        if (name, seed) not in self.base_score:
            _, s, n, sec = self.fit_score(name, seed=seed)
            self.base_score[(name, seed)] = self.record("M3", name, FEATURE_SET, seed, s, n, sec)["pr_auc"]
        base = self.base_score[(name, seed)]
        top = self.ranking[:min(self.args.topk, len(self.groups) - 1)]    # 피처가 하나는 남도록
        rows = []
        for mode in ["drop_one", "cumulative"]:
            for i, c in enumerate(top):
                removed = [c] if mode == "drop_one" else top[:i + 1]
                _, s, n, sec = self.fit_score(name, removed, seed)
                m = self.record("ablation", name, "-" + "+".join(removed), seed, s, n, sec, mode)
                rows.append({"mode": mode, "removed": "+".join(removed), "pr_auc": m["pr_auc"],
                             "delta_vs_all": m["pr_auc"] - base})
        tab = pd.DataFrame(rows)
        tab.to_csv(RESULTS_DIR / f"step1_ablation_{self.kind}_{self.args.split}.csv", index=False, encoding="utf-8-sig")
        print(tab.to_string(index=False, float_format=lambda v: f"{v:+.4f}"))

        if self.args.easy:
            self.easy, reason = [c for c in self.args.easy if c in self.groups], "--easy 로 직접 지정"
        else:
            drop_one = tab[tab["mode"] == "drop_one"].set_index("removed")["delta_vs_all"]
            self.easy = [c for c in self.ranking
                         if self.single_ap.get(c, 0) >= self.args.easy_single_ap
                         or drop_one.get(c, 0) <= -self.args.easy_drop]
            reason = f"자동: 단독 PR-AUC ≥ {self.args.easy_single_ap} 또는 뺐을 때 PR-AUC 하락 ≥ {self.args.easy_drop}"
        (RESULTS_DIR / f"step1_easy_features_{self.kind}_{self.args.split}.txt").write_text(
            f"# {self.kind}/{self.args.split} 쉬운 피처 초안 ({reason})\n" + "\n".join(self.easy) + "\n",
            encoding="utf-8")
        print(f"  쉬운 피처 초안: {self.easy}  ({reason})")

    # ---- M4: 쉬운 피처 제외 ----
    def stage_m4(self):
        if self.easy is None:
            if self.args.easy:
                self.easy = [c for c in self.args.easy if c in self.groups]
            else:
                self.stage_ablation()
        if len(self.easy) >= len(self.groups):
            print("  [warn] 쉬운 피처를 빼니 남는 피처가 없음 → M4 건너뜀")
            return
        for name in [m for m in ("RF", "LGBM") if m in self.models and m in self.args.models]:
            for seed in self.args.seeds:
                _, s, n, sec = self.fit_score(name, self.easy, seed)
                self.record("M4", name, f"{FEATURE_SET}-easy({len(self.easy)})", seed, s, n, sec, "+".join(self.easy))

    # ---- M5: 보내는 쪽 이력 피처 추가 (STEP 3 비교 조건 B·D 미리 보기) ----
    def stage_m5(self):
        easy = self.easy if self.easy is not None else (
            [c for c in self.args.easy if c in self.groups] if self.args.easy else None)
        if not easy:
            print("  [warn] m5에는 --easy로 쉬운 피처 목록이 필요함 → M5 건너뜀")
            return
        hist_all = self.hist_names
        hist_no_amt = [h for h in hist_all if h not in AMOUNT_DERIVED]
        hist_ratio = [h for h in hist_all if h not in AMOUNT_LEVEL]
        conditions = [
            ("B", (), hist_all, f"{FEATURE_SET}+snd"),
            ("D", easy, hist_all, f"{FEATURE_SET}-easy({len(easy)})+snd"),
            ("D-ratio", easy, hist_ratio, f"{FEATURE_SET}-easy({len(easy)})+snd(금액은 상대값만)"),
            ("D-amt", easy, hist_no_amt, f"{FEATURE_SET}-easy({len(easy)})+snd(금액파생제외)"),
        ]
        for name in [m for m in ("RF", "LGBM") if m in self.models and m in self.args.models]:
            for seed in self.args.seeds:
                for cond, removed, hist, label in conditions:
                    _, s, n, sec = self.fit_score(name, removed, seed, hist)
                    self.record("M5", name, label, seed, s, n, sec, f"조건{cond}: " + "+".join(easy))

    # ---- 그림 ----
    def plot(self):
        panels = [p for p in [
            ("피처 하나만 썼을 때 PR-AUC (M1)", pd.Series(self.single_ap)) if self.single_ap else None,
            ("RF 불순도 중요도, 원래 열 단위 합 (M3)", self.importance) if self.importance is not None else None,
        ] if p is not None]
        if not panels:
            return
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import font_manager
        names = {f.name for f in font_manager.fontManager.ttflist}
        for font in ["Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR"]:
            if font in names:
                plt.rcParams["font.family"] = font
                break
        plt.rcParams["axes.unicode_minus"] = False
        fig, axes = plt.subplots(1, len(panels), figsize=(7 * len(panels), 6), squeeze=False)
        for ax, (title, s) in zip(axes[0], panels):
            s = s.sort_values().tail(20)
            ax.barh(s.index, s.values, color="#4C72B0")
            ax.set_title(f"{self.kind}/{self.args.split}: {title}")
        fig.tight_layout()
        fig.savefig(RESULTS_DIR / f"step1_feature_importance_{self.kind}_{self.args.split}.png", dpi=150)
        plt.close(fig)


def summarize(rows):
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "step1_shortcut_scores.csv", index=False, encoding="utf-8-sig")
    metrics = ["pr_auc", "roc_auc", "recall_fpr0.1", "recall_fpr1"]
    g = df.groupby(["dataset", "split", "stage", "model", "features", "note"], sort=False, dropna=False)[metrics]
    summ = g.mean().round(4).astype(str) + " ± " + g.std().fillna(0).round(4).astype(str)
    summ["n_seeds"] = g.size()
    summ = summ.reset_index()
    summ.to_csv(RESULTS_DIR / "step1_shortcut_summary.csv", index=False, encoding="utf-8-sig")
    print("\n===== 요약 (평균 ± 표준편차) =====")
    print(summ.to_string(index=False))


def parse_args():
    ap = argparse.ArgumentParser(description="STEP 1 쉬운 피처 분석 (담당 B)")
    ap.add_argument("--kind", choices=["card", "transfer", "both"], default="both")
    ap.add_argument("--split", choices=["official", "customer", "time", "customer_time"], default="official")
    ap.add_argument("--stages", nargs="+", choices=STAGES, default=STAGES)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--balanced", action="store_true",
                    help="get_baseline_models(balanced=True). 기본은 A의 step2와 같은 False")
    ap.add_argument("--sample-frac", type=float, default=None, help="빠른 확인용 표본 비율 (예: 0.05)")
    ap.add_argument("--topk", type=int, default=6, help="피처 빼기에 쓸 M1 상위 피처 수")
    ap.add_argument("--models", nargs="+", choices=MODEL_ORDER, default=MODEL_ORDER,
                    help="m3·m4에서 돌릴 모델 (예: --models LGBM). 기본은 전부")
    ap.add_argument("--ablation-model", default="LGBM", choices=MODEL_ORDER)
    ap.add_argument("--easy", nargs="+", default=None, help="쉬운 피처 직접 지정 (예: --easy 승인거래코드 일시불할부구분코드)")
    ap.add_argument("--easy-single-ap", type=float, default=0.5)
    ap.add_argument("--easy-drop", type=float, default=0.01)
    args = ap.parse_args()
    if args.sample_frac is not None and not 0 < args.sample_frac <= 1:
        ap.error("--sample-frac은 0보다 크고 1 이하")
    return args


def main():
    args = parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    kinds = ["transfer", "card"] if args.kind == "both" else [args.kind]
    rows = []
    for kind in kinds:
        exp = Step1(kind, args)
        for stage in STAGES:                      # 순서 고정
            if stage in args.stages:
                getattr(exp, f"stage_{stage}")()
        exp.plot()
        rows += exp.rows
    summarize(rows)


if __name__ == "__main__":
    main()
