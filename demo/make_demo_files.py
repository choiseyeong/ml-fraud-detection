"""제출용 데모 파일 만들기 (한 번만 실행). 저장소 최상위에서: python demo/make_demo_files.py
최종 모델 = LightGBM x hist8, customer_time split, 튜닝 최고 후보 50번 설정(step4_holdout.py와 같음),
train 고액 구간(거래금액 >= 200만 원, 25,680건)으로 학습, 입력에서 거래금액 제외(118열 + 이력 8개 = 126열).
만드는 파일 (demo/):
  final_model_lgbm_hist8.txt  학습된 LightGBM 모델 (booster.save_model)
  feature_names.json          모델 입력 열 126개의 순서와 이름
  sample_input.csv            dev 고액 구간에서 층화 추출한 300건 (전처리된 입력 126열 + 정답·유형 + 학습 당시 예측 점수)
                              계좌번호·원본 행 번호 같은 식별자는 넣지 않는다. holdout은 쓰지 않는다.
"""
import sys, json; sys.path.insert(0, 'code')
from pathlib import Path
import numpy as np, pandas as pd
import step1_shortcut as S1, step4_tune as T
from sklearn.metrics import average_precision_score as AP, roc_auc_score as ROC
OUT = Path('demo'); OUT.mkdir(exist_ok=True)
P_HIST8 = {'subsample': 0.9, 'reg_lambda': 1.0, 'reg_alpha': 0, 'num_leaves': 63, 'n_estimators': 100,
           'min_child_samples': 10, 'max_depth': -1, 'learning_rate': 0.1, 'colsample_bytree': 1.0}
EXTRA = T.PROCESSED_DIR / 'transfer_sndv2_features.parquet'
seen = {}
_orig = S1.Step1.cols_without
def _spy(self, removed):                          # 입력 열 이름을 알아내려고 선택된 열 번호를 기록
    c = _orig(self, removed); seen['exp'], seen['cols'] = self, c; return c
S1.Step1.cols_without = _spy
d = T.prepare('customer_time', 'hist8', 'lgbm', None, EXTRA)
names = [seen['exp'].feature_names[j] for j in seen['cols']] + list(T.HIST8)
assert len(names) == d.n_cols == 126, (len(names), d.n_cols)
m = T.base_model('lgbm', P_HIST8).fit(d.Xtr, d.ytr)
p = m.predict_proba(d.Xdv)[:, 1]
pr, roc = AP(d.ydv, p), ROC(d.ydv, p)
print(f'dev 고액 PR-AUC {pr:.4f} ROC-AUC {roc:.4f} (보고서 0.7094 / 0.7776)')
assert abs(pr - 0.7094) < 0.0005, '보고서 숫자와 다름: 저장하지 않음'
m.booster_.save_model(str(OUT / 'final_model_lgbm_hist8.txt'))
json.dump({'n_features': len(names), 'feature_names': names, 'params': P_HIST8,
           'train': 'transfer customer_time train, 거래금액 >= 200만 원 (25,680건)',
           'dev_pr_auc': round(pr, 4), 'dev_roc_auc': round(roc, 4)},
          open(OUT / 'feature_names.json', 'w'), ensure_ascii=False, indent=1)
rng = np.random.default_rng(42)
pos, neg = np.flatnonzero(d.ydv == 1), np.flatnonzero(d.ydv == 0)
k_pos = round(300 * len(pos) / len(d.ydv))
idx = np.sort(np.r_[rng.choice(pos, k_pos, replace=False), rng.choice(neg, 300 - k_pos, replace=False)])
X = d.Xdv[idx].toarray()
S = pd.DataFrame(X, columns=names)
S['is_fraud'] = d.ydv[idx]; S['fraud_type'] = pd.Series(d.types_dv[idx]).fillna('정상').values
S['expected_score'] = p[idx]
S.to_csv(OUT / 'sample_input.csv', index=False, encoding='utf-8-sig')
print(f'저장: demo/final_model_lgbm_hist8.txt, feature_names.json, sample_input.csv ({len(S)}건, 이상 {int(S.is_fraud.sum())}건)')
