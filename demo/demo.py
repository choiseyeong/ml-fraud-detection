"""학습된 최종 모델을 불러와 작은 입력 표본으로 예측해 보는 데모. 학습 데이터는 필요 없다.
실행 (저장소 최상위에서): python demo/demo.py
입력: demo/final_model_lgbm_hist8.txt, demo/feature_names.json, demo/sample_input.csv
"""
import json
from pathlib import Path
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import average_precision_score, roc_auc_score
HERE = Path(__file__).resolve().parent
booster = lgb.Booster(model_file=str(HERE / 'final_model_lgbm_hist8.txt'))
meta = json.load(open(HERE / 'feature_names.json', encoding='utf-8'))
df = pd.read_csv(HERE / 'sample_input.csv', encoding='utf-8-sig')
X = df[meta['feature_names']].to_numpy(dtype=float)          # 학습 때와 같은 열 순서 (결측은 NaN 그대로)
score = booster.predict(X)
y = df['is_fraud'].to_numpy()
print(f'모델: LightGBM, 입력 {booster.num_feature()}열, 트리 {booster.num_trees()}개')
print(f'표본: {len(df)}건 (이상거래 {int(y.sum())}건, 무작위 기준선 PR-AUC {y.mean():.3f})')
print(f'PR-AUC  {average_precision_score(y, score):.4f}')
print(f'ROC-AUC {roc_auc_score(y, score):.4f}')
print(f'학습 당시 점수와 최대 차이: {np.abs(score - df["expected_score"].to_numpy()).max():.2e}  (0에 가까우면 같은 모델)')
top = df.assign(score=score).sort_values('score', ascending=False).head(10)
print('\n점수가 높은 10건:'); print(top[['score', 'is_fraud', 'fraud_type']].to_string(index=False, float_format=lambda v: f'{v:.3f}'))
