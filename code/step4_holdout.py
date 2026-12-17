"""최종 모델(LGBM x hist8, customer_time, 튜닝 최고 후보 50번) holdout 1회 평가 + 비교용 튜닝 base(후보 74번).
실행 (저장소 최상위에서): python code/step4_holdout.py results/holdout
먼저 dev를 재현해(PR-AUC 0.7094, ROC 0.7776) 같은 모델인지 확인하고, 맞을 때만 holdout을 연다. 설정은 고정, holdout은 한 번만.
2026-12-17 실행 결과: holdout PR-AUC 0.6934 / ROC 0.7785 (base 0.5810 / 0.7165). 전처리는 step0_baseline.prepare_features 그대로(전체 데이터 fit).
이력 새 피처 2개는 processed/transfer_snd_extra.parquet, 없으면 processed/transfer_sndv2_features.parquet(같은 두 열)을 쓴다.
부트스트랩: python code/step4_bootstrap.py results/holdout/holdout_lgbm_base_customer_time_pred.csv results/holdout/holdout_lgbm_hist8_customer_time_pred.csv
"""

import sys, json; sys.path.insert(0, 'code')
import numpy as np, pandas as pd
import step1_shortcut as S1, step4_tune as T
from sklearn.metrics import average_precision_score as AP, roc_auc_score as ROC
OUT = sys.argv[1]
P_HIST8 = {'subsample': 0.9, 'reg_lambda': 1.0, 'reg_alpha': 0, 'num_leaves': 63, 'n_estimators': 100, 'min_child_samples': 10, 'max_depth': -1, 'learning_rate': 0.1, 'colsample_bytree': 1.0}
P_BASE = {'subsample': 0.7, 'reg_lambda': 0.1, 'reg_alpha': 0.1, 'num_leaves': 31, 'n_estimators': 200, 'min_child_samples': 5, 'max_depth': 10, 'learning_rate': 0.05, 'colsample_bytree': 0.9}
EXTRA = T.PROCESSED_DIR / 'transfer_snd_extra.parquet'
if not EXTRA.exists(): EXTRA = T.PROCESSED_DIR / 'transfer_sndv2_features.parquet'
def metrics(y, p, types):
    neg = np.sort(p[y==0])[::-1]; t10 = neg[int(0.1*len(neg))]; t1 = neg[int(0.01*len(neg))]
    r = {'rows': len(y), 'fraud': int(y.sum()), 'baseline': float(y.mean()), 'pr_auc': AP(y,p), 'roc_auc': ROC(y,p),
         'recall@fpr10%': float((p[y==1]>t10).mean()), 'recall@fpr1%': float((p[y==1]>t1).mean())}
    ty = {}
    for t in sorted(set(types[y==1])):
        m = (types==t)&(y==1); ty[str(t)] = {'n': int(m.sum()), 'r@10%': float((p[m]>t10).mean()), 'r@1%': float((p[m]>t1).mean())}
    return r, ty
def run(which):
    res = {}
    for cond, params in [('hist8', P_HIST8), ('base', P_BASE)]:
        d = T.prepare('customer_time', cond, 'lgbm', None, EXTRA)
        p = T.fit_predict('lgbm', params, d.Xtr, d.ytr, d.Xdv)
        r, ty = metrics(d.ydv, p, d.types_dv); res[cond] = (r, ty)
        print(which, cond, {k: round(v,4) if isinstance(v,float) else v for k,v in r.items()}, flush=True)
        T.save_pred(d, p, __import__('pathlib').Path(f'{OUT}/{which}_lgbm_{cond}_customer_time_pred.csv'))
    return res
# 1) dev 재현
dev = run('dev')
ok = abs(dev['hist8'][0]['pr_auc'] - 0.7094) < 0.0005 and abs(dev['hist8'][0]['roc_auc'] - 0.7776) < 0.0005
print('dev 재현', 'OK' if ok else 'MISMATCH', flush=True)
if not ok: sys.exit(2)
# 2) holdout 1회: 'dev' 요청을 holdout으로 바꿔서 같은 파이프라인을 그대로 사용
orig = T.load_split
def ho(kind, split, which): return orig(kind, split, 'holdout' if which == 'dev' else which)
T.load_split = ho; S1.load_split = ho
hold = run('holdout')
json.dump({'dev': dev, 'holdout': hold, 'params': {'hist8': P_HIST8, 'base': P_BASE}}, open(f'{OUT}/holdout_final_metrics.json','w'), ensure_ascii=False, indent=1, default=float)
