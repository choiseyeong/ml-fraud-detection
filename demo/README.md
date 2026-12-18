# 최종 모델 데모

학습 데이터 없이, 학습이 끝난 최종 모델을 불러와 작은 입력 표본으로 예측이 동작하는지 확인한다.

## 실행

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt   # Python 3.11 (3.12도 가능)
python demo/demo.py
```

## 파일

| 파일 | 내용 |
|---|---|
| `final_model_lgbm_hist8.txt` | 최종 모델. LightGBM, 이체 customer_time 분할의 train 고액 구간(거래금액 200만 원 이상, 25,680건)으로 학습, 튜닝 최고 설정(후보 50번) |
| `feature_names.json` | 모델 입력 126열의 순서와 이름 (기본 피처 118열 + 보내는 쪽 이력 8개, 거래금액 제외), 설정값, dev 성능 |
| `sample_input.csv` | dev 고액 구간에서 층화 추출한 300건(이상거래 113건). 전처리가 끝난 입력 126열 + 정답(`is_fraud`)·유형(`fraud_type`) + 학습 당시 예측 점수(`expected_score`). 계좌번호 등 식별자는 없다 |
| `demo.py` | 위 세 파일을 불러와 예측하고 PR-AUC·ROC-AUC, 점수 상위 10건을 출력 |
| `make_demo_files.py` | 위 파일을 만든 스크립트 (원본 데이터와 `processed/`가 있어야 실행 가능, 제출 확인에는 필요 없음) |

## 예상 출력

```
모델: LightGBM, 입력 126열, 트리 100개
표본: 300건 (이상거래 113건, 무작위 기준선 PR-AUC 0.377)
PR-AUC  0.7154
ROC-AUC 0.7957
학습 당시 점수와 최대 차이: 1.11e-16  (0에 가까우면 같은 모델)
```

표본 300건 기준 점수이며, 보고서의 dev 성능(1,161건, PR-AUC 0.709, ROC-AUC 0.778)과 holdout 성능(PR-AUC 0.693)은 `feature_names.json`과 보고서를 참고한다.
