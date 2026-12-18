# ml-fraud-detection

2026-2 기계학습 팀프로젝트: 금융거래 이상거래 탐지(FDS)

## 연구 질문

생성 규칙에 의존하는 피처에 기대지 않고, 처음 보는 고객의 미래 거래에서도 이상거래를 탐지할 수 있는가?

- Q1. 높은 점수는 생성 규칙 덕분인가? (STEP 1)
- Q2. 처음 보는 고객의 미래 거래에서도 성능이 유지되는가? (STEP 2)
- Q3. 규칙 없이 과거 행동 이력으로 성능을 되찾을 수 있는가? (STEP 3, 4)
- Q4. 다른 데이터에서도 같은 결론이 나오는가? (STEP 5)

## 주요 결과

| 항목 | 결과 |
|---|---|
| 생성 규칙 의존 | 규칙 의존 피처 제외 시 PR-AUC 카드 0.994 → 0.420, 이체 0.634 → 0.096 |
| 이체 구조 | 거래금액 200만 원 미만은 규칙으로 정상 처리, 200만 원 이상(고액 구간)만 모델로 판정 |
| 최종 모델 | LightGBM + 보내는 쪽 이력 8개(hist8), customer_time 분할, 튜닝 후보 50번 |
| holdout | PR-AUC 0.693 (기준선 0.356), 이력 효과 +0.112 [+0.066, +0.169] |
| 외부 데이터 (SAML-D) | AI-Hub 학습 모델의 전이 ROC-AUC 0.73~0.75, 규칙 의존 피처 제외 후에도 이력 효과 +0.132 (LightGBM PR-AUC) |

## 데이터

- AI Hub 「이상 판별을 위한 금융거래 정보 및 사용자 패턴 합성데이터」
  - 카드 거래 (2021 Q1 ~ 2024 Q4), 1,952,871건, 이상거래 3.69%
  - 전자금융공동망 이체 거래 (2021 Q3 ~ 2024 Q4), 4,373,568건, 이상거래 0.38%
- 외부 검증: SAML-D (Kaggle, 합성 자금세탁 거래 9,504,852건)

원본 데이터는 용량과 배포 조건 때문에 저장소에 포함하지 않는다. 아래 위치에 둔다.

```
data/Training/     AI Hub Training 분기별 CSV (카드데이터·이체데이터 파일을 이 폴더에 바로)
data/Validation/   AI Hub Validation 분기별 CSV
ood/SAML-D.csv     SAML-D (외부 검증 스크립트에서만 사용)
```

## 폴더 구조

```
code/         전처리·분할·실험 코드 (모든 스크립트는 code/ 폴더에서 실행)
processed/    전처리 결과 parquet, 분할 인덱스, 이력 피처 캐시 (Git 제외)
results/      실험 결과 CSV
data/, ood/   원본 데이터 (Git 제외)
```

## 환경 세팅

Python 3.11.9를 기준으로 한다(3.12도 가능). 3.13은 고정 버전의 numpy·pandas 설치 파일이 없어 설치에 실패한다.

```powershell
py -3.11 -m venv venv         # Mac/Linux: python3.11 -m venv venv
.\venv\Scripts\Activate.ps1   # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
```

| 패키지 | 버전 |
|---|---|
| numpy / pandas / pyarrow | 1.26.4 / 2.2.2 / 16.1.0 |
| scikit-learn / scipy / lightgbm | 1.5.1 / 1.17.1 / 4.5.0 |
| imbalanced-learn | 0.12.3 |
| matplotlib / seaborn | 3.9.2 / 0.13.2 |

활성화가 보안 정책으로 막히면 같은 창에서 `Set-ExecutionPolicy -Scope Process Bypass`를 먼저 실행한다.
Windows에서 한글 출력이 깨지면 실행 전에 `$env:PYTHONUTF8=1`을 설정한다.

## 실행 순서

모든 명령은 `code/` 폴더에서 실행한다. 난수 시드는 42로 고정되어 있다.

```bash
cd code

# 1. 전처리와 분할
python preprocess.py                 # 원본 CSV → processed/*_raw.parquet
python make_splits.py                # 분할 4종 × train/dev/holdout 인덱스 (전처리를 다시 하면 --force)

# 2. 이력 피처 캐시
python step3_feature_cache.py --names snd sndv2   # 보내는 쪽 이력 (hist8의 재료)

# 3. 본 실험 (보고서 5장 순서)
python step0_baseline.py                                   # 5.1 모델 비교 (LR·RF·LightGBM)
python step0_lgbm_imbalance.py                          # 5.1 LightGBM 불균형 대응 조합 비교
python step1_shortcut.py --kind both --split official   # 5.2 규칙 의존 피처 분해
python step2_split.py                            # 5.3 기준 모델로 분할 4종 비교
python step3_transfer_by_type.py                          # 5.3~5.4 유형 구성 보정, 이체 유형별 재현율
python step3_card_by_type.py                                   # 5.2 카드 유형별 구간 분석

# 4. 튜닝과 신뢰구간 (5.5): model ∈ {lgbm, rf}, cond ∈ {base, hist8}
python step4_rf_default.py                              # RF 고정 설정(class_weight) 결정
python step4_tune.py --model lgbm --cond base --n-iter 100
python step4_tune.py --model lgbm --cond hist8 --n-iter 100
python step4_tune.py --model rf --cond base --n-iter 100
python step4_tune.py --model rf --cond hist8 --n-iter 100
python step4_bootstrap.py ../results/tune_lgbm_base_customer_time_dev_pred.csv ../results/tune_lgbm_hist8_customer_time_dev_pred.csv

# 5. 최종 모델 holdout 평가 (5.6, 모델 확정 후 한 번만)
python step4_holdout.py ../results/holdout

# 6. 외부 데이터 SAML-D (5.7)
python step5_ood_transfer.py             # 전이 평가: AI-Hub 학습 → SAML-D 적용
python step5_ood_saml.py                 # 방법 재현: 규칙 의존 피처 판정 → 최종 모델 → 통제 실험
```

`step4_tune.py`는 `results/`에 이미 있는 후보는 건너뛴다. 실행 여부만 빠르게 확인하려면 `--n-iter 1`로 실행한다.

holdout은 실험 중에는 열지 않고, 최종 모델이 확정된 뒤 `step4_holdout.py`로 한 번만 평가한다.

## 코드 설명

### 공통

| 파일 | 역할 |
|---|---|
| `preprocess.py` | 분기별 CSV 병합, 필수 열 결측·완전 중복 제거, raw / 공통 형식 parquet 저장 |
| `make_splits.py` | official·customer·time·customer_time 분할과 dev/holdout(50:50, 층화) 인덱스 생성 |
| `common.py` | 경로·시드, 분할 로드, 평가 지표, 계좌 단위 GroupKFold, 기준 모델과 튜닝 모델 설정 |
| `features.py` | 이력 피처 함수: 보내는 쪽(`make_sender_features`, `_v2`), 받는 쪽(`make_receiver_features`), 앞서 들어온 돈(`make_flow_features`) |

### 본 실험 (보고서 5장)

| 파일 | 보고서 | 하는 일 |
|---|---|---|
| `step0_baseline.py` | 5.1 | 모델 3종 × 분할 비교 (`prepare_features`: 모델 입력 생성, 다른 스크립트가 공통 사용) |
| `step0_lgbm_imbalance.py` | 5.1 | LightGBM 불균형 대응 8조합(max_delta_step × balanced × SMOTE) 비교 |
| `step1_shortcut.py` | 5.2 | M1~M5 단계별 분해, 피처 단독 성능·누적 제거, 규칙 의존 피처 판정 |
| `step2_split.py` | 5.3 | 기준 모델(max_delta_step=1)로 분할 4종 성능 비교 (표 5-8 보정 전) |
| `step3_transfer_by_type.py` | 5.3, 5.4 | 이체 고액 구간 실험, 유형 구성 보정, 유형별 재현율 |
| `step3_card_by_type.py` | 5.2 | 카드 유형별 구간(09·17·03번) 분석 |
| `step4_rf_default.py` | 5.5 | RF 고정 설정 결정 (class_weight None vs balanced, 표 5-19 기본 설정) |
| `step4_tune.py` | 5.5 | LightGBM·RF × base·hist8 튜닝 (계좌 단위 5-fold, 후보 100개), dev 평가·예측 저장 |
| `step4_bootstrap.py` | 5.5, 5.6 | 두 조건 차이의 95% 신뢰구간 (거래·계좌 단위 부트스트랩 2,000회) |
| `step4_holdout.py` | 5.6 | 최종 모델 holdout 1회 평가 |
| `step5_ood_transfer.py` | 5.7 | 전이 평가: AI-Hub에서 학습한 모델을 SAML-D에 학습 없이 적용 |
| `step5_ood_saml.py` | 5.7 | 방법 재현: SAML-D에서 규칙 의존 피처 판정, base와 이력 조건 비교, 통제 실험 (부록 A 포함) |

### 보조 검증

| 파일 | 보고서 | 하는 일 |
|---|---|---|
| `step1_highamount.py`, `step1_highamount_train.py` | 5.2 | 고액 구간 평가, 전체 학습 vs 고액만 학습 비교 |
| `step3_check_new_receiver.py` | 5.4 | `snd_is_new_receiver` 제거·단독 추가 점검 |
| `step3_check_snd_v2.py` | 4.5 | `make_sender_features_v2`를 느린 참조 구현과 비교 검증 |
| `step4_model_compare.py` | 5.5 | 최종 프로토콜에서 후보 모델 비교 |
| `step3_verify_by_type.py` | 5.4 | 카드 유형·이체 고액 결과 독립 재현 |

### 이력 피처 탐색 (4.5, 5.4)

| 파일 | 하는 일 |
|---|---|
| `step3_feature_cache.py` | 이력 피처 캐시 생성 (`processed/transfer_{snd,sndv2,rcv,flow}_features.parquet`) |
| `step3_exp_common.py` | 이력 피처 실험 공통 함수 |
| `step3_link_features.py` | 계좌 연결(lnk_) 피처 |
| `step3_transfer.py`, `step3_card.py`, `step3_combo.py` | 이체·카드의 이력 묶음별 추가 효과 |
| `step3_link.py`, `step3_rcvx.py` | 계좌 연결 피처, 받는 쪽 확장 피처의 추가 효과 |
| `step3_select.py`, `step3_sel9.py`, `step3_redo.py` | 보내는 쪽 피처 선택과 선택한 피처의 재평가 |
| `step3_hionly.py`, `step3_supp.py` | 이력 계산 범위 비교, 보충 실험(단독 AUC·묶음별 제거·반복 분할) |
| `step3_plot.py`, `step3_plot_supp.py` | 이력 피처 실험 그래프 (`step3_transfer.py`·`step3_card.py`, `step3_supp.py`를 먼저 실행) |

탐색 스크립트는 인자 없이 실행하면 모든 단계를 돌리고 결과를 `results/step3_explore/`에 저장한다. 필요한 이력 피처 캐시가 없으면 처음 실행할 때 만든다.

## 결과 파일 (results/)

모든 결과 파일은 위 실행 순서대로 스크립트를 실행하면 `results/`에 만들어진다. 저장소에는 그중 일부만 들어 있다.

**저장소에 포함된 결과**

| 파일 | 내용 |
|---|---|
| `tune_rf_{base,hist8}_customer_time_*.csv` | RF 튜닝 후보별 CV(`trials`), 최종 dev 지표(`dev`), 유형별 재현율(`dev_type`), 거래별 예측(`dev_pred`) |
| `tune_lgbm_hist8_customer_time_*.csv` | LightGBM hist8 튜닝 결과 (같은 형식) |
| `bootstrap_*__vs__*.csv` | 두 조건 차이의 신뢰구간 |
| `holdout/holdout_final_metrics.json` | 최종 모델 holdout 결과 |
| `ood_transfer_*.csv` | 전이 평가 (`_krw`: 금액을 원화로 환산한 버전) |
| `ood_saml_repro_*` | SAML-D 방법 재현: 기본·이력 피처 판정(`base_*`, `hist_*`), 최종 평가(`final_*`), 통제 실험(`control_*`) |
| `d_model_compare_*.csv` | 후보 모델 비교 |
| `step2_split_comparison.csv`, `experiment_log.csv` | 모델 × 분할 비교, 실험 로그 |

**실행 시 생성되는 결과 (저장소 미포함)**

| 파일 | 만드는 스크립트 |
|---|---|
| `step0_lgbm_imbalance.csv` | `step0_lgbm_imbalance.py` |
| `step2_split_stable.csv` | `step2_split.py` |
| `step4_rf_default.csv` | `step4_rf_default.py` |
| `tune_lgbm_base_customer_time_*.csv` | `step4_tune.py --model lgbm --cond base` |
