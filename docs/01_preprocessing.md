# 공통 전처리 완료 안내 (B·C·D에게)

작성자: A
완료 날짜: 2026-11-10

Notion 작업표 1번·2번에 해당하는 작업이 완료됐습니다. 이 문서는 팀원들이 **"무엇이 어떻게 준비됐고, 앞으로 각자 작업에서 어떻게 써야 하는지"** 를 이해하기 위한 안내입니다.

---

## 1. 결정된 환경

### Python / 라이브러리
- **Python 3.11.9** 사용
- 전체 의존성은 `requirements.txt`에 고정
- **세팅 방법**:
  ```powershell
  python -m venv venv
  .\venv\Scripts\Activate.ps1          # Windows
  # source venv/bin/activate            # Mac/Linux
  pip install -r requirements.txt
  ```

핵심 라이브러리: pandas 2.2.2, numpy 1.26.4, scikit-learn 1.5.1, lightgbm 4.5.0, pyarrow 16.1.0, matplotlib, seaborn

---

## 2. 폴더 구조

```
ml_project_eda/
├── code/
│   ├── eda.py              EDA (완료)
│   ├── preprocess.py       전처리 (완료, A 담당)
│   ├── common.py           공통 함수 (분할, 평가) — 작업 중 (A)
│   ├── features.py         행동 피처 — 작업 예정 (C, D)
│   ├── step1_shortcut.py   STEP 1 (A)
│   ├── step2_split.py      STEP 2 (B)
│   ├── step3_behavior.py   STEP 3 (C)
│   └── step4_bank.py       STEP 4 (D)
├── data/                   원본 CSV (git 제외, 각자 보유)
├── processed/              전처리 parquet (git 제외, 로컬에서 생성)
├── notebooks/              각자 탐색용
├── results/                성능표(csv), 그래프(png)
├── docs/                   팀 공유 문서 (이 폴더)
├── requirements.txt
└── README.md
```

---

## 3. 공통 형식 정의 (7컬럼)

### 열 이름

| 열 | 뜻 | 타입 | 비고 |
|---|---|---|---|
| `sender` | 돈을 쓴·보낸 쪽 | str | 모델 입력에는 넣지 않음 (피처 계산용 키) |
| `receiver` | 돈을 받은 쪽 | str | 모델 입력에는 넣지 않음 (피처 계산용 키) |
| `time` | 거래 시각 | datetime64 | 날짜 + 시간대 |
| `amount` | 거래 금액 | int / float | 원본 단위 그대로 |
| `label` | 이상거래 여부 | int (0/1) | **피처 계산에 절대 쓰지 말 것** |
| `order` | 같은 시각 내 순서 | int | 정렬 보조. 모델에는 넣지 않음 |
| `source` | AI-Hub 원본 폴더 | str (`train`/`val`) | 공식 분할용 보조 컬럼 |

### 데이터별 매핑

| 공통 열 | 카드 | 이체 | PaySim |
|---|---|---|---|
| `sender` | 카드KEY | 출금계좌일련번호 | nameOrig |
| `receiver` | 가맹점KEY | 입금계좌일련번호 | nameDest |
| `time` | 승인일자 + 승인시간대 | 거래일자 + 거래시간대(3h) | 기준일 + step시간 |
| `amount` | 통합승인금액 | 거래금액 | amount |
| `label` | 이상거래여부 | 이상거래여부 | isFraud |
| `order` | 승인SEQ | 0 (SEQ 없음) | 0 |
| `source` | train/val | train/val | (없음, 6컬럼) |

### 중요 원칙

- **공통 형식은 행동 피처 계산용 임시 작업대**일 뿐, **모델 입력이 아님**.
  - 모델에는 원본 전체 컬럼(카드 32개, 이체 12개)에 행동 피처를 join한 결과가 들어감.
- **"과거"의 기준**: 그 거래보다 `time`이 앞선 거래만 과거로 본다.
  - 카드: `time`이 같으면 `order`(승인SEQ)가 더 작은 것만 과거로 봄
  - 이체: `time`이 같으면 순서를 알 수 없으므로 **과거로 보지 않음**
- **피처 계산에 label 사용 금지**. "과거에 이상거래가 있던 계좌" 같은 피처는 **금지**.
- **PaySim은 거래 전후 잔액 열(oldbalanceOrg 등)을 쓰지 않음.** AI Hub에 없고, 그것만으로 사기가 거의 구분되는 쉬운 피처라 공정 비교 불가.

---

## 4. 처리 파이프라인 (preprocess.py)

### 실행 방법

```powershell
python code/preprocess.py                # 기본 (parquet 있으면 skip)
python code/preprocess.py --force        # 강제 재실행
python code/preprocess.py --only card    # 카드만
```

처음 실행 시 2~3분 소요. parquet 생성 후엔 재실행해도 skip.

### 산출물

| 파일 | 크기 | 행 수 | 컬럼 수 | 설명 |
|------|------|-------|---------|------|
| `processed/card_raw.parquet` | 33.6 MB | 1,952,871 | 33 | 카드 원본 통합 (+ source) |
| `processed/card_common.parquet` | 10.0 MB | 1,952,871 | 7 | 카드 공통 형식 |
| `processed/transfer_raw.parquet` | 45.0 MB | 4,373,568 | 13 | 이체 원본 통합 (+ source) |
| `processed/transfer_common.parquet` | 37.1 MB | 4,373,568 | 7 | 이체 공통 형식 |

### 파이프라인 단계

```
1. load_card() / load_transfer()
   data/Training/*.csv + data/Validation/*.csv 전체 로드
   source 컬럼 부여 (train/val)
   전부 str로 읽음 (BOM 제거, 타입 추론 오류 방지)

2. clean_card() / clean_transfer()
   - 필수 컬럼(이상거래여부/날짜/sender 식별자) 결측 drop
   - 완전 중복 행 제거
   - 수치형(금액, 한도, SEQ 등) → int/float 변환
   - 범주형(연령, 지역, 업종 코드 등) → str 유지 ('01', '02' zero-pad 보존)
   - 다중 키 시간순 정렬 (카드: 날짜→시간→SEQ, 이체: 날짜→시간)

3. 저장: card_raw.parquet, transfer_raw.parquet

4. to_common_format(df, kind)
   원본 → 7컬럼 공통 형식
   sort_for_history(common): 최종 정렬 보장

5. 저장: card_common.parquet, transfer_common.parquet
```

---

## 5. 핵심 결정 사항 (왜 이렇게 했는가)

### (1) Training/Validation을 합쳤다 (source 컬럼으로 구분)
- AI-Hub의 train/val 분할은 **같은 시간대에서 랜덤 샘플링** 임을 확인
  (예: 2021-09-01 거래가 train에도 val에도 존재)
- 따라서 AI-Hub 분할만으로는 **시간 일반화**를 평가할 수 없음
- 네 가지 분할(공식/고객/시간/고객+시간)을 비교하기 위해 전체 풀로 합치되, `source` 컬럼으로 원래 분할도 유지
- **"공식 분할" 사용 시**: `df[df["source"] == "train"]` / `df[df["source"] == "val"]`

### (2) 전부 str로 읽은 뒤 명시적 타입 변환
- pandas가 파일마다 타입을 다르게 추론하는 문제 방지 (예: 한 분기 연령 int, 다른 분기 object)
- 범주형 코드의 zero-pad 보존 ('01' → 1로 바뀌면 안 됨)

### (3) 결측치는 치명적인 것만 drop
- drop 대상: `이상거래여부`, `승인일자`/`거래일자`, `카드KEY`/`출금계좌일련번호`
- 보존: 그 외 모든 결측 (연령, 지역, 업종, 가맹점 정보 등)
- 이유: **모델링 단계에서 각자 다른 전략**(평균 대치, 별도 카테고리, 모델 자체 처리)을 쓸 수 있도록 원본 보존

### (4) 완전 중복 행만 제거
- 부분 중복(같은 카드·같은 날짜의 다른 거래)은 유지
- **이체 데이터에서 60,538건(1.4%) 중복 발견**되어 제거됨

### (5) 공통 형식 변환은 index를 유지
- `to_common_format()`은 입력 df의 index를 그대로 복사
- 나중에 피처 계산 결과를 원본에 `df.join(snd).join(rcv)`로 붙이기 위함

---

## 6. 사용법 예시 (B·C·D가 자기 step 파일에서)

### 데이터 로드
```python
import pandas as pd

# 원본 전체 (모델 학습용)
card = pd.read_parquet("processed/card_raw.parquet")
transfer = pd.read_parquet("processed/transfer_raw.parquet")

# 공통 형식 (행동 피처 계산용)
card_common = pd.read_parquet("processed/card_common.parquet")
transfer_common = pd.read_parquet("processed/transfer_common.parquet")
```

### 공식 분할 (source 컬럼 활용)
```python
train = card[card["source"] == "train"]
test = card[card["source"] == "val"]
```

### 공통 형식 변환 함수 import (PaySim 등 다른 데이터에서)
```python
from preprocess import to_common_format, sort_for_history

paysim_common = to_common_format(paysim_df, "paysim")
paysim_common = sort_for_history(paysim_common)
```

### C·D가 피처 함수 작성할 때
```python
# features.py 안
def make_sender_features(df):
    """df는 공통 형식 (sender/receiver/time/amount/label/order[/source])"""
    # sender로 groupby, time으로 정렬된 상태 가정
    # 피처는 반드시 'snd_' 접두사
    ...
```

---

## 7. EDA 교차 검증 결과

전처리 결과가 기존 EDA 결과와 일치함을 확인:

| 지표 | EDA (Training만) | 전처리 결과 (Training+Val 합산) |
|------|-----------------|-------------------------------|
| 카드 이상거래 비율 | 3.6873% | 3.6873% |
| 이체 이상거래 비율 | 0.3873% | 0.3793% |
| 카드 시간 범위 | 2021 Q1 ~ 2024 Q4 | 2021-01-01 ~ 2024-12-31 |
| 이체 시간 범위 | 2021 Q3 ~ 2024 Q4 | 2021-09-01 ~ 2024-12-31 |

---

## 8. 이번 작업에서 알게 된 중요 사실 (프로젝트 진행·발표에 활용)

### (A) AI-Hub 분할은 시간 분할이 아님
- train과 val이 같은 날짜에 공존 → "미래 거래 일반화"를 공식 분할로 검증 불가
- **"시간 분할이 왜 별도로 필요한가"에 대한 데이터 기반 근거** → 최종 보고서에 활용

### (B) 카드 데이터에 매우 강한 피처 2개 존재 (STEP 1 핵심)
- **승인거래코드 01**: 이상거래 비율 **90.8%**
- **일시불할부구분코드 B**: 이상거래 비율 **97.8%**
- 거래 시점에 결정되는 속성이라 leakage는 아니지만, 모델이 이에 과도하게 의존할 수 있음
- STEP 1에서 "쉬운 피처"로 분류, 제거 실험 대상

### (C) 이체 데이터는 클래스 불균형이 훨씬 심함
- 이체 이상거래 0.38% vs 카드 3.69%
- 샘플링/class_weight 등 불균형 처리가 이체에서 더 중요

### (D) 카드 결측 패턴 흥미
- `가맹점광역시도코드/개인법인구분_가맹점/가맹점여부_신규/인터넷판매여부` 4개 컬럼이 **동일 29,176건**에서 함께 결측
- 특정 가맹점 그룹에서 발생한 패턴으로 추정 → STEP 1에서 추가 분석해볼 거리

### (E) 이체 데이터 완전 중복 1.4% 존재
- 분기 경계에서 같은 거래가 두 번 들어간 것으로 추정
- 전처리에서 제거됨

---

## 9. 각자 다음 작업 참고

### B (STEP 2 담당)
- `preprocess.py`의 `clean_*` 함수 완료 상태 참고
- 네 가지 분할(공식/고객/시간/고객+시간)별 성능 비교 — **공식 분할**은 `source == 'val'`로 사용
- 11/12부터 작업 가능 (현재 A가 `common.py` 작업 중)

### C (STEP 3 담당, features.py)
- 11/15까지 `make_sender_features(df)` 초안 필요
- 입력은 **7컬럼 공통 형식**. `df` 형식은 `card_common.parquet` 또는 `transfer_common.parquet` 그대로
- 피처명은 반드시 `snd_` 접두사 (예: `snd_amount_ratio`, `snd_is_new_receiver`)
- 반환: 입력과 **같은 index**, 피처 열만

### D (STEP 4/PaySim 담당, features.py)
- `make_receiver_features(df)` 초안 필요 (피처명 `rcv_` 접두사)
- PaySim 원본 받아서 `to_common_format(paysim_df, "paysim")`으로 변환해 사용
- PaySim 시간 해상도 조정은 `floor_to_3h()` 사용

---

## 10. 남은 A의 작업

- `common.py` 완성: 분할 4종 + 평가 함수 + 실험 로그
  - 각 분할에서 **개발용 검증 + 최종 평가 데이터 분리 저장** 포함
- 기한: 11/14
- 완료 시 또 공유 문서 올릴 예정

---

## 질문·버그 발견 시

- 슬랙/채팅으로 A에게 공유
- 전처리 결과가 이상하다 싶으면 먼저 `python code/preprocess.py --force`로 재생성 후 확인
