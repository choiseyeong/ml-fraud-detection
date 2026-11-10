# ml-fraud-detection

2026-2 기계학습 팀프로젝트: 금융거래 이상거래 탐지 모델 개발

## 데이터

AI Hub 「이상 판별을 위한 금융거래 정보 및 사용자 패턴 합성데이터」
- 카드 거래 (2021 Q1 ~ 2024 Q4)
- 전자금융공동망 이체 거래 (2021 Q3 ~ 2024 Q4)

## 목표

이상거래를 쉽게 구분하는 일부 피처에 의존하지 않고도, 새로운 고객·새로운 시점·새로운 데이터에서 이상거래를 탐지할 수 있는가?

## 폴더 구조

```
code/         분석/전처리/모델 코드
notebooks/    각자 탐색용 노트북
processed/    전처리 결과 (Git 제외)
results/      성능표, 그래프
data/         원본 데이터 (Git 제외, 별도 전달)
```

## 환경 세팅

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1   # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
```
