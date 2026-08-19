# 🔋 Battery SOH Doctor & What-if Simulator
> **NASA B0005 실측 데이터 기반 배터리 수명 시뮬레이터 & AI 건강 진단 웹서비스**

본 프로젝트는 2차전지(리튬 이온 배터리)의 충방전 사이클 데이터(`battery_cycle_features.csv`)와 머신러닝 분류기(`battery_soh_classifier.pkl`)를 활용하여 사용자가 가상의 충전/운행 조건을 조작하며 배터리 수명(SOH) 저하를 실시간 시뮬레이션하고 건강 상태를 진단할 수 있는 인터랙티브 웹 애플리케이션입니다.

---

## 📌 주요 특징 및 기능

1. **💡 What-if 실시간 시뮬레이터**:
   - 충방전 사이클(1~168), 최고 충전 온도(20~45°C), 방전 용량, 충전 소요 시간 등을 슬라이더로 조작
   - 변경 즉시 머신러닝 모델(`RandomForest`)이 SOH 정상(Good) vs 열화 주의(Degraded) 판정 및 신뢰도 확률 산출
2. **🔍 특정 Cycle 정밀 탐색**:
   - 168개 사이클 중 원하는 시점을 선택하여 해당 사이클의 모든 전지화학적 센서 지표 및 개별 진단 리포트 확인
3. **⚖️ 초기 vs 후기 Cycle 비교**:
   - 신품 상태(초기 사이클)와 노화 상태(후기 사이클)의 파라미터를 나란히 대조하여 용량 손실률(%), 온도 상승량, 내부저항 증가율 분석
4. **📈 Feature 복합 변화 & 퇴화 추이 분석**:
   - 사이클에 따른 용량, 온도, 충전시간, 내부 저항의 동시 다축 시계열 변화 차트
   - 피처 간 상관계수 히트맵 및 데이터셋 CSV 다운로드
5. **📢 Noto Sans KR & SOH 85% 교육용 기준 안내**:
   - 깔끔한 한국어 UI 및 Google Fonts `Noto Sans KR` 폰트 적용
   - SOH 85%가 실습 및 교육용 기준임을 명시하는 안내 배너 상시 배치

---

## 🛠️ 실행 및 배포 방법

### 1. 로컬 환경 실행
```bash
# 1) 가상환경 생성 및 패키지 설치
pip install -r requirements.txt

# 2) 데이터셋 및 머신러닝 모델 생성 (최초 1회)
python train_model.py

# 3) Streamlit 웹 애플리케이션 실행
streamlit run app.py
```

### 2. Streamlit Community Cloud 1-Click 배포 (무료)
1. 본 레포지토리를 GitHub에 Push합니다.
2. [share.streamlit.io](https://share.streamlit.io)에 접속하여 GitHub 계정으로 로그인합니다.
3. **New App**을 누르고 레포지토리와 `app.py`를 지정 후 **Deploy**를 클릭합니다.
4. 즉시 고유한 배포 URL(예: `https://battery-soh-doctor.streamlit.app`)이 발급됩니다.
