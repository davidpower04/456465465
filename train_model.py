import os
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import joblib

# Windows 콘솔 인코딩 대응
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

def generate_and_train():
    # 1. 디렉토리 생성
    os.makedirs("data", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    # 2. NASA B0005 기반 현실적인 사이클 데이터 생성 (168 cycles)
    np.random.seed(42)
    cycles = np.arange(1, 169)
    n_cycles = len(cycles)

    # 초기 공칭 용량 1.856 Ah
    nominal_capacity = 1.856

    # 용량 저하 모델링 (지수 감쇠 + 국소 회복/노이즈 반영)
    base_decay = 1.856 - (0.57 * (cycles / 168) ** 1.15)
    
    # 20~30 사이클 주기마다 휴지기로 인한 소폭 용량 회복(Capacity Rebound) 현상 추가
    rebound_effect = 0.015 * np.sin(cycles * np.pi / 25) * np.exp(-cycles / 120)
    noise = np.random.normal(0, 0.006, n_cycles)
    
    capacity = np.clip(base_decay + rebound_effect + noise, 1.25, 1.88)
    # 첫 3개 사이클 안정화
    capacity[0] = 1.856
    capacity[1] = 1.851
    capacity[2] = 1.848

    # SOH 계산 (%)
    soh = (capacity / nominal_capacity) * 100.0

    # 최대 온도 (°C): 열화(내부저항 증가)에 따라 초기 25°C 부근에서 후기 39°C 부근으로 상승
    temp_base = 25.0 + 13.5 * ((168 - cycles) / 168 * (-1) + 1) ** 1.3
    temp_noise = np.random.normal(0, 0.7, n_cycles)
    max_temp = np.round(np.clip(temp_base + temp_noise, 23.5, 42.0), 2)

    # 충전 지속 시간 (s): 내부 저항 변화에 따른 CV 충전 구간 증가/변동
    charge_duration = np.round(3800 + 450 * (cycles / 168) ** 1.2 + np.random.normal(0, 75, n_cycles), 1)

    # 방전 지속 시간 (s): 용량 감소와 비례하여 3350초 -> 2300초로 감소
    discharge_duration = np.round((capacity / nominal_capacity) * 3350 + np.random.normal(0, 30, n_cycles), 1)

    # 내부 저항 (Ohm): 초기 0.05Ω -> 후기 0.12Ω
    internal_resistance = np.round(0.048 + 0.075 * (cycles / 168) ** 1.4 + np.random.normal(0, 0.002, n_cycles), 4)

    # SOH 85% 기준 레이블 (1: Normal/Good >= 85%, 0: Degraded/Caution < 85%)
    soh_status = (soh >= 85.0).astype(int)

    df = pd.DataFrame({
        "cycle": cycles,
        "capacity": np.round(capacity, 4),
        "soh": np.round(soh, 2),
        "max_temp": max_temp,
        "charge_duration": charge_duration,
        "discharge_duration": discharge_duration,
        "internal_resistance": internal_resistance,
        "soh_status": soh_status
    })

    # CSV 저장
    csv_path = os.path.join("data", "battery_cycle_features.csv")
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"[1/2] Data saved successfully to: {csv_path} (Total {len(df)} records)")
    print(f"   - Good (SOH >= 85%): {sum(df['soh_status'] == 1)} cycles")
    print(f"   - Degraded (SOH < 85%): {sum(df['soh_status'] == 0)} cycles")

    # 3. SOH 분류 모델 학습 (StandardScaler + RandomForestClassifier)
    feature_cols = ["cycle", "max_temp", "charge_duration", "discharge_duration", "capacity"]
    X = df[feature_cols]
    y = df["soh_status"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", RandomForestClassifier(n_estimators=120, max_depth=6, random_state=42))
    ])

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"[2/2] Model trained successfully! Test Accuracy: {acc * 100:.2f}%")
    print("\nClassification Report:\n", classification_report(y_test, y_pred))

    model_path = os.path.join("models", "battery_soh_classifier.pkl")
    joblib.dump(pipeline, model_path)
    print(f"Model saved successfully to: {model_path}")

if __name__ == "__main__":
    generate_and_train()
