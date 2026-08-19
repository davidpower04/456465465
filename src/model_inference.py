import os
import joblib
import pandas as pd
import numpy as np
import streamlit as st

MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "battery_soh_classifier.pkl")

@st.cache_resource(show_spinner=False)
def load_classifier_model(file_path: str = MODEL_PATH):
    """battery_soh_classifier.pkl 머신러닝 파이프라인을 로드합니다."""
    if not os.path.exists(file_path):
        from train_model import generate_and_train
        generate_and_train()
    
    model = joblib.load(file_path)
    return model

def predict_battery_soh(
    cycle: int,
    max_temp: float,
    charge_duration: float,
    discharge_duration: float,
    capacity: float,
    model = None
) -> dict:
    """
    사용자가 입력한 What-if 조건에 대해 SOH 상태를 추론합니다.
    - Status: 1 (정상/Good), 0 (주의/Degraded)
    - Probability: 정상일 확률(%) 및 주의일 확률(%)
    """
    if model is None:
        model = load_classifier_model()

    input_df = pd.DataFrame([{
        "cycle": cycle,
        "max_temp": max_temp,
        "charge_duration": charge_duration,
        "discharge_duration": discharge_duration,
        "capacity": capacity
    }])

    # 예측 및 확률 계산
    pred_class = int(model.predict(input_df)[0])
    prob = model.predict_proba(input_df)[0]
    
    # 클래스 매핑: 0 = Degraded, 1 = Good
    prob_degraded = float(prob[0] * 100.0)
    prob_good = float(prob[1] * 100.0)

    # 대략적인 SOH(%) 추정치 (공칭용량 1.856Ah 기준)
    estimated_soh = (capacity / 1.856) * 100.0

    # 상태 문자열 및 컬러
    if pred_class == 1:
        status_label = "정상 (Good / 양호)"
        status_color = "#10B981" # Green
        status_badge = "🟢 정상 운영 가능"
        summary_msg = "현재 배터리 셀은 SOH 85% 이상의 양호한 상태를 유지하고 있습니다."
    else:
        status_label = "주의 (Degraded / 교체권고)"
        status_color = "#EF4444" # Red
        status_badge = "🔴 열화 주의 / 정밀진단 권고"
        summary_msg = "배터리가 SOH 85% 미만으로 열화되었거나 충방전 스트레스(온도/시간)가 높은 상태입니다."

    # 피처 기여도 / 진단 조언
    recommendations = []
    if max_temp >= 35.0:
        recommendations.append("⚠️ **고온 스트레스 경고**: 최고 충전 온도가 35°C 이상입니다. 냉각 시스템 점검 및 급속 충전 빈도 조절을 권장합니다.")
    if cycle >= 100:
        recommendations.append("🔄 **사이클 누적 주의**: 100 사이클 이상 경과하여 셀 내부 활물질 손실 및 SEI 피막 두께가 증가한 상태입니다.")
    if charge_duration >= 4200:
        recommendations.append("⏱️ **충전 지연 감지**: CV(정전압) 충전 구간이 길어져 내부 저항 증가가 의심됩니다.")
    if estimated_soh < 85.0:
        recommendations.append("🔋 **용량 감소**: 공칭 용량 대비 85% 미만으로 감소하여 주행거리/사용시간이 체감될 수 있습니다.")
    if not recommendations:
        recommendations.append("✨ **최적 상태**: 충방전 온도 및 지속 시간이 매우 안정적인 이상적인 상태입니다.")

    return {
        "status_code": pred_class,
        "status_label": status_label,
        "status_color": status_color,
        "status_badge": status_badge,
        "summary_msg": summary_msg,
        "prob_good": round(prob_good, 1),
        "prob_degraded": round(prob_degraded, 1),
        "estimated_soh": round(estimated_soh, 2),
        "recommendations": recommendations,
        "inputs": {
            "cycle": cycle,
            "max_temp": max_temp,
            "charge_duration": charge_duration,
            "discharge_duration": discharge_duration,
            "capacity": capacity
        }
    }

def get_feature_importances(model=None) -> pd.DataFrame:
    """RandomForest 분류기 내부의 Feature Importance를 반환합니다."""
    if model is None:
        model = load_classifier_model()
    
    feature_names = ["사이클(Cycle)", "최고온도(Max Temp)", "충전지속시간(Charge)", "방전지속시간(Discharge)", "방전용량(Capacity)"]
    raw_names = ["cycle", "max_temp", "charge_duration", "discharge_duration", "capacity"]
    
    rf = model.named_steps.get("classifier", None)
    if rf is not None and hasattr(rf, "feature_importances_"):
        importances = rf.feature_importances_
    else:
        importances = [0.2, 0.2, 0.2, 0.2, 0.2]
        
    df_imp = pd.DataFrame({
        "피처": feature_names,
        "컬럼명": raw_names,
        "중요도": importances,
        "중요도(%)": np.round(importances * 100.0, 2)
    }).sort_values(by="중요도", ascending=False)
    
    return df_imp
