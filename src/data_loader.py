import os
import pandas as pd
import streamlit as st

DATA_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "battery_cycle_features.csv")

@st.cache_data(show_spinner=False)
def load_battery_data(file_path: str = DATA_PATH) -> pd.DataFrame:
    """battery_cycle_features.csv 데이터를 로드하고 캐싱합니다."""
    if not os.path.exists(file_path):
        # 파일이 없을 경우 대비
        from train_model import generate_and_train
        generate_and_train()
    
    df = pd.read_csv(file_path)
    return df

def get_cycle_record(df: pd.DataFrame, cycle_num: int) -> dict:
    """특정 사이클의 데이터 레코드를 딕셔너리로 반환합니다."""
    record = df[df["cycle"] == cycle_num]
    if not record.empty:
        return record.iloc[0].to_dict()
    return {}

def get_summary_statistics(df: pd.DataFrame) -> dict:
    """전체 데이터셋의 핵심 통계 지표를 계산합니다."""
    total_cycles = len(df)
    initial_cap = df.iloc[0]["capacity"]
    final_cap = df.iloc[-1]["capacity"]
    cap_loss_pct = ((initial_cap - final_cap) / initial_cap) * 100.0
    good_cycles = (df["soh_status"] == 1).sum()
    degraded_cycles = (df["soh_status"] == 0).sum()
    threshold_cycle = df[df["soh_status"] == 0]["cycle"].min() if degraded_cycles > 0 else total_cycles

    return {
        "total_cycles": total_cycles,
        "initial_capacity": initial_cap,
        "final_capacity": final_cap,
        "capacity_loss_pct": round(cap_loss_pct, 2),
        "good_cycles_count": good_cycles,
        "degraded_cycles_count": degraded_cycles,
        "threshold_cycle": threshold_cycle,
        "avg_max_temp": round(df["max_temp"].mean(), 2),
        "min_temp": df["max_temp"].min(),
        "max_temp": df["max_temp"].max(),
    }

def compare_two_cycles(df: pd.DataFrame, cycle_a: int, cycle_b: int) -> dict:
    """두 개의 사이클(예: 초기 vs 후기)을 비교하여 절대값 및 변화율(Delta)을 계산합니다."""
    rec_a = get_cycle_record(df, cycle_a)
    rec_b = get_cycle_record(df, cycle_b)
    
    if not rec_a or not rec_b:
        return {}

    def calc_delta(val_b, val_a):
        diff = val_b - val_a
        pct = (diff / val_a * 100.0) if val_a != 0 else 0.0
        return diff, pct

    cap_diff, cap_pct = calc_delta(rec_b["capacity"], rec_a["capacity"])
    soh_diff, soh_pct = calc_delta(rec_b["soh"], rec_a["soh"])
    temp_diff, temp_pct = calc_delta(rec_b["max_temp"], rec_a["max_temp"])
    chg_diff, chg_pct = calc_delta(rec_b["charge_duration"], rec_a["charge_duration"])
    dis_diff, dis_pct = calc_delta(rec_b["discharge_duration"], rec_a["discharge_duration"])

    return {
        "cycle_a": rec_a,
        "cycle_b": rec_b,
        "delta": {
            "capacity": {"diff": round(cap_diff, 4), "pct": round(cap_pct, 2)},
            "soh": {"diff": round(soh_diff, 2), "pct": round(soh_pct, 2)},
            "max_temp": {"diff": round(temp_diff, 2), "pct": round(temp_pct, 2)},
            "charge_duration": {"diff": round(chg_diff, 1), "pct": round(chg_pct, 2)},
            "discharge_duration": {"diff": round(dis_diff, 1), "pct": round(dis_pct, 2)},
        }
    }
