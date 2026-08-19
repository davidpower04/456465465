import sys
import os

# Set utf-8 encoding for stdout
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

from src.data_loader import load_battery_data, get_cycle_record, get_summary_statistics, compare_two_cycles
from src.model_inference import load_classifier_model, predict_battery_soh, get_feature_importances
from src.visualizer import (
    create_soh_gauge_chart,
    create_cycle_degradation_chart,
    create_feature_importance_chart,
    create_early_vs_late_comparison_chart,
    create_multi_feature_timeseries_chart,
    create_correlation_heatmap
)

def run_tests():
    print("--- [1] Testing Data Loader ---")
    df = load_battery_data()
    assert len(df) == 168, f"Expected 168 rows, got {len(df)}"
    assert "soh" in df.columns
    assert "max_temp" in df.columns
    print(f"Data Loader OK: {len(df)} rows, columns={list(df.columns)}")

    stats = get_summary_statistics(df)
    print(f"Stats OK: initial_cap={stats['initial_capacity']}, final_cap={stats['final_capacity']}, good_cycles={stats['good_cycles_count']}")

    rec = get_cycle_record(df, 45)
    assert rec["cycle"] == 45
    print(f"Cycle 45 record OK: Capacity={rec['capacity']}, SOH={rec['soh']}%")

    cmp_data = compare_two_cycles(df, 5, 150)
    assert "delta" in cmp_data
    print(f"Compare 5 vs 150 OK: Capacity delta={cmp_data['delta']['capacity']['pct']}%")

    print("\n--- [2] Testing Model Inference ---")
    model = load_classifier_model()
    assert model is not None
    
    # Test Good state
    res_good = predict_battery_soh(5, 25.0, 3800, 3300, 1.85, model)
    assert res_good["status_code"] == 1
    print(f"Good state test OK: status={res_good['status_label']}, prob_good={res_good['prob_good']}%")

    # Test Degraded state
    res_deg = predict_battery_soh(160, 42.0, 4500, 2200, 1.28, model)
    assert res_deg["status_code"] == 0
    print(f"Degraded state test OK: status={res_deg['status_label']}, prob_good={res_deg['prob_good']}%")

    df_imp = get_feature_importances(model)
    assert len(df_imp) == 5
    print("Feature Importances OK:\n", df_imp)

    print("\n--- [3] Testing Plotly Visualizers ---")
    fig1 = create_soh_gauge_chart(res_good["prob_good"], res_good["estimated_soh"], res_good["status_label"])
    assert fig1 is not None
    
    fig2 = create_cycle_degradation_chart(df, 45, 1.75, 94.2)
    assert fig2 is not None

    fig3 = create_feature_importance_chart(df_imp)
    assert fig3 is not None

    fig4 = create_early_vs_late_comparison_chart(cmp_data["cycle_a"], cmp_data["cycle_b"], 5, 150)
    assert fig4 is not None

    fig5 = create_multi_feature_timeseries_chart(df)
    assert fig5 is not None

    fig6 = create_correlation_heatmap(df)
    assert fig6 is not None

    print("\n All tests passed successfully!")

if __name__ == "__main__":
    run_tests()
