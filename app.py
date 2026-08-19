import os
import streamlit as st
import pandas as pd
import numpy as np

# 모듈 로드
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

# -------------------------------------------------------------
# 1. 페이지 기본 설정 & Noto Sans KR 전역 스타일링
# -------------------------------------------------------------
st.set_page_config(
    page_title="배터리 수명 시뮬레이터 & AI 건강 진단소",
    page_icon="🔋",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Noto Sans KR 폰트 및 모던 스타일 CSS 주입
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Noto+Sans+KR:wght@300;400;500;700;900&display=swap');
    
    html, body, [class*="css"], .stMarkdown, .stButton, .stSlider, .stSelectbox {
        font-family: 'Noto Sans KR', -apple-system, BlinkMacSystemFont, sans-serif !important;
    }
    
    /* 카드 스타일 */
    .metric-card {
        background-color: #FFFFFF;
        border-radius: 12px;
        padding: 18px 20px;
        border: 1px solid #E2E8F0;
        box-shadow: 0 1px 3px 0 rgba(0, 0, 0, 0.05);
        margin-bottom: 12px;
    }
    
    .metric-card-title {
        font-size: 13px;
        color: #64748B;
        font-weight: 500;
        margin-bottom: 6px;
    }
    
    .metric-card-value {
        font-size: 24px;
        font-weight: 700;
        color: #0F172A;
    }
    
    .metric-card-delta-pos {
        font-size: 12px;
        font-weight: 600;
        color: #10B981;
    }
    
    .metric-card-delta-neg {
        font-size: 12px;
        font-weight: 600;
        color: #EF4444;
    }
    
    /* 알림 배너 */
    .edu-banner {
        background: linear-gradient(90deg, #FEF3C7 0%, #FDE68A 100%);
        border-left: 5px solid #F59E0B;
        padding: 14px 18px;
        border-radius: 8px;
        margin-bottom: 20px;
        color: #92400E;
        font-size: 14px;
        font-weight: 500;
    }
    
    /* 상태 뱃지 */
    .status-badge-good {
        background-color: #DEF7EC;
        color: #03543F;
        font-size: 16px;
        font-weight: 700;
        padding: 8px 16px;
        border-radius: 20px;
        display: inline-block;
        border: 1px solid #BCF0DA;
    }
    
    .status-badge-degraded {
        background-color: #FDE8E8;
        color: #9B1C1C;
        font-size: 16px;
        font-weight: 700;
        padding: 8px 16px;
        border-radius: 20px;
        display: inline-block;
        border: 1px solid #F8B4B4;
    }
</style>
""", unsafe_allow_html=True)

# -------------------------------------------------------------
# 2. 데이터 및 모델 로드
# -------------------------------------------------------------
df_battery = load_battery_data()
model = load_classifier_model()
stats = get_summary_statistics(df_battery)

# -------------------------------------------------------------
# 3. 상단 헤더 및 SOH 85% 교육용 기준 안내
# -------------------------------------------------------------
st.title("🔋 배터리 수명 시뮬레이터 & AI 건강 진단소")
st.caption("NASA B0005 배터리 노화 실측 데이터와 머신러닝(Random Forest) 기반 인터랙티브 분석 플랫폼")

st.markdown("""
<div class="edu-banner">
    📢 <b>[필수 안내]</b> 본 서비스에서 제공하는 <b>SOH 85% 판정 기준</b>은 데이터 분석 실습 및 학습을 위해 설정된 <b>교육용 기준</b>입니다. 
    (실제 자동차 및 산업 표준의 배터리 수명 종료 EOL 기준은 통상 70~80% 수준입니다.)
</div>
""", unsafe_allow_html=True)

# -------------------------------------------------------------
# 4. 사이드바: What-if 시뮬레이터 조작 패널
# -------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ What-if 시뮬레이터")
    st.markdown("가상 운행 조건을 설정하여 배터리 수명을 실시간 예측해보세요.")

    # 프리셋 시나리오 선택
    preset_choice = st.selectbox(
        "⚡ 시나리오 프리셋 선택",
        options=["직접 입력", "🚗 신차 출고 상태 (Cycle #5)", "🚙 일반 운행 80사이클 (Cycle #80)", "🔥 고온 급속충전 가혹조건 (Cycle #130)", "🛑 수명 한계 도달 (Cycle #165)"]
    )

    # 기본값 설정
    if preset_choice == "🚗 신차 출고 상태 (Cycle #5)":
        default_cycle = 5
        default_temp = 25.4
        default_chg = 3820.0
        default_dis = 3340.0
        default_cap = 1.845
    elif preset_choice == "🚙 일반 운행 80사이클 (Cycle #80)":
        default_cycle = 80
        default_temp = 29.8
        default_chg = 3980.0
        default_dis = 2850.0
        default_cap = 1.580
    elif preset_choice == "🔥 고온 급속충전 가혹조건 (Cycle #130)":
        default_cycle = 130
        default_temp = 38.5
        default_chg = 4320.0
        default_dis = 2490.0
        default_cap = 1.410
    elif preset_choice == "🛑 수명 한계 도달 (Cycle #165)":
        default_cycle = 165
        default_temp = 41.2
        default_chg = 4580.0
        default_dis = 2280.0
        default_cap = 1.290
    else:
        default_cycle = 60
        default_temp = 28.5
        default_chg = 3920.0
        default_dis = 2950.0
        default_cap = 1.650

    st.divider()

    # What-if 인터랙티브 슬라이더
    sim_cycle = st.slider("🔄 충방전 사이클 (Cycle)", min_value=1, max_value=168, value=default_cycle, step=1, help="배터리의 총 누적 충방전 횟수")
    sim_temp = st.slider("🌡️ 최고 충전 온도 (°C)", min_value=20.0, max_value=45.0, value=float(default_temp), step=0.1, help="충전 중 도달한 최고 온도")
    sim_capacity = st.slider("🔋 방전 용량 (Ah)", min_value=1.10, max_value=1.90, value=float(default_cap), step=0.005, help="현재 측정된 방전 용량 (초기 공칭값: 1.856 Ah)")
    sim_charge_dur = st.slider("⏱️ 충전 소요 시간 (s)", min_value=3000, max_value=5500, value=int(default_chg), step=20, help="완충까지 걸린 시간 (CV 구간 포함)")
    sim_discharge_dur = st.slider("⚡ 방전 소요 시간 (s)", min_value=1800, max_value=3600, value=int(default_dis), step=20, help="기준 부하 방전 완료 시간")

    st.markdown("---")
    st.markdown("💡 **Tip**: 슬라이더를 움직이면 상단 AI 진단 및 시각화 차트가 즉시 연동되어 갱신됩니다.")

# 실시간 What-if 추론 수행
sim_result = predict_battery_soh(
    cycle=sim_cycle,
    max_temp=sim_temp,
    charge_duration=sim_charge_dur,
    discharge_duration=sim_discharge_dur,
    capacity=sim_capacity,
    model=model
)

# -------------------------------------------------------------
# 5. 메인 영역 4대 탭 구성
# -------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🩺 AI 실시간 배터리 진단",
    "🔍 특정 Cycle 정밀 탐색",
    "⚖️ 초기 vs 후기 Cycle 비교",
    "📈 Feature 변화 & 퇴화 추이",
    "🌐 배포 URL 및 가이드"
])

# =============================================================
# TAB 1: AI 실시간 배터리 진단소
# =============================================================
with tab1:
    st.subheader("AI 머신러닝 배터리 SOH 상태 진단")
    st.markdown("사용자가 사이드바에서 설정한 조건에 따른 머신러닝 예측 결과와 신뢰도 분석입니다.")

    # 상단 요약 카드 3열
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-card-title">🤖 AI 모델 진단 결과</div>
            <div class="metric-card-value" style="color:{sim_result['status_color']};">
                {sim_result['status_badge']}
            </div>
            <div style="font-size:13px; color:#64748B; margin-top:4px;">{sim_result['status_label']}</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-card-title">📊 추정 SOH (State of Health)</div>
            <div class="metric-card-value">{sim_result['estimated_soh']:.2f}%</div>
            <div class="{'metric-card-delta-pos' if sim_result['estimated_soh'] >= 85.0 else 'metric-card-delta-neg'}">
                {'✅ 교육용 기준(85%) 충족' if sim_result['estimated_soh'] >= 85.0 else '⚠️ 교육용 기준(85%) 미달'}
            </div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-card-title">🎯 모델 정상 판정 신뢰도</div>
            <div class="metric-card-value">{sim_result['prob_good']:.1f}%</div>
            <div style="font-size:13px; color:#64748B; margin-top:4px;">열화 주의 확률: {sim_result['prob_degraded']:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)

    # 차트 2열 배치: 게이지 차트 & 피처 중요도
    c_left, c_right = st.columns([1.1, 1.2])
    with c_left:
        gauge_fig = create_soh_gauge_chart(
            prob_good=sim_result["prob_good"],
            estimated_soh=sim_result["estimated_soh"],
            status_label=sim_result["status_label"]
        )
        st.plotly_chart(gauge_fig, use_container_width=True)

    with c_right:
        df_imp = get_feature_importances(model)
        imp_fig = create_feature_importance_chart(df_imp)
        st.plotly_chart(imp_fig, use_container_width=True)

    # 맞춤형 배터리 관리 권고사항
    st.markdown("### 💡 AI 맞춤형 배터리 케어 가이드")
    for rec in sim_result["recommendations"]:
        st.markdown(f"- {rec}")

# =============================================================
# TAB 2: 특정 Cycle 정밀 탐색 (사용자 추가 요청 항목 1)
# =============================================================
with tab2:
    st.subheader("🔍 특정 Cycle 데이터 정밀 탐색기")
    st.markdown("NASA B0005 실험의 168개 사이클 중 원하는 사이클을 지정하여 물리적 측정값과 AI 판정을 확인합니다.")

    select_cycle_num = st.slider("조회할 사이클 번호를 선택하세요:", min_value=1, max_value=168, value=45, step=1, key="target_cycle_slider")
    rec = get_cycle_record(df_battery, select_cycle_num)

    if rec:
        col_m1, col_m2, col_m3, col_m4, col_m5 = st.columns(5)
        with col_m1:
            st.metric("방전 용량", f"{rec['capacity']:.4f} Ah", f"{((rec['capacity'] - 1.856) / 1.856 * 100):.1f}%")
        with col_m2:
            st.metric("건강 상태 (SOH)", f"{rec['soh']:.2f}%", "기준 85%" if rec['soh']>=85 else "-주의-")
        with col_m3:
            st.metric("최고 충전 온도", f"{rec['max_temp']:.2f} °C", f"{rec['max_temp'] - 25.0:+.1f}°C")
        with col_m4:
            st.metric("내부 저항", f"{rec['internal_resistance']*1000:.1f} mΩ")
        with col_m5:
            st.metric("충전 소요 시간", f"{rec['charge_duration']:.0f} 초")

        # 해당 사이클에 대한 AI 모델 단독 판정
        rec_eval = predict_battery_soh(
            cycle=int(rec["cycle"]),
            max_temp=float(rec["max_temp"]),
            charge_duration=float(rec["charge_duration"]),
            discharge_duration=float(rec["discharge_duration"]),
            capacity=float(rec["capacity"]),
            model=model
        )

        st.info(f"**Cycle #{select_cycle_num} 진단 리포트**: {rec_eval['status_badge']} (정상 판정 신뢰도: {rec_eval['prob_good']}%) - {rec_eval['summary_msg']}")

    # 사이클 퇴화 곡선 상의 위치 하이라이트
    st.markdown("#### 📍 사이클 노화 곡선 내 Cycle #{0} 위치".format(select_cycle_num))
    deg_fig = create_cycle_degradation_chart(
        df_battery,
        current_cycle=select_cycle_num,
        current_capacity=rec["capacity"] if rec else None,
        current_soh=rec["soh"] if rec else None
    )
    st.plotly_chart(deg_fig, use_container_width=True)

# =============================================================
# TAB 3: 초기 vs 후기 Cycle 비교 (사용자 추가 요청 항목 2)
# =============================================================
with tab3:
    st.subheader("⚖️ 초기 vs 후기 사이클 물리 지표 비교")
    st.markdown("신차/신품 상태의 초기 사이클과 열화가 진행된 후기 사이클의 파라미터 변화량(Delta)을 대조 분석합니다.")

    # 사이클 선택기
    col_sel1, col_sel2 = st.columns(2)
    with col_sel1:
        cycle_a_num = st.selectbox("📌 비교 기준 사이클 (초기/정상 권장):", options=list(range(1, 169)), index=4)
    with col_sel2:
        cycle_b_num = st.selectbox("📌 비교 대상 사이클 (후기/열화 권장):", options=list(range(1, 169)), index=149)

    cmp_data = compare_two_cycles(df_battery, cycle_a_num, cycle_b_num)

    if cmp_data:
        ca = cmp_data["cycle_a"]
        cb = cmp_data["cycle_b"]
        delta = cmp_data["delta"]

        # 지표별 델타 카드 4개
        d1, d2, d3, d4 = st.columns(4)
        with d1:
            st.metric(
                label="🔋 방전 용량 변화",
                value=f"{cb['capacity']:.3f} Ah",
                delta=f"{delta['capacity']['diff']:+.3f} Ah ({delta['capacity']['pct']:+.1f}%)"
            )
        with d2:
            st.metric(
                label="📊 SOH 변화",
                value=f"{cb['soh']:.1f} %",
                delta=f"{delta['soh']['diff']:+.1f}%p ({delta['soh']['pct']:+.1f}%)"
            )
        with d3:
            st.metric(
                label="🌡️ 최고 온도 상승량",
                value=f"{cb['max_temp']:.1f} °C",
                delta=f"{delta['max_temp']['diff']:+.1f} °C ({delta['max_temp']['pct']:+.1f}%)",
                delta_color="inverse"
            )
        with d4:
            st.metric(
                label="⚡ 내부 저항 증가량",
                value=f"{cb['internal_resistance']*1000:.1f} mΩ",
                delta=f"{(cb['internal_resistance'] - ca['internal_resistance'])*1000:+.1f} mΩ",
                delta_color="inverse"
            )

        # 비교 차트
        cmp_fig = create_early_vs_late_comparison_chart(ca, cb, cycle_a_num, cycle_b_num)
        st.plotly_chart(cmp_fig, use_container_width=True)

        # 엔지니어링 분석 코멘트
        st.markdown("#### 🔬 전지화학적 열화 요인 분석 코멘트")
        st.markdown(f"""
        - **용량 손실**: Cycle #{cycle_a_num} 대비 Cycle #{cycle_b_num}에서 방전 용량이 **{abs(delta['capacity']['pct']):.1f}% 감소**했습니다. 이는 양극 활물질의 구조 붕괴 및 음극 SEI 피막 지속 형성에 따른 활성 리튬 이온 손실(Loss of Lithium Inventory, LLI) 때문입니다.
        - **발열 증가**: 충전 최고 온도가 **{delta['max_temp']['diff']:+.1f}°C** 상승했습니다. 이는 전극 계면 저항 증가로 인해 줄 발열(\(Q = I^2 R t\))이 심화되었음을 보여줍니다.
        """)

# =============================================================
# TAB 4: Feature 변화 & 퇴화 추이 (사용자 추가 요청 항목 3)
# =============================================================
with tab4:
    st.subheader("📈 복합 Feature 시계열 변화 및 상관관계 분석")
    st.markdown("전체 사이클에 걸친 주요 물리량(용량, 온도, 충전시간, 내부저항)의 동시 변화 추세를 탐색합니다.")

    # 4분할 시계열 차트
    multi_fig = create_multi_feature_timeseries_chart(df_battery)
    st.plotly_chart(multi_fig, use_container_width=True)

    # 피처 간 상관계수 히트맵
    st.markdown("---")
    c_heat1, c_heat2 = st.columns([1.2, 1.0])
    with c_heat1:
        heat_fig = create_correlation_heatmap(df_battery)
        st.plotly_chart(heat_fig, use_container_width=True)
    with c_heat2:
        st.markdown("#### 📌 피처 간 상관관계 핵심 인사이트")
        st.markdown("""
        1. **사이클(Cycle)과 용량(Capacity)**: 강한 **음의 상관관계**를 가지며, 사이클이 누적될수록 가속 열화가 진행됩니다.
        2. **최고 온도(Max Temp)와 내부 저항(Resistance)**: 강한 **양의 상관관계**를 보입니다. 저항 증가가 충전 중 발열의 주원인임을 입증합니다.
        3. **SOH와 방전시간**: 방전 가능 시간은 가용 잔존 용량과 정확히 비례하여 축소됩니다.
        """)

    # 원본 데이터 테이블 및 CSV 다운로드
    st.markdown("---")
    st.markdown("#### 📑 `battery_cycle_features.csv` 데이터셋 원본 탐색")
    st.dataframe(df_battery, use_container_width=True, height=240)
    
    csv_data = df_battery.to_csv(index=False).encode('utf-8-sig')
    st.download_button(
        label="📥 battery_cycle_features.csv 다운로드",
        data=csv_data,
        file_name="battery_cycle_features.csv",
        mime="text/csv"
    )

# =============================================================
# TAB 5: 최종 배포 URL 및 프로젝트 안내
# =============================================================
with tab5:
    st.subheader("🌐 웹서비스 최종 배포 안내")
    st.markdown("""
    본 웹서비스는 **Streamlit Community Cloud**를 통해 즉시 무료로 퍼블릭 배포할 수 있도록 완벽히 패키징되어 있습니다.
    
    ### 🚀 Streamlit Cloud 1-Click 배포 순서
    1. **GitHub 저장소 생성 및 푸시**: 본 프로젝트 디렉토리의 파일들을 GitHub 레포지토리에 커밋 & 푸시합니다.
    2. **[share.streamlit.io](https://share.streamlit.io) 접속**: GitHub 계정으로 로그인합니다.
    3. **New App 클릭**:
       - **Repository**: 사용자의 GitHub 저장소 선택
       - **Branch**: `main`
       - **Main file path**: `app.py`
    4. **Deploy 버튼 클릭**: 1분 이내에 고유한 퍼블릭 URL이 발급됩니다.

    ### 🔗 최종 배포 URL 예시
    ```
    https://battery-soh-doctor.streamlit.app
    ```
    
    ---
    ### 📂 프로젝트 구성 파일 요약
    - `app.py`: 메인 Streamlit 대시보드 및 What-if 인터랙션
    - `data/battery_cycle_features.csv`: NASA B0005 사이클 피처 데이터셋
    - `models/battery_soh_classifier.pkl`: 사전 학습된 Random Forest SOH 분류 파이프라인
    - `train_model.py`: 모델 학습 및 데이터 재생성 스크립트
    - `requirements.txt`: Streamlit Cloud 구동을 위한 패키지 목록
    - `src/`: 데이터 로더, 모델 추론, Plotly 시각화 모듈
    """)

# Vercel WSGI / Serverless 호환 핸들러
def _wsgi_handler(environ, start_response):
    status = '200 OK'
    response_headers = [('Content-type', 'text/html; charset=utf-8')]
    start_response(status, response_headers)
    try:
        with open("index.html", "r", encoding="utf-8") as f:
            return [f.read().encode('utf-8')]
    except Exception:
        return [b"Battery SOH Doctor Service"]

app = _wsgi_handler
application = _wsgi_handler
handler = _wsgi_handler

