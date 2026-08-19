import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px
import pandas as pd
import numpy as np

# Noto Sans KR 폰트 전역 스타일
FONT_FAMILY = "Noto Sans KR, -apple-system, BlinkMacSystemFont, Segoe UI, Roboto, sans-serif"

def create_soh_gauge_chart(prob_good: float, estimated_soh: float, status_label: str) -> go.Figure:
    """SOH 진단 신뢰도 및 상태를 보여주는 반원형 게이지 차트"""
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=prob_good,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': f"<b>AI 모델 '정상(Good)' 판정 확률</b><br><span style='font-size:14px;color:#64748B;'>추정 SOH: {estimated_soh:.1f}% ({status_label})</span>", 'font': {'size': 18, 'family': FONT_FAMILY}},
        delta={'reference': 50, 'increasing': {'color': "#10B981"}, 'decreasing': {'color': "#EF4444"}},
        number={'suffix': "%", 'font': {'size': 36, 'family': FONT_FAMILY}},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#94A3B8"},
            'bar': {'color': "#2563EB", 'thickness': 0.28},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "#E2E8F0",
            'steps': [
                {'range': [0, 50], 'color': 'rgba(239, 68, 68, 0.18)'},
                {'range': [50, 80], 'color': 'rgba(245, 158, 11, 0.18)'},
                {'range': [80, 100], 'color': 'rgba(16, 185, 129, 0.18)'}
            ],
            'threshold': {
                'line': {'color': "#DC2626", 'width': 4},
                'thickness': 0.85,
                'value': 50
            }
        }
    ))

    fig.update_layout(
        height=320,
        margin=dict(l=30, r=30, t=60, b=20),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(family=FONT_FAMILY)
    )
    return fig

def create_cycle_degradation_chart(df: pd.DataFrame, current_cycle: int = None, current_capacity: float = None, current_soh: float = None) -> go.Figure:
    """사이클별 용량 및 SOH 퇴화 곡선 (85% 교육용 기준선 및 시뮬레이션 위치 마커 포함)"""
    fig = go.Figure()

    # SOH 추세선 (기본 데이터)
    fig.add_trace(go.Scatter(
        x=df["cycle"],
        y=df["soh"],
        mode="lines",
        name="실제 배터리 SOH 추세 (%)",
        line=dict(color="#2563EB", width=3),
        hovertemplate="<b>Cycle %{x}</b><br>SOH: %{y:.2f}%<br>용량: %{customdata:.3f} Ah<extra></extra>",
        customdata=df["capacity"]
    ))

    # SOH 85% 교육용 기준선
    fig.add_hline(
        y=85.0,
        line_dash="dash",
        line_color="#DC2626",
        line_width=2,
        annotation_text="💡 SOH 85% (교육용 정상/열화 판정 기준선)",
        annotation_position="bottom right",
        annotation_font=dict(size=12, color="#DC2626", family=FONT_FAMILY)
    )

    # 85% 이상 영역 (Good) / 미만 영역 (Degraded) 배경 하이라이트
    fig.add_hrect(
        y0=85.0, y1=105.0,
        fillcolor="rgba(16, 185, 129, 0.07)",
        layer="below", line_width=0,
        annotation_text="정상 영역 (Good)", annotation_position="top left",
        annotation_font=dict(size=11, color="#059669", family=FONT_FAMILY)
    )
    fig.add_hrect(
        y0=60.0, y1=85.0,
        fillcolor="rgba(239, 68, 68, 0.07)",
        layer="below", line_width=0,
        annotation_text="열화/주의 영역 (Degraded)", annotation_position="bottom left",
        annotation_font=dict(size=11, color="#DC2626", family=FONT_FAMILY)
    )

    # 현재 시뮬레이션 중인 What-if 포인트 마커
    if current_cycle is not None and current_soh is not None:
        marker_color = "#10B981" if current_soh >= 85.0 else "#EF4444"
        fig.add_trace(go.Scatter(
            x=[current_cycle],
            y=[current_soh],
            mode="markers+text",
            name="현재 What-if 시뮬레이션 위치",
            marker=dict(size=16, color=marker_color, symbol="star", line=dict(width=2, color="#FFFFFF")),
            text=[f"📍 내 배터리 ({current_soh:.1f}%)"],
            textposition="top center",
            textfont=dict(size=13, color=marker_color, family=FONT_FAMILY),
            hovertemplate=f"<b>[시뮬레이션 포인트]</b><br>Cycle: {current_cycle}<br>SOH: {current_soh:.2f}%<br>용량: {current_capacity:.3f} Ah<extra></extra>"
        ))

    fig.update_layout(
        title=dict(text="<b>📈 사이클 경과에 따른 배터리 건강상태(SOH) 퇴화 곡선</b>", font=dict(size=16, family=FONT_FAMILY)),
        xaxis=dict(title="사이클 (Cycle)", showgrid=True, gridcolor="#E2E8F0"),
        yaxis=dict(title="SOH (%)", showgrid=True, gridcolor="#E2E8F0", range=[65, 105]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=40, r=40, t=60, b=40),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        height=380,
        font=dict(family=FONT_FAMILY)
    )
    return fig

def create_feature_importance_chart(df_imp: pd.DataFrame) -> go.Figure:
    """머신러닝 모델의 피처 중요도 수평 바 차트"""
    fig = px.bar(
        df_imp,
        x="중요도(%)",
        y="피처",
        orientation='h',
        text="중요도(%)",
        color="중요도(%)",
        color_continuous_scale="Blues"
    )

    fig.update_traces(
        texttemplate='%{text:.1f}%',
        textposition='outside',
        marker_line_color='rgb(8,48,107)',
        marker_line_width=1.5,
        opacity=0.85
    )

    fig.update_layout(
        title=dict(text="<b>🧠 AI 모델이 SOH 판단 시 중요하게 본 물리 변수 (Feature Importance)</b>", font=dict(size=15, family=FONT_FAMILY)),
        xaxis=dict(title="상대적 기여도 (%)", showgrid=True, gridcolor="#E2E8F0"),
        yaxis=dict(title="", autorange="reversed"),
        coloraxis_showscale=False,
        height=280,
        margin=dict(l=30, r=30, t=50, b=30),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(family=FONT_FAMILY)
    )
    return fig

def create_early_vs_late_comparison_chart(cycle_a: dict, cycle_b: dict, num_a: int, num_b: int) -> go.Figure:
    """초기 사이클 vs 후기 사이클의 주요 피처 방사형(Radar) 및 바 비교 차트"""
    categories = ["방전 용량(Ah)", "SOH(%)", "최고온도(°C)", "충전시간(x100s)", "방전시간(x100s)"]

    # 정규화된 시각화를 위한 스케일링
    val_a = [
        cycle_a["capacity"],
        cycle_a["soh"] / 10.0,
        cycle_a["max_temp"],
        cycle_a["charge_duration"] / 100.0,
        cycle_a["discharge_duration"] / 100.0
    ]
    val_b = [
        cycle_b["capacity"],
        cycle_b["soh"] / 10.0,
        cycle_b["max_temp"],
        cycle_b["charge_duration"] / 100.0,
        cycle_b["discharge_duration"] / 100.0
    ]

    fig = go.Figure()

    fig.add_trace(go.Bar(
        name=f"Cycle #{num_a} (초기/기준)",
        x=["방전용량 (Ah)", "최고온도 (°C)", "내부저항 (mΩ)", "충전시간 (s/100)", "방전시간 (s/100)"],
        y=[cycle_a["capacity"], cycle_a["max_temp"], cycle_a["internal_resistance"]*1000, cycle_a["charge_duration"]/100, cycle_a["discharge_duration"]/100],
        marker_color="#3B82F6",
        text=[f"{cycle_a['capacity']:.2f}Ah", f"{cycle_a['max_temp']:.1f}°C", f"{cycle_a['internal_resistance']*1000:.1f}mΩ", f"{cycle_a['charge_duration']:.0f}s", f"{cycle_a['discharge_duration']:.0f}s"],
        textposition="auto"
    ))

    fig.add_trace(go.Bar(
        name=f"Cycle #{num_b} (후기/비교)",
        x=["방전용량 (Ah)", "최고온도 (°C)", "내부저항 (mΩ)", "충전시간 (s/100)", "방전시간 (s/100)"],
        y=[cycle_b["capacity"], cycle_b["max_temp"], cycle_b["internal_resistance"]*1000, cycle_b["charge_duration"]/100, cycle_b["discharge_duration"]/100],
        marker_color="#EF4444" if cycle_b["soh_status"] == 0 else "#10B981",
        text=[f"{cycle_b['capacity']:.2f}Ah", f"{cycle_b['max_temp']:.1f}°C", f"{cycle_b['internal_resistance']*1000:.1f}mΩ", f"{cycle_b['charge_duration']:.0f}s", f"{cycle_b['discharge_duration']:.0f}s"],
        textposition="auto"
    ))

    fig.update_layout(
        barmode='group',
        title=dict(text=f"<b>⚖️ Cycle #{num_a} vs Cycle #{num_b} 물리 지표 정밀 비교</b>", font=dict(size=16, family=FONT_FAMILY)),
        yaxis=dict(title="측정값 (단위 스케일 조정)", showgrid=True, gridcolor="#E2E8F0"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=30, r=30, t=60, b=30),
        height=360,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(family=FONT_FAMILY)
    )
    return fig

def create_multi_feature_timeseries_chart(df: pd.DataFrame) -> go.Figure:
    """사이클 경과에 따른 다중 피처(용량, 온도, 충전시간, 내부저항)의 변화 추세 서브플롯"""
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            "🔋 방전 용량 변화 (Capacity, Ah)",
            "🌡️ 최고 충전 온도 추이 (Max Temp, °C)",
            "⏱️ 충전 소요 시간 (Charge Duration, s)",
            "⚡ 내부 저항 증가율 (Internal Resistance, Ω)"
        ),
        vertical_spacing=0.15,
        horizontal_spacing=0.10
    )

    # 1. Capacity
    fig.add_trace(
        go.Scatter(x=df["cycle"], y=df["capacity"], name="방전 용량(Ah)", line=dict(color="#2563EB", width=2.5)),
        row=1, col=1
    )
    # 2. Max Temp
    fig.add_trace(
        go.Scatter(x=df["cycle"], y=df["max_temp"], name="최고 온도(°C)", line=dict(color="#F97316", width=2.5)),
        row=1, col=2
    )
    # 3. Charge Duration
    fig.add_trace(
        go.Scatter(x=df["cycle"], y=df["charge_duration"], name="충전 시간(s)", line=dict(color="#8B5CF6", width=2.5)),
        row=2, col=1
    )
    # 4. Internal Resistance
    fig.add_trace(
        go.Scatter(x=df["cycle"], y=df["internal_resistance"], name="내부 저항(Ω)", line=dict(color="#EC4899", width=2.5)),
        row=2, col=2
    )

    fig.update_xaxes(title_text="Cycle", showgrid=True, gridcolor="#F1F5F9")
    fig.update_yaxes(showgrid=True, gridcolor="#F1F5F9")

    fig.update_layout(
        title=dict(text="<b>📊 배터리 노화에 따른 4대 핵심 물리 피처 시계열 변화 추이</b>", font=dict(size=16, family=FONT_FAMILY)),
        height=520,
        showlegend=False,
        margin=dict(l=40, r=40, t=70, b=40),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(family=FONT_FAMILY)
    )
    return fig

def create_correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    """피처 간 상관계수 인터랙티브 히트맵"""
    cols = ["cycle", "capacity", "soh", "max_temp", "charge_duration", "discharge_duration", "internal_resistance"]
    col_labels = ["사이클", "용량", "SOH", "최고온도", "충전시간", "방전시간", "내부저항"]
    
    corr = df[cols].corr().round(3)
    
    fig = px.imshow(
        corr.values,
        x=col_labels,
        y=col_labels,
        color_continuous_scale="RdBu_r",
        zmin=-1, zmax=1,
        text_auto=True,
        aspect="auto"
    )

    fig.update_layout(
        title=dict(text="<b>🔍 배터리 열화 피처 간 상관계수 분석 (Correlation Matrix)</b>", font=dict(size=15, family=FONT_FAMILY)),
        height=380,
        margin=dict(l=30, r=30, t=50, b=30),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(family=FONT_FAMILY)
    )
    return fig
