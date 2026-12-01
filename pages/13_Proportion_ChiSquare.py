import dash
from dash import dcc, html, register_page, Input, Output, State
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from scipy import stats
from datetime import datetime
from omt_ui.common import (
    apply_plotly_theme,
    build_offline_html_report,
    component_to_html,
)

register_page(__name__, path='/proportion-test', name='불량률(비율)·카이제곱 검정', title='불량률(모비율) 및 카이제곱 검정')


def _parse_strict_int(val):
    """소수 입력이 조용히 잘리는 문제를 방지하기 위한 엄격한 정수 파서입니다."""
    if val is None or isinstance(val, bool):
        raise ValueError("정수 값이 비어 있습니다.")
    fval = float(val)
    if not np.isfinite(fval) or not fval.is_integer():
        raise ValueError("사건 수(X)와 시행 수(N)는 반드시 정수여야 합니다.")
    return int(fval)


def _newcombe_wilson_diff_ci(x1: int, n1: int, x2: int, n2: int, alpha: float):
    """두 모비율 차이(p1 - p2)의 양측 Newcombe-Wilson 점수 신뢰구간을 계산합니다 (x1=x2=0 안전, [-1, 1] 보장)."""
    z = float(stats.norm.ppf(1.0 - alpha / 2.0))
    z2 = z * z

    def _wilson_bounds(x: int, n: int):
        p = x / float(n)
        denom = 2.0 * (n + z2)
        center = 2.0 * n * p + z2
        half = z * np.sqrt(z2 + 4.0 * n * p * (1.0 - p))
        return max(0.0, (center - half) / denom), min(1.0, (center + half) / denom)

    p1 = x1 / float(n1)
    p2 = x2 / float(n2)
    l1, u1 = _wilson_bounds(x1, n1)
    l2, u2 = _wilson_bounds(x2, n2)

    diff = p1 - p2
    low = max(-1.0, diff - np.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2))
    high = min(1.0, diff + np.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2))
    return float(low), float(high)


layout = html.Div(
    style={'fontFamily': 'Arial, sans-serif', 'maxWidth': '1100px', 'margin': 'auto', 'padding': '20px'},
    children=[
        dcc.Store(id='prop-download-store'),
        dcc.Download(id='prop-download-component'),

        html.H1("🧮 불량률(모비율) 및 카이제곱 검정 (1P / 2P / χ² Test)", style={'textAlign': 'center', 'color': '#333'}),
        html.P(
            "계수형 데이터(합격/불합격, 양품/불량품 건수)의 비율이 목표 기준과 다른지, 또는 두 그룹(라인·자재·조건) 간 불량률에 유의한 차이가 있는지 검정합니다.",
            style={'textAlign': 'center', 'color': '#555', 'marginBottom': '20px'}
        ),

        # 검정 모드 선택 탭
        html.Div([
            html.Label("분석 모드 선택:", style={'fontWeight': 'bold', 'marginRight': '15px', 'fontSize': '16px'}),
            dcc.RadioItems(
                id='prop-mode-radio',
                options=[
                    {'label': ' 👥 2-표본 비율 및 교차표 검정 (2-Proportions / Fisher 정확 검정 / χ² 검정)', 'value': '2p'},
                    {'label': ' 🎯 1-표본 비율 검정 (1-Proportion Test: 단일 그룹 불량률 vs 목표 비율)', 'value': '1p'},
                ],
                value='2p',
                inline=True,
                style={'fontWeight': 'bold', 'fontSize': '15px'}
            )
        ], style={'padding': '14px 20px', 'backgroundColor': '#e7f1ff', 'borderRadius': '8px', 'borderLeft': '5px solid #0056b3', 'marginBottom': '20px'}),

        html.Div([
            html.Button("📋 샘플 데이터 불러오기", id="prop-sample-btn", n_clicks=0,
                        style={'padding': '6px 14px', 'marginRight': '8px', 'borderRadius': '6px', 'border': '1px solid #cbd5e1', 'backgroundColor': '#f8fafc', 'cursor': 'pointer', 'fontWeight': 'bold'}),
            html.Button("🗑️ 초기화", id="prop-clear-btn", n_clicks=0,
                        style={'padding': '6px 14px', 'borderRadius': '6px', 'border': '1px solid #cbd5e1', 'backgroundColor': '#fff', 'cursor': 'pointer'}),
        ], style={'marginBottom': '12px'}),

        # 2-표본 입력 영역
        html.Div(id='prop-2p-inputs', children=[
            html.Div([
                html.Div([
                    html.H5("그룹 1 (예: 기존 공정 / A 라인)", style={'fontWeight': 'bold', 'color': '#1e293b', 'marginBottom': '10px'}),
                    html.Label("그룹 1 이름:", style={'fontWeight': 'bold', 'fontSize': '13px'}),
                    dcc.Input(id='prop-g1-name', type='text', value='기존 공정 (A)', style={'width': '100%', 'padding': '7px', 'marginBottom': '10px', 'borderRadius': '5px', 'border': '1px solid #ccc'}),
                    html.Label("사건(불량) 발생 건수 (X₁):", style={'fontWeight': 'bold', 'fontSize': '13px'}),
                    dcc.Input(id='prop-x1', type='number', value=18, min=0, step=1, style={'width': '100%', 'padding': '7px', 'marginBottom': '10px', 'borderRadius': '5px', 'border': '1px solid #ccc'}),
                    html.Label("전체 검사(시행) 건수 (N₁):", style={'fontWeight': 'bold', 'fontSize': '13px'}),
                    dcc.Input(id='prop-n1', type='number', value=500, min=1, step=1, style={'width': '100%', 'padding': '7px', 'borderRadius': '5px', 'border': '1px solid #ccc'}),
                ], style={'flex': '1', 'padding': '18px', 'backgroundColor': '#f8f9fa', 'borderRadius': '8px', 'border': '1px solid #dee2e6'}),

                html.Div([
                    html.H5("그룹 2 (예: 개선 공정 / B 라인)", style={'fontWeight': 'bold', 'color': '#1e293b', 'marginBottom': '10px'}),
                    html.Label("그룹 2 이름:", style={'fontWeight': 'bold', 'fontSize': '13px'}),
                    dcc.Input(id='prop-g2-name', type='text', value='개선 공정 (B)', style={'width': '100%', 'padding': '7px', 'marginBottom': '10px', 'borderRadius': '5px', 'border': '1px solid #ccc'}),
                    html.Label("사건(불량) 발생 건수 (X₂):", style={'fontWeight': 'bold', 'fontSize': '13px'}),
                    dcc.Input(id='prop-x2', type='number', value=6, min=0, step=1, style={'width': '100%', 'padding': '7px', 'marginBottom': '10px', 'borderRadius': '5px', 'border': '1px solid #ccc'}),
                    html.Label("전체 검사(시행) 건수 (N₂):", style={'fontWeight': 'bold', 'fontSize': '13px'}),
                    dcc.Input(id='prop-n2', type='number', value=500, min=1, step=1, style={'width': '100%', 'padding': '7px', 'borderRadius': '5px', 'border': '1px solid #ccc'}),
                ], style={'flex': '1', 'padding': '18px', 'backgroundColor': '#f8f9fa', 'borderRadius': '8px', 'border': '1px solid #dee2e6'}),
            ], style={'display': 'flex', 'gap': '20px', 'marginBottom': '18px'})
        ]),

        # 1-표본 입력 영역
        html.Div(id='prop-1p-inputs', style={'display': 'none'}, children=[
            html.Div([
                html.Div([
                    html.Label("사건(불량) 발생 건수 (X):", style={'fontWeight': 'bold'}),
                    dcc.Input(id='prop-1p-x', type='number', value=12, min=0, step=1, style={'width': '100%', 'padding': '8px', 'marginTop': '5px', 'borderRadius': '5px', 'border': '1px solid #ccc'})
                ], style={'flex': '1'}),
                html.Div([
                    html.Label("전체 검사(시행) 건수 (N):", style={'fontWeight': 'bold'}),
                    dcc.Input(id='prop-1p-n', type='number', value=400, min=1, step=1, style={'width': '100%', 'padding': '8px', 'marginTop': '5px', 'borderRadius': '5px', 'border': '1px solid #ccc'})
                ], style={'flex': '1'}),
                html.Div([
                    html.Label("목표(귀무가설) 비율 p₀ (0 ~ 1):", style={'fontWeight': 'bold'}),
                    dcc.Input(id='prop-1p-p0', type='number', value=0.015, min=0.0001, max=0.9999, step=0.001, style={'width': '100%', 'padding': '8px', 'marginTop': '5px', 'borderRadius': '5px', 'border': '1px solid #ccc'})
                ], style={'flex': '1'}),
            ], style={'display': 'flex', 'gap': '20px', 'padding': '18px', 'backgroundColor': '#f8f9fa', 'borderRadius': '8px', 'border': '1px solid #dee2e6', 'marginBottom': '18px'})
        ]),

        # 공통 가설 및 유의수준 설정
        html.Div([
            html.Div([
                html.Label("유의 수준 (α):", style={'fontWeight': 'bold', 'display': 'block'}),
                dcc.Slider(id='prop-alpha-slider', min=0.01, max=0.10, step=0.01, value=0.05,
                           marks={val: f'{val:.2f}' for val in [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10]},
                           tooltip={"placement": "bottom", "always_visible": True})
            ], style={'flex': '1', 'marginRight': '25px'}),

            html.Div([
                html.Label("대립 가설 (H₁):", style={'fontWeight': 'bold', 'display': 'block', 'marginBottom': '6px'}),
                dcc.RadioItems(
                    id='prop-alt-radio',
                    options=[
                        {'label': ' 양측 검정: 비율이 서로 다름 (p₁ ≠ p₂ 또는 p ≠ p₀)', 'value': 'two-sided'},
                        {'label': ' 단측 검정(크다): p₁ > p₂ (또는 p > p₀)', 'value': 'greater'},
                        {'label': ' 단측 검정(작다): p₁ < p₂ (또는 p < p₀)', 'value': 'less'},
                    ],
                    value='two-sided',
                    style={'lineHeight': '1.7', 'fontSize': '14px'}
                )
            ], style={'flex': '1.3'})
        ], style={'display': 'flex', 'padding': '16px 20px', 'backgroundColor': '#f8f9fa', 'borderRadius': '8px', 'border': '1px solid #e9ecef', 'marginBottom': '18px'}),

        html.Button(
            "비율 및 카이제곱 검정 실행",
            id='prop-run-btn',
            n_clicks=0,
            style={'width': '100%', 'padding': '12px', 'fontSize': '18px', 'fontWeight': 'bold', 'backgroundColor': '#007BFF', 'color': 'white', 'border': 'none', 'borderRadius': '6px', 'cursor': 'pointer'}
        ),

        dcc.Loading(
            type="circle",
            children=[
                html.Div([
                    html.Button(
                        "📥 비율 검정 리포트 다운로드 (HTML)",
                        id="prop-download-btn",
                        style={'marginTop': '15px', 'marginBottom': '10px', 'padding': '8px 16px', 'backgroundColor': '#198754', 'color': 'white', 'border': 'none', 'borderRadius': '5px', 'cursor': 'pointer', 'fontWeight': 'bold', 'display': 'none'}
                    )
                ]),
                html.Div(id='prop-results-output', style={'marginTop': '15px', 'padding': '20px', 'backgroundColor': '#f9f9f9', 'borderRadius': '8px'}),
                dcc.Graph(id='prop-plot-graph', style={'marginTop': '15px'})
            ]
        )
    ]
)


@dash.callback(
    Output('prop-2p-inputs', 'style'),
    Output('prop-1p-inputs', 'style'),
    Input('prop-mode-radio', 'value')
)
def toggle_prop_mode(mode):
    if mode == '1p':
        return {'display': 'none'}, {'display': 'block'}
    return {'display': 'block'}, {'display': 'none'}


@dash.callback(
    Output('prop-g1-name', 'value'), Output('prop-x1', 'value'), Output('prop-n1', 'value'),
    Output('prop-g2-name', 'value'), Output('prop-x2', 'value'), Output('prop-n2', 'value'),
    Output('prop-1p-x', 'value'), Output('prop-1p-n', 'value'), Output('prop-1p-p0', 'value'),
    Input('prop-sample-btn', 'n_clicks'),
    Input('prop-clear-btn', 'n_clicks'),
    prevent_initial_call=True
)
def fill_prop_sample(_s, _c):
    trig = dash.ctx.triggered_id
    if trig == 'prop-sample-btn':
        return '기존 공정 (A)', 18, 500, '개선 공정 (B)', 6, 500, 12, 400, 0.015
    if trig == 'prop-clear-btn':
        return '그룹 1', 0, 100, '그룹 2', 0, 100, 0, 100, 0.05
    return (dash.no_update,) * 9


@dash.callback(
    Output('prop-plot-graph', 'figure'),
    Output('prop-results-output', 'children'),
    Output('prop-download-store', 'data'),
    Output('prop-download-btn', 'style'),
    Input('prop-run-btn', 'n_clicks'),
    Input('app-theme-store', 'data'),
    State('prop-mode-radio', 'value'),
    State('prop-g1-name', 'value'), State('prop-x1', 'value'), State('prop-n1', 'value'),
    State('prop-g2-name', 'value'), State('prop-x2', 'value'), State('prop-n2', 'value'),
    State('prop-1p-x', 'value'), State('prop-1p-n', 'value'), State('prop-1p-p0', 'value'),
    State('prop-alpha-slider', 'value'),
    State('prop-alt-radio', 'value')
)
def run_proportion_test(n_clicks, theme, mode, g1_name, x1, n1, g2_name, x2, n2, x_1p, n_1p, p0_1p, alpha, alt_mode):
    if not n_clicks:
        empty_fig = go.Figure()
        empty_fig.update_layout(
            title="데이터를 확인하고 '비율 및 카이제곱 검정 실행' 버튼을 클릭하세요.",
            height=160,
            xaxis={'visible': False}, yaxis={'visible': False},
            annotations=[{'text': '기본 예제 데이터가 입력되어 있습니다. 버튼을 눌러 바로 실행해 보세요.', 'xref': 'paper', 'yref': 'paper', 'showarrow': False, 'font': {'size': 15}}]
        )
        apply_plotly_theme(empty_fig, theme)
        return empty_fig, "분석 대기 중... (상단의 '비율 및 카이제곱 검정 실행' 버튼을 클릭하세요)", None, {'display': 'none'}

    alpha_val = float(alpha) if alpha is not None else 0.05
    conf_pct = (1.0 - alpha_val) * 100.0

    def _err_return(msg: str):
        err_fig = go.Figure(layout=dict(height=140, xaxis=dict(visible=False), yaxis=dict(visible=False)))
        apply_plotly_theme(err_fig, theme)
        return err_fig, html.Div(msg, style={'color': 'red', 'fontWeight': 'bold'}), None, {'display': 'none'}

    if mode == '1p':
        try:
            x = _parse_strict_int(x_1p)
            n = _parse_strict_int(n_1p)
            p0 = float(p0_1p)
            if not np.isfinite(p0) or n <= 0 or x < 0 or x > n or not (0.0 < p0 < 1.0):
                raise ValueError("범위 오류")
        except (ValueError, TypeError):
            return _err_return("오류: 사건 수(X)와 시행 수(N)는 정수(0 ≤ X ≤ N, N ≥ 1)여야 하며, 목표 비율은 0 < p₀ < 1 범위여야 합니다.")

        p_hat = x / float(n)
        ppm_hat = p_hat * 1e6
        ppm_0 = p0 * 1e6

        # 정확 이항 검정 및 Clopper-Pearson 신뢰구간 (표: 선택 대립가설 기준 / 그래프: 양측 CI로 시각 일관성 유지)
        bt = stats.binomtest(x, n, p=p0, alternative=alt_mode)
        exact_p = float(bt.pvalue)
        cp_ci = bt.proportion_ci(confidence_level=1.0 - alpha_val, method='exact')
        ci_l, ci_u = float(cp_ci.low), float(cp_ci.high)

        bt_two = stats.binomtest(x, n, p=p0, alternative='two-sided')
        cp_two = bt_two.proportion_ci(confidence_level=1.0 - alpha_val, method='exact')
        plot_ci_l, plot_ci_u = float(cp_two.low), float(cp_two.high)

        # 정규 근사 Z-검정
        se_0 = np.sqrt(p0 * (1.0 - p0) / n)
        z_stat = (p_hat - p0) / se_0 if se_0 > 0 else 0.0
        if alt_mode == 'greater':
            z_p = float(stats.norm.sf(z_stat))
        elif alt_mode == 'less':
            z_p = float(stats.norm.cdf(z_stat))
        else:
            z_p = float(2.0 * stats.norm.sf(abs(z_stat)))

        is_sig = exact_p < alpha_val
        verdict_color = "#dc2626" if is_sig else "#16a34a"
        if alt_mode == 'greater':
            verdict_title = (
                f"🔍 판정 결론: 표본 비율({p_hat*100:.2f}%)이 목표 비율({p0*100:.2f}%)보다 통계적으로 유의하게 큽니다 (단측 Exact P = {exact_p:.4f} < α)."
                if is_sig else
                f"✅ 판정 결론: 표본 비율({p_hat*100:.2f}%)이 목표 비율({p0*100:.2f}%)보다 유의하게 크다고 볼 수 없습니다 (단측 Exact P = {exact_p:.4f} ≥ α)."
            )
            ci_label = f"{conf_pct:.0f}% 단측 하한 (p > p₀)"
        elif alt_mode == 'less':
            verdict_title = (
                f"🔍 판정 결론: 표본 비율({p_hat*100:.2f}%)이 목표 비율({p0*100:.2f}%)보다 통계적으로 유의하게 작습니다 (단측 Exact P = {exact_p:.4f} < α)."
                if is_sig else
                f"✅ 판정 결론: 표본 비율({p_hat*100:.2f}%)이 목표 비율({p0*100:.2f}%)보다 유의하게 작다고 볼 수 없습니다 (단측 Exact P = {exact_p:.4f} ≥ α)."
            )
            ci_label = f"{conf_pct:.0f}% 단측 상한 (p < p₀)"
        else:
            verdict_title = (
                f"🔍 판정 결론: 표본 비율({p_hat*100:.2f}%)이 목표 비율({p0*100:.2f}%)과 통계적으로 유의하게 다릅니다 (양측 Exact P = {exact_p:.4f} < α)."
                if is_sig else
                f"✅ 판정 결론: 표본 비율({p_hat*100:.2f}%)이 목표 비율({p0*100:.2f}%)과 유의한 차이가 없습니다 (양측 Exact P = {exact_p:.4f} ≥ α)."
            )
            ci_label = f"{conf_pct:.0f}% 양측 정확 신뢰구간"

        stats_div = html.Div([
            html.H3("🎯 1-표본 모비율 검정 (1-Proportion Test) 결과", style={'textAlign': 'center', 'color': '#0056b3', 'marginBottom': '20px'}),
            html.Div([
                html.H5(verdict_title, style={'fontWeight': 'bold', 'color': verdict_color, 'marginBottom': '0'})
            ], style={'padding': '16px 20px', 'backgroundColor': '#fff', 'borderLeft': f'5px solid {verdict_color}', 'borderRadius': '6px', 'marginBottom': '20px'}),

            html.H4("1. 기술 통계량 및 정확 신뢰구간 (Clopper-Pearson)", style={'borderBottom': '1px solid #ddd', 'paddingBottom': '5px'}),
            html.Table([
                html.Thead(html.Tr([
                    html.Th("시행 수 (N)"), html.Th("사건 수 (X)"), html.Th("표본 비율 (p̂)"),
                    html.Th("환산 PPM"), html.Th(ci_label),
                    html.Th("정확 이항 P-Value"), html.Th("정규 근사 Z (P-Value)")
                ])),
                html.Tbody([html.Tr([
                    html.Td(f"{n}", style={'textAlign': 'center'}),
                    html.Td(f"{x}", style={'textAlign': 'center', 'fontWeight': 'bold'}),
                    html.Td(f"{p_hat:.5f} ({p_hat*100:.2f}%)", style={'textAlign': 'right', 'fontWeight': 'bold', 'color': '#0056b3'}),
                    html.Td(f"{ppm_hat:,.0f} PPM (목표: {ppm_0:,.0f})", style={'textAlign': 'right'}),
                    html.Td(f"({ci_l:.5f}, {ci_u:.5f})", style={'textAlign': 'center', 'fontWeight': 'bold'}),
                    html.Td(f"{exact_p:.4f}", style={'textAlign': 'right', 'fontWeight': 'bold', 'color': verdict_color}),
                    html.Td(f"Z = {z_stat:.3f} (P = {z_p:.4f})", style={'textAlign': 'right'})
                ])])
            ], className="table table-bordered table-striped", style={'width': '100%'})
        ])

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=[p_hat * 100.0], y=["표본 비율 (p̂)"],
            mode="markers+text",
            text=[f"p̂ = {p_hat*100:.2f}%"],
            textposition="top center",
            marker=dict(size=14, color="#2563eb"),
            error_x=dict(
                type="data", symmetric=False,
                array=[max(0.0, (plot_ci_u - p_hat) * 100.0)],
                arrayminus=[max(0.0, (p_hat - plot_ci_l) * 100.0)],
                thickness=3, width=10, color="#2563eb"
            ),
            name=f"양측 {conf_pct:.0f}% 정확 CI"
        ))
        fig.add_vline(x=p0 * 100.0, line_dash="dash", line_color="#dc2626", line_width=2, annotation_text=f"목표 비율 p₀ = {p0*100:.2f}%")
        if alt_mode == 'greater':
            fig.add_vline(x=ci_l * 100.0, line_dash="dot", line_color="#16a34a", line_width=2, annotation_text=f"단측 하한 = {ci_l*100:.2f}%", annotation_position="bottom right")
        elif alt_mode == 'less':
            fig.add_vline(x=ci_u * 100.0, line_dash="dot", line_color="#16a34a", line_width=2, annotation_text=f"단측 상한 = {ci_u*100:.2f}%", annotation_position="bottom left")
        title_suffix = " (오차막대: 양측 CI, 녹색 점선: 단측 신뢰한계)" if alt_mode != 'two-sided' else ""
        fig.update_layout(
            title=f"1-표본 비율({p_hat*100:.2f}%) 및 {conf_pct:.0f}% 신뢰구간 vs 목표 비율({p0*100:.2f}%){title_suffix}",
            xaxis_title="비율 (%)", height=340
        )

    else:
        # 2-표본 비율 및 교차표 검정
        try:
            x1_i = _parse_strict_int(x1)
            n1_i = _parse_strict_int(n1)
            x2_i = _parse_strict_int(x2)
            n2_i = _parse_strict_int(n2)
            if n1_i <= 0 or n2_i <= 0 or x1_i < 0 or x1_i > n1_i or x2_i < 0 or x2_i > n2_i:
                raise ValueError("범위 오류")
        except (ValueError, TypeError):
            return _err_return("오류: 각 그룹의 사건 수(X)와 시행 수(N)는 정수여야 하며, 0 ≤ X ≤ N, N ≥ 1 조건을 만족해야 합니다.")

        name1 = g1_name.strip() if g1_name and g1_name.strip() else "그룹 1"
        name2 = g2_name.strip() if g2_name and g2_name.strip() else "그룹 2"

        p1 = x1_i / float(n1_i)
        p2 = x2_i / float(n2_i)
        diff_p = p1 - p2

        # 각 그룹 개별 양측 Clopper-Pearson 신뢰구간
        ci1 = stats.binomtest(x1_i, n1_i).proportion_ci(confidence_level=1.0 - alpha_val)
        ci2 = stats.binomtest(x2_i, n2_i).proportion_ci(confidence_level=1.0 - alpha_val)

        # 비율 차이 신뢰구간 (Newcombe-Wilson 점수 구간: [-1, 1] 보장 및 x1=x2=0 비퇴화)
        diff_ci_l, diff_ci_u = _newcombe_wilson_diff_ci(x1_i, n1_i, x2_i, n2_i, alpha_val)

        # 합동 비율 기반 Z-검정 (Pooled Z-test)
        p_pool = (x1_i + x2_i) / float(n1_i + n2_i)
        se_pool = np.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n1_i + 1.0 / n2_i))
        z_stat = diff_p / se_pool if se_pool > 0 else 0.0
        if alt_mode == 'greater':
            z_p = float(stats.norm.sf(z_stat))
        elif alt_mode == 'less':
            z_p = float(stats.norm.cdf(z_stat))
        else:
            z_p = float(2.0 * stats.norm.sf(abs(z_stat)))

        # 2x2 교차표: [[불량1, 양품1], [불량2, 양품2]]
        table_2x2 = np.array([[x1_i, n1_i - x1_i], [x2_i, n2_i - x2_i]])
        odds_ratio, fisher_p = stats.fisher_exact(table_2x2, alternative=alt_mode)
        odds_ratio = float(odds_ratio)
        fisher_p = float(fisher_p)
        try:
            chi2_stat, chi2_p, _, _ = stats.chi2_contingency(table_2x2, correction=False)
            chi2_stat, chi2_p = float(chi2_stat), float(chi2_p)
        except Exception:
            chi2_stat, chi2_p = np.nan, np.nan

        rel_risk = (p1 / p2) if p2 > 0 else np.nan
        is_sig = fisher_p < alpha_val
        verdict_color = "#dc2626" if is_sig else "#16a34a"

        if alt_mode == 'greater':
            verdict_title = (
                f"🔍 판정 결론: '{name1}'({p1*100:.2f}%)의 비율이 '{name2}'({p2*100:.2f}%)보다 통계적으로 유의하게 큽니다 (단측 Fisher P = {fisher_p:.4f}, Z-검정 P = {z_p:.4f})."
                if is_sig else
                f"✅ 판정 결론: '{name1}'({p1*100:.2f}%)의 비율이 '{name2}'({p2*100:.2f}%)보다 유의하게 크다고 볼 수 없습니다 (단측 Fisher P = {fisher_p:.4f}, Z-검정 P = {z_p:.4f})."
            )
        elif alt_mode == 'less':
            verdict_title = (
                f"🔍 판정 결론: '{name1}'({p1*100:.2f}%)의 비율이 '{name2}'({p2*100:.2f}%)보다 통계적으로 유의하게 작습니다 (단측 Fisher P = {fisher_p:.4f}, Z-검정 P = {z_p:.4f})."
                if is_sig else
                f"✅ 판정 결론: '{name1}'({p1*100:.2f}%)의 비율이 '{name2}'({p2*100:.2f}%)보다 유의하게 작다고 볼 수 없습니다 (단측 Fisher P = {fisher_p:.4f}, Z-검정 P = {z_p:.4f})."
            )
        else:
            verdict_title = (
                f"🔍 판정 결론: '{name1}'({p1*100:.2f}%)과 '{name2}'({p2*100:.2f}%) 간 비율에 통계적으로 유의한 차이가 있습니다 (양측 Fisher P = {fisher_p:.4f}, Z-검정 P = {z_p:.4f})."
                if is_sig else
                f"✅ 판정 결론: 두 그룹 간 비율 차이가 통계적으로 유의하지 않습니다 (양측 Fisher P = {fisher_p:.4f}, Z-검정 P = {z_p:.4f})."
            )

        or_str = "∞" if np.isinf(odds_ratio) else (f"{odds_ratio:.3f}" if np.isfinite(odds_ratio) else "-")

        stats_div = html.Div([
            html.H3("👥 2-표본 비율 및 교차표 검정 (2-Proportions & χ² Test) 리포트", style={'textAlign': 'center', 'color': '#0056b3', 'marginBottom': '20px'}),
            html.Div([
                html.H5(verdict_title, style={'fontWeight': 'bold', 'color': verdict_color, 'marginBottom': '0'})
            ], style={'padding': '16px 20px', 'backgroundColor': '#fff', 'borderLeft': f'5px solid {verdict_color}', 'borderRadius': '6px', 'marginBottom': '20px'}),

            html.H4("1. 그룹별 비율 및 PPM 요약", style={'borderBottom': '1px solid #ddd', 'paddingBottom': '5px'}),
            html.Table([
                html.Thead(html.Tr([
                    html.Th("그룹명"), html.Th("시행 수 (N)", style={'textAlign': 'center'}),
                    html.Th("사건/불량 수 (X)", style={'textAlign': 'center'}),
                    html.Th("양품 수 (N - X)", style={'textAlign': 'center'}),
                    html.Th("비율 (p̂)", style={'textAlign': 'right'}),
                    html.Th("환산 PPM", style={'textAlign': 'right'}),
                    html.Th(f"{conf_pct:.0f}% 양측 정확 신뢰구간", style={'textAlign': 'center'})
                ])),
                html.Tbody([
                    html.Tr([
                        html.Td(name1, style={'fontWeight': 'bold'}),
                        html.Td(f"{n1_i}", style={'textAlign': 'center'}),
                        html.Td(f"{x1_i}", style={'textAlign': 'center', 'fontWeight': 'bold', 'color': '#dc2626'}),
                        html.Td(f"{n1_i - x1_i}", style={'textAlign': 'center'}),
                        html.Td(f"{p1:.5f} ({p1*100:.2f}%)", style={'textAlign': 'right', 'fontWeight': 'bold'}),
                        html.Td(f"{p1*1e6:,.0f} PPM", style={'textAlign': 'right'}),
                        html.Td(f"({ci1.low:.5f}, {ci1.high:.5f})", style={'textAlign': 'center'})
                    ]),
                    html.Tr([
                        html.Td(name2, style={'fontWeight': 'bold'}),
                        html.Td(f"{n2_i}", style={'textAlign': 'center'}),
                        html.Td(f"{x2_i}", style={'textAlign': 'center', 'fontWeight': 'bold', 'color': '#2563eb'}),
                        html.Td(f"{n2_i - x2_i}", style={'textAlign': 'center'}),
                        html.Td(f"{p2:.5f} ({p2*100:.2f}%)", style={'textAlign': 'right', 'fontWeight': 'bold'}),
                        html.Td(f"{p2*1e6:,.0f} PPM", style={'textAlign': 'right'}),
                        html.Td(f"({ci2.low:.5f}, {ci2.high:.5f})", style={'textAlign': 'center'})
                    ])
                ])
            ], className="table table-bordered table-striped", style={'width': '100%', 'marginBottom': '20px'}),

            html.H4("2. 비율 차이 추정 및 검정 결과 (Z-Test / Fisher's Exact / Chi-Square)", style={'borderBottom': '1px solid #ddd', 'paddingBottom': '5px'}),
            html.Table([
                html.Thead(html.Tr([
                    html.Th("비교 및 검정 항목"),
                    html.Th("추정값 / 통계량", style={'textAlign': 'right'}),
                    html.Th("P-Value / 신뢰구간", style={'textAlign': 'right'}),
                    html.Th("비고 및 해석")
                ])),
                html.Tbody([
                    html.Tr([
                        html.Td("비율 차이 (p̂₁ - p̂₂)", style={'fontWeight': 'bold'}),
                        html.Td(f"{diff_p:+.5f} ({diff_p*100:+.2f}%p)", style={'textAlign': 'right', 'fontWeight': 'bold'}),
                        html.Td(f"양측 {conf_pct:.0f}% Newcombe-Wilson CI: ({diff_ci_l:+.5f}, {diff_ci_u:+.5f})", style={'textAlign': 'right'}),
                        html.Td(f"PPM 차이: {diff_p*1e6:+,.0f} PPM (극소 건수·0건에서도 [-1, 1] 안전 구간)")
                    ]),
                    html.Tr([
                        html.Td("합동 2-비율 Z-검정 (Pooled Z)", style={'fontWeight': 'bold'}),
                        html.Td(f"Z = {z_stat:.3f}", style={'textAlign': 'right'}),
                        html.Td(f"P = {z_p:.4f}", style={'textAlign': 'right', 'fontWeight': 'bold', 'color': verdict_color}),
                        html.Td("대표본 정규 근사 기준 모비율 차이 검정")
                    ]),
                    html.Tr([
                        html.Td("Fisher의 정확 검정 (Fisher's Exact)", style={'fontWeight': 'bold'}),
                        html.Td(f"오즈비(OR) = {or_str}", style={'textAlign': 'right'}),
                        html.Td(f"P = {fisher_p:.4f}", style={'textAlign': 'right', 'fontWeight': 'bold', 'color': verdict_color}),
                        html.Td(f"불량 건수가 적을 때도 정확한 확률 제공 (상대위험도 RR = {rel_risk:.3f})" if not np.isnan(rel_risk) else "불량 건수가 적을 때도 정확한 확률 제공")
                    ]),
                    html.Tr([
                        html.Td("Pearson 카이제곱 검정 (χ², DF=1)", style={'fontWeight': 'bold'}),
                        html.Td(f"χ² = {chi2_stat:.3f}" if not np.isnan(chi2_stat) else "-", style={'textAlign': 'right'}),
                        html.Td(f"P = {chi2_p:.4f}" if not np.isnan(chi2_p) else "-", style={'textAlign': 'right', 'fontWeight': 'bold'}),
                        html.Td("2×2 교차표 독립성 검정 (양측 기준 참고치)")
                    ]),
                ])
            ], className="table table-bordered", style={'width': '100%'})
        ])

        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=(f"그룹별 비율(%) 및 양측 {conf_pct:.0f}% 신뢰구간 비교", "그룹별 사건(불량) vs 정상 비율 막대 그래프"),
            horizontal_spacing=0.14
        )
        fig.add_trace(
            go.Scatter(
                x=[p1 * 100.0, p2 * 100.0],
                y=[name1, name2],
                mode="markers+text",
                text=[f"{p1*100:.2f}% ({p1*1e6:,.0f} PPM)", f"{p2*100:.2f}% ({p2*1e6:,.0f} PPM)"],
                textposition="top center",
                marker=dict(size=13, color=['#dc2626', '#2563eb']),
                error_x=dict(
                    type='data', symmetric=False,
                    array=[max(0.0, (ci1.high - p1) * 100.0), max(0.0, (ci2.high - p2) * 100.0)],
                    arrayminus=[max(0.0, (p1 - ci1.low) * 100.0), max(0.0, (p2 - ci2.low) * 100.0)],
                    thickness=2.5, width=9
                ),
                name="비율 신뢰구간"
            ),
            row=1, col=1
        )
        fig.add_trace(
            go.Bar(x=[name1, name2], y=[p1 * 100.0, p2 * 100.0], text=[f"{x1_i}/{n1_i} ({p1*100:.2f}%)", f"{x2_i}/{n2_i} ({p2*100:.2f}%)"],
                   textposition="auto", marker_color=['#ef4444', '#3b82f6'], name="사건(불량) 비율 (%)"),
            row=1, col=2
        )
        fig.update_xaxes(title_text="비율 (%)", row=1, col=1)
        fig.update_yaxes(autorange="reversed", row=1, col=1)
        fig.update_yaxes(title_text="사건(불량) 비율 (%)", row=1, col=2)
        fig.update_layout(height=420, showlegend=False, margin=dict(l=40, r=40, t=60, b=40))

    report_fig = go.Figure(fig)
    apply_plotly_theme(report_fig, "light")
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    inner_html = f'<p style="color:#64748b; font-size:13px;">생성 일시: {now_str}</p>' + component_to_html(stats_div)
    report_html = build_offline_html_report("불량률(모비율) 및 카이제곱 검정 리포트", inner_html, report_fig)

    apply_plotly_theme(fig, theme)

    dl_style = {'marginTop': '15px', 'marginBottom': '10px', 'padding': '8px 16px', 'backgroundColor': '#198754', 'color': 'white', 'border': 'none', 'borderRadius': '5px', 'cursor': 'pointer', 'fontWeight': 'bold', 'display': 'inline-block'}
    return fig, stats_div, report_html, dl_style


@dash.callback(
    Output('prop-download-component', 'data'),
    Input('prop-download-btn', 'n_clicks'),
    State('prop-download-store', 'data'),
    prevent_initial_call=True
)
def download_prop_report(n_clicks, html_content):
    if not n_clicks or not html_content:
        return dash.no_update
    return dict(content=html_content, filename="proportion_chisquare_report.html")
