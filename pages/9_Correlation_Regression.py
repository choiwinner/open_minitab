import dash
from dash import dcc, html, register_page
from dash.dependencies import Input, Output, State
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import math
import numpy as np
import pandas as pd
from scipy import stats

from omt_ui.common import (
    apply_plotly_theme,
    build_offline_html_report,
    component_to_html,
    parse_numeric_text,
    render_html_to_png_bytes,
)

register_page(__name__, path='/regression', name='상관 · 회귀 분석', title='상관·회귀 분석 (Correlation & Regression)')


def _fit_polynomial_ols_qr(x: np.ndarray, y: np.ndarray, deg: int):
    """
    X를 표준화(z = (x - mean) / sd)한 뒤 QR 분해로 다항 회귀를 수치 안정적으로 적합하고,
    이항정리 선형변환 행렬로 원 단위 계수(beta)와 공분산 행렬을 정밀 복원합니다.
    """
    x_mean = float(np.mean(x))
    x_sd = float(np.std(x, ddof=0))
    if x_sd <= 1e-12:
        raise ValueError("독립변수 X의 모든 값이 동일하여 회귀 분석을 수행할 수 없습니다.")

    z = (x - x_mean) / x_sd
    Z_mat = np.column_stack([z ** p for p in range(deg + 1)])
    Q, R = np.linalg.qr(Z_mat, mode='reduced')
    try:
        R_inv = np.linalg.inv(R)
    except np.linalg.LinAlgError:
        R_inv = np.linalg.pinv(R)

    z_beta = R_inv @ (Q.T @ y)
    ztz_inv = R_inv @ R_inv.T
    y_hat = Z_mat @ z_beta
    hat_diag = np.sum(Q ** 2, axis=1)

    # z^k = ((x - mu)/sd)^k = sum_{j=0}^k comb(k, j) * (-mu)^(k-j) / sd^k * x^j
    # beta_x[j] = sum_{k=j}^deg T[j, k] * z_beta[k]
    T = np.zeros((deg + 1, deg + 1), dtype=float)
    for k in range(deg + 1):
        scale_k = x_sd ** k
        for j in range(k + 1):
            T[j, k] = math.comb(k, j) * ((-x_mean) ** (k - j)) / scale_k

    beta_x = T @ z_beta
    xtx_inv_equiv = T @ ztz_inv @ T.T
    return {
        "x_mean": x_mean,
        "x_sd": x_sd,
        "z_beta": z_beta,
        "ztz_inv": ztz_inv,
        "beta": beta_x,
        "xtx_inv": xtx_inv_equiv,
        "y_hat": y_hat,
        "hat_diag": hat_diag,
    }


# 기본 예제 데이터 (공정 온도 X에 따른 증착 두께 Y)
DEFAULT_X_DATA = "150\n155\n160\n165\n170\n175\n180\n185\n190\n195\n200\n205\n210\n215\n220"
DEFAULT_Y_DATA = "82.4\n85.1\n88.9\n91.2\n94.8\n97.5\n100.2\n103.6\n106.1\n109.4\n112.0\n115.3\n118.1\n120.8\n124.2"

layout = html.Div(
    style={'fontFamily': 'Arial, sans-serif', 'maxWidth': '1000px', 'margin': 'auto', 'padding': '20px'},
    children=[
        dcc.Store(id='reg-download-store'),
        dcc.Download(id='reg-download-component'),

        html.H1("상관 · 회귀 분석 (Correlation & Fitted Line Regression)", style={'textAlign': 'center', 'color': '#333'}),
        html.P(
            "두 연속형 변수(X, Y) 간의 상관계수(Pearson / Spearman)를 구하고, 회귀 방정식과 신뢰구간(CI)·예측구간(PI) 및 잔차 진단을 수행합니다. "
            "엑셀에서 X 열과 Y 열을 각각 복사해 붙여넣으세요.",
            style={'textAlign': 'center', 'color': '#555', 'marginBottom': '25px'}
        ),

        # 1. X, Y 데이터 입력 영역
        html.Div([
            html.Div([
                html.Label("독립변수 (X, 원인/입력 인자) 이름 및 데이터:", style={'fontWeight': 'bold', 'marginBottom': '5px', 'display': 'block'}),
                dcc.Input(
                    id='reg-x-name', type='text', value='공정 온도 (°C)',
                    style={'width': '100%', 'padding': '6px 10px', 'marginBottom': '6px', 'fontWeight': 'bold', 'borderRadius': '5px', 'border': '1px solid #bbb'}
                ),
                dcc.Textarea(
                    id='reg-x-data', value=DEFAULT_X_DATA,
                    placeholder="한 줄에 숫자 하나씩 입력",
                    style={'width': '100%', 'height': '170px', 'fontSize': '15px', 'borderRadius': '5px', 'border': '1px solid #ccc'}
                )
            ], style={'flex': '1', 'marginRight': '10px'}),

            html.Div([
                html.Label("종속변수 (Y, 결과/품질 특성) 이름 및 데이터:", style={'fontWeight': 'bold', 'marginBottom': '5px', 'display': 'block'}),
                dcc.Input(
                    id='reg-y-name', type='text', value='박막 두께 (nm)',
                    style={'width': '100%', 'padding': '6px 10px', 'marginBottom': '6px', 'fontWeight': 'bold', 'borderRadius': '5px', 'border': '1px solid #bbb'}
                ),
                dcc.Textarea(
                    id='reg-y-data', value=DEFAULT_Y_DATA,
                    placeholder="X와 같은 행 순서로 숫자 입력",
                    style={'width': '100%', 'height': '170px', 'fontSize': '15px', 'borderRadius': '5px', 'border': '1px solid #ccc'}
                )
            ], style={'flex': '1', 'marginLeft': '10px'})
        ], style={'display': 'flex', 'marginBottom': '20px'}),

        # 2. 모형 및 예측 옵션 영역
        html.Div([
            html.Div([
                html.Label("회귀 모형 차수 (Polynomial Degree):", style={'fontWeight': 'bold', 'display': 'block', 'marginBottom': '6px'}),
                dcc.RadioItems(
                    id='reg-degree-radio',
                    options=[
                        {'label': ' 1차 선형 회귀 (Linear: Y = b0 + b1·X)', 'value': 1},
                        {'label': ' 2차 다항 회귀 (Quadratic: Y = b0 + b1·X + b2·X²)', 'value': 2},
                        {'label': ' 3차 다항 회귀 (Cubic: Y = b0 + b1·X + b2·X² + b3·X³)', 'value': 3}
                    ],
                    value=1,
                    labelStyle={'display': 'block', 'marginBottom': '4px', 'cursor': 'pointer'}
                )
            ], style={'width': '48%', 'display': 'inline-block', 'marginRight': '4%', 'verticalAlign': 'top'}),

            html.Div([
                html.Label("유의 수준 (α):", style={'fontWeight': 'bold'}),
                dcc.Slider(
                    id='reg-alpha-slider',
                    min=0.01, max=0.10, step=0.01, value=0.05,
                    marks={val: f'{val:.2f}' for val in [0.01, 0.03, 0.05, 0.07, 0.10]},
                    tooltip={"placement": "bottom", "always_visible": True}
                ),
                html.Div([
                    html.Label("예측할 X 값 (선택사항 — 입력 시 예측치 Y 및 CI/PI 산출):", style={'fontWeight': 'bold', 'fontSize': '13px'}),
                    dcc.Input(
                        id='reg-predict-x', type='number', value=188,
                        placeholder="예: 188",
                        style={'width': '100%', 'padding': '6px 10px', 'marginTop': '4px', 'borderRadius': '5px', 'border': '1px solid #ccc'}
                    )
                ], style={'marginTop': '12px'})
            ], style={'width': '48%', 'display': 'inline-block', 'verticalAlign': 'top'})
        ], style={'padding': '15px', 'backgroundColor': '#f8f9fa', 'borderRadius': '8px', 'marginBottom': '15px'}),

        # 3. 분석 실행 버튼
        html.Button(
            '상관 · 회귀 분석 실행',
            id='run-reg-btn',
            n_clicks=0,
            style={
                'width': '100%', 'padding': '12px', 'fontSize': '18px', 'fontWeight': 'bold',
                'backgroundColor': '#007BFF', 'color': 'white', 'border': 'none',
                'borderRadius': '5px', 'cursor': 'pointer'
            }
        ),

        # 4. 결과 출력 영역
        dcc.Loading(
            id="loading-reg",
            type="circle",
            children=[
                html.Div([
                    html.Button("📷 통계 결과 이미지로 다운로드", id="reg-download-btn", style={'display': 'none'})
                ], style={'marginTop': '15px'}),
                html.Div(id='reg-results-output', style={'marginTop': '15px', 'padding': '20px', 'backgroundColor': '#f9f9f9', 'borderRadius': '8px'}),
                dcc.Graph(id='reg-plot-graph', style={'marginTop': '15px'})
            ]
        )
    ]
)


@dash.callback(
    [Output('reg-plot-graph', 'figure'),
     Output('reg-results-output', 'children'),
     Output('reg-download-store', 'data'),
     Output('reg-download-btn', 'style')],
    [Input('run-reg-btn', 'n_clicks'),
     Input('app-theme-store', 'data')],
    [State('reg-x-name', 'value'),
     State('reg-y-name', 'value'),
     State('reg-x-data', 'value'),
     State('reg-y-data', 'value'),
     State('reg-degree-radio', 'value'),
     State('reg-alpha-slider', 'value'),
     State('reg-predict-x', 'value')]
)
def run_regression_analysis(n_clicks, theme_data, x_name, y_name, x_str, y_str, degree, alpha, pred_x):
    theme = str(theme_data or 'light')
    if not n_clicks or not (x_str and y_str):
        empty_fig = go.Figure()
        empty_fig.update_layout(
            title="X, Y 데이터를 입력하고 '상관 · 회귀 분석 실행' 버튼을 클릭하세요.",
            height=160,
            xaxis={'visible': False}, yaxis={'visible': False},
            annotations=[{'text': '기본 예제 데이터가 입력되어 있습니다. 버튼을 눌러 바로 실행해 보세요.', 'xref': 'paper', 'yref': 'paper', 'showarrow': False, 'font': {'size': 15}}]
        )
        return apply_plotly_theme(empty_fig, theme), "분석 대기 중... (상단의 '상관 · 회귀 분석 실행' 버튼을 클릭하세요)", None, {'display': 'none'}

    x_label = x_name.strip() if x_name and x_name.strip() else "X"
    y_label = y_name.strip() if y_name and y_name.strip() else "Y"
    deg = int(degree) if degree is not None else 1
    alpha_val = float(alpha) if alpha is not None else 0.05
    conf_pct = (1.0 - alpha_val) * 100.0

    try:
        x = parse_numeric_text(x_str)
        y = parse_numeric_text(y_str)
    except ValueError as e:
        err = f"오류: X 또는 Y 데이터 파싱 실패 ({e})"
        return apply_plotly_theme(go.Figure(layout=dict(height=140, xaxis=dict(visible=False), yaxis=dict(visible=False))), theme), html.Div(err, style={'color': 'red', 'fontWeight': 'bold'}), None, {'display': 'none'}

    if len(x) != len(y):
        err = f"오류: X 데이터 개수({len(x)}개)와 Y 데이터 개수({len(y)}개)가 일치해야 합니다."
        return apply_plotly_theme(go.Figure(layout=dict(height=140, xaxis=dict(visible=False), yaxis=dict(visible=False))), theme), html.Div(err, style={'color': 'red', 'fontWeight': 'bold'}), None, {'display': 'none'}

    n = len(x)
    if n <= deg + 1:
        err = f"오류: {deg}차 회귀 분석을 수행하려면 최소 {deg + 2}쌍 이상의 데이터가 필요합니다. (현재 {n}쌍)"
        return apply_plotly_theme(go.Figure(layout=dict(height=140, xaxis=dict(visible=False), yaxis=dict(visible=False))), theme), html.Div(err, style={'color': 'red', 'fontWeight': 'bold'}), None, {'display': 'none'}

    # 1. 상관 분석 (Pearson & Spearman)
    if np.std(x) <= 1e-12 or np.std(y) <= 1e-12:
        err = "오류: X 또는 Y 데이터의 모든 값이 동일하여 상관·회귀 분석을 수행할 수 없습니다."
        return apply_plotly_theme(go.Figure(layout=dict(height=140, xaxis=dict(visible=False), yaxis=dict(visible=False))), theme), html.Div(err, style={'color': 'red', 'fontWeight': 'bold'}), None, {'display': 'none'}

    pearson_r, pearson_p = stats.pearsonr(x, y)
    spearman_r, spearman_p = stats.spearmanr(x, y)

    # 2. 표준화 QR 기반 수치 안정적 다항 회귀 적합
    try:
        fit = _fit_polynomial_ols_qr(x, y, deg)
    except ValueError as e:
        return apply_plotly_theme(go.Figure(layout=dict(height=140, xaxis=dict(visible=False), yaxis=dict(visible=False))), theme), html.Div(f"오류: {e}", style={'color': 'red', 'fontWeight': 'bold'}), None, {'display': 'none'}

    x_mean, x_sd = fit["x_mean"], fit["x_sd"]
    z_beta, ztz_inv = fit["z_beta"], fit["ztz_inv"]
    beta, xtx_inv = fit["beta"], fit["xtx_inv"]
    y_hat = fit["y_hat"]
    residuals = y - y_hat

    df_reg = deg
    df_err = n - deg - 1
    df_tot = n - 1

    y_mean = np.mean(y)
    ss_tot = float(np.sum((y - y_mean) ** 2))
    ss_err = float(np.sum(residuals ** 2))
    ss_reg = max(0.0, ss_tot - ss_err)

    ms_reg = ss_reg / df_reg if df_reg > 0 else np.nan
    ms_err = ss_err / df_err if df_err > 0 else np.nan
    s_err = np.sqrt(ms_err) if ms_err >= 0 else np.nan

    f_reg = ms_reg / ms_err if ms_err > 0 else np.nan
    p_reg = stats.f.sf(f_reg, df_reg, df_err) if not np.isnan(f_reg) else np.nan

    r_sq = (ss_reg / ss_tot * 100.0) if ss_tot > 0 else 0.0
    r_sq_adj = max(0.0, (1.0 - (ms_err / (ss_tot / df_tot))) * 100.0) if ss_tot > 0 else 0.0

    # QR 직교 기저에서 산출된 정확한 레버리지(h_ii)로 PRESS 계산
    hat_diag = fit["hat_diag"]
    denom_press = np.where(np.abs(1.0 - hat_diag) < 1e-9, 1e-9, 1.0 - hat_diag)
    press = float(np.sum((residuals / denom_press) ** 2))
    r_sq_pred = max(0.0, (1.0 - press / ss_tot) * 100.0) if ss_tot > 0 else 0.0

    # 계수 표준오차, t, p, 신뢰구간 계산
    cov_beta = ms_err * xtx_inv
    se_beta = np.sqrt(np.maximum(0.0, np.diag(cov_beta)))
    t_crit = stats.t.ppf(1.0 - alpha_val / 2.0, df_err)

    term_names = ["상수항 (Constant)", f"{x_label}", f"({x_label})²", f"({x_label})³"]
    coef_rows = []
    for p_idx in range(deg + 1):
        b_val = float(beta[p_idx])
        se_val = float(se_beta[p_idx])
        t_val = b_val / se_val if se_val > 0 else np.nan
        p_val = float(2.0 * stats.t.sf(abs(t_val), df_err)) if not np.isnan(t_val) else np.nan
        ci_l = b_val - t_crit * se_val
        ci_u = b_val + t_crit * se_val

        coef_rows.append(html.Tr([
            html.Td(term_names[p_idx], style={'fontWeight': 'bold'}),
            html.Td(f"{b_val:.5f}", style={'textAlign': 'right', 'fontWeight': 'bold'}),
            html.Td(f"{se_val:.5f}", style={'textAlign': 'right'}),
            html.Td(f"{t_val:.3f}", style={'textAlign': 'right'}),
            html.Td(f"{p_val:.4f}", style={'textAlign': 'right', 'fontWeight': 'bold', 'color': '#0056b3' if p_val < alpha_val else '#333'}),
            html.Td(f"({ci_l:.5f}, {ci_u:.5f})", style={'textAlign': 'center'})
        ]))

    # 회귀 방정식 문자열 생성
    eq_parts = [f"{beta[0]:.4f}"]
    for p_idx in range(1, deg + 1):
        sign = "+" if beta[p_idx] >= 0 else "-"
        var_str = f"{x_label}" if p_idx == 1 else f"({x_label})^{p_idx}"
        eq_parts.append(f" {sign} {abs(beta[p_idx]):.4f} × {var_str}")
    eq_str = f"{y_label} = " + "".join(eq_parts)

    # 잔차 정규성 검정 (Shapiro-Wilk)
    _, shapiro_p = stats.shapiro(residuals) if n >= 3 else (np.nan, np.nan)

    # 특정 X0 값에 대한 예측 (표준화 공간에서 정밀 산출)
    pred_section = None
    x0_val, y0_hat = None, None
    if pred_x is not None and str(pred_x).strip() != "":
        x0_val = float(pred_x)
        z0 = (x0_val - x_mean) / x_sd
        z0_vec = np.array([z0 ** p for p in range(deg + 1)], dtype=float)
        y0_hat = float(z0_vec @ z_beta)
        se_fit_0 = float(s_err * np.sqrt(max(0.0, z0_vec @ ztz_inv @ z0_vec)))
        se_pred_0 = float(np.sqrt(ms_err + se_fit_0 ** 2))
        ci_0 = (y0_hat - t_crit * se_fit_0, y0_hat + t_crit * se_fit_0)
        pi_0 = (y0_hat - t_crit * se_pred_0, y0_hat + t_crit * se_pred_0)

        pred_section = html.Div([
            html.H4(f"3. 지정 조건 ({x_label} = {x0_val:g})에 대한 예측 결과", style={'borderBottom': '1px solid #ddd', 'paddingBottom': '5px'}),
            html.Table([
                html.Thead(html.Tr([
                    html.Th(f"입력값 ({x_label})"),
                    html.Th(f"예측 평균값 (Fitted {y_label})", style={'textAlign': 'right'}),
                    html.Th("예측 표준오차 (SE Fit)", style={'textAlign': 'right'}),
                    html.Th(f"{conf_pct:.0f}% 평균 신뢰구간 (CI)", style={'textAlign': 'center'}),
                    html.Th(f"{conf_pct:.0f}% 개별 예측구간 (PI)", style={'textAlign': 'center'})
                ])),
                html.Tbody([html.Tr([
                    html.Td(f"{x0_val:g}", style={'fontWeight': 'bold'}),
                    html.Td(f"{y0_hat:.4f}", style={'textAlign': 'right', 'fontWeight': 'bold', 'color': '#0056b3'}),
                    html.Td(f"{se_fit_0:.4f}", style={'textAlign': 'right'}),
                    html.Td(f"({ci_0[0]:.4f}, {ci_0[1]:.4f})", style={'textAlign': 'center'}),
                    html.Td(f"({pi_0[0]:.4f}, {pi_0[1]:.4f})", style={'textAlign': 'center', 'fontWeight': 'bold'})
                ])])
            ], className="table table-bordered", style={'width': '100%', 'marginBottom': '20px'})
        ])

    # 최종 해석 박스
    abs_r = abs(pearson_r)
    corr_strength = "매우 강한" if abs_r >= 0.8 else ("중간 정도의" if abs_r >= 0.5 else ("약한" if abs_r >= 0.3 else "거의 없는"))
    corr_dir = "양(+)의" if pearson_r >= 0 else "음(-)의"
    sig_model = p_reg < alpha_val
    border_color = '#28A745' if sig_model else '#D97706'

    interpretation_div = html.Div([
        html.H4("🔍 상관 · 회귀 분석 최종 판정 및 실무 해석", style={'borderBottom': '2px solid #ddd', 'paddingBottom': '8px', 'fontWeight': 'bold', 'color': '#333'}),
        html.P(
            f"결론: 회귀 모형이 통계적으로 {'유의미합니다' if sig_model else '유의하지 않습니다'} "
            f"(F = {f_reg:.3f}, P-Value = {p_reg:.4f} {'<' if sig_model else '≥'} α = {alpha_val})",
            style={'fontWeight': 'bold', 'fontSize': '18px', 'color': border_color, 'marginTop': '12px'}
        ),
        html.Ul([
            html.Li(f"선형 상관관계: Pearson r = {pearson_r:.4f} (P = {pearson_p:.4f}) → 두 변수 간에 {corr_strength} {corr_dir} 선형 상관관계가 있습니다."),
            html.Li(f"모형 설명력 (R-sq): {y_label} 전체 변동의 {r_sq:.2f}%를 {x_label} 회귀 모형으로 설명할 수 있습니다. (수정 R-sq = {r_sq_adj:.2f}%, 예측 R-sq = {r_sq_pred:.2f}%)"),
            html.Li(f"잔차 정규성 (Shapiro-Wilk): P = {shapiro_p:.4f} → 잔차가 정규분포 가정을 {'만족합니다' if shapiro_p >= alpha_val else '일부 벗어납니다 (이상점 여부를 확인하세요)'}.")
        ], style={'lineHeight': '1.7', 'marginBottom': '0'})
    ], style={'padding': '20px', 'backgroundColor': '#fff', 'border': f'3px solid {border_color}', 'borderRadius': '8px', 'marginTop': '15px'})

    stats_div = html.Div([
        html.H3("상관 · 회귀 분석 (Correlation & Regression) 결과 보고서", style={'textAlign': 'center', 'color': '#0056b3', 'marginBottom': '20px'}),

        # 회귀 방정식 배너
        html.Div([
            html.Span("📐 도출된 회귀 방정식: ", style={'fontWeight': 'bold', 'color': '#555'}),
            html.Span(eq_str, style={'fontWeight': 'bold', 'fontSize': '18px', 'color': '#0056b3'})
        ], style={'padding': '14px 18px', 'backgroundColor': '#eff6ff', 'border': '1px solid #bfdbfe', 'borderRadius': '8px', 'marginBottom': '20px', 'textAlign': 'center'}),

        # 1. 상관계수 및 모형 요약
        html.Div([
            html.Div([
                html.H5("상관 분석 (Correlation)", style={'borderBottom': '1px solid #ccc', 'paddingBottom': '4px'}),
                html.P(f"• 관측 데이터 수 (N): {n}쌍"),
                html.P(f"• Pearson 상관계수 (r): {pearson_r:.4f} (P-Value = {pearson_p:.4f})"),
                html.P(f"• Spearman 순위상관 (ρ): {spearman_r:.4f} (P-Value = {spearman_p:.4f})")
            ], style={'flex': '1', 'marginRight': '20px'}),
            html.Div([
                html.H5("회귀 모형 요약 (Model Summary)", style={'borderBottom': '1px solid #ccc', 'paddingBottom': '4px'}),
                html.P(f"• 잔차 표준오차 (S): {s_err:.5f}"),
                html.P(f"• 결정계수 (R-sq): {r_sq:.2f}%  |  수정 R-sq(adj): {r_sq_adj:.2f}%"),
                html.P(f"• 예측 결정계수 (R-sq pred): {r_sq_pred:.2f}% (PRESS = {press:.4f})")
            ], style={'flex': '1'})
        ], style={'display': 'flex', 'marginBottom': '20px'}),

        # 2. 회귀 계수 검정 표
        html.H4("1. 회귀 계수 검정 (Coefficients)", style={'borderBottom': '1px solid #ddd', 'paddingBottom': '5px'}),
        html.Table([
            html.Thead(html.Tr([
                html.Th("항 (Term)"),
                html.Th("계수 (Coef)", style={'textAlign': 'right'}),
                html.Th("표준오차 (SE Coef)", style={'textAlign': 'right'}),
                html.Th("T-Value", style={'textAlign': 'right'}),
                html.Th("P-Value", style={'textAlign': 'right'}),
                html.Th(f"{conf_pct:.0f}% 신뢰구간", style={'textAlign': 'center'})
            ])),
            html.Tbody(coef_rows)
        ], className="table table-bordered table-striped", style={'width': '100%', 'marginBottom': '20px'}),

        # 3. 분산분석표
        html.H4("2. 회귀 분산분석표 (Analysis of Variance)", style={'borderBottom': '1px solid #ddd', 'paddingBottom': '5px'}),
        html.Table([
            html.Thead(html.Tr([
                html.Th("요인 (Source)"),
                html.Th("DF", style={'textAlign': 'center'}),
                html.Th("SS", style={'textAlign': 'right'}),
                html.Th("MS", style={'textAlign': 'right'}),
                html.Th("F-Value", style={'textAlign': 'right'}),
                html.Th("P-Value", style={'textAlign': 'right'})
            ])),
            html.Tbody([
                html.Tr([
                    html.Td("회귀 (Regression)", style={'fontWeight': 'bold'}),
                    html.Td(f"{df_reg}", style={'textAlign': 'center'}),
                    html.Td(f"{ss_reg:.4f}", style={'textAlign': 'right'}),
                    html.Td(f"{ms_reg:.4f}", style={'textAlign': 'right'}),
                    html.Td(f"{f_reg:.3f}", style={'textAlign': 'right', 'fontWeight': 'bold'}),
                    html.Td(f"{p_reg:.4f}", style={'textAlign': 'right', 'fontWeight': 'bold', 'color': '#0056b3'})
                ]),
                html.Tr([
                    html.Td("오차 (Residual Error)"),
                    html.Td(f"{df_err}", style={'textAlign': 'center'}),
                    html.Td(f"{ss_err:.4f}", style={'textAlign': 'right'}),
                    html.Td(f"{ms_err:.4f}", style={'textAlign': 'right'}),
                    html.Td("-", style={'textAlign': 'right'}),
                    html.Td("-", style={'textAlign': 'right'})
                ]),
                html.Tr([
                    html.Td("합계 (Total)", style={'fontWeight': 'bold'}),
                    html.Td(f"{df_tot}", style={'textAlign': 'center', 'fontWeight': 'bold'}),
                    html.Td(f"{ss_tot:.4f}", style={'textAlign': 'right', 'fontWeight': 'bold'}),
                    html.Td("-", style={'textAlign': 'right'}),
                    html.Td("-", style={'textAlign': 'right'}),
                    html.Td("-", style={'textAlign': 'right'})
                ])
            ])
        ], className="table table-bordered", style={'width': '100%', 'marginBottom': '20px'}),

        pred_section,
        interpretation_div
    ])

    # --- Plotly 2x2 회귀 및 잔차 진단 플롯 ---
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            f"적합선 플롯 (Fitted Line Plot, R-sq = {r_sq:.1f}%)",
            "잔차 대 적합치 (Residuals vs Fits)",
            "잔차 정규 확률도 (Normal Probability Plot of Residuals)",
            "관측 순서별 잔차 (Residuals vs Order)"
        ),
        vertical_spacing=0.14,
        horizontal_spacing=0.12
    )

    # (1, 1) Fitted Line + CI + PI Band (표준화 좌표에서 수치 안정적 계산)
    x_min, x_max = float(np.min(x)), float(np.max(x))
    if x0_val is not None:
        x_min, x_max = min(x_min, x0_val), max(x_max, x0_val)
    span = x_max - x_min if x_max > x_min else 1.0
    x_grid = np.linspace(x_min - 0.05 * span, x_max + 0.05 * span, 200)
    z_grid = (x_grid - x_mean) / x_sd
    Zg_mat = np.column_stack([z_grid ** p for p in range(deg + 1)])
    y_grid = Zg_mat @ z_beta

    se_fit_grid = s_err * np.sqrt(np.maximum(0.0, np.einsum('ij,jk,ik->i', Zg_mat, ztz_inv, Zg_mat)))
    se_pred_grid = np.sqrt(ms_err + se_fit_grid ** 2)

    ci_u_grid, ci_l_grid = y_grid + t_crit * se_fit_grid, y_grid - t_crit * se_fit_grid
    pi_u_grid, pi_l_grid = y_grid + t_crit * se_pred_grid, y_grid - t_crit * se_pred_grid

    fig.add_trace(go.Scatter(x=x_grid, y=pi_u_grid, mode='lines', line=dict(color='#6f42c1', width=1, dash='dot'), name=f'{conf_pct:.0f}% PI 상한/하한'), row=1, col=1)
    fig.add_trace(go.Scatter(x=x_grid, y=pi_l_grid, mode='lines', line=dict(color='#6f42c1', width=1, dash='dot'), showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=x_grid, y=ci_u_grid, mode='lines', line=dict(color='#28a745', width=1.5, dash='dash'), name=f'{conf_pct:.0f}% CI 상한/하한'), row=1, col=1)
    fig.add_trace(go.Scatter(x=x_grid, y=ci_l_grid, mode='lines', line=dict(color='#28a745', width=1.5, dash='dash'), fill='tonexty', fillcolor='rgba(40,167,69,0.10)', showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=x_grid, y=y_grid, mode='lines', line=dict(color='#DC3545', width=2.5), name='회귀 적합선'), row=1, col=1)
    fig.add_trace(go.Scatter(x=x, y=y, mode='markers', marker=dict(color='#007BFF', size=8), name='관측 데이터'), row=1, col=1)

    if x0_val is not None and y0_hat is not None:
        fig.add_trace(go.Scatter(
            x=[x0_val], y=[y0_hat], mode='markers',
            marker=dict(color='#fd7e14', size=13, symbol='star', line=dict(color='#333', width=1)),
            name=f'예측점 ({x0_val:g}, {y0_hat:.2f})'
        ), row=1, col=1)

    fig.update_xaxes(title_text=x_label, row=1, col=1)
    fig.update_yaxes(title_text=y_label, row=1, col=1)

    # (1, 2) Residuals vs Fits
    fig.add_trace(go.Scatter(
        x=y_hat, y=residuals, mode='markers',
        marker=dict(color='#007BFF', size=8), name='잔차', showlegend=False
    ), row=1, col=2)
    fig.add_hline(y=0, line_dash="dash", line_color="#DC3545", row=1, col=2)
    fig.update_xaxes(title_text="적합치 (Fitted Value)", row=1, col=2)
    fig.update_yaxes(title_text="잔차 (Residual)", row=1, col=2)

    # (2, 1) Normal Probability Plot of Residuals
    prob_res = stats.probplot(residuals, dist="norm")
    theo_q, ord_res = prob_res[0][0], prob_res[0][1]
    slope, intercept, _ = prob_res[1]
    fig.add_trace(go.Scatter(x=theo_q, y=ord_res, mode='markers', marker=dict(color='#007BFF', size=8), showlegend=False), row=2, col=1)
    fig.add_trace(go.Scatter(x=theo_q, y=slope * theo_q + intercept, mode='lines', line=dict(color='#DC3545', width=2, dash='dash'), showlegend=False), row=2, col=1)
    fig.update_xaxes(title_text="이론적 분위수 (Theoretical Quantiles)", row=2, col=1)
    fig.update_yaxes(title_text="잔차 (Ordered Residuals)", row=2, col=1)

    # (2, 2) Residuals vs Order
    order_idx = np.arange(1, n + 1)
    fig.add_trace(go.Scatter(
        x=order_idx, y=residuals, mode='lines+markers',
        line=dict(color='#0056b3', width=1.5), marker=dict(size=7, color='#007BFF'), showlegend=False
    ), row=2, col=2)
    fig.add_hline(y=0, line_dash="dash", line_color="#DC3545", row=2, col=2)
    fig.update_xaxes(title_text="관측 순서 (Observation Order)", row=2, col=2)
    fig.update_yaxes(title_text="잔차 (Residual)", row=2, col=2)

    fig.update_layout(
        title_text=f"<b>{y_label} vs {x_label} 적합선 플롯 및 잔차 진단</b>",
        title_x=0.5, height=850,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=50, r=40, t=90, b=50)
    )
    fig = apply_plotly_theme(fig, theme)

    btn_style = {
        'display': 'inline-block', 'marginBottom': '10px', 'padding': '8px 15px',
        'backgroundColor': '#6C757D', 'color': 'white', 'border': 'none', 'borderRadius': '5px', 'cursor': 'pointer'
    }
    return fig, stats_div, stats_div, btn_style


@dash.callback(
    Output("reg-download-component", "data"),
    Input("reg-download-btn", "n_clicks"),
    State("reg-download-store", "data"),
    State("reg-plot-graph", "figure"),
    prevent_initial_call=True
)
def download_regression_report(n_clicks, component_dict, fig_dict):
    if not n_clicks or not component_dict:
        return None
    inner_html = component_to_html(component_dict)
    png_bytes, _ = render_html_to_png_bytes(inner_html, width=900, height=1450)
    if png_bytes:
        return dcc.send_bytes(png_bytes, "correlation_regression_report.png")
    fig_obj = go.Figure(fig_dict) if fig_dict else None
    html_rep = build_offline_html_report("상관 · 회귀 분석 보고서", inner_html, fig=fig_obj)
    return dict(content=html_rep, filename="correlation_regression_report.html")
