
import dash
from dash import dcc, html, register_page
from dash.dependencies import Input, Output, State
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from scipy import stats
import plotly.express as px

from omt_ui.common import (
    component_to_html,
    apply_plotly_theme,
    build_offline_html_report,
    render_html_to_png_bytes,
    parse_numeric_text,
)

register_page(__name__, name="1-Sample t 검정", title="1-Sample t 검정")


def _make_message_fig(title, text="", theme="light", height=160):
    """안내 또는 오류 메시지용 빈 Plotly Figure를 생성하고 현재 테마를 적용합니다."""
    fig = go.Figure()
    annotations = []
    if text:
        annotations.append({
            'text': text,
            'xref': 'paper',
            'yref': 'paper',
            'showarrow': False,
            'font': {'size': 15}
        })
    fig.update_layout(
        title=title,
        height=height,
        xaxis={'visible': False},
        yaxis={'visible': False},
        annotations=annotations,
    )
    return apply_plotly_theme(fig, theme)


def calculate_one_sample_power(n_val, diff_val, std_val, alpha, alternative):
    """
    1표본 t-검정 검정력(Power)을 계산합니다.
    - 단측 검정('greater', 'less')에서는 방향 부호를 보존합니다.
    - scipy.stats.nct.cdf가 NaN이거나 수치 불안정 시 정규 근사로 자동 폴백합니다.
    """
    if n_val < 2 or std_val <= 0 or not np.isfinite(std_val):
        return np.nan
    df_v = n_val - 1
    if alternative == 'two-sided':
        effect_d = abs(diff_val) / std_val
    elif alternative == 'greater':
        effect_d = diff_val / std_val
    elif alternative == 'less':
        effect_d = -diff_val / std_val
    else:
        effect_d = abs(diff_val) / std_val

    nc = effect_d * np.sqrt(n_val)
    try:
        if alternative == 'two-sided':
            t_c = stats.t.ppf(1.0 - alpha / 2.0, df_v)
            pw = 1.0 - stats.nct.cdf(t_c, df_v, nc) + stats.nct.cdf(-t_c, df_v, nc)
        else:
            t_c = stats.t.ppf(1.0 - alpha, df_v)
            pw = 1.0 - stats.nct.cdf(t_c, df_v, nc)
        pw = float(pw)
        if not np.isfinite(pw) or pw < -1e-6 or pw > 1.0 + 1e-6:
            raise ValueError("nct.cdf 수치 불안정")
        return float(np.clip(pw, 0.0, 1.0))
    except (ValueError, FloatingPointError, OverflowError):
        # nct.cdf NaN 또는 수치 오류 시 정규 근사 폴백
        if alternative == 'two-sided':
            z_c = stats.norm.ppf(1.0 - alpha / 2.0)
            pw = (1.0 - stats.norm.cdf(z_c - nc)) + stats.norm.cdf(-z_c - nc)
        else:
            z_c = stats.norm.ppf(1.0 - alpha)
            pw = 1.0 - stats.norm.cdf(z_c - nc)
        return float(np.clip(float(pw), 0.0, 1.0))


# 앱 레이아웃 정의
layout = html.Div(
    style={'fontFamily': 'Arial, sans-serif', 'maxWidth': '1000px', 'margin': 'auto', 'padding': '20px'},
    children=[
        # 데이터 전달 및 다운로드를 위한 컴포넌트
        dcc.Store(id='home-stats-download-store'),
        dcc.Download(id='home-stats-download-component'),
        
        html.H1(
            "1표본 t-검정 및 정규성 검정",
            style={'textAlign': 'center', 'color': '#333'}
        ),

        html.P(
            "데이터 열(column)을 복사한 후, 아래 텍스트 상자에 붙여넣으세요. (숫자만, 한 줄에 하나씩)",
            style={'textAlign': 'center', 'color': '#555'}
        ),

        html.Div([
            html.Button("📋 샘플 데이터 불러오기", id="home-sample-btn", n_clicks=0,
                        style={'padding': '6px 14px', 'marginRight': '8px', 'borderRadius': '6px', 'border': '1px solid #cbd5e1', 'backgroundColor': '#f8fafc', 'cursor': 'pointer', 'fontWeight': '600'}),
            html.Button("🗑️ 초기화", id="home-clear-btn", n_clicks=0,
                        style={'padding': '6px 14px', 'borderRadius': '6px', 'border': '1px solid #cbd5e1', 'backgroundColor': '#fff', 'cursor': 'pointer'}),
        ], style={'marginBottom': '10px'}),

        # 데이터 입력을 위한 텍스트 영역
        dcc.Textarea(
            id='home-data-input-area',
            placeholder="예:\n10.2\n11.5\n9.8\n...",
            style={'width': '100%', 'height': '200px', 'fontSize': '16px', 'borderRadius': '5px', 'border': '1px solid #ccc'}
        ),

        # t-검정 및 옵션 입력을 위한 Div
        html.Div([
            html.Div([
                html.Label("가설 평균 (H₀):", style={'marginRight': '10px'}),
                dcc.Input(
                    id='home-hypothesized-mean-input',
                    type='number',
                    placeholder='검정할 평균값',
                    style={'width': '150px'}
                )
            ], style={'display': 'inline-block', 'marginRight': '30px', 'marginTop': '10px'}),

            html.Div([
                html.Label("유의 수준 (α):", style={'fontWeight': 'bold'}),
                dcc.Slider(
                    id='home-significance-level-input',
                    min=0.01,
                    max=0.1,
                    step=0.01,
                    value=0.05, # 기본값 0.05
                    marks={
                        val: f'{val:.2f}' for val in [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10]
                    },
                    tooltip={"placement": "bottom", "always_visible": True}
                )
            ], style={'width': '48%', 'display': 'inline-block', 'marginRight': '2%', 'verticalAlign': 'top'}),

            html.Div([
                html.Label("귀무 가설 (H₀):", style={'marginRight': '10px', 'fontWeight': 'bold'}),
                dcc.RadioItems(
                    id='home-hypothesis-selection-radio',
                    options=[
                        {'label': '평균 = 가설 평균', 'value': 'equal'},
                        {'label': '평균 ≥ 가설 평균', 'value': 'greater_or_equal'},
                        {'label': '평균 ≤ 가설 평균', 'value': 'less_or_equal'}
                    ],
                    value='equal', # Default selection
                    inline=True,
                    style={'marginTop': '5px'}
                )
            ], style={'display': 'block', 'marginTop': '10px'}),
        ], style={'marginTop': '15px', 'marginBottom': '10px'}),

        # 분석 실행 버튼
        html.Button(
            '분석 실행',
            id='home-run-analysis-button',
            n_clicks=0,
            style={'width': '100%', 'padding': '10px', 'fontSize': '18px', 'fontWeight': 'bold', 'backgroundColor': '#007BFF', 'color': 'white', 'border': 'none', 'borderRadius': '5px', 'marginTop': '10px', 'cursor': 'pointer'}
        ),

        # 로딩 스피너
        dcc.Loading(
            children=[
                # 이미지 다운로드 버튼 영역 추가
                html.Div([
                    html.Button(
                        "📷 통계 결과 이미지로 다운로드",
                        id="home-stats-download-btn",
                        style={
                            'marginBottom': '10px', 'padding': '8px 15px', 'backgroundColor': '#6C757D',
                            'color': 'white', 'border': 'none', 'borderRadius': '5px', 'cursor': 'pointer',
                            'display': 'none' # 초기에는 숨김
                        }
                    )
                ]),
                html.Div(id='home-stats-results-output', style={'marginTop': '20px', 'padding': '15px', 'backgroundColor': '#f9f9f9', 'borderRadius': '5px'}),
                dcc.Graph(id='home-normality-plot-graph')
            ]
        ),
    ]
)

# 콜백 0: 샘플 데이터 불러오기 및 초기화
@dash.callback(
    Output('home-data-input-area', 'value'),
    Output('home-hypothesized-mean-input', 'value'),
    Input('home-sample-btn', 'n_clicks'),
    Input('home-clear-btn', 'n_clicks'),
    prevent_initial_call=True
)
def fill_one_sample_example(_s, _c):
    trig = dash.ctx.triggered_id
    if trig == 'home-sample-btn':
        sample_str = "\n".join(["10.24", "10.18", "10.35", "10.09", "10.41", "10.22", "10.15", "10.31", "10.28", "10.19", "10.38", "10.12", "10.27", "10.33", "10.21"])
        return sample_str, 10.0
    if trig == 'home-clear-btn':
        return "", None
    return dash.no_update, dash.no_update


# 콜백: 버튼 클릭 또는 테마 변경 시 그래프 및 통계 업데이트
@dash.callback(
    [Output('home-normality-plot-graph', 'figure'), 
     Output('home-stats-results-output', 'children'),
     Output('home-stats-download-store', 'data'),
     Output('home-stats-download-btn', 'style')],
    [Input('home-run-analysis-button', 'n_clicks'),
     Input('app-theme-store', 'data')],
    [State('home-data-input-area', 'value'),
     State('home-hypothesized-mean-input', 'value'),
     State('home-hypothesis-selection-radio', 'value'),
     State('home-significance-level-input', 'value')]
)
def update_one_sample_analysis(n_clicks, theme, data_string, hypo_mean, null_hypothesis, alpha_level):
    # 버튼이 클릭되지 않았거나 입력이 없으면 빈 상태 반환
    if not n_clicks or not data_string:
        empty_fig = _make_message_fig(
            "데이터를 입력하고 '분석 실행' 버튼을 클릭하세요.",
            "결과가 여기에 표시됩니다.",
            theme=theme,
            height=160,
        )
        return empty_fig, "분석 대기 중...", None, {'display': 'none'}

    # 입력된 텍스트 데이터를 파싱 (엑셀 헤더 자동 스킵 · 천단위 쉼표 지원)
    try:
        data = parse_numeric_text(data_string)
        if len(data) == 0:
            raise ValueError("데이터가 없습니다.")
    except ValueError as e:
        error_fig = _make_message_fig("입력 오류", f"데이터 파싱 오류: {e}", theme=theme, height=160)
        return error_fig, html.Div(str(e), style={'color': 'red', 'fontWeight': 'bold'}), None, {'display': 'none'}

    # t-검정 및 신뢰구간을 위해 최소 2개 이상의 데이터 필요
    if len(data) < 2:
        error_fig = _make_message_fig("데이터 부족", "분석을 위해 2개 이상의 데이터가 필요합니다.", theme=theme, height=160)
        return error_fig, html.Div(f"오류: 2개 이상의 데이터가 필요합니다. (현재 {len(data)}개)", style={'color': 'red', 'fontWeight': 'bold'}), None, {'display': 'none'}

    # 유의수준 파싱
    try:
        if alpha_level is None:
            alpha_level = 0.05  # 기본값
        alpha_level_float = float(alpha_level)
        if not (0 < alpha_level_float < 1.0):
            raise ValueError("유의수준은 0과 1 사이여야 합니다.")
    except (ValueError, TypeError) as e:
        error_fig = _make_message_fig("입력 오류", f"유의 수준 값 오류: {e}", theme=theme, height=160)
        return error_fig, html.Div(f"오류: 유의 수준이 올바르지 않습니다. (입력값: {alpha_level})", style={'color': 'red', 'fontWeight': 'bold'}), None, {'display': 'none'}

    conf_level_float = round((1 - alpha_level_float) * 100, 1)

    # --- 통계량 계산 ---
    n = len(data)
    mean = np.mean(data)
    median = float(np.median(data))
    std = np.std(data, ddof=1)
    df = n - 1
    sem = stats.sem(data)

    # 신뢰구간 계산
    ci_mean = (np.nan, np.nan)
    ci_note = "모든 데이터 값이 동일하여 신뢰구간을 계산할 수 없습니다."
    if sem > 0:
        ci_mean = stats.t.interval(confidence=conf_level_float / 100.0, df=df, loc=mean, scale=sem)
        ci_note = f"평균에 대한 {conf_level_float}% CI: "
    elif n > 1:
        ci_mean = (mean, mean)
        ci_note = f"모든 데이터 값이 동일합니다. {conf_level_float}% CI: "
    else:
        ci_note = "N=1 이므로 신뢰구간을 계산할 수 없습니다."

    # Shapiro-Wilk 정규성 검정 (정규성 미충족 시에도 중단하지 않고 경고 표시 후 비모수 검정 병행 제공)
    shapiro_p = None
    shapiro_conclusion = "N < 3 이므로 Shapiro-Wilk 검정을 생략합니다."
    shapiro_conclusion_style = {'color': 'gray', 'fontStyle': 'italic'}
    if n >= 3:
        shapiro_stat, shapiro_p = stats.shapiro(data)
        if shapiro_p > alpha_level_float:
            shapiro_conclusion = f"P-value ({shapiro_p:.4f}) > α ({alpha_level_float}) 이므로, 데이터는 정규분포 가정을 만족합니다."
            shapiro_conclusion_style = {'color': 'green', 'fontWeight': 'bold'}
        else:
            shapiro_conclusion = f"⚠️ 주의: P-value ({shapiro_p:.4f}) ≤ α ({alpha_level_float}) 이므로 정규성 가정이 충족되지 않습니다. 아래 비모수 검정(Wilcoxon 부호순위 검정) 결과를 함께 참고하세요."
            shapiro_conclusion_style = {'color': '#d97706', 'fontWeight': 'bold'}

    # 1-Sample t-Test & 비모수 Wilcoxon 부호순위 검정 & 표본 크기/검정력 계산
    t_test_results_div = []
    if hypo_mean is not None and str(hypo_mean).strip() != '':
        try:
            hypo_mean_float = float(hypo_mean)
            if std == 0 or np.isnan(std):
                t_test_results_div = [html.P("모든 데이터 값이 동일하여 t-검정을 수행할 수 없습니다.", style={'color': 'orange'})]
            else:
                # 사용자가 선택한 귀무가설을 scipy의 대립가설 파라미터로 변환
                hypothesis_map = {
                    'equal': 'two-sided',      # H₀: μ = μ₀  => H₁: μ ≠ μ₀
                    'less_or_equal': 'greater',# H₀: μ ≤ μ₀  => H₁: μ > μ₀
                    'greater_or_equal': 'less' # H₀: μ ≥ μ₀  => H₁: μ < μ₀
                }
                alternative_hypothesis = hypothesis_map[null_hypothesis]

                t_stat, t_p_value = stats.ttest_1samp(data, hypo_mean_float, alternative=alternative_hypothesis)

                # 비모수 1-표본 Wilcoxon 부호순위 검정 (중앙값 = 가설값)
                diffs_from_hypo = data - hypo_mean_float
                nonzero_diffs = diffs_from_hypo[diffs_from_hypo != 0]
                wilcox_stat, wilcox_p = (np.nan, np.nan)
                if len(nonzero_diffs) >= 1:
                    try:
                        w_res = stats.wilcoxon(nonzero_diffs, alternative=alternative_hypothesis)
                        wilcox_stat, wilcox_p = float(w_res.statistic), float(w_res.pvalue)
                    except Exception:
                        pass

                # 관측 효과크기 기준 검정력(Power) 및 80%/90% 달성 필요 표본 크기(N) 계산 (단측 방향 부호 보존)
                diff_from_mu0 = mean - hypo_mean_float
                if alternative_hypothesis == 'two-sided':
                    effect_d_dir = abs(diff_from_mu0) / std if std > 0 else 0.0
                elif alternative_hypothesis == 'greater':
                    effect_d_dir = diff_from_mu0 / std if std > 0 else 0.0
                else:  # 'less'
                    effect_d_dir = -diff_from_mu0 / std if std > 0 else 0.0

                power_section = []
                if abs(effect_d_dir) > 1e-6:
                    obs_power = calculate_one_sample_power(n, diff_from_mu0, std, alpha_level_float, alternative_hypothesis)
                    req_n80, req_n90 = None, None
                    if effect_d_dir > 1e-6:
                        for cand_n in range(2, 2001):
                            pw = calculate_one_sample_power(cand_n, diff_from_mu0, std, alpha_level_float, alternative_hypothesis)
                            if req_n80 is None and pw >= 0.80:
                                req_n80 = cand_n
                            if req_n90 is None and pw >= 0.90:
                                req_n90 = cand_n
                                break
                        n80_txt = f"{req_n80}개" if req_n80 else "2000+개"
                        n90_txt = f"{req_n90}개" if req_n90 else "2000+개"
                    else:
                        n80_txt = "산출 불가 (대립가설과 반대 방향)"
                        n90_txt = "산출 불가 (대립가설과 반대 방향)"

                    power_section = [
                        html.H5("⚡ 검정력 및 필요 표본 크기 (Power & Sample Size)", style={'marginTop': '15px'}),
                        html.P(
                            f"관측된 차이(x̄ - μ₀ = {diff_from_mu0:.4f}, 방향 효과크기 d = {effect_d_dir:.3f}) 기준: "
                            f"현재 검정력(Power) = {obs_power*100:.1f}%  |  "
                            f"80% 검정력 필요 샘플 수 N = {n80_txt}  |  "
                            f"90% 검정력 필요 샘플 수 N = {n90_txt}",
                            style={'color': '#334155', 'fontSize': '14px'}
                        )
                    ]

                null_hypo_text_map = {
                    'equal': f"귀무가설 (H₀): 평균 = {hypo_mean_float}",
                    'greater_or_equal': f"귀무가설 (H₀): 평균 ≥ {hypo_mean_float}",
                    'less_or_equal': f"귀무가설 (H₀): 평균 ≤ {hypo_mean_float}"
                }
                alt_hypo_text = f"대립가설 (H₁): {null_hypo_text_map[null_hypothesis].replace('H₀', 'H₁').replace('=', '≠').replace('≥', '<').replace('≤', '>')}"

                if t_p_value < alpha_level_float:
                    conclusion_text = f"결론: P-값 ({t_p_value:.4f}) < α ({alpha_level_float}) 이므로, 귀무가설을 기각합니다."
                    conclusion_style = {'color': 'red', 'fontWeight': 'bold', 'marginTop': '10px'}
                else:
                    conclusion_text = f"결론: P-값 ({t_p_value:.4f}) ≥ α ({alpha_level_float}) 이므로, 귀무가설을 기각할 수 없습니다."
                    conclusion_style = {'color': 'green', 'fontWeight': 'bold', 'marginTop': '10px'}

                t_test_results_div = [
                    html.H4("1표본 t-검정 및 비모수 검정 결과", style={'marginTop': '20px', 'borderBottom': '1px solid #ddd', 'paddingBottom': '5px'}),
                    html.P(null_hypo_text_map[null_hypothesis]),
                    html.P(alt_hypo_text),
                    html.P(f"유의수준 (α): {alpha_level_float}"),
                    html.Table([
                        html.Tr([html.Td("t-Value"), html.Td(f"{t_stat:.3f}", style={'textAlign': 'right', 'fontWeight': 'bold'})]),
                        html.Tr([html.Td("t-검정 P-Value"), html.Td(f"{t_p_value:.4f}", style={'textAlign': 'right', 'fontWeight': 'bold'})]),
                        html.Tr([html.Td("자유도 (DF)"), html.Td(f"{df}", style={'textAlign': 'right', 'fontWeight': 'bold'})]),
                        html.Tr([html.Td("Wilcoxon 부호순위 P-Value (비모수)"), html.Td(f"{wilcox_p:.4f}" if not np.isnan(wilcox_p) else "-", style={'textAlign': 'right', 'fontWeight': 'bold', 'color': '#0284c7'})]),
                    ], style={'width': '340px', 'marginTop': '10px'}),
                    html.P(conclusion_text, style=conclusion_style),
                    *power_section
                ]
        except (ValueError, TypeError):
            t_test_results_div = [html.P(f"오류: 가설 평균 '{hypo_mean}'이(가) 올바른 숫자가 아닙니다.", style={'color': 'red'})]

    # --- 통계 결과 Div 생성 ---
    stats_div = html.Div([
        html.H4("요약 통계량", style={'borderBottom': '1px solid #ddd', 'paddingBottom': '5px'}),
        html.Table([
            html.Tr([html.Td("데이터 개수 (N)"), html.Td(f"{n}", style={'textAlign': 'right', 'fontWeight': 'bold'})]),
            html.Tr([html.Td("평균 (Mean)"), html.Td(f"{mean:.4f}", style={'textAlign': 'right', 'fontWeight': 'bold'})]),
            html.Tr([html.Td("중앙값 (Median)"), html.Td(f"{median:.4f}", style={'textAlign': 'right', 'fontWeight': 'bold'})]),
            html.Tr([html.Td("표준편차 (StDev)"), html.Td(f"{std:.4f}", style={'textAlign': 'right', 'fontWeight': 'bold'})]),
        ], style={'width': '300px'}),

        html.H5(f"평균에 대한 {conf_level_float}% 신뢰 구간", style={'marginTop': '15px'}),
        html.P([ci_note, html.B(f"({ci_mean[0]:.4f}, {ci_mean[1]:.4f})") if not np.isnan(ci_mean[0]) else ""]),

        html.H4("정규성 검정 (Shapiro-Wilk)", style={'marginTop': '20px', 'borderBottom': '1px solid #ddd', 'paddingBottom': '5px'}),
        html.P(f"P-value: {shapiro_p:.4f}" if shapiro_p is not None else "N < 3"),
        html.P(shapiro_conclusion, style=shapiro_conclusion_style),

        *t_test_results_div,
    ])

    # --- Plotly 그래프 생성 (1x2 subplots) ---
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            "히스토그램 (Fitted Normal Distribution)", "정규 확률도 (Normal Probability Plot)",
            "박스 플롯 (Box Plot)", f"{conf_level_float}% 평균의 신뢰 구간 (Confidence Interval)"
        ),
        vertical_spacing=0.15
    )

    # 히스토그램
    fig.add_trace(go.Histogram(x=data, name='데이터', histnorm='probability density', marker_color='#007BFF', opacity=0.7), row=1, col=1)
    if std > 0 and not np.isnan(std):
        x_curve = np.linspace(data.min() - std, data.max() + std, 100)
        y_curve = stats.norm.pdf(x_curve, mean, std)
        fig.add_trace(go.Scatter(x=x_curve, y=y_curve, mode='lines', name='정규분포 곡선', line=dict(color='red', width=2)), row=1, col=1)
    fig.update_yaxes(title_text="밀도 (Density)", row=1, col=1)
    fig.update_xaxes(title_text="데이터 값", row=1, col=1)

    # Q-Q Plot
    if n >= 2:
        prob_plot_data = stats.probplot(data, dist="norm")
        theoretical_quantiles, ordered_values = prob_plot_data[0]
        slope, intercept, r = prob_plot_data[1]
        fig.add_trace(go.Scatter(x=theoretical_quantiles, y=ordered_values, mode='markers', name='데이터 포인트', marker_color='#007BFF'), row=1, col=2)
        fit_line_y = slope * theoretical_quantiles + intercept
        fig.add_trace(go.Scatter(x=theoretical_quantiles, y=fit_line_y, mode='lines', name='적합선', line=dict(color='red', width=2, dash='dash')), row=1, col=2)
    fig.update_yaxes(title_text="데이터 값 (Ordered Values)", row=1, col=2)
    fig.update_xaxes(title_text="이론적 분위수 (Theoretical Quantiles)", row=1, col=2)

    # Box Plot (요청 1)
    # plotly.express를 사용하여 box plot 생성
    #box_fig = px.box(y=data, points="all", color_discrete_sequence=['#007BFF'])
    box_fig = px.box(y=data, color_discrete_sequence=['#007BFF'])
    #box_fig.update_traces(name='데이터', boxmean='sd') # 평균 및 표준편차 표시, 이름 설정
    fig.add_trace(box_fig.data[0], row=2, col=1)
    fig.update_yaxes(title_text="데이터 값", row=2, col=1)

    # Confidence Interval Plot (요청 2)
    if not np.isnan(ci_mean[0]):
        # Minitab 스타일로 신뢰구간을 x축에 표시
        fig.add_trace(go.Scatter(
            x=[mean],
            y=['평균'],
            error_x=dict(
                type='data',
                symmetric=False,
                array=[ci_mean[1] - mean],
                arrayminus=[mean - ci_mean[0]],
                thickness=1.5,
                color='#007BFF'
            ),
            mode='markers', # 마커만 표시하도록 변경
            marker=dict(size=12, color='#007BFF', symbol='circle'),
            name=f'{conf_level_float}% CI'
        ), row=2, col=2)

        # 신뢰구간 양 끝에 텍스트 추가 (add_annotation 사용)
        # 하한값
        fig.add_annotation(x=ci_mean[0], y='평균', text=f"{ci_mean[0]:.4f}",
                           showarrow=False, yshift=-20, font=dict(color="black"), row=2, col=2)
        # 상한값
        fig.add_annotation(x=ci_mean[1], y='평균', text=f"{ci_mean[1]:.4f}",
                           showarrow=False, yshift=-20, font=dict(color="black"), row=2, col=2)

    fig.update_yaxes(showticklabels=False, title_text="", row=2, col=2)
    fig.update_xaxes(title_text="평균 신뢰 구간(Confidence Interval)", row=2, col=2)

    # 가설 평균이 있을 경우, 박스 플롯과 신뢰구간 그래프에 선 추가
    if hypo_mean is not None and str(hypo_mean).strip() != '':
        try:
            hypo_mean_float = float(hypo_mean)
            if np.isfinite(hypo_mean_float):
                fig.add_hline(y=hypo_mean_float, line_dash="dot", line_color="green",
                              annotation=dict(
                                  text=f"가설 평균: {hypo_mean}",
                                  font=dict(color="green")
                              ),
                              annotation_position="bottom right",
                              row=2, col=1)
                # 신뢰구간 플롯에는 수직선(vline)으로 가설 평균 표시
                fig.add_vline(x=hypo_mean_float, line_dash="dot", line_color="green",
                              annotation=dict(
                                  text=f"가설 평균: {hypo_mean}",
                                  font=dict(color="green")
                              ),
                              annotation_position="top right",
                              row=2, col=2)
        except (ValueError, TypeError):
            pass  # hypo_mean이 숫자가 아니면 무시

    fig.update_layout(
        title_text=f"<b>데이터 정규성 검정 결과</b><br>(Shapiro-Wilk P-value: {f'{shapiro_p:.4f}' if shapiro_p is not None else 'N/A'})",
        title_x=0.5,
        showlegend=False,
        height=800,  # 그래프 높이 조정
        bargap=0.01
    )
    apply_plotly_theme(fig, theme)

    # 안전한 이스케이프 HTML 문자열로 직렬화하여 Store에 저장
    stats_html = component_to_html(stats_div)
    return fig, stats_div, stats_html, {'display': 'inline-block', 'marginBottom': '10px', 'padding': '8px 15px', 'backgroundColor': '#6C757D', 'color': 'white', 'border': 'none', 'borderRadius': '5px', 'cursor': 'pointer'}


# --- 분석 결과 다운로드 콜백 (PNG 우선, 미설치/실패 시 오프라인 HTML 폴백) ---
@dash.callback(
    Output("home-stats-download-component", "data"),
    Input("home-stats-download-btn", "n_clicks"),
    State('home-stats-download-store', 'data'),
    prevent_initial_call=True
)
def download_stats_image_final(n_clicks, stats_html):
    if not n_clicks or not stats_html:
        return dash.no_update

    inner_html = stats_html if isinstance(stats_html, str) else component_to_html(stats_html)
    body_html = f'<div style="padding:20px;background-color:#f9f9f9;border-radius:6px;border:1px solid #e2e8f0;">{inner_html}</div>'

    png_bytes, _err = render_html_to_png_bytes(body_html, width=720, height=1100)
    if png_bytes:
        return dcc.send_bytes(png_bytes, "one_sample_t_test_report.png")

    # html2image 미설치 또는 캡처 불가 시 폐쇄망 호환 오프라인 HTML 보고서로 자동 폴백
    offline_html = build_offline_html_report("1표본 t-검정 분석 보고서", inner_html)
    return dcc.send_string(offline_html, "one_sample_t_test_report.html")