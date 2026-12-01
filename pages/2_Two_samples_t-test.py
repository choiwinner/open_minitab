import dash
from dash import dcc, html, register_page
from dash.dependencies import Input, Output, State
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from scipy import stats

from omt_ui.common import (
    component_to_html,
    apply_plotly_theme,
    build_offline_html_report,
    render_html_to_png_bytes,
    parse_numeric_text,
)

register_page(__name__, name="2-Sample t 검정", title="2-Sample t 검정")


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


def calculate_two_sample_power(n1_val, n2_val, diff_val, pooled_sd, alpha, alternative):
    """
    2표본 t-검정 검정력(Power)을 계산합니다.
    - 단측 검정('greater', 'less')에서는 방향 부호를 보존합니다.
    - scipy.stats.nct.cdf가 NaN이거나 수치 불안정 시 정규 근사로 자동 폴백합니다.
    """
    df_v = n1_val + n2_val - 2
    if df_v <= 0 or n1_val <= 0 or n2_val <= 0 or pooled_sd <= 0 or not np.isfinite(pooled_sd):
        return np.nan

    if alternative == 'two-sided':
        effect_d = abs(diff_val) / pooled_sd
    elif alternative == 'greater':
        effect_d = diff_val / pooled_sd
    elif alternative == 'less':
        effect_d = -diff_val / pooled_sd
    else:
        effect_d = abs(diff_val) / pooled_sd

    nc = effect_d * np.sqrt((n1_val * n2_val) / (n1_val + n2_val))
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

# 앱 레이아웃 정의 (기존 레이아웃 유지 + 다운로드 컴포넌트 추가)
layout = html.Div(
    style={'fontFamily': 'Arial, sans-serif', 'maxWidth': '1000px', 'margin': 'auto', 'padding': '20px'},
    children=[
        # 데이터 전달 및 다운로드를 위한 컴포넌트
        dcc.Store(id='stats-download-store-v4'),
        dcc.Download(id='stats-download-component-v4'),

        html.H1(
            "2표본 t-검정 및 정규성 검정", # Updated title
            style={'textAlign': 'center', 'color': '#333'}
        ),

        html.P(
            "두 개의 데이터 열(column)을 복사한 후, 아래 텍스트 상자에 각각 붙여넣으세요. (숫자만, 한 줄에 하나씩)", # Updated instruction
            style={'textAlign': 'center', 'color': '#555'}
        ),

        html.Div([
            html.Button("📋 샘플 데이터 불러오기", id="t2-sample-btn", n_clicks=0,
                        style={'padding': '6px 14px', 'marginRight': '8px', 'borderRadius': '6px', 'border': '1px solid #cbd5e1', 'backgroundColor': '#f8fafc', 'cursor': 'pointer', 'fontWeight': '600'}),
            html.Button("🗑️ 초기화", id="t2-clear-btn", n_clicks=0,
                        style={'padding': '6px 14px', 'borderRadius': '6px', 'border': '1px solid #cbd5e1', 'backgroundColor': '#fff', 'cursor': 'pointer'}),
        ], style={'marginBottom': '10px'}),

        # 데이터 입력을 위한 텍스트 영역 (두 개)
        html.Div([
            html.Div([
                html.Label("데이터 1 (Sample 1):", style={'fontWeight': 'bold', 'marginBottom': '5px'}),
                dcc.Textarea(
                    id='data-input-area-1-v4',
                    placeholder="예:\n10.2\n11.5\n9.8\n...",
                    style={'width': '100%', 'height': '150px', 'fontSize': '16px', 'borderRadius': '5px', 'border': '1px solid #ccc'}
                ),
            ], style={'flex': '1', 'marginRight': '10px'}), # Use flexbox for side-by-side

            html.Div([
                html.Label("데이터 2 (Sample 2):", style={'fontWeight': 'bold', 'marginBottom': '5px'}),
                dcc.Textarea(
                    id='data-input-area-2-v4',
                    placeholder="예:\n9.5\n10.8\n10.0\n...",
                    style={'width': '100%', 'height': '150px', 'fontSize': '16px', 'borderRadius': '5px', 'border': '1px solid #ccc'}
                ),
            ], style={'flex': '1', 'marginLeft': '10px'}), # Use flexbox for side-by-side
        ], style={'display': 'flex', 'marginBottom': '15px'}), # Flex container for textareas

        # 신뢰수준 및 가설 선택을 위한 Div
        html.Div([
            html.Div([
                html.Label("유의 수준 (α):", style={'fontWeight': 'bold'}),
                dcc.Slider(
                    id='significance-level-input-v4',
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
                html.Label("귀무 가설 (Null Hypothesis):", style={'marginRight': '10px', 'fontWeight': 'bold'}),
                dcc.RadioItems(
                    id='hypothesis-selection-radio-v4',
                    options=[
                        {'label': '평균 1 = 평균 2', 'value': 'equal'},
                        {'label': '평균 1 ≤ 평균 2', 'value': 'less_or_equal'},
                        {'label': '평균 1 ≥ 평균 2', 'value': 'greater_or_equal'}
                    ],
                    value='equal', # Default selection
                    inline=True,
                    style={'marginTop': '5px'}
                )
            ], style={'display': 'block', 'marginTop': '10px'}), # Use 'block' for better layout

            html.Div([
                html.Label("t-검정 유형:", style={'marginRight': '10px', 'fontWeight': 'bold'}),
                dcc.RadioItems(
                    id='ttest-type-radio-v4',
                    options=[
                        {'label': "Welch's t-test (등분산 가정 안함)", 'value': 'welch'},
                        {'label': 'Pooled t-test (등분산 가정함)', 'value': 'pooled'},
                        {'label': 'F-검정 후 자동 선택', 'value': 'auto'}
                    ],
                    value='auto',  # 도구 선택기 안내(F-검정 후 자동 판정)와 일치
                    inline=True
                )
            ], style={'display': 'block', 'marginTop': '15px'}),

            # 보고서 스타일 선택 추가
            html.Div([
                html.Label("보고서 스타일:", style={'marginRight': '10px', 'fontWeight': 'bold'}),
                dcc.RadioItems(
                    id='report-style-radio-v4',
                    options=[
                        {'label': '전통적 통계 분석 스타일', 'value': 'traditional'},
                        {'label': '실무형 비즈니스 인사이트 스타일', 'value': 'practical'}
                    ],
                    value='traditional',
                    inline=True,
                    style={'marginTop': '5px'}
                )
            ], style={'display': 'block', 'marginTop': '15px', 'padding': '10px', 'backgroundColor': '#f0f4f8', 'borderRadius': '5px'})
        ], style={'marginTop': '15px', 'marginBottom': '10px'}),

        # 분석 실행 버튼
        html.Button(
            '분석 실행',
            id='run-analysis-button-v4',
            n_clicks=0,
            style={
                'width': '100%',
                'padding': '10px',
                'fontSize': '18px',
                'fontWeight': 'bold',
                'backgroundColor': '#007BFF',
                'color': 'white',
                'border': 'none',
                'borderRadius': '5px',
                'marginTop': '10px',
                'cursor': 'pointer'
            }
        ),

        # 로딩 스피너
        dcc.Loading(
            id="loading-spinner-v4",
            type="circle",
            children=[
                # 이미지 다운로드 버튼 영역 추가
                html.Div([
                    html.Button(
                        "📷 통계 결과 이미지로 다운로드",
                        id="stats-download-btn-v4",
                        style={
                            'marginBottom': '10px', 'padding': '8px 15px', 'backgroundColor': '#6C757D',
                            'color': 'white', 'border': 'none', 'borderRadius': '5px', 'cursor': 'pointer',
                            'display': 'none' # 초기에는 숨김
                        }
                    )
                ]),
                # 통계 결과 출력 영역
                html.Div(id='stats-results-output-v4', style={'marginTop': '20px', 'padding': '15px', 'backgroundColor': '#f9f9f9', 'borderRadius': '5px'}),
                # 그래프 출력 영역
                dcc.Graph(id='normality-plot-graph-v4')
            ]
        ) # This closes the dcc.Loading component
    ]
)

# 콜백 0: 샘플 데이터 불러오기 및 초기화
@dash.callback(
    Output('data-input-area-1-v4', 'value'),
    Output('data-input-area-2-v4', 'value'),
    Input('t2-sample-btn', 'n_clicks'),
    Input('t2-clear-btn', 'n_clicks'),
    prevent_initial_call=True
)
def fill_two_sample_example(_s, _c):
    trig = dash.ctx.triggered_id
    if trig == 't2-sample-btn':
        s1 = "\n".join(["102.4", "101.8", "103.1", "102.9", "101.5", "102.2", "103.5", "102.0", "102.7", "101.9", "102.6", "103.0"])
        s2 = "\n".join(["100.8", "101.2", "100.5", "101.6", "100.9", "100.3", "101.4", "100.7", "101.1", "100.6", "101.0", "100.4"])
        return s1, s2
    if trig == 't2-clear-btn':
        return "", ""
    return dash.no_update, dash.no_update


# 콜백: 버튼 클릭 또는 테마 변경 시 그래프 및 통계 업데이트
@dash.callback(
    [Output('normality-plot-graph-v4', 'figure'),
     Output('stats-results-output-v4', 'children'),
     Output('stats-download-store-v4', 'data'),
     Output('stats-download-btn-v4', 'style')],
    [Input('run-analysis-button-v4', 'n_clicks'),
     Input('app-theme-store', 'data')],
    [State('data-input-area-1-v4', 'value'),
     State('data-input-area-2-v4', 'value'),
     State('hypothesis-selection-radio-v4', 'value'),
     State('significance-level-input-v4', 'value'),
     State('ttest-type-radio-v4', 'value'),
     State('report-style-radio-v4', 'value')]
)
def update_two_sample_analysis(n_clicks, theme, data_string_1, data_string_2, null_hypothesis, alpha_level, ttest_type, report_style):
    # 버튼이 클릭되지 않았거나 입력이 없으면 빈 상태 반환
    if not n_clicks or not (data_string_1 or data_string_2):
        empty_fig = _make_message_fig(
            "두 데이터를 입력하고 '분석 실행' 버튼을 클릭하세요.",
            "결과가 여기에 표시됩니다.",
            theme=theme,
            height=160,
        )
        return empty_fig, "분석 대기 중...", None, {'display': 'none'}

    # 입력된 텍스트 데이터를 파싱 (엑셀 헤더 자동 스킵 · 천단위 쉼표 지원)
    def parse_data(data_str, sample_name):
        try:
            arr = parse_numeric_text(data_str)
            if len(arr) == 0:
                raise ValueError(f"{sample_name} 데이터가 없습니다.")
            return arr
        except ValueError as e:
            raise ValueError(f"오류: {sample_name} 데이터를 파싱할 수 없습니다. 숫자만 입력하세요. ({e})")

    try:
        data1 = parse_data(data_string_1, "Sample 1")
        data2 = parse_data(data_string_2, "Sample 2")
    except ValueError as e:
        error_fig = _make_message_fig("입력 오류", str(e), theme=theme, height=160)
        return error_fig, html.Div(str(e), style={'color': 'red', 'fontWeight': 'bold'}), None, {'display': 'none'}

    # t-검정 및 신뢰구간을 위해 최소 2개 이상의 데이터 필요
    if len(data1) < 2 or len(data2) < 2:
        error_fig = _make_message_fig("데이터 부족", "각 샘플에 대해 2개 이상의 데이터가 필요합니다.", theme=theme, height=160)
        return error_fig, html.Div(f"오류: 각 샘플에 2개 이상의 데이터가 필요합니다. (Sample 1: {len(data1)}개, Sample 2: {len(data2)}개)", style={'color': 'red', 'fontWeight': 'bold'}), None, {'display': 'none'}

    # 유의수준 파싱
    try:
        if alpha_level is None:
            alpha_level = 0.05  # 기본값
        alpha_level_float = float(alpha_level)
        if not (0 < alpha_level_float < 1):
            raise ValueError("유의수준은 0과 1 사이여야 합니다.")
    except (ValueError, TypeError) as e:
        error_fig = _make_message_fig("입력 오류", f"유의 수준 값 오류: {e}", theme=theme, height=160)
        return error_fig, html.Div(f"오류: 유의 수준이 올바르지 않습니다. (입력값: {alpha_level})", style={'color': 'red', 'fontWeight': 'bold'}), None, {'display': 'none'}

    conf_level_float = round((1 - alpha_level_float) * 100, 1)


    # --- 통계량 계산 ---
    results = {}
    for i, data in enumerate([data1, data2]):
        sample_name = f"Sample {i+1}"
        n = len(data)
        mean = np.mean(data)
        std = np.std(data, ddof=1) # 표본 표준편차
        sem = stats.sem(data) # 표준 오차

        # Shapiro-Wilk 정규성 검정
        shapiro_p = None
        shapiro_conclusion = "N < 3 이므로 Shapiro-Wilk 검정을 생략합니다."
        shapiro_conclusion_style = {'color': 'gray', 'fontStyle': 'italic'}

        if n >= 3:
            shapiro_stat, shapiro_p = stats.shapiro(data)
            if shapiro_p > alpha_level_float:
                shapiro_conclusion = f"P-value ({shapiro_p:.4f}) > α ({alpha_level_float}) 이므로, 데이터는 정규분포 가정을 만족합니다."
                shapiro_conclusion_style = {'color': 'green', 'fontWeight': 'bold'}
            else:
                shapiro_conclusion = f"⚠️ 주의: P-value ({shapiro_p:.4f}) ≤ α ({alpha_level_float}) 이므로 정규성 가정이 충족되지 않습니다. 하단 Mann-Whitney U 비모수 검정 결과를 함께 참고하세요."
                shapiro_conclusion_style = {'color': '#d97706', 'fontWeight': 'bold'}
            
        results[sample_name] = {
            'n': n, 'mean': mean, 'median': float(np.median(data)), 'std': std, 'sem': sem,
            'shapiro_p': shapiro_p, 'shapiro_conclusion': shapiro_conclusion,
            'shapiro_conclusion_style': shapiro_conclusion_style
        }

    # --- 2-Sample t-Test ---
    # 기본 옵션은 F-검정 후 자동 선택('auto')이며, 비등분산 시 Welch's t-test(equal_var=False)를 적용합니다.
    # alternative 인자는 'two-sided', 'less', 'greater' 중 하나입니다.

    # 사용자가 선택한 귀무가설을 scipy의 대립가설 파라미터로 변환
    hypothesis_map = {
        'equal': 'two-sided',       # H0: μ1 = μ2  => H1: μ1 ≠ μ2
        'less_or_equal': 'greater', # H0: μ1 ≤ μ2  => H1: μ1 > μ2
        'greater_or_equal': 'less'  # H0: μ1 ≥ μ2  => H1: μ1 < μ2
    }
    alternative_hypothesis = hypothesis_map[null_hypothesis]

    # t-검정 유형 결정
    variance_test_results = []
    equal_var_flag = False  # 기본값: Welch's
    ttest_method_str = "Welch's t-test (등분산 가정 안함)"

    if ttest_type == 'pooled':
        equal_var_flag = True
        ttest_method_str = "Pooled t-test (등분산 가정함)"
    elif ttest_type == 'auto':
        # 등분산 검정 (F-Test)
        var1, var2 = results['Sample 1']['std']**2, results['Sample 2']['std']**2
        n1, n2 = results['Sample 1']['n'], results['Sample 2']['n']

        # 두 분산이 모두 0인 경우 등분산(f_stat=1.0, p=1.0)으로 처리
        if var1 == 0 and var2 == 0:
            f_stat = 1.0
            f_p_value = 1.0
        elif var1 >= var2:
            f_stat = var1 / var2 if var2 > 0 else np.inf
            dfn, dfd = n1 - 1, n2 - 1
            f_p_value = min(1.0, float(stats.f.sf(f_stat, dfn, dfd) * 2)) if np.isfinite(f_stat) else 0.0
        else:
            f_stat = var2 / var1 if var1 > 0 else np.inf
            dfn, dfd = n2 - 1, n1 - 1
            f_p_value = min(1.0, float(stats.f.sf(f_stat, dfn, dfd) * 2)) if np.isfinite(f_stat) else 0.0

        variance_test_results.append(html.H5("등분산 검정 (F-Test)", style={'marginTop': '15px'}))
        variance_test_results.append(html.P(f"F-Value: {f_stat:.3f}, P-Value: {f_p_value:.4f}"))

        if f_p_value < alpha_level_float:
            equal_var_flag = False  # 비등분산 -> Welch's
            ttest_method_str = "Welch's t-test (F-검정 결과: 등분산 가정 안함)"
            variance_test_results.append(html.P(f"결론: P-값({f_p_value:.4f}) < α({alpha_level_float}) 이므로 등분산 가정을 기각합니다.", style={'color': 'red'}))
        else:
            equal_var_flag = True  # 등분산 -> Pooled
            ttest_method_str = "Pooled t-test (F-검정 결과: 등분산 가정함)"
            variance_test_results.append(html.P(f"결론: P-값({f_p_value:.4f}) ≥ α({alpha_level_float}) 이므로 등분산 가정을 기각할 수 없습니다.", style={'color': 'green'}))

    # scipy.stats.ttest_ind 수행
    t_stat, t_p_value = stats.ttest_ind(data1, data2, equal_var=equal_var_flag, alternative=alternative_hypothesis)

    # 비모수 Mann-Whitney U 검정 수행
    try:
        mw_stat, mw_p_value = stats.mannwhitneyu(data1, data2, alternative=alternative_hypothesis)
    except Exception:
        mw_stat, mw_p_value = np.nan, np.nan

    # 자유도(DF) 및 신뢰구간(CI) 계산
    n1, n2 = len(data1), len(data2)
    mean1, mean2 = np.mean(data1), np.mean(data2)
    std1, std2 = np.std(data1, ddof=1), np.std(data2, ddof=1)
    mean_diff = mean1 - mean2

    # 관측 효과크기 기준 검정력(Power) 및 그룹당 필요 표본 크기(N) 계산 (단측 방향 부호 보존)
    pooled_sd_est = np.sqrt(((n1 - 1) * std1**2 + (n2 - 1) * std2**2) / max(1, n1 + n2 - 2))
    if alternative_hypothesis == 'two-sided':
        effect_d_2s_dir = abs(mean_diff) / pooled_sd_est if pooled_sd_est > 0 else 0.0
    elif alternative_hypothesis == 'greater':
        effect_d_2s_dir = mean_diff / pooled_sd_est if pooled_sd_est > 0 else 0.0
    else:  # 'less'
        effect_d_2s_dir = -mean_diff / pooled_sd_est if pooled_sd_est > 0 else 0.0

    obs_power_2s, req_n80_2s, req_n90_2s = np.nan, None, None
    if abs(effect_d_2s_dir) > 1e-6:
        obs_power_2s = calculate_two_sample_power(n1, n2, mean_diff, pooled_sd_est, alpha_level_float, alternative_hypothesis)
        if effect_d_2s_dir > 1e-6:
            for cand_n in range(2, 2001):
                pw = calculate_two_sample_power(cand_n, cand_n, mean_diff, pooled_sd_est, alpha_level_float, alternative_hypothesis)
                if req_n80_2s is None and pw >= 0.80:
                    req_n80_2s = cand_n
                if req_n90_2s is None and pw >= 0.90:
                    req_n90_2s = cand_n
                    break

    if equal_var_flag:
        df_test = n1 + n2 - 2
        sp = np.sqrt(((n1 - 1) * std1**2 + (n2 - 1) * std2**2) / df_test)
        se_diff = sp * np.sqrt(1 / n1 + 1 / n2)
    else:  # Welch's t-test
        s1_sq_n1 = std1**2 / n1
        s2_sq_n2 = std2**2 / n2
        se_diff = np.sqrt(s1_sq_n1 + s2_sq_n2)
        # Welch-Satterthwaite 자유도 근사식
        numerator = (s1_sq_n1 + s2_sq_n2)**2
        denominator = (s1_sq_n1**2 / (n1 - 1)) + (s2_sq_n2**2 / (n2 - 1))
        df_test = numerator / denominator if denominator > 0 else np.nan

    if se_diff > 0 and not np.isnan(df_test):
        t_critical = stats.t.ppf(1 - alpha_level_float / 2, df_test)
        margin_of_error = t_critical * se_diff
        ci_diff = (mean_diff - margin_of_error, mean_diff + margin_of_error)
    else:
        ci_diff = (mean_diff, mean_diff)

    ci_diff_note = f"차이에 대한 {conf_level_float}% CI (평균1 - 평균2): "

    # --- 통계 결과 Div 생성 ---
    stats_div_children = []

    if report_style == 'practical':
        # [실무형 보고서 스타일]
        stats_div_children.append(html.H4("🏭 실무형 분석 인사이트 리포트", style={'borderBottom': '2px solid #007BFF', 'paddingBottom': '10px', 'color': '#007BFF'}))

        # 1. 데이터 건전성 검증 (n=2 시 shapiro_p None 방어 및 alpha_level_float 반영)
        stats_div_children.append(html.H5("✅ 데이터 분석 전제 조건 검증", style={'marginTop': '20px'}))
        shapiro_p1 = results['Sample 1']['shapiro_p']
        shapiro_p2 = results['Sample 2']['shapiro_p']
        if shapiro_p1 is None or shapiro_p2 is None:
            normality_li_text = "데이터 분포(정규성): 검정 생략 (N < 3인 표본이 포함되어 Shapiro-Wilk 정규성 검정을 수행할 수 없습니다.)"
        elif shapiro_p1 > alpha_level_float and shapiro_p2 > alpha_level_float:
            normality_li_text = f"데이터 분포(정규성): 정상 (α={alpha_level_float} 기준 분석에 적합한 데이터 분포를 가지고 있습니다.)"
        else:
            normality_li_text = f"데이터 분포(정규성): 주의 (α={alpha_level_float} 기준 일부 데이터가 정규분포에서 벗어나 있으므로 표본 크기 및 비모수 검정 결과를 함께 고려하세요.)"
        variance_status = "동일" if equal_var_flag else "다름"

        check_list = [
            html.Li(normality_li_text),
            html.Li(f"데이터 산포(등분산): {variance_status} (두 그룹의 데이터 퍼짐 정도가 {variance_status} 것으로 판단되어 그에 맞는 분석 기법을 적용했습니다.)")
        ]
        stats_div_children.append(html.Ul(check_list, style={'paddingLeft': '20px', 'lineHeight': '1.6'}))

        # 2. 핵심 분석 결과 (현장 언어로 번역)
        stats_div_children.append(html.H5("📈 공정 유의차 분석 결과", style={'marginTop': '20px'}))

        diff_val = mean1 - mean2
        diff_percent = (abs(diff_val) / abs(mean2) * 100.0) if mean2 != 0 else 0.0

        if not np.isnan(t_p_value) and t_p_value < alpha_level_float:
            result_main_nodes = ["두 공정(그룹) 간에는 통계적으로 ", html.B("명확한 차이"), "가 존재합니다."]
            result_insight = f"이 차이는 단순한 데이터 흔들림(산포)에 의한 우연일 가능성이 {t_p_value*100:.2f}% 미만으로 매우 낮습니다. 즉, 현재 관측된 {abs(diff_val):.4f} ({diff_percent:.1f}%)의 차이는 실무적으로 유의미한 변화로 간주할 수 있습니다."
            conclusion_style = {'backgroundColor': '#e8f5e9', 'padding': '15px', 'borderRadius': '5px', 'borderLeft': '5px solid #2e7d32'}
        else:
            result_main_nodes = ["두 공정(그룹) 간에는 통계적으로 ", html.B("유의미한 차이가 없습니다"), "."]
            result_insight = f"현재 관측된 {abs(diff_val):.4f}의 차이는 데이터의 일상적인 변동 범위 내에 있습니다. 즉, 실제 공정상의 변화라기보다 우연히 발생했을 가능성이 높으므로 추가 조치보다는 현재 수준 유지를 권장합니다."
            conclusion_style = {'backgroundColor': '#fff3e0', 'padding': '15px', 'borderRadius': '5px', 'borderLeft': '5px solid #ef6c00'}

        stats_div_children.append(html.Div([
            html.P(result_main_nodes, style={'fontSize': '1.1rem'}),
            html.P(result_insight)
        ], style=conclusion_style))

        # 3. 상세 지표 요약
        stats_div_children.append(html.H5("🔍 상세 비교 지표", style={'marginTop': '20px'}))
        stats_div_children.append(html.Table([
            html.Tr([html.Td("평균 차이 (Δ)"), html.Td(f"{diff_val:.4f}", style={'textAlign': 'right', 'fontWeight': 'bold'})]),
            html.Tr([html.Td(f"차이의 {conf_level_float}% 신뢰구간"), html.Td(f"({ci_diff[0]:.4f} ~ {ci_diff[1]:.4f})", style={'textAlign': 'right'})]),
            html.Tr([html.Td("P-Value (확률값)"), html.Td(f"{t_p_value:.4f}" if not np.isnan(t_p_value) else "N/A", style={'textAlign': 'right'})]),
        ], style={'width': '100%', 'marginTop': '10px', 'borderCollapse': 'collapse'}))

        stats_div_children.append(html.P(f"* 본 리포트는 설정된 유의수준(α={alpha_level_float})을 기준으로 자동 생성한 분석 의견입니다.", style={'fontSize': '0.8rem', 'color': '#888', 'marginTop': '20px'}))

    else:
        # [전통적 통계 분석 스타일] - 기존 로직
        # Summary Statistics for Sample 1
        stats_div_children.append(html.H4("요약 통계량 (Sample 1)", style={'borderBottom': '1px solid #ddd', 'paddingBottom': '5px'}))
        stats_div_children.append(html.Table([
            html.Tr([html.Td("데이터 개수 (N)"), html.Td(f"{results['Sample 1']['n']}", style={'textAlign': 'right', 'fontWeight': 'bold'})]),
            html.Tr([html.Td("평균 (Mean)"), html.Td(f"{results['Sample 1']['mean']:.4f}", style={'textAlign': 'right', 'fontWeight': 'bold'})]),
            html.Tr([html.Td("표준편차 (StDev)"), html.Td(f"{results['Sample 1']['std']:.4f}", style={'textAlign': 'right', 'fontWeight': 'bold'})]),
        ], style={'width': '300px'}))
        shapiro_p_text_1 = f"{results['Sample 1']['shapiro_p']:.4f}" if results['Sample 1']['shapiro_p'] is not None else 'N < 3'
        stats_div_children.append(html.H5("정규성 검정 (Shapiro-Wilk)", style={'marginTop': '10px'}))
        stats_div_children.append(html.P(f"P-value: {shapiro_p_text_1}"))
        stats_div_children.append(html.P(results['Sample 1']['shapiro_conclusion'], style=results['Sample 1']['shapiro_conclusion_style']))

        # Summary Statistics for Sample 2
        stats_div_children.append(html.H4("요약 통계량 (Sample 2)", style={'marginTop': '20px', 'borderBottom': '1px solid #ddd', 'paddingBottom': '5px'}))
        stats_div_children.append(html.Table([
            html.Tr([html.Td("데이터 개수 (N)"), html.Td(f"{results['Sample 2']['n']}", style={'textAlign': 'right', 'fontWeight': 'bold'})]),
            html.Tr([html.Td("평균 (Mean)"), html.Td(f"{results['Sample 2']['mean']:.4f}", style={'textAlign': 'right', 'fontWeight': 'bold'})]),
            html.Tr([html.Td("표준편차 (StDev)"), html.Td(f"{results['Sample 2']['std']:.4f}", style={'textAlign': 'right', 'fontWeight': 'bold'})]),
        ], style={'width': '300px'}))
        shapiro_p_text_2 = f"{results['Sample 2']['shapiro_p']:.4f}" if results['Sample 2']['shapiro_p'] is not None else 'N < 3'
        stats_div_children.append(html.H5("정규성 검정 (Shapiro-Wilk)", style={'marginTop': '10px'}))
        stats_div_children.append(html.P(f"P-value: {shapiro_p_text_2}"))
        stats_div_children.append(html.P(results['Sample 2']['shapiro_conclusion'], style=results['Sample 2']['shapiro_conclusion_style']))

        # Hypothesis Test Results
        stats_div_children.append(html.H4("가설 검정 결과 (Hypothesis Test Result)", style={'marginTop': '20px', 'borderBottom': '1px solid #ddd', 'paddingBottom': '5px'}))
        
        # 가설 정의
        null_hypo_text = {
            'equal': "귀무가설 (H0): 평균 1 = 평균 2",
            'less_or_equal': "귀무가설 (H0): 평균 1 ≤ 평균 2",
            'greater_or_equal': "귀무가설 (H0): 평균 1 ≥ 평균 2"
        }
        alt_hypo_text = {
            'equal': "대립가설 (H1): 평균 1 ≠ 평균 2",
            'less_or_equal': "대립가설 (H1): 평균 1 > 평균 2",
            'greater_or_equal': "대립가설 (H1): 평균 1 < 평균 2"
        }
        stats_div_children.append(html.P(null_hypo_text[null_hypothesis]))
        stats_div_children.append(html.P(alt_hypo_text[null_hypothesis]))
        stats_div_children.append(html.P(f"유의수준 (α): {alpha_level_float}"))

        # 등분산 검정 결과가 있으면 추가
        stats_div_children.extend(variance_test_results)

        # 가설 검정 결론
        if np.isnan(t_p_value):
            conclusion_text = "결론: 두 표본의 분산이 모두 0이어서 t-검정 P-값을 산출할 수 없습니다."
            conclusion_style = {'color': '#d97706', 'fontWeight': 'bold', 'marginTop': '10px'}
        elif t_p_value < alpha_level_float:
            conclusion_text = f"결론: P-값 ({t_p_value:.4f})이 유의수준 ({alpha_level_float})보다 작으므로, '{null_hypo_text[null_hypothesis]}' 을 기각합니다."
            conclusion_style = {'color': 'red', 'fontWeight': 'bold', 'marginTop': '10px'}
        else:
            conclusion_text = f"결론: P-값 ({t_p_value:.4f})이 유의수준 ({alpha_level_float})보다 크거나 같으므로, '{null_hypo_text[null_hypothesis]}' 을 기각할 수 없습니다."
            conclusion_style = {'color': 'green', 'fontWeight': 'bold', 'marginTop': '10px'}

        stats_div_children.append(html.P(f"수행된 검정: {ttest_method_str}", style={'fontStyle': 'italic', 'color': '#555', 'marginTop': '10px'}))
        stats_div_children.append(html.Table([
            html.Tr([html.Td("평균 1 / 중앙값 1"), html.Td(f"{results['Sample 1']['mean']:.4f} / {results['Sample 1']['median']:.4f}", style={'textAlign': 'right'})]),
            html.Tr([html.Td("평균 2 / 중앙값 2"), html.Td(f"{results['Sample 2']['mean']:.4f} / {results['Sample 2']['median']:.4f}", style={'textAlign': 'right'})]),
            html.Tr([html.Td("평균 차이 (Mean Diff)"), html.Td(f"{results['Sample 1']['mean'] - results['Sample 2']['mean']:.4f}", style={'textAlign': 'right', 'fontWeight': 'bold'})]),
            html.Tr([html.Td("t-Value"), html.Td(f"{t_stat:.3f}" if not np.isnan(t_stat) else "N/A", style={'textAlign': 'right', 'fontWeight': 'bold'})]),
            html.Tr([html.Td("t-검정 P-Value"), html.Td(f"{t_p_value:.4f}" if not np.isnan(t_p_value) else "N/A", style={'textAlign': 'right', 'fontWeight': 'bold'})]),
            html.Tr([html.Td("자유도 (DF)"), html.Td(f"{df_test:.2f}" if not np.isnan(df_test) else "N/A", style={'textAlign': 'right', 'fontWeight': 'bold'})]),
            html.Tr([html.Td("Mann-Whitney U P-Value (비모수)"), html.Td(f"{mw_p_value:.4f}" if not np.isnan(mw_p_value) else "-", style={'textAlign': 'right', 'fontWeight': 'bold', 'color': '#0284c7'})]),
        ], style={'width': '360px', 'marginTop': '10px'}))

        stats_div_children.append(html.P(conclusion_text, style=conclusion_style))

        stats_div_children.append(html.H5(f"{conf_level_float}% 신뢰 구간 (Confidence Interval for Difference)", style={'marginTop': '15px'}))
        stats_div_children.append(html.P([
            ci_diff_note,
            html.B(f"({ci_diff[0]:.4f}, {ci_diff[1]:.4f})") if not np.isnan(ci_diff[0]) else ""
        ]))
        if not np.isnan(obs_power_2s):
            if effect_d_2s_dir > 1e-6:
                n80_txt = f"{req_n80_2s}개" if req_n80_2s else "2000+개"
                n90_txt = f"{req_n90_2s}개" if req_n90_2s else "2000+개"
            else:
                n80_txt = "산출 불가 (대립가설과 반대 방향)"
                n90_txt = "산출 불가 (대립가설과 반대 방향)"
            stats_div_children.append(html.H5("⚡ 검정력 및 필요 표본 크기 (Power & Sample Size)", style={'marginTop': '15px'}))
            stats_div_children.append(html.P(
                f"관측된 차이(Δ = {mean_diff:.4f}, 방향 효과크기 d = {effect_d_2s_dir:.3f}) 기준: "
                f"현재 검정력 = {obs_power_2s*100:.1f}%  |  "
                f"80% 검정력 그룹당 필요 샘플 수 = {n80_txt}  |  "
                f"90% 검정력 그룹당 필요 샘플 수 = {n90_txt}",
                style={'color': '#334155', 'fontSize': '14px'}
            ))

    stats_div = html.Div(stats_div_children)


    # --- Plotly 그래프 생성 (2x2 subplots) ---
    fig = make_subplots(
        rows=3, cols=2,
        subplot_titles=(
            "Sample 1 히스토그램 (Fitted Normal Distribution)", "Sample 1 정규 확률도 (Normal Probability Plot)",
            "Sample 2 히스토그램 (Fitted Normal Distribution)", "Sample 2 정규 확률도 (Normal Probability Plot)",
            "데이터 비교 박스 플롯 (Box Plot)", f"{conf_level_float}% 평균 차이의 신뢰 구간"
        ),
        vertical_spacing=0.1
    )

    # Helper function to add plots for a single sample
    def add_sample_plots(fig, data, sample_name, row_offset, color):
        n = len(data)
        mean = np.mean(data)
        std = np.std(data, ddof=1)

        # Histogram
        fig.add_trace(
            go.Histogram(
                x=data,
                name=f'{sample_name} 데이터',
                histnorm='probability density',
                marker_color=color,
                opacity=0.7,
                showlegend=False
            ),
            row=row_offset, col=1
        )
        if std > 0 and not np.isnan(std):
            x_curve = np.linspace(data.min() - std, data.max() + std, 100)
            y_curve = stats.norm.pdf(x_curve, mean, std)
            fig.add_trace(
                go.Scatter(
                    x=x_curve,
                    y=y_curve,
                    mode='lines',
                    name=f'{sample_name} 정규분포 곡선',
                    line=dict(color='red', width=2),
                    showlegend=False
                ),
                row=row_offset, col=1
            )
        fig.update_yaxes(title_text="밀도 (Density)", row=row_offset, col=1)
        fig.update_xaxes(title_text="데이터 값", row=row_offset, col=1)

        # Q-Q Plot
        if n >= 2:
            prob_plot_data = stats.probplot(data, dist="norm")
            theoretical_quantiles = prob_plot_data[0][0]
            ordered_values = prob_plot_data[0][1]
            slope, intercept, r = prob_plot_data[1]

            fig.add_trace(
                go.Scatter(
                    x=theoretical_quantiles,
                    y=ordered_values,
                    mode='markers',
                    name=f'{sample_name} 데이터 포인트',
                    marker_color=color,
                    showlegend=False
                ),
                row=row_offset, col=2
            )
            fit_line_y = slope * theoretical_quantiles + intercept
            fig.add_trace(
                go.Scatter(
                    x=theoretical_quantiles,
                    y=fit_line_y,
                    mode='lines',
                    name=f'{sample_name} 적합선',
                    line=dict(color='red', width=2, dash='dash'),
                    showlegend=False
                ),
                row=row_offset, col=2
            )
        fig.update_yaxes(title_text="데이터 값 (Ordered Values)", row=row_offset, col=2)
        fig.update_xaxes(title_text="이론적 분위수 (Theoretical Quantiles)", row=row_offset, col=2)

    add_sample_plots(fig, data1, "Sample 1", 1, '#007BFF')
    add_sample_plots(fig, data2, "Sample 2", 2, '#28A745') # Different color for Sample 2

    # Box Plot for comparing two samples (go.Box 직접 사용으로 pandas groupby 호환성 보장)
    fig.add_trace(go.Box(y=data1, name='Sample 1', marker_color='#007BFF', boxpoints='outliers'), row=3, col=1)
    fig.add_trace(go.Box(y=data2, name='Sample 2', marker_color='#28A745', boxpoints='outliers'), row=3, col=1)
    fig.update_yaxes(title_text="데이터 값", row=3, col=1)
    fig.update_xaxes(title_text="", row=3, col=1)

    # Confidence Interval Plot for the difference
    if not np.isnan(ci_diff[0]):
        fig.add_trace(go.Scatter(
            x=[mean_diff],
            y=['평균 차이'],
            error_x=dict(
                type='data', symmetric=False,
                array=[ci_diff[1] - mean_diff],
                arrayminus=[mean_diff - ci_diff[0]],
                thickness=1.5, color='#EF553B'
            ),
            mode='markers',
            marker=dict(size=12, color='#EF553B', symbol='circle'),
        ), row=3, col=2)

        # Add annotations for CI values
        fig.add_annotation(x=ci_diff[0], y='평균 차이', text=f"{ci_diff[0]:.4f}", showarrow=False, yshift=-20, font=dict(color="black"), row=3, col=2)
        fig.add_annotation(x=ci_diff[1], y='평균 차이', text=f"{ci_diff[1]:.4f}", showarrow=False, yshift=-20, font=dict(color="black"), row=3, col=2)

        # 차이 = 0 기준선 표시 (귀무가설 기준선)
        fig.add_vline(x=0, line_dash="dot", line_color="green",
                      annotation=dict(text="차이 = 0", font=dict(color="green")),
                      annotation_position="top right",
                      row=3, col=2)

    fig.update_yaxes(showticklabels=False, title_text="", row=3, col=2)
    fig.update_xaxes(title_text="신뢰 구간 (평균1 - 평균2)", row=3, col=2)

    fig.update_layout(
        title_text="<b>2표본 t-검정 및 정규성 검정 결과</b>",
        title_x=0.5,
        showlegend=False,
        height=1200,  # 3x2 그래프 높이
        bargap=0.01
    )
    apply_plotly_theme(fig, theme)

    # 안전한 이스케이프 HTML 문자열로 직렬화하여 Store에 저장
    stats_html = component_to_html(stats_div)
    return fig, stats_div, stats_html, {'display': 'inline-block', 'marginBottom': '10px', 'padding': '8px 15px', 'backgroundColor': '#6C757D', 'color': 'white', 'border': 'none', 'borderRadius': '5px', 'cursor': 'pointer'}


# --- 분석 결과 다운로드 콜백 (PNG 우선, 미설치/실패 시 오프라인 HTML 폴백) ---
@dash.callback(
    Output("stats-download-component-v4", "data"),
    Input("stats-download-btn-v4", "n_clicks"),
    State('stats-download-store-v4', 'data'),
    prevent_initial_call=True
)
def download_stats_image_final(n_clicks, stats_html):
    if not n_clicks or not stats_html:
        return dash.no_update

    inner_html = stats_html if isinstance(stats_html, str) else component_to_html(stats_html)
    body_html = f'<div style="padding:20px;background-color:#f9f9f9;border-radius:6px;border:1px solid #e2e8f0;">{inner_html}</div>'

    png_bytes, _err = render_html_to_png_bytes(body_html, width=720, height=1300)
    if png_bytes:
        return dcc.send_bytes(png_bytes, "two_sample_t_test_report.png")

    # html2image 미설치 또는 캡처 불가 시 폐쇄망 호환 오프라인 HTML 보고서로 자동 폴백
    offline_html = build_offline_html_report("2표본 t-검정 분석 보고서", inner_html)
    return dcc.send_string(offline_html, "two_sample_t_test_report.html")
