import dash
from dash import dcc, html, register_page, Input, Output, State
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from scipy import stats
import re
from datetime import datetime

register_page(__name__, path='/variance-test', name='분산(산포) 비교 검정', title='분산(산포) 비교 검정')

SAMPLE_VAR_G1 = """100.8
98.4
101.9
97.6
102.5
99.1
101.4
98.2
100.5
102.1
97.9
101.2"""

SAMPLE_VAR_G2 = """100.1
99.7
100.4
99.8
100.2
99.6
100.3
99.9
100.1
99.8
100.2
100.0"""


def component_to_html(component):
    if component is None or isinstance(component, bool):
        return ""
    if isinstance(component, (str, int, float)):
        return str(component)
    if isinstance(component, list):
        return "".join(component_to_html(c) for c in component)
    if hasattr(component, 'to_plotly_json'):
        d = component.to_plotly_json()
    elif isinstance(component, dict):
        d = component
    else:
        return str(component)

    tag_name = d.get('type', 'div').lower()
    props = d.get('props', {})
    style_dict = props.get('style', {})
    style_parts = []
    for k, v in style_dict.items():
        k_kebab = re.sub('([A-Z])', r'-\1', k).lower()
        style_parts.append(f"{k_kebab}:{v}")
    style_str = f' style="{"; ".join(style_parts)}"' if style_parts else ""
    class_name = props.get('className', '')
    class_str = f' class="{class_name}"' if class_name else ""
    children = props.get('children', [])
    if tag_name in ['br', 'hr', 'img', 'input']:
        return f"<{tag_name}{class_str}{style_str} />"
    return f"<{tag_name}{class_str}{style_str}>{component_to_html(children)}</{tag_name}>"


layout = html.Div(
    style={'fontFamily': 'Arial, sans-serif', 'maxWidth': '1150px', 'margin': 'auto', 'padding': '20px'},
    children=[
        dcc.Store(id='var-download-store'),
        dcc.Download(id='var-download-component'),

        html.H1("📐 분산(산포) 비교 검정 (Test for Equal Variances)", style={'textAlign': 'center', 'color': '#333'}),
        html.P(
            "두 개 이상의 공정·그룹 간 산포(표준편차·분산)가 동일한지, 또는 개선 후 산포가 유의미하게 줄어들었는지 검정합니다.",
            style={'textAlign': 'center', 'color': '#555', 'marginBottom': '20px'}
        ),

        html.Div([
            html.H5("💡 산포 비교 검정 안내", style={'fontWeight': 'bold', 'color': '#0056b3', 'marginBottom': '8px'}),
            html.Ul([
                html.Li([html.B("F-검정 (2그룹 비교): "), "두 그룹이 정규분포를 따를 때 표준편차 비율(σ₁/σ₂)과 분산 비율(σ₁²/σ₂²)의 신뢰구간 및 유의확률을 정확히 계산합니다."]),
                html.Li([html.B("Bartlett 검정: "), "정규분포를 따르는 2개 이상 그룹의 등분산성을 높은 검정력으로 비교합니다."]),
                html.Li([html.B("Levene 검정 (중앙값 기준): "), "데이터가 정규분포에서 다소 벗어나더라도 안정적으로 산포 차이를 판별합니다."]),
            ], style={'marginBottom': '0', 'fontSize': '14px', 'color': '#444'})
        ], style={'padding': '15px 20px', 'backgroundColor': '#e7f1ff', 'borderRadius': '8px', 'borderLeft': '5px solid #0056b3', 'marginBottom': '20px'}),

        html.Div([
            html.Button("📋 샘플 데이터 불러오기 (개선 전/후 산포 비교)", id="var-sample-btn", n_clicks=0,
                        style={'padding': '6px 14px', 'marginRight': '8px', 'borderRadius': '6px', 'border': '1px solid #cbd5e1', 'backgroundColor': '#f8fafc', 'cursor': 'pointer', 'fontWeight': 'bold'}),
            html.Button("🗑️ 초기화", id="var-clear-btn", n_clicks=0,
                        style={'padding': '6px 14px', 'borderRadius': '6px', 'border': '1px solid #cbd5e1', 'backgroundColor': '#fff', 'cursor': 'pointer'}),
        ], style={'marginBottom': '12px'}),

        # 4개 그룹 입력창 (3, 4번은 선택)
        html.Div([
            html.Div([
                dcc.Input(id='var-name-1', type='text', value='기존 공정 (그룹 1)', style={'width': '100%', 'fontWeight': 'bold', 'marginBottom': '6px', 'padding': '5px', 'borderRadius': '4px', 'border': '1px solid #ccc'}),
                dcc.Textarea(id='var-data-1', value=SAMPLE_VAR_G1, placeholder="숫자 입력...", style={'width': '100%', 'height': '165px', 'fontFamily': 'monospace', 'padding': '8px', 'borderRadius': '6px', 'border': '1px solid #ccc'})
            ], style={'flex': '1'}),
            html.Div([
                dcc.Input(id='var-name-2', type='text', value='개선 공정 (그룹 2)', style={'width': '100%', 'fontWeight': 'bold', 'marginBottom': '6px', 'padding': '5px', 'borderRadius': '4px', 'border': '1px solid #ccc'}),
                dcc.Textarea(id='var-data-2', value=SAMPLE_VAR_G2, placeholder="숫자 입력...", style={'width': '100%', 'height': '165px', 'fontFamily': 'monospace', 'padding': '8px', 'borderRadius': '6px', 'border': '1px solid #ccc'})
            ], style={'flex': '1'}),
            html.Div([
                dcc.Input(id='var-name-3', type='text', value='그룹 3 (선택)', style={'width': '100%', 'fontWeight': 'bold', 'marginBottom': '6px', 'padding': '5px', 'borderRadius': '4px', 'border': '1px solid #ccc'}),
                dcc.Textarea(id='var-data-3', value='', placeholder="(선택) 3개 이상 그룹 비교 시 입력", style={'width': '100%', 'height': '165px', 'fontFamily': 'monospace', 'padding': '8px', 'borderRadius': '6px', 'border': '1px solid #ccc'})
            ], style={'flex': '1'}),
            html.Div([
                dcc.Input(id='var-name-4', type='text', value='그룹 4 (선택)', style={'width': '100%', 'fontWeight': 'bold', 'marginBottom': '6px', 'padding': '5px', 'borderRadius': '4px', 'border': '1px solid #ccc'}),
                dcc.Textarea(id='var-data-4', value='', placeholder="(선택) 4개 그룹 비교 시 입력", style={'width': '100%', 'height': '165px', 'fontFamily': 'monospace', 'padding': '8px', 'borderRadius': '6px', 'border': '1px solid #ccc'})
            ], style={'flex': '1'}),
        ], style={'display': 'flex', 'gap': '12px', 'marginBottom': '18px'}),

        # 옵션 영역
        html.Div([
            html.Div([
                html.Label("유의 수준 (α):", style={'fontWeight': 'bold', 'display': 'block'}),
                dcc.Slider(id='var-alpha-slider', min=0.01, max=0.10, step=0.01, value=0.05,
                           marks={val: f'{val:.2f}' for val in [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10]},
                           tooltip={"placement": "bottom", "always_visible": True})
            ], style={'flex': '1', 'marginRight': '25px'}),

            html.Div([
                html.Label("2그룹 비교 시 대립 가설 (F-검정 방향):", style={'fontWeight': 'bold', 'display': 'block', 'marginBottom': '6px'}),
                dcc.RadioItems(
                    id='var-alt-radio',
                    options=[
                        {'label': ' 양측 검정: σ₁ ≠ σ₂ (산포가 서로 다름)', 'value': 'two-sided'},
                        {'label': ' 단측 검정: σ₁ > σ₂ (그룹 1 산포가 그룹 2보다 큼 / 그룹 2 산포 감소)', 'value': 'greater'},
                        {'label': ' 단측 검정: σ₁ < σ₂ (그룹 1 산포가 그룹 2보다 작음)', 'value': 'less'},
                    ],
                    value='two-sided',
                    style={'lineHeight': '1.7', 'fontSize': '14px'}
                )
            ], style={'flex': '1.3'})
        ], style={'display': 'flex', 'padding': '16px 20px', 'backgroundColor': '#f8f9fa', 'borderRadius': '8px', 'border': '1px solid #e9ecef', 'marginBottom': '18px'}),

        html.Button(
            "분산(산포) 비교 검정 실행",
            id='var-run-btn',
            n_clicks=0,
            style={'width': '100%', 'padding': '12px', 'fontSize': '18px', 'fontWeight': 'bold', 'backgroundColor': '#007BFF', 'color': 'white', 'border': 'none', 'borderRadius': '6px', 'cursor': 'pointer'}
        ),

        dcc.Loading(
            type="circle",
            children=[
                html.Div([
                    html.Button(
                        "📥 산포 검정 리포트 다운로드 (HTML)",
                        id="var-download-btn",
                        style={'marginTop': '15px', 'marginBottom': '10px', 'padding': '8px 16px', 'backgroundColor': '#198754', 'color': 'white', 'border': 'none', 'borderRadius': '5px', 'cursor': 'pointer', 'fontWeight': 'bold', 'display': 'none'}
                    )
                ]),
                html.Div(id='var-results-output', style={'marginTop': '15px', 'padding': '20px', 'backgroundColor': '#f9f9f9', 'borderRadius': '8px'}),
                dcc.Graph(id='var-plot-graph', style={'marginTop': '15px'})
            ]
        )
    ]
)


@dash.callback(
    Output('var-name-1', 'value'), Output('var-data-1', 'value'),
    Output('var-name-2', 'value'), Output('var-data-2', 'value'),
    Output('var-name-3', 'value'), Output('var-data-3', 'value'),
    Output('var-name-4', 'value'), Output('var-data-4', 'value'),
    Input('var-sample-btn', 'n_clicks'),
    Input('var-clear-btn', 'n_clicks'),
    prevent_initial_call=True
)
def fill_var_sample(_s, _c):
    trig = dash.ctx.triggered_id
    if trig == 'var-sample-btn':
        return '기존 공정 (그룹 1)', SAMPLE_VAR_G1, '개선 공정 (그룹 2)', SAMPLE_VAR_G2, '그룹 3 (선택)', '', '그룹 4 (선택)', ''
    if trig == 'var-clear-btn':
        return '그룹 1', '', '그룹 2', '', '그룹 3 (선택)', '', '그룹 4 (선택)', ''
    return (dash.no_update,) * 8


@dash.callback(
    Output('var-plot-graph', 'figure'),
    Output('var-results-output', 'children'),
    Output('var-download-store', 'data'),
    Output('var-download-btn', 'style'),
    Input('var-run-btn', 'n_clicks'),
    State('var-name-1', 'value'), State('var-data-1', 'value'),
    State('var-name-2', 'value'), State('var-data-2', 'value'),
    State('var-name-3', 'value'), State('var-data-3', 'value'),
    State('var-name-4', 'value'), State('var-data-4', 'value'),
    State('var-alpha-slider', 'value'),
    State('var-alt-radio', 'value')
)
def run_variance_test(n_clicks, n1, d1, n2, d2, n3, d3, n4, d4, alpha, alt_mode):
    if n_clicks == 0:
        empty_fig = go.Figure()
        empty_fig.update_layout(
            title="그룹별 데이터를 입력하고 '분산(산포) 비교 검정 실행' 버튼을 클릭하세요.",
            height=160,
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            font={'color': '#888'}, xaxis={'visible': False}, yaxis={'visible': False},
            annotations=[{'text': '기본 예제 데이터가 입력되어 있습니다. 버튼을 눌러 바로 실행해 보세요.', 'xref': 'paper', 'yref': 'paper', 'showarrow': False, 'font': {'size': 15, 'color': '#888'}}]
        )
        return empty_fig, "분석 대기 중... (상단의 '분산(산포) 비교 검정 실행' 버튼을 클릭하세요)", None, {'display': 'none'}

    alpha_val = float(alpha) if alpha is not None else 0.05
    conf_pct = (1.0 - alpha_val) * 100.0

    raw_inputs = [(n1, d1, 1), (n2, d2, 2), (n3, d3, 3), (n4, d4, 4)]
    names, groups = [], []
    for g_name, g_str, idx in raw_inputs:
        if not g_str or not g_str.strip():
            continue
        clean_name = (g_name.strip() if g_name and g_name.strip() else f"그룹 {idx}").replace("(선택)", "").strip()
        try:
            vals = [float(tok) for tok in re.split(r'[\s,;]+', g_str.strip()) if tok]
        except ValueError:
            err = f"오류: '{clean_name}'에 숫자가 아닌 값이 포함되어 있습니다."
            return go.Figure(layout=dict(height=140, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', xaxis=dict(visible=False), yaxis=dict(visible=False))), html.Div(err, style={'color': 'red', 'fontWeight': 'bold'}), None, {'display': 'none'}
        if len(vals) < 2:
            err = f"오류: '{clean_name}'의 데이터가 부족합니다 ({len(vals)}개). 최소 2개 이상 입력해 주세요."
            return go.Figure(layout=dict(height=140, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', xaxis=dict(visible=False), yaxis=dict(visible=False))), html.Div(err, style={'color': 'red', 'fontWeight': 'bold'}), None, {'display': 'none'}
        names.append(clean_name)
        groups.append(np.array(vals, dtype=float))

    k = len(groups)
    if k < 2:
        err = "오류: 산포를 비교하려면 최소 2개 이상의 그룹에 데이터를 입력해야 합니다."
        return go.Figure(layout=dict(height=140, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', xaxis=dict(visible=False), yaxis=dict(visible=False))), html.Div(err, style={'color': 'red', 'fontWeight': 'bold'}), None, {'display': 'none'}

    # 그룹별 표준편차, 분산, 카이제곱 기반 표준편차 신뢰구간 계산
    group_rows = []
    sds, ci_lows, ci_highs = [], [], []
    for name, g in zip(names, groups):
        ni = len(g)
        dfi = ni - 1
        mi = float(np.mean(g))
        sdi = float(np.std(g, ddof=1))
        vari = sdi ** 2
        chi2_low = stats.chi2.ppf(1.0 - alpha_val / 2.0, dfi)
        chi2_high = stats.chi2.ppf(alpha_val / 2.0, dfi)
        sd_ci_l = sdi * np.sqrt(dfi / chi2_low) if chi2_low > 0 else np.nan
        sd_ci_u = sdi * np.sqrt(dfi / chi2_high) if chi2_high > 0 else np.nan
        sds.append(sdi)
        ci_lows.append(sd_ci_l)
        ci_highs.append(sd_ci_u)

        sh_p = stats.shapiro(g)[1] if ni >= 3 else np.nan
        group_rows.append(html.Tr([
            html.Td(name, style={'fontWeight': 'bold'}),
            html.Td(f"{ni}", style={'textAlign': 'center'}),
            html.Td(f"{mi:.4f}", style={'textAlign': 'right'}),
            html.Td(f"{sdi:.4f}", style={'textAlign': 'right', 'fontWeight': 'bold', 'color': '#0056b3'}),
            html.Td(f"{vari:.4f}", style={'textAlign': 'right'}),
            html.Td(f"({sd_ci_l:.4f}, {sd_ci_u:.4f})", style={'textAlign': 'center'}),
            html.Td(f"{sh_p:.4f}" if not np.isnan(sh_p) else "N<3", style={'textAlign': 'center'})
        ]))

    # 등분산 검정 (Levene 중앙값 기준 & Bartlett)
    lev_stat, lev_p = stats.levene(*groups, center='median')
    bart_stat, bart_p = stats.bartlett(*groups)

    # 2그룹일 때 F-검정 및 비율 신뢰구간 추가 계산
    two_group_section = []
    primary_p = bart_p
    if k == 2:
        df1, df2 = len(groups[0]) - 1, len(groups[1]) - 1
        var1, var2 = sds[0] ** 2, sds[1] ** 2
        f_ratio = var1 / var2 if var2 > 0 else np.inf
        sd_ratio = sds[0] / sds[1] if sds[1] > 0 else np.inf

        if alt_mode == 'greater':
            f_p = float(stats.f.sf(f_ratio, df1, df2))
            f_ci_var_l = f_ratio / stats.f.ppf(1.0 - alpha_val, df1, df2)
            f_ci_var_u = np.inf
        elif alt_mode == 'less':
            f_p = float(stats.f.cdf(f_ratio, df1, df2))
            f_ci_var_l = 0.0
            f_ci_var_u = f_ratio / stats.f.ppf(alpha_val, df1, df2)
        else:
            p_tail = min(stats.f.cdf(f_ratio, df1, df2), stats.f.sf(f_ratio, df1, df2))
            f_p = float(min(1.0, 2.0 * p_tail))
            f_ci_var_l = f_ratio / stats.f.ppf(1.0 - alpha_val / 2.0, df1, df2)
            f_ci_var_u = f_ratio / stats.f.ppf(alpha_val / 2.0, df1, df2)

        f_ci_sd_l = np.sqrt(f_ci_var_l)
        f_ci_sd_u = np.sqrt(f_ci_var_u) if not np.isinf(f_ci_var_u) else np.inf
        primary_p = f_p

        two_group_section = [
            html.H4(f"2. 2-그룹 비율 추정 및 F-검정 ({names[0]} / {names[1]})", style={'borderBottom': '1px solid #ddd', 'paddingBottom': '5px', 'marginTop': '20px'}),
            html.Table([
                html.Thead(html.Tr([
                    html.Th("비율 지표"),
                    html.Th("점 추정치 (Ratio)", style={'textAlign': 'right'}),
                    html.Th(f"{conf_pct:.0f}% 신뢰구간 (F-분포 기준)", style={'textAlign': 'center'}),
                    html.Th("F 통계량 (DF1, DF2)", style={'textAlign': 'center'}),
                    html.Th("F-검정 P-Value", style={'textAlign': 'right'})
                ])),
                html.Tbody([
                    html.Tr([
                        html.Td("표준편차 비율 (σ₁ / σ₂)", style={'fontWeight': 'bold'}),
                        html.Td(f"{sd_ratio:.4f}", style={'textAlign': 'right', 'fontWeight': 'bold'}),
                        html.Td(f"({f_ci_sd_l:.4f}, {'∞' if np.isinf(f_ci_sd_u) else f'{f_ci_sd_u:.4f}'})", style={'textAlign': 'center'}),
                        html.Td(f"F = {f_ratio:.3f} ({df1}, {df2})", rowSpan=2, style={'textAlign': 'center', 'verticalAlign': 'middle', 'fontWeight': 'bold'}),
                        html.Td(f"{f_p:.4f}", rowSpan=2, style={'textAlign': 'right', 'verticalAlign': 'middle', 'fontWeight': 'bold', 'color': '#dc2626' if f_p < alpha_val else '#16a34a'})
                    ]),
                    html.Tr([
                        html.Td("분산 비율 (σ₁² / σ₂²)", style={'fontWeight': 'bold'}),
                        html.Td(f"{f_ratio:.4f}", style={'textAlign': 'right', 'fontWeight': 'bold'}),
                        html.Td(f"({f_ci_var_l:.4f}, {'∞' if np.isinf(f_ci_var_u) else f'{f_ci_var_u:.4f}'})", style={'textAlign': 'center'}),
                    ])
                ])
            ], className="table table-bordered", style={'width': '100%', 'marginBottom': '20px'})
        ]

    is_diff = (primary_p < alpha_val) or (lev_p < alpha_val)
    verdict_color = "#dc2626" if is_diff else "#16a34a"
    if is_diff:
        min_idx = int(np.argmin(sds))
        max_idx = int(np.argmax(sds))
        verdict_title = f"🔍 판정 결론: 그룹 간 산포(표준편차)에 통계적으로 유의한 차이가 있습니다. (유의수준 α = {alpha_val})"
        verdict_desc = f"산포가 가장 작은 그룹은 '{names[min_idx]}' (SD = {sds[min_idx]:.4f}), 가장 큰 그룹은 '{names[max_idx]}' (SD = {sds[max_idx]:.4f})입니다."
    else:
        verdict_title = f"✅ 판정 결론: 그룹 간 산포(표준편차) 차이가 통계적으로 유의하지 않습니다. (등분산 가정 만족)"
        verdict_desc = "관측된 표준편차 차이는 표본 추출에 의한 우연한 변동 범위 내에 있으므로 산포가 다르다고 볼 수 없습니다."

    stats_div = html.Div([
        html.H3("📐 분산(산포) 비교 검정 결과 리포트", style={'textAlign': 'center', 'color': '#0056b3', 'marginBottom': '20px'}),

        html.Div([
            html.H5(verdict_title, style={'fontWeight': 'bold', 'color': verdict_color, 'marginBottom': '6px'}),
            html.P(verdict_desc, style={'marginBottom': '0'})
        ], style={'padding': '16px 20px', 'backgroundColor': '#fff', 'borderLeft': f'5px solid {verdict_color}', 'borderRadius': '6px', 'marginBottom': '20px'}),

        html.H4(f"1. 그룹별 산포 요약 및 표준편차 {conf_pct:.0f}% 신뢰구간", style={'borderBottom': '1px solid #ddd', 'paddingBottom': '5px'}),
        html.Table([
            html.Thead(html.Tr([
                html.Th("그룹명"),
                html.Th("N", style={'textAlign': 'center'}),
                html.Th("평균 (Mean)", style={'textAlign': 'right'}),
                html.Th("표준편차 (StDev)", style={'textAlign': 'right'}),
                html.Th("분산 (Variance)", style={'textAlign': 'right'}),
                html.Th(f"표준편차 {conf_pct:.0f}% 신뢰구간", style={'textAlign': 'center'}),
                html.Th("정규성 (Shapiro P)", style={'textAlign': 'center'})
            ])),
            html.Tbody(group_rows)
        ], className="table table-bordered table-striped", style={'width': '100%', 'marginBottom': '20px'}),

        *two_group_section,

        html.H4("3. 등분산 검정 결과 요약 (Bartlett & Levene)", style={'borderBottom': '1px solid #ddd', 'paddingBottom': '5px'}),
        html.Table([
            html.Thead(html.Tr([
                html.Th("검정 방법"),
                html.Th("특징 및 권장 조건"),
                html.Th("검정 통계량", style={'textAlign': 'right'}),
                html.Th("P-Value", style={'textAlign': 'right'}),
                html.Th("판정", style={'textAlign': 'center'})
            ])),
            html.Tbody([
                html.Tr([
                    html.Td("Bartlett 검정", style={'fontWeight': 'bold'}),
                    html.Td("정규분포 가정 시 가장 민감하게 산포 차이를 검출"),
                    html.Td(f"{bart_stat:.3f}", style={'textAlign': 'right'}),
                    html.Td(f"{bart_p:.4f}", style={'textAlign': 'right', 'fontWeight': 'bold'}),
                    html.Td("산포 다름 (기각)" if bart_p < alpha_val else "등분산 (채택)", style={'textAlign': 'center', 'fontWeight': 'bold', 'color': '#dc2626' if bart_p < alpha_val else '#16a34a'})
                ]),
                html.Tr([
                    html.Td("Levene 검정 (중앙값 기준)", style={'fontWeight': 'bold'}),
                    html.Td("비정규 분포나 이상점이 있을 때도 강건한 검정 (Brown-Forsythe)"),
                    html.Td(f"{lev_stat:.3f}", style={'textAlign': 'right'}),
                    html.Td(f"{lev_p:.4f}", style={'textAlign': 'right', 'fontWeight': 'bold'}),
                    html.Td("산포 다름 (기각)" if lev_p < alpha_val else "등분산 (채택)", style={'textAlign': 'center', 'fontWeight': 'bold', 'color': '#dc2626' if lev_p < alpha_val else '#16a34a'})
                ])
            ])
        ], className="table table-bordered", style={'width': '100%'})
    ])

    # 시각화 (1행 2열: 표준편차 신뢰구간 비교 + 그룹별 박스 플롯)
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=(f"그룹별 표준편차(StDev) 및 {conf_pct:.0f}% 신뢰구간", "그룹별 데이터 분포 및 산포 비교 (Box Plot)"),
        horizontal_spacing=0.12
    )

    err_plus = [u - s for s, u in zip(sds, ci_highs)]
    err_minus = [s - l for s, l in zip(sds, ci_lows)]

    fig.add_trace(
        go.Scatter(
            x=sds, y=names,
            mode='markers+text',
            text=[f"SD={s:.3f}" for s in sds],
            textposition="top center",
            marker=dict(size=12, color='#2563eb'),
            error_x=dict(type='data', symmetric=False, array=err_plus, arrayminus=err_minus, color='#2563eb', thickness=2.5, width=8),
            name='표준편차 신뢰구간'
        ),
        row=1, col=1
    )

    palette = ['#2563eb', '#16a34a', '#d97706', '#9333ea']
    for idx, (name, g) in enumerate(zip(names, groups)):
        fig.add_trace(
            go.Box(y=g, name=name, boxpoints='all', jitter=0.25, pointpos=-1.5, marker_color=palette[idx % len(palette)]),
            row=1, col=2
        )

    fig.update_xaxes(title_text="표준편차 (Standard Deviation)", row=1, col=1)
    fig.update_yaxes(title_text="그룹", autorange="reversed", row=1, col=1)
    fig.update_yaxes(title_text="측정값", row=1, col=2)
    fig.update_layout(height=460, template="plotly_white", margin=dict(l=40, r=40, t=60, b=40), showlegend=False)

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    inner_html = component_to_html(stats_div)
    fig_html = fig.to_html(full_html=False, include_plotlyjs='cdn')
    report_html = f"""<!DOCTYPE html>
<html lang="ko">
<head>
    <meta charset="UTF-8">
    <title>분산(산포) 비교 검정 리포트</title>
    <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.2/dist/css/bootstrap.min.css">
    <style>
        body {{ font-family: 'Malgun Gothic', sans-serif; background: #f8fafc; padding: 30px; color: #1e293b; }}
        .box {{ max-width: 1100px; margin: 0 auto; background: #fff; padding: 30px; border-radius: 12px; box-shadow: 0 4px 16px rgba(0,0,0,0.08); }}
    </style>
</head>
<body>
    <div class="box">
        <p style="color:#64748b; font-size:13px;">생성 일시: {now_str}</p>
        {inner_html}
        <hr/>
        {fig_html}
    </div>
</body>
</html>"""

    dl_style = {'marginTop': '15px', 'marginBottom': '10px', 'padding': '8px 16px', 'backgroundColor': '#198754', 'color': 'white', 'border': 'none', 'borderRadius': '5px', 'cursor': 'pointer', 'fontWeight': 'bold', 'display': 'inline-block'}
    return fig, stats_div, report_html, dl_style


@dash.callback(
    Output('var-download-component', 'data'),
    Input('var-download-btn', 'n_clicks'),
    State('var-download-store', 'data'),
    prevent_initial_call=True
)
def download_var_report(n_clicks, html_content):
    if not n_clicks or not html_content:
        return dash.no_update
    return dict(content=html_content, filename="variance_test_report.html")
