import dash
from dash import dcc, html, register_page, Input, Output, State, callback, no_update
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from scipy import stats
import re
from datetime import datetime

register_page(__name__, path='/1-3-outlier-test', name='이상점 검정 (Grubbs)', title='이상점 검정 (Grubbs)')

SAMPLE_OUTLIER_DATA = """10.12
10.05
9.98
10.08
10.15
9.94
10.02
10.11
11.45
9.99
10.04
10.07
9.96
10.09
10.01"""


def component_to_html(component):
    """Dash 컴포넌트를 독립 HTML 문자열로 직렬화합니다."""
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


def calc_single_grubbs(arr, alpha=0.05, side='both'):
    """단일 단계 Grubbs 통계량(G), 임계값(G_crit), P-Value 및 대상 후보값을 계산합니다."""
    arr = np.asarray(arr, dtype=float)
    n = len(arr)
    mean = np.mean(arr)
    std = np.std(arr, ddof=1)
    if n < 3 or std == 0:
        return {'val': np.nan, 'g': 0.0, 'g_crit': np.nan, 'p': 1.0}

    if side == 'smallest':
        val = float(np.min(arr))
        g_stat = (mean - val) / std
    elif side == 'largest':
        val = float(np.max(arr))
        g_stat = (val - mean) / std
    else:  # both
        diffs = np.abs(arr - mean)
        idx = int(np.argmax(diffs))
        val = float(arr[idx])
        g_stat = float(diffs[idx] / std)

    # 임계값 G_crit 계산
    alpha_tail = alpha / (2.0 * n) if side == 'both' else alpha / float(n)
    t_crit = stats.t.ppf(1.0 - alpha_tail, n - 2)
    g_crit = ((n - 1) / np.sqrt(n)) * np.sqrt((t_crit ** 2) / (n - 2 + t_crit ** 2))

    # G 통계량으로부터 P-Value 계산
    denom = (n - 1) ** 2 - n * (g_stat ** 2)
    if denom <= 0:
        p_val = 0.0
    else:
        t_sq = (n * (n - 2) * (g_stat ** 2)) / denom
        tail_prob = 1.0 - stats.t.cdf(np.sqrt(max(0.0, t_sq)), n - 2)
        p_val = float(min(1.0, (2 * n if side == 'both' else n) * tail_prob))

    return {'val': val, 'g': float(g_stat), 'g_crit': float(g_crit), 'p': p_val}


def find_multiple_outliers(data, alpha=0.05, side='both'):
    """반복적 Grubbs 검정을 통해 유의수준 alpha 미만의 이상점을 순차적으로 탐지합니다."""
    current_data = list(data)
    original_data = list(data)
    outliers = []
    first_step = calc_single_grubbs(original_data, alpha=alpha, side=side)

    while len(current_data) >= 3:
        step = calc_single_grubbs(current_data, alpha=alpha, side=side)
        if np.isnan(step['val']):
            break
        if step['p'] < alpha:
            val = step['val']
            used_indices = {o['idx'] for o in outliers}
            for i, v in enumerate(original_data):
                if v == val and i not in used_indices:
                    outliers.append({
                        'val': val,
                        'idx': i,
                        'g': step['g'],
                        'g_crit': step['g_crit'],
                        'p': step['p']
                    })
                    break
            current_data.remove(val)
        else:
            break

    return first_step, outliers


# --- 레이아웃 ---
layout = html.Div([
    dbc.Container([
        html.Div([
            html.H2("🚨 이상점 검정 (Grubbs' Outlier Test)", style={'fontWeight': 'bold', 'color': '#1e293b', 'marginBottom': '6px'}),
            html.P("데이터 중 다른 값들과 동떨어진 이상점(특이치)이 존재하는지 Grubbs 검정으로 판별합니다.", style={'color': '#64748b', 'marginBottom': '20px'})
        ]),

        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardHeader("데이터 및 검정 옵션 입력", style={'fontWeight': 'bold'}),
                    dbc.CardBody([
                        html.Div([
                            dbc.Button("📋 샘플 데이터 불러오기", id='outlier-sample-btn', color="secondary", outline=True, size="sm", className="me-2"),
                            dbc.Button("🗑️ 초기화", id='outlier-clear-btn', color="light", size="sm"),
                        ], className="mb-3"),

                        html.Label("데이터 입력 (숫자, 줄바꿈 또는 공백 구분):", style={'fontWeight': 'bold'}),
                        dcc.Textarea(
                            id='outlier-data-input',
                            style={'width': '100%', 'height': '210px', 'fontFamily': 'monospace', 'borderRadius': '6px', 'padding': '8px'},
                            placeholder="예:\n10.12\n10.05\n9.98\n11.45\n..."
                        ),

                        html.Label("대립 가설 (검정 방향):", className="mt-3", style={'fontWeight': 'bold'}),
                        dcc.Dropdown(
                            id='outlier-side-input',
                            value='both',
                            options=[
                                {'label': '양측: 가장 크거나 가장 작은 값이 특이치', 'value': 'both'},
                                {'label': '단측(하한): 가장 작은 데이터 값이 특이치', 'value': 'smallest'},
                                {'label': '단측(상한): 가장 큰 데이터 값이 특이치', 'value': 'largest'}
                            ],
                            clearable=False
                        ),

                        html.Label("유의 수준 (α):", className="mt-3", style={'fontWeight': 'bold'}),
                        dcc.Input(
                            id='outlier-alpha-input',
                            type='number',
                            value=0.05,
                            min=0.001,
                            max=0.2,
                            step=0.01,
                            style={'width': '100%', 'padding': '6px', 'borderRadius': '6px', 'border': '1px solid #cbd5e1'}
                        ),

                        dbc.Button("분석 실행", id='run-outlier-btn', color="primary", className="mt-4 w-100", style={'fontWeight': 'bold', 'padding': '10px'}),
                    ])
                ])
            ], md=4),

            dbc.Col([
                dcc.Loading(children=html.Div(id='outlier-result-area'))
            ], md=8)
        ]),
        dcc.Download(id="download-outlier-image")
    ], fluid=True, style={'padding': '20px', 'maxWidth': '1300px'})
])


@callback(
    Output('outlier-data-input', 'value'),
    Input('outlier-sample-btn', 'n_clicks'),
    Input('outlier-clear-btn', 'n_clicks'),
    prevent_initial_call=True
)
def fill_outlier_sample(_s, _c):
    trig = dash.ctx.triggered_id
    if trig == 'outlier-sample-btn':
        return SAMPLE_OUTLIER_DATA
    if trig == 'outlier-clear-btn':
        return ""
    return no_update


@callback(
    Output('outlier-result-area', 'children'),
    Input('run-outlier-btn', 'n_clicks'),
    State('outlier-data-input', 'value'),
    State('outlier-side-input', 'value'),
    State('outlier-alpha-input', 'value'),
    prevent_initial_call=True
)
def update_outlier_analysis(n, data_str, side, alpha):
    if not data_str or not data_str.strip():
        return dbc.Alert("데이터를 입력한 뒤 '분석 실행' 버튼을 클릭하세요.", color="warning")
    try:
        data = [float(x) for x in re.split(r'[\s,]+', data_str.strip()) if x]
    except ValueError:
        return dbc.Alert("오류: 올바른 숫자 데이터를 입력하세요.", color="danger")

    if len(data) < 3:
        return dbc.Alert(f"오류: Grubbs 이상점 검정을 위해서는 최소 3개 이상의 데이터가 필요합니다. (현재 {len(data)}개)", color="danger")

    try:
        alpha = float(alpha) if alpha is not None else 0.05
        if not (0 < alpha < 1):
            alpha = 0.05
    except (ValueError, TypeError):
        alpha = 0.05

    arr = np.array(data, dtype=float)
    n_count = len(arr)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1))
    min_v, max_v = float(np.min(arr)), float(np.max(arr))

    first_step, outliers = find_multiple_outliers(arr, alpha=alpha, side=side)

    # Shapiro-Wilk 정규성 검정 (원본 데이터 및 이상점 제거 후 데이터)
    shapiro_stat, shapiro_p = stats.shapiro(arr)
    norm_note = (
        f"원본 데이터 Shapiro-Wilk P-Value = {shapiro_p:.4f} "
        f"({'정규성 만족' if shapiro_p > alpha else '특이치 영향 또는 비정규 분포 가능성 있음'})"
    )

    side_label_map = {
        'both': '가장 크거나 가장 작은 데이터 값이 특이치 (양측 검정)',
        'smallest': '가장 작은 데이터 값이 특이치 (하한 단측 검정)',
        'largest': '가장 큰 데이터 값이 특이치 (상한 단측 검정)',
    }

    # 1. 방법 및 결론 요약 박스
    if outliers:
        conc_title = f"🚨 검정 결론: 특이치 {len(outliers)}개가 발견되었습니다 (1차 P-Value = {first_step['p']:.4f} < α = {alpha})."
        conc_color = "#dc2626"
    else:
        conc_title = f"✅ 검정 결론: 유의수준 α = {alpha}에서 통계적으로 유의한 특이치가 없습니다 (P-Value = {first_step['p']:.4f} ≥ α)."
        conc_color = "#16a34a"

    method_box = html.Div([
        html.H5("1. 검정 방법 및 최종 결론", style={'color': '#0056b3', 'fontWeight': 'bold', 'marginBottom': '10px'}),
        html.P(f"• 귀무 가설 (H₀): 모든 데이터 값이 동일한 정규 모집단에서 추출되었습니다 (특이치 없음).", style={'marginBottom': '4px'}),
        html.P(f"• 대립 가설 (H₁): {side_label_map.get(side, side)} (반복적 Grubbs 검정)", style={'marginBottom': '4px'}),
        html.P(f"• 유의 수준: α = {alpha}  |  {norm_note}", style={'marginBottom': '10px', 'color': '#475569'}),
        html.Div(conc_title, style={'fontWeight': 'bold', 'color': conc_color, 'fontSize': '1.05rem'})
    ], style={'backgroundColor': '#f8f9fa', 'padding': '15px', 'borderLeft': '5px solid #0056b3', 'marginBottom': '20px', 'borderRadius': '6px'})

    # 2. Grubbs 검정 통계량 테이블 (특이치 미발견 시에도 1차 G, G_crit, P-Value 정확히 표시)
    stats_table = html.Div([
        html.H5("2. Grubbs 검정 통계량 (1차 검정 기준)", style={'color': '#0056b3', 'fontWeight': 'bold', 'marginBottom': '10px'}),
        dbc.Table([
            html.Thead(html.Tr([
                html.Th("변수"), html.Th("N"), html.Th("평균"), html.Th("표준편차"),
                html.Th("최소값"), html.Th("최대값"), html.Th("검정 대상값"),
                html.Th("G 통계량"), html.Th(f"임계값 (G_crit)"), html.Th("P-Value")
            ])),
            html.Tbody(html.Tr([
                html.Td("데이터"),
                html.Td(f"{n_count}"),
                html.Td(f"{mean:.4f}"),
                html.Td(f"{std:.4f}"),
                html.Td(f"{min_v:.4f}"),
                html.Td(f"{max_v:.4f}"),
                html.Td(f"{first_step['val']:.4f}"),
                html.Td(f"{first_step['g']:.4f}", style={'fontWeight': 'bold'}),
                html.Td(f"{first_step['g_crit']:.4f}"),
                html.Td(f"{first_step['p']:.4f}", style={'fontWeight': 'bold', 'color': conc_color}),
            ]))
        ], bordered=True, hover=True, size="sm")
    ], style={'marginBottom': '20px'})

    # 3. 발견된 특이치 상세 테이블
    if outliers:
        rows = [
            html.Tr([
                html.Td(f"{step_i + 1}차"),
                html.Td(f"{o['idx'] + 1}행"),
                html.Td(f"{o['val']:.4f}", style={'fontWeight': 'bold', 'color': '#dc2626'}),
                html.Td(f"{o['g']:.4f}"),
                html.Td(f"{o['g_crit']:.4f}"),
                html.Td(f"{o['p']:.4f}")
            ])
            for step_i, o in enumerate(outliers)
        ]
    else:
        rows = [html.Tr([html.Td("-", colSpan=6, style={'textAlign': 'center', 'color': '#64748b'}), ])]
        rows = [html.Tr([
            html.Td("-"), html.Td("-"), html.Td("발견된 특이치 없음"),
            html.Td(f"{first_step['g']:.4f}"), html.Td(f"{first_step['g_crit']:.4f}"), html.Td(f"{first_step['p']:.4f}")
        ])]

    outlier_box = html.Div([
        html.H5("3. 단계별 특이치 탐지 내역", style={'color': '#0056b3', 'fontWeight': 'bold', 'marginBottom': '10px'}),
        dbc.Table([
            html.Thead(html.Tr([
                html.Th("검정 단계"), html.Th("원본 행 번호"), html.Th("특이치 값"),
                html.Th("G 통계량"), html.Th("임계값 (G_crit)"), html.Th("P-Value")
            ])),
            html.Tbody(rows)
        ], bordered=True, hover=True, size="sm")
    ], style={'marginBottom': '20px'})

    # 4. 시각화 (1행 2열: 이상점 박스 플롯 & 정규 확률도)
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("이상점 박스 플롯 (Grubbs 임계 범위 표시)", "정규 확률도 (Normal Probability Plot)"),
        horizontal_spacing=0.12
    )

    outlier_indices = {o['idx'] for o in outliers}
    normal_vals = [v for i, v in enumerate(arr) if i not in outlier_indices]

    fig.add_trace(
        go.Box(x=arr, y=['데이터'] * len(arr), name='전체 분포', boxpoints=False, marker_color='#3b82f6', line_color='#2563eb', opacity=0.6),
        row=1, col=1
    )
    if normal_vals:
        fig.add_trace(
            go.Scatter(
                x=normal_vals, y=['데이터'] * len(normal_vals),
                mode='markers', marker=dict(size=9, color='#2563eb', opacity=0.8),
                name='정상 데이터'
            ),
            row=1, col=1
        )
    if outliers:
        fig.add_trace(
            go.Scatter(
                x=[o['val'] for o in outliers],
                y=['데이터'] * len(outliers),
                mode='markers+text',
                text=[f"행 {o['idx']+1} ({o['val']:.3g})" for o in outliers],
                textposition='top center',
                marker=dict(size=12, color='#dc2626', symbol='diamond'),
                name='특이치 (Outlier)'
            ),
            row=1, col=1
        )

    # Grubbs 임계 경계선 표시 (mean ± G_crit * std)
    if not np.isnan(first_step['g_crit']) and std > 0:
        if side in ('both', 'smallest'):
            low_thr = mean - first_step['g_crit'] * std
            fig.add_vline(x=low_thr, line_dash="dash", line_color="#ef4444", annotation_text="하한 임계치", row=1, col=1)
        if side in ('both', 'largest'):
            high_thr = mean + first_step['g_crit'] * std
            fig.add_vline(x=high_thr, line_dash="dash", line_color="#ef4444", annotation_text="상한 임계치", row=1, col=1)

    # 정규 확률도 (Q-Q Plot)
    (osm, osr), (slope, intercept, _) = stats.probplot(arr, dist="norm")
    fig.add_trace(
        go.Scatter(x=osm, y=osr, mode='markers', name='관측치', marker=dict(color='#2563eb', size=8)),
        row=1, col=2
    )
    line_x = np.array([np.min(osm), np.max(osm)])
    fig.add_trace(
        go.Scatter(x=line_x, y=slope * line_x + intercept, mode='lines', name='정규 기준선', line=dict(color='#ef4444', dash='dash')),
        row=1, col=2
    )
    fig.update_xaxes(title_text="측정값", row=1, col=1)
    fig.update_xaxes(title_text="이론적 분위수 (Theoretical Quantiles)", row=1, col=2)
    fig.update_yaxes(title_text="표본 분위수 (Sample Quantiles)", row=1, col=2)
    fig.update_layout(height=430, plot_bgcolor='white', margin=dict(l=30, r=30, t=50, b=40), legend=dict(orientation='h', y=-0.18))

    return html.Div([
        dbc.Button("📥 리포트 다운로드 (HTML)", id='download-outlier-img-btn', color="success", className="mb-3", style={'fontWeight': 'bold'}),
        html.Div([method_box, stats_table, outlier_box], id='outlier-report-content'),
        dcc.Graph(id='outlier-plot', figure=fig, config={'displayModeBar': True})
    ])


@callback(
    Output("download-outlier-image", "data"),
    Input("download-outlier-img-btn", "n_clicks"),
    State('outlier-report-content', 'children'),
    State('outlier-plot', 'figure'),
    prevent_initial_call=True
)
def download_outlier_report(n, children, fig_dict):
    if not n or not children:
        return no_update
    inner_stats = component_to_html(children)
    fig_html = ""
    if fig_dict:
        fig_obj = go.Figure(fig_dict)
        fig_html = fig_obj.to_html(full_html=False, include_plotlyjs='cdn')

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    html_str = f"""<!DOCTYPE html>
<html lang="ko">
<head>
    <meta charset="UTF-8">
    <title>이상점 검정 (Grubbs) 분석 리포트</title>
    <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.2/dist/css/bootstrap.min.css">
    <style>
        body {{ font-family: 'Malgun Gothic', -apple-system, sans-serif; background: #f8fafc; color: #1e293b; padding: 30px; }}
        .report-box {{ max-width: 1100px; margin: 0 auto; background: #fff; padding: 32px; border-radius: 12px; box-shadow: 0 4px 16px rgba(0,0,0,0.08); }}
    </style>
</head>
<body>
    <div class="report-box">
        <h2 style="font-weight:800; border-bottom:2px solid #2563eb; padding-bottom:10px;">🚨 이상점 검정 (Grubbs' Outlier Test) 리포트</h2>
        <p style="color:#64748b; font-size:13px;">생성 일시: {now_str}</p>
        {inner_stats}
        <hr/>
        {fig_html}
    </div>
</body>
</html>"""
    return dict(content=html_str, filename="outlier_test_report.html")
