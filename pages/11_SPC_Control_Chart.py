import dash
from dash import dcc, html, register_page, Input, Output, State
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from scipy.special import gammaln
from datetime import datetime

from omt_ui.common import (
    component_to_html,
    apply_plotly_theme,
    build_offline_html_report,
    parse_numeric_text,
)

register_page(__name__, path='/spc', name='SPC 관리도 (I-MR / Xbar-R)', title='SPC 관리도 분석')


def _make_message_fig(title="", text="", theme="light", height=160):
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

# 기본 예제 데이터 (30개 측정값, 18번째 점에 특수원인 이상점 포함)
DEFAULT_SPC_DATA = """50.12
49.85
50.31
49.94
50.08
50.22
49.76
50.15
49.91
50.04
50.19
49.88
50.27
49.95
50.11
49.82
50.06
51.42
50.14
49.92
50.21
49.87
50.03
50.17
49.96
50.09
49.84
50.13
50.01
49.93"""

# Minitab 표준 d2, d3 상수표 (m = 2 ~ 25)
D2_TABLE = {
    2: 1.128379, 3: 1.692569, 4: 2.058751, 5: 2.325929,
    6: 2.534413, 7: 2.704357, 8: 2.847201, 9: 2.970026, 10: 3.077505,
    11: 3.172873, 12: 3.258455, 13: 3.335980, 14: 3.406763, 15: 3.471827,
    16: 3.531983, 17: 3.587884, 18: 3.640064, 19: 3.688963, 20: 3.734950,
    21: 3.778336, 22: 3.819385, 23: 3.858324, 24: 3.895348, 25: 3.930629
}

D3_TABLE = {
    2: 0.852502, 3: 0.888368, 4: 0.879808, 5: 0.864082,
    6: 0.848040, 7: 0.833205, 8: 0.819831, 9: 0.807834, 10: 0.797051,
    11: 0.787315, 12: 0.778478, 13: 0.770416, 14: 0.763024, 15: 0.756215,
    16: 0.749915, 17: 0.744062, 18: 0.738602, 19: 0.733491, 20: 0.728693,
    21: 0.724175, 22: 0.719909, 23: 0.715871, 24: 0.712041, 25: 0.708399
}


def get_c4(m):
    """표본 크기 m에 대한 비편향 상수 c4를 계산합니다."""
    if m <= 1:
        return 1.0
    log_c4 = 0.5 * np.log(2.0 / (m - 1.0)) + gammaln(m / 2.0) - gammaln((m - 1.0) / 2.0)
    return float(np.exp(log_c4))


def detect_nelson_rules(series, cl, ucl, lcl, active_rules):
    """
    시계열에 대해 선택된 Nelson Rules 위반 인덱스와 사유를 반환합니다.
    active_rules: ['rule1', 'rule2', 'rule3', 'rule4'] (빈 리스트 [] 허용)
    부동소수점 오차에 의한 상수 데이터 오탐을 막기 위해 tol = 1e-12 * max(1.0, abs(cl))을 적용합니다.
    """
    n = len(series)
    violations = {}  # idx -> list of rule descriptions
    if not active_rules:
        return violations

    tol = 1e-12 * max(1.0, abs(float(cl)))

    def add_v(idx, msg):
        violations.setdefault(idx, [])
        if msg not in violations[idx]:
            violations[idx].append(msg)

    # Rule 1: 1점이 3시그마(UCL/LCL) 한계선 이탈 (부동소수점 허용 오차 tol 적용)
    if 'rule1' in active_rules:
        for i, val in enumerate(series):
            if val > ucl + tol or val < lcl - tol:
                add_v(i, "Rule 1 (3σ 한계선 이탈)")

    # Rule 2: 연속 9점이 중심선(CL)의 같은 쪽에 위치
    if 'rule2' in active_rules and n >= 9:
        sides = [1 if v > cl + tol else (-1 if v < cl - tol else 0) for v in series]
        run_len = 0
        prev_side = 0
        for i, s in enumerate(sides):
            if s != 0 and s == prev_side:
                run_len += 1
            elif s != 0:
                prev_side = s
                run_len = 1
            else:
                prev_side = 0
                run_len = 0
            if run_len >= 9:
                add_v(i, "Rule 2 (연속 9점 중심선 편향)")

    # Rule 3: 연속 6점이 계속 증가하거나 계속 감소
    if 'rule3' in active_rules and n >= 6:
        inc_run = 1
        dec_run = 1
        for i in range(1, n):
            if series[i] > series[i - 1] + tol:
                inc_run += 1
                dec_run = 1
            elif series[i] < series[i - 1] - tol:
                dec_run += 1
                inc_run = 1
            else:
                inc_run = 1
                dec_run = 1
            if inc_run >= 6:
                add_v(i, "Rule 3 (연속 6점 단조 증가)")
            if dec_run >= 6:
                add_v(i, "Rule 3 (연속 6점 단조 감소)")

    # Rule 4: 연속 14점이 교대로 증감 반복
    if 'rule4' in active_rules and n >= 14:
        dirs = []
        for i in range(1, n):
            if series[i] > series[i - 1] + tol:
                dirs.append(1)
            elif series[i] < series[i - 1] - tol:
                dirs.append(-1)
            else:
                dirs.append(0)
        alt_len = 1
        for i in range(1, len(dirs)):
            if dirs[i] != 0 and dirs[i] == -dirs[i - 1]:
                alt_len += 1
            else:
                alt_len = 1
            if alt_len >= 13:  # 13번 방향 전환 = 14개 연속 점
                add_v(i + 1, "Rule 4 (연속 14점 교대 증감)")

    return violations


layout = html.Div(
    style={'fontFamily': 'Arial, sans-serif', 'maxWidth': '1150px', 'margin': 'auto', 'padding': '20px'},
    children=[
        dcc.Store(id='spc-download-store'),
        dcc.Download(id='spc-download-component'),

        html.H1("📉 SPC 관리도 분석 (I-MR / X̄-R / X̄-S Chart)", style={'textAlign': 'center', 'color': '#333'}),
        html.P(
            "시간 순서대로 수집된 공정 데이터의 중심과 산포가 통계적 관리 상태(In-Control)에 있는지 평가하고 특수 원인(Nelson Rules)을 탐지합니다.",
            style={'textAlign': 'center', 'color': '#555', 'marginBottom': '25px'}
        ),

        # 도움말 카드
        html.Div([
            html.H5("💡 부분군 크기(m) 및 관리도 유형 선택 가이드", style={'fontWeight': 'bold', 'color': '#0056b3', 'marginBottom': '8px'}),
            html.Ul([
                html.Li([html.B("부분군 크기 m = 1 (I-MR 관리도): "), "개별 측정값(Individual)과 인접 데이터 간 이동범위(Moving Range)를 관리합니다."]),
                html.Li([html.B("부분군 크기 2 ≤ m ≤ 8 (X̄-R 관리도 권장): "), "연속된 m개 데이터를 하나의 부분군으로 묶어 평균(X̄)과 범위(R)를 관리합니다."]),
                html.Li([html.B("부분군 크기 m ≥ 9 (X̄-S 관리도 권장): "), "부분군 크기가 클 때 범위(R) 대신 부분군 표준편차(S)를 사용하여 산포를 관리합니다."])
            ], style={'marginBottom': '0', 'fontSize': '14px', 'color': '#444'})
        ], style={'padding': '15px 20px', 'backgroundColor': '#e7f1ff', 'borderRadius': '8px', 'borderLeft': '5px solid #0056b3', 'marginBottom': '20px'}),

        html.Div([
            # 좌측: 데이터 입력
            html.Div([
                html.Div([
                    html.Button("📋 샘플 데이터 불러오기", id="spc-sample-btn", n_clicks=0,
                                style={'padding': '6px 12px', 'marginRight': '8px', 'borderRadius': '6px', 'border': '1px solid #cbd5e1', 'backgroundColor': '#f8fafc', 'cursor': 'pointer', 'fontWeight': 'bold'}),
                    html.Button("🗑️ 초기화", id="spc-clear-btn", n_clicks=0,
                                style={'padding': '6px 12px', 'borderRadius': '6px', 'border': '1px solid #cbd5e1', 'backgroundColor': '#fff', 'cursor': 'pointer'}),
                ], style={'marginBottom': '10px'}),
                html.Label("시계열 측정 데이터 입력 (시간 순서대로 한 줄에 하나씩):", style={'fontWeight': 'bold', 'display': 'block', 'marginBottom': '5px'}),
                dcc.Textarea(
                    id='spc-data-input',
                    value=DEFAULT_SPC_DATA,
                    style={'width': '100%', 'height': '230px', 'fontFamily': 'monospace', 'fontSize': '14px', 'padding': '8px', 'borderRadius': '6px', 'border': '1px solid #ccc'}
                )
            ], style={'flex': '1.2', 'marginRight': '20px'}),

            # 우측: 옵션 설정
            html.Div([
                html.Div([
                    html.Label("부분군 크기 (Subgroup Size, m):", style={'fontWeight': 'bold', 'display': 'block'}),
                    html.Small("1 입력 시 I-MR 관리도, 2~25 입력 시 X̄-R 또는 X̄-S 관리도가 생성됩니다.", style={'color': '#666'}),
                    dcc.Input(id='spc-subgroup-size', type='number', value=1, min=1, max=25, step=1,
                              style={'width': '100%', 'padding': '8px', 'marginTop': '5px', 'borderRadius': '5px', 'border': '1px solid #ccc'})
                ], style={'marginBottom': '15px'}),

                html.Div([
                    html.Label("산포 관리도 유형 (m ≥ 2일 때 적용):", style={'fontWeight': 'bold', 'display': 'block', 'marginBottom': '5px'}),
                    dcc.RadioItems(
                        id='spc-chart-mode',
                        options=[
                            {'label': ' 자동 선택 (m ≤ 8: X̄-R, m ≥ 9: X̄-S)', 'value': 'auto'},
                            {'label': ' X̄-R 관리도 (평균 - 범위)', 'value': 'xbar_r'},
                            {'label': ' X̄-S 관리도 (평균 - 표준편차)', 'value': 'xbar_s'}
                        ],
                        value='auto',
                        style={'lineHeight': '1.8', 'fontSize': '14px'}
                    )
                ], style={'marginBottom': '15px'}),

                html.Div([
                    html.Label("이상 원인 탐지 규칙 (Nelson Rules):", style={'fontWeight': 'bold', 'display': 'block', 'marginBottom': '5px'}),
                    dcc.Checklist(
                        id='spc-nelson-rules',
                        options=[
                            {'label': ' Rule 1: 1점이 중심선으로부터 3σ(UCL/LCL) 바깥에 위치', 'value': 'rule1'},
                            {'label': ' Rule 2: 연속 9점이 중심선(CL)의 같은 쪽에 위치', 'value': 'rule2'},
                            {'label': ' Rule 3: 연속 6점이 계속 증가하거나 감소 (추세)', 'value': 'rule3'},
                            {'label': ' Rule 4: 연속 14점이 교대로 증감 반복', 'value': 'rule4'},
                        ],
                        value=['rule1', 'rule2', 'rule3'],
                        style={'lineHeight': '1.8', 'fontSize': '13.5px'}
                    )
                ])
            ], style={'flex': '1', 'padding': '18px', 'backgroundColor': '#f8f9fa', 'borderRadius': '8px', 'border': '1px solid #e9ecef'})
        ], style={'display': 'flex', 'marginBottom': '20px'}),

        html.Button(
            "SPC 관리도 분석 실행",
            id='spc-run-btn',
            n_clicks=0,
            style={'width': '100%', 'padding': '12px', 'fontSize': '18px', 'fontWeight': 'bold', 'backgroundColor': '#007BFF', 'color': 'white', 'border': 'none', 'borderRadius': '6px', 'cursor': 'pointer'}
        ),

        dcc.Loading(
            type="circle",
            children=[
                html.Div([
                    html.Button(
                        "📥 관리도 리포트 다운로드 (HTML)",
                        id="spc-download-btn",
                        style={'marginTop': '15px', 'marginBottom': '10px', 'padding': '8px 16px', 'backgroundColor': '#198754', 'color': 'white', 'border': 'none', 'borderRadius': '5px', 'cursor': 'pointer', 'fontWeight': 'bold', 'display': 'none'}
                    )
                ]),
                html.Div(id='spc-results-output', style={'marginTop': '15px', 'padding': '20px', 'backgroundColor': '#f9f9f9', 'borderRadius': '8px'}),
                dcc.Graph(id='spc-plot-graph', style={'marginTop': '15px'})
            ]
        )
    ]
)


@dash.callback(
    Output('spc-data-input', 'value'),
    Output('spc-subgroup-size', 'value'),
    Input('spc-sample-btn', 'n_clicks'),
    Input('spc-clear-btn', 'n_clicks'),
    prevent_initial_call=True
)
def fill_spc_sample(_s, _c):
    trig = dash.ctx.triggered_id
    if trig == 'spc-sample-btn':
        return DEFAULT_SPC_DATA, 1
    if trig == 'spc-clear-btn':
        return "", 1
    return dash.no_update, dash.no_update


@dash.callback(
    Output('spc-plot-graph', 'figure'),
    Output('spc-results-output', 'children'),
    Output('spc-download-store', 'data'),
    Output('spc-download-btn', 'style'),
    Input('spc-run-btn', 'n_clicks'),
    Input('app-theme-store', 'data'),
    State('spc-data-input', 'value'),
    State('spc-subgroup-size', 'value'),
    State('spc-chart-mode', 'value'),
    State('spc-nelson-rules', 'value')
)
def run_spc_analysis(n_clicks, theme, data_str, m_input, chart_mode, active_rules):
    if not n_clicks or not data_str or not data_str.strip():
        empty_fig = _make_message_fig(
            "데이터를 입력하고 'SPC 관리도 분석 실행' 버튼을 클릭하세요.",
            "기본 예제 데이터가 입력되어 있습니다. 버튼을 눌러 바로 실행해 보세요.",
            theme=theme,
            height=160,
        )
        return empty_fig, "분석 대기 중... (상단의 'SPC 관리도 분석 실행' 버튼을 클릭하세요)", None, {'display': 'none'}

    try:
        data = parse_numeric_text(data_str)
        if len(data) == 0:
            raise ValueError("데이터가 없습니다.")
    except ValueError as e:
        err = f"오류: 숫자가 아닌 값이 포함되어 있습니다. 숫자만 입력해 주세요. ({e})"
        return _make_message_fig("입력 오류", err, theme=theme, height=140), html.Div(err, style={'color': 'red', 'fontWeight': 'bold'}), None, {'display': 'none'}

    try:
        m = int(m_input) if m_input is not None else 1
        if m < 1 or m > 25:
            raise ValueError
    except (ValueError, TypeError):
        err = "오류: 부분군 크기(m)는 1에서 25 사이의 정수로 입력해 주세요."
        return _make_message_fig("입력 오류", err, theme=theme, height=140), html.Div(err, style={'color': 'red', 'fontWeight': 'bold'}), None, {'display': 'none'}

    n_total = len(data)
    # Nelson Rules 전체 체크 해제([]) 시 강제 복원하지 않고 사용자 선택을 그대로 존중
    active_rules = list(active_rules) if active_rules is not None else []
    remainder_warning = None

    if m == 1:
        if n_total < 3:
            err = f"오류: I-MR 관리도를 생성하려면 최소 3개 이상의 데이터가 필요합니다. (현재 {n_total}개)"
            return _make_message_fig("데이터 부족", err, theme=theme, height=140), html.Div(err, style={'color': 'red', 'fontWeight': 'bold'}), None, {'display': 'none'}

        chart_title = "I-MR 관리도 (Individual - Moving Range Chart)"
        top_name = "개별값 (Individual, I)"
        bot_name = "이동범위 (Moving Range, MR)"

        top_x = list(range(1, n_total + 1))
        top_y = data
        bot_x = list(range(2, n_total + 1))
        bot_y = np.abs(np.diff(data))

        top_cl = float(np.mean(top_y))
        bot_cl = float(np.mean(bot_y))
        sigma_within = bot_cl / D2_TABLE[2]

        top_ucl = top_cl + 3.0 * sigma_within
        top_lcl = top_cl - 3.0 * sigma_within

        d3_2 = D3_TABLE[2]
        d2_2 = D2_TABLE[2]
        D4_2 = 1.0 + 3.0 * (d3_2 / d2_2)
        bot_ucl = D4_2 * bot_cl
        bot_lcl = 0.0
        k_groups = n_total
    else:
        k_groups = n_total // m
        if k_groups < 2:
            err = f"오류: 부분군 크기 m={m}일 때 최소 2개 이상의 부분군(데이터 {2*m}개 이상)이 필요합니다. (현재 {n_total}개)"
            return _make_message_fig("데이터 부족", err, theme=theme, height=140), html.Div(err, style={'color': 'red', 'fontWeight': 'bold'}), None, {'display': 'none'}

        # 말단 잔여 표본 제외 안내 경고
        if n_total % m != 0:
            rem = n_total % m
            used_n = k_groups * m
            remainder_warning = html.Div(
                f"⚠️ 부분군 분할 안내: 전체 데이터 {n_total}개 중 부분군 크기(m={m})로 나누어떨어지지 않는 말단 잔여 표본 {rem}개는 관리도 계산(부분군 {k_groups}개 = {used_n}개 데이터)에서 제외되었습니다.",
                style={'padding': '10px 14px', 'backgroundColor': '#fff7ed', 'borderLeft': '4px solid #ea580c', 'borderRadius': '6px', 'color': '#9a3412', 'marginBottom': '16px', 'fontSize': '14px'}
            )

        subgroups = [data[j * m:(j + 1) * m] for j in range(k_groups)]
        top_x = list(range(1, k_groups + 1))
        top_y = np.array([float(np.mean(sg)) for sg in subgroups])
        bot_x = top_x

        use_s = (chart_mode == 'xbar_s') or (chart_mode == 'auto' and m >= 9)
        if not use_s:
            chart_title = f"X̄-R 관리도 (부분군 크기 m = {m}, 부분군 수 k = {k_groups})"
            top_name = "부분군 평균 (X̄)"
            bot_name = "부분군 범위 (Range, R)"
            bot_y = np.array([float(np.max(sg) - np.min(sg)) for sg in subgroups])

            top_cl = float(np.mean(top_y))
            bot_cl = float(np.mean(bot_y))
            d2_m = D2_TABLE[m]
            d3_m = D3_TABLE[m]
            sigma_within = bot_cl / d2_m

            top_ucl = top_cl + 3.0 * (sigma_within / np.sqrt(m))
            top_lcl = top_cl - 3.0 * (sigma_within / np.sqrt(m))
            bot_ucl = (1.0 + 3.0 * (d3_m / d2_m)) * bot_cl
            bot_lcl = max(0.0, (1.0 - 3.0 * (d3_m / d2_m)) * bot_cl)
        else:
            chart_title = f"X̄-S 관리도 (부분군 크기 m = {m}, 부분군 수 k = {k_groups})"
            top_name = "부분군 평균 (X̄)"
            bot_name = "부분군 표준편차 (StDev, S)"
            bot_y = np.array([float(np.std(sg, ddof=1)) for sg in subgroups])

            top_cl = float(np.mean(top_y))
            bot_cl = float(np.mean(bot_y))
            c4_m = get_c4(m)
            sigma_within = bot_cl / c4_m

            top_ucl = top_cl + 3.0 * (sigma_within / np.sqrt(m))
            top_lcl = top_cl - 3.0 * (sigma_within / np.sqrt(m))

            sigma_s = sigma_within * np.sqrt(max(0.0, 1.0 - c4_m ** 2))
            bot_ucl = bot_cl + 3.0 * sigma_s
            bot_lcl = max(0.0, bot_cl - 3.0 * sigma_s)

    sigma_overall = float(np.std(data, ddof=1))
    is_zero_within = sigma_within <= 1e-12

    # 이상 원인 점 탐지 (상단 차트: 선택된 Nelson Rules 전체, 하단 차트: Rule 1 한계선 이탈)
    top_violations = detect_nelson_rules(top_y, top_cl, top_ucl, top_lcl, active_rules)
    bot_violations = detect_nelson_rules(bot_y, bot_cl, bot_ucl, bot_lcl, ['rule1'] if 'rule1' in active_rules else [])

    in_control = (len(top_violations) == 0) and (len(bot_violations) == 0)

    # 위반 내역 행 구성
    violation_rows = []
    for idx, reasons in sorted(top_violations.items()):
        pt_num = top_x[idx]
        violation_rows.append(html.Tr([
            html.Td(top_name, style={'fontWeight': 'bold'}),
            html.Td(f"#{pt_num}", style={'textAlign': 'center', 'fontWeight': 'bold', 'color': '#dc2626'}),
            html.Td(f"{top_y[idx]:.4f}", style={'textAlign': 'right', 'fontWeight': 'bold'}),
            html.Td(", ".join(reasons), style={'color': '#dc2626'})
        ]))
    for idx, reasons in sorted(bot_violations.items()):
        pt_num = bot_x[idx]
        violation_rows.append(html.Tr([
            html.Td(bot_name, style={'fontWeight': 'bold'}),
            html.Td(f"#{pt_num}", style={'textAlign': 'center', 'fontWeight': 'bold', 'color': '#dc2626'}),
            html.Td(f"{bot_y[idx]:.4f}", style={'textAlign': 'right', 'fontWeight': 'bold'}),
            html.Td(", ".join(reasons), style={'color': '#dc2626'})
        ]))

    constant_notice = None
    if is_zero_within and in_control:
        verdict_color = "#0284c7"
        verdict_title = "ℹ️ 변동 없음 (상수 데이터): 군내 변동(σ_within ≈ 0)이 감지되지 않았습니다."
        verdict_desc = "모든 측정값이 동일하여 관리 한계선(UCL/LCL)이 중심선(CL)과 일치합니다. 계측기 해상도(소수 자릿수) 부족 또는 동일값 입력 여부를 확인하세요."
    elif in_control:
        verdict_color = "#16a34a"
        if not active_rules:
            verdict_title = "ℹ️ 이상 원인 탐지 규칙 미선택: Nelson Rules 검사가 수행되지 않았습니다."
            verdict_desc = "모든 Nelson Rules 항목이 체크 해제되어 있어 관리 한계선 이탈 및 패턴 검사를 생략했습니다. 탐지가 필요하면 우측 옵션에서 규칙을 선택하세요."
        else:
            verdict_title = "✅ 공정 안정 판정 (In-Control): 탐지된 관리 이탈 점이 없습니다."
            verdict_desc = "공정의 중심과 산포가 모두 통계적 관리 한계 내에서 안정적으로 유지되고 있습니다. 공정능력(Cpk) 분석을 진행하기에 적합한 상태입니다."
    else:
        verdict_color = "#dc2626"
        total_v = len(top_violations) + len(bot_violations)
        verdict_title = f"🚨 관리 이탈 감지 (Out-of-Control): 총 {total_v}개의 점에서 특수 원인이 탐지되었습니다."
        verdict_desc = "아래 표와 그래프의 빨간색 다이아몬드(◆) 포인트를 확인하여 설비·자재·작업 조건의 이상 원인을 먼저 조사하고 조치하세요."
        if is_zero_within:
            constant_notice = html.Div(
                "ℹ️ 군내 변동 없음 안내: 부분군 내 표준편차(σ_within ≈ 0)가 0으로 추정되어 상단 관리도의 UCL과 LCL이 중심선(CL)과 일치합니다. 계측기 해상도 또는 부분군 구성을 확인하세요.",
                style={'padding': '10px 14px', 'backgroundColor': '#e0f2fe', 'borderLeft': '4px solid #0284c7', 'borderRadius': '6px', 'color': '#075985', 'marginBottom': '16px', 'fontSize': '14px'}
            )

    empty_violation_msg = "선택된 Nelson Rules가 없어 위반 검사를 생략했습니다." if not active_rules else ("변동 없음 (상수 데이터 — 관리 이탈 없음)" if is_zero_within else "모든 점 정상 (위반 사항 없음)")

    stats_children = [
        html.H3(f"📊 {chart_title} 분석 리포트", style={'textAlign': 'center', 'color': '#0056b3', 'marginBottom': '20px'}),

        html.Div([
            html.H5(verdict_title, style={'fontWeight': 'bold', 'color': verdict_color, 'marginBottom': '6px'}),
            html.P(verdict_desc, style={'marginBottom': '0'})
        ], style={'padding': '16px 20px', 'backgroundColor': '#fff', 'borderLeft': f'5px solid {verdict_color}', 'borderRadius': '6px', 'marginBottom': '20px', 'boxShadow': '0 1px 4px rgba(0,0,0,0.06)'}),
    ]
    if constant_notice is not None:
        stats_children.append(constant_notice)
    if remainder_warning is not None:
        stats_children.append(remainder_warning)

    stats_children.extend([
        html.H4("1. 관리 한계선 및 표준편차 추정 요약", style={'borderBottom': '1px solid #ddd', 'paddingBottom': '5px'}),
        html.Table([
            html.Thead(html.Tr([
                html.Th("관리도 구분"),
                html.Th("하한 관리선 (LCL)", style={'textAlign': 'right'}),
                html.Th("중심선 (CL)", style={'textAlign': 'right'}),
                html.Th("상한 관리선 (UCL)", style={'textAlign': 'right'}),
                html.Th("추정 군내 표준편차 (σ_within)", style={'textAlign': 'right'}),
                html.Th("전체 표준편차 (σ_overall)", style={'textAlign': 'right'})
            ])),
            html.Tbody([
                html.Tr([
                    html.Td(top_name, style={'fontWeight': 'bold'}),
                    html.Td(f"{top_lcl:.4f}", style={'textAlign': 'right', 'color': '#dc2626', 'fontWeight': 'bold'}),
                    html.Td(f"{top_cl:.4f}", style={'textAlign': 'right', 'color': '#16a34a', 'fontWeight': 'bold'}),
                    html.Td(f"{top_ucl:.4f}", style={'textAlign': 'right', 'color': '#dc2626', 'fontWeight': 'bold'}),
                    html.Td(f"{sigma_within:.4f}", style={'textAlign': 'right', 'fontWeight': 'bold'}),
                    html.Td(f"{sigma_overall:.4f}", style={'textAlign': 'right'})
                ]),
                html.Tr([
                    html.Td(bot_name, style={'fontWeight': 'bold'}),
                    html.Td(f"{bot_lcl:.4f}", style={'textAlign': 'right', 'color': '#dc2626', 'fontWeight': 'bold'}),
                    html.Td(f"{bot_cl:.4f}", style={'textAlign': 'right', 'color': '#16a34a', 'fontWeight': 'bold'}),
                    html.Td(f"{bot_ucl:.4f}", style={'textAlign': 'right', 'color': '#dc2626', 'fontWeight': 'bold'}),
                    html.Td("-", style={'textAlign': 'right'}),
                    html.Td("-", style={'textAlign': 'right'})
                ])
            ])
        ], className="table table-bordered table-striped", style={'width': '100%', 'marginBottom': '20px'}),

        html.H4("2. 이상 원인 (Nelson Rules) 탐지 내역", style={'borderBottom': '1px solid #ddd', 'paddingBottom': '5px'}),
        html.Table([
            html.Thead(html.Tr([
                html.Th("관리도"),
                html.Th("표본/부분군 번호", style={'textAlign': 'center'}),
                html.Th("측정/통계값", style={'textAlign': 'right'}),
                html.Th("위반 규칙 상세")
            ])),
            html.Tbody(violation_rows if violation_rows else [
                html.Tr([html.Td(empty_violation_msg, colSpan=4, style={'textAlign': 'center', 'color': '#16a34a', 'fontWeight': 'bold'})])
            ])
        ], className="table table-bordered", style={'width': '100%'})
    ])
    stats_div = html.Div(stats_children)

    # 2행 1열 관리도 그래프 생성
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.12,
        subplot_titles=(
            f"{top_name} 관리도 (UCL={top_ucl:.4f}, CL={top_cl:.4f}, LCL={top_lcl:.4f})",
            f"{bot_name} 관리도 (UCL={bot_ucl:.4f}, CL={bot_cl:.4f}, LCL={bot_lcl:.4f})"
        )
    )

    # 상단 차트 라인 및 한계선
    fig.add_trace(go.Scatter(x=top_x, y=top_y, mode='lines+markers', name=top_name,
                             line=dict(color='#2563eb', width=2), marker=dict(size=7, color='#2563eb')), row=1, col=1)
    fig.add_hline(y=top_cl, line_color='#16a34a', line_width=2, annotation_text=f"CL={top_cl:.3f}", annotation_position="right", row=1, col=1)
    fig.add_hline(y=top_ucl, line_color='#dc2626', line_dash='dash', line_width=1.8, annotation_text=f"UCL={top_ucl:.3f}", annotation_position="right", row=1, col=1)
    fig.add_hline(y=top_lcl, line_color='#dc2626', line_dash='dash', line_width=1.8, annotation_text=f"LCL={top_lcl:.3f}", annotation_position="right", row=1, col=1)

    if top_violations:
        v_indices = sorted(top_violations.keys())
        fig.add_trace(go.Scatter(
            x=[top_x[i] for i in v_indices],
            y=[top_y[i] for i in v_indices],
            mode='markers+text',
            text=[f"#{top_x[i]}" for i in v_indices],
            textposition="top center",
            hovertext=["; ".join(top_violations[i]) for i in v_indices],
            marker=dict(size=12, color='#dc2626', symbol='diamond'),
            name='이상 원인 점 (상단)'
        ), row=1, col=1)

    # 하단 차트 라인 및 한계선
    fig.add_trace(go.Scatter(x=bot_x, y=bot_y, mode='lines+markers', name=bot_name,
                             line=dict(color='#0284c7', width=2), marker=dict(size=7, color='#0284c7')), row=2, col=1)
    fig.add_hline(y=bot_cl, line_color='#16a34a', line_width=2, annotation_text=f"CL={bot_cl:.3f}", annotation_position="right", row=2, col=1)
    fig.add_hline(y=bot_ucl, line_color='#dc2626', line_dash='dash', line_width=1.8, annotation_text=f"UCL={bot_ucl:.3f}", annotation_position="right", row=2, col=1)
    fig.add_hline(y=bot_lcl, line_color='#dc2626', line_dash='dash', line_width=1.8, annotation_text=f"LCL={bot_lcl:.3f}", annotation_position="right", row=2, col=1)

    if bot_violations:
        bv_indices = sorted(bot_violations.keys())
        fig.add_trace(go.Scatter(
            x=[bot_x[i] for i in bv_indices],
            y=[bot_y[i] for i in bv_indices],
            mode='markers+text',
            text=[f"#{bot_x[i]}" for i in bv_indices],
            textposition="top center",
            hovertext=["; ".join(bot_violations[i]) for i in bv_indices],
            marker=dict(size=12, color='#dc2626', symbol='diamond'),
            name='이상 원인 점 (하단)'
        ), row=2, col=1)

    fig.update_xaxes(title_text="관측 / 부분군 순서 (Observation / Subgroup Index)", row=2, col=1)
    fig.update_yaxes(title_text=top_name, row=1, col=1)
    fig.update_yaxes(title_text=bot_name, row=2, col=1)
    fig.update_layout(height=680, margin=dict(l=40, r=90, t=60, b=40), legend=dict(orientation='h', y=-0.12))

    # 폐쇄망 100% 오프라인 독립 실행형 HTML 보고서 생성 (외부 CDN 없음, include_plotlyjs=True)
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    inner_html = component_to_html(stats_div)
    report_fig = apply_plotly_theme(go.Figure(fig), "light")
    report_html = build_offline_html_report(
        title=f"{chart_title} 분석 리포트",
        stats_html=inner_html,
        fig=report_fig,
        extra_html=f'<p style="color:#64748b; font-size:13px;">생성 일시: {now_str}</p>',
    )

    # UI 표시용 차트에 현재 다크/라이트 테마 적용
    apply_plotly_theme(fig, theme)

    dl_style = {'marginTop': '15px', 'marginBottom': '10px', 'padding': '8px 16px', 'backgroundColor': '#198754', 'color': 'white', 'border': 'none', 'borderRadius': '5px', 'cursor': 'pointer', 'fontWeight': 'bold', 'display': 'inline-block'}
    return fig, stats_div, report_html, dl_style


@dash.callback(
    Output('spc-download-component', 'data'),
    Input('spc-download-btn', 'n_clicks'),
    State('spc-download-store', 'data'),
    prevent_initial_call=True
)
def download_spc_report(n_clicks, html_content):
    if not n_clicks or not html_content:
        return dash.no_update
    return dict(content=html_content, filename="spc_control_chart_report.html")
