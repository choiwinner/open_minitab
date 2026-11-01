import dash
from dash import dcc, html, register_page
from dash.dependencies import Input, Output, State
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
import pandas as pd
from scipy import stats
from itertools import combinations, product
import os
import tempfile
import re
from html2image import Html2Image

register_page(__name__, path='/doe', name='실험 계획법 (DOE)', title='실험 계획법 (DOE - 요인 실험 및 최적화)')

# --- 헬퍼 함수: Dash 컴포넌트를 HTML 문자열로 변환 (리포트 이미지 다운로드용) ---
def camel_to_kebab(name):
    return re.sub(r'(?<!^)(?=[A-Z])', '-', name).lower()

def component_to_html(d):
    if d is None:
        return ""
    if isinstance(d, (str, int, float)):
        return str(d)
    if isinstance(d, list):
        return "".join([component_to_html(c) for c in d])
    if hasattr(d, 'to_plotly_json'):
        d = d.to_plotly_json()
    props = d.get('props', {})
    tag_name = d.get('type', 'div').lower()
    style_str = ""
    style = props.get('style')
    if style:
        style_parts = [f"{camel_to_kebab(k)}: {v}" for k, v in style.items()]
        style_str = f' style="{"; ".join(style_parts)}"'
    class_str = ""
    class_name = props.get('className')
    if class_name:
        class_str = f' class="{class_name}"'
    children = props.get('children')
    return f"<{tag_name}{style_str}{class_str}>{component_to_html(children)}</{tag_name}>"


# 기본 예제 데이터: 3인자(온도, 압력, 시간) 2수준 × 2반복 = 16런 수율(%) 실험 데이터
DEFAULT_DOE_DATA = """온도\t압력\t시간\t수율
150\t2.0\t10\t78.4
150\t2.0\t10\t79.2
200\t2.0\t10\t88.5
200\t2.0\t10\t87.9
150\t4.0\t10\t81.2
150\t4.0\t10\t80.6
200\t4.0\t10\t94.8
200\t4.0\t10\t95.4
150\t2.0\t20\t80.1
150\t2.0\t20\t79.7
200\t2.0\t20\t89.8
200\t2.0\t20\t90.4
150\t4.0\t20\t82.5
150\t4.0\t20\t83.1
200\t4.0\t20\t96.5
200\t4.0\t20\t97.1"""

layout = html.Div(
    style={'fontFamily': 'Arial, sans-serif', 'maxWidth': '1000px', 'margin': 'auto', 'padding': '20px'},
    children=[
        dcc.Store(id='doe-download-store'),
        dcc.Download(id='doe-download-component'),

        html.H1("실험 계획법 — 요인 설계 분석 및 반응 최적화 (Factorial DOE)", style={'textAlign': 'center', 'color': '#333'}),
        html.P(
            "여러 공정 인자(2~4개)와 교호작용이 결과(반응값 Y)에 미치는 영향을 분석하고, 파레토 차트·주효과도·교호작용도·등고선도 및 최적 공정 조건을 도출합니다.",
            style={'textAlign': 'center', 'color': '#555', 'marginBottom': '20px'}
        ),

        # 1. 실험 계획표 템플릿 생성 도우미
        html.Div([
            html.Div([
                html.B("🛠️ 실험 계획표 빠른 생성기: "),
                html.Span("원하는 요인 설계를 선택해 표준 실험표를 생성하거나, 아래 입력창에 엑셀 데이터를 바로 붙여넣으세요.", style={'fontSize': '13px', 'color': '#555'})
            ], style={'marginBottom': '10px'}),
            html.Div([
                dcc.Dropdown(
                    id='doe-template-select',
                    options=[
                        {'label': '예제 1: 3인자 완전요인 (2³ × 2반복 = 16런, 온도·압력·시간 → 수율)', 'value': 'ex_3f'},
                        {'label': '예제 2: 2인자 완전요인 (2² × 3반복 = 12런, 에칭시간·RF파워 → 식각률)', 'value': 'ex_2f'},
                        {'label': '빈 템플릿: 2인자 2수준 × 2반복 (8런)', 'value': 'tpl_2f'},
                        {'label': '빈 템플릿: 3인자 2수준 × 2반복 (16런)', 'value': 'tpl_3f'}
                    ],
                    value='ex_3f',
                    clearable=False,
                    style={'flex': '1'}
                ),
                html.Button(
                    "📋 선택한 실험표 불러오기",
                    id='doe-load-template-btn',
                    n_clicks=0,
                    style={
                        'padding': '8px 16px', 'backgroundColor': '#475569', 'color': 'white',
                        'border': 'none', 'borderRadius': '5px', 'cursor': 'pointer', 'fontWeight': 'bold'
                    }
                )
            ], style={'display': 'flex', 'gap': '10px', 'alignItems': 'center'})
        ], style={'padding': '14px 16px', 'backgroundColor': '#eff6ff', 'border': '1px solid #bfdbfe', 'borderRadius': '8px', 'marginBottom': '18px'}),

        # 2. 실험 데이터 입력 영역
        html.Div([
            html.Label("실험 데이터 입력 (첫 줄: 인자 이름들... 마지막 열은 반응값 Y 이름):",
                       style={'fontWeight': 'bold', 'display': 'block', 'marginBottom': '4px'}),
            html.P("마지막 열이 자동으로 반응변수(Y)로 인식되며, 앞의 열들(2~4개)이 실험 인자(X1, X2, ...)로 분석됩니다.",
                   style={'fontSize': '12px', 'color': '#666', 'marginTop': '0px'}),
            dcc.Textarea(
                id='doe-data-input',
                value=DEFAULT_DOE_DATA,
                style={'width': '100%', 'height': '220px', 'fontSize': '14px', 'fontFamily': 'monospace', 'borderRadius': '5px', 'border': '1px solid #ccc'}
            )
        ], style={'marginBottom': '20px'}),

        # 3. 모형 및 반응 최적화 설정 영역
        html.Div([
            html.Div([
                html.Label("분석 모형 포함 항:", style={'fontWeight': 'bold', 'display': 'block', 'marginBottom': '6px'}),
                dcc.RadioItems(
                    id='doe-model-order',
                    options=[
                        {'label': ' 주효과 + 2원 교호작용 포함 (권장)', 'value': 2},
                        {'label': ' 주효과만 분석 (Main Effects Only)', 'value': 1}
                    ],
                    value=2,
                    labelStyle={'display': 'block', 'marginBottom': '4px', 'cursor': 'pointer'}
                ),
                html.Div([
                    html.Label("유의 수준 (α):", style={'fontWeight': 'bold', 'marginRight': '10px'}),
                    dcc.Dropdown(
                        id='doe-alpha-select',
                        options=[
                            {'label': 'α = 0.01 (99% 신뢰수준)', 'value': 0.01},
                            {'label': 'α = 0.05 (95% 신뢰수준, 표준)', 'value': 0.05},
                            {'label': 'α = 0.10 (90% 신뢰수준, 스크리닝)', 'value': 0.10}
                        ],
                        value=0.05, clearable=False, style={'marginTop': '4px'}
                    )
                ], style={'marginTop': '10px'})
            ], style={'width': '48%', 'display': 'inline-block', 'marginRight': '4%', 'verticalAlign': 'top'}),

            html.Div([
                html.Label("🎯 반응 최적화 목표 (Response Optimizer):", style={'fontWeight': 'bold', 'display': 'block', 'marginBottom': '6px'}),
                dcc.RadioItems(
                    id='doe-opt-goal',
                    options=[
                        {'label': ' 망대 특성 (Maximize — 반응값이 클수록 좋음)', 'value': 'max'},
                        {'label': ' 망소 특성 (Minimize — 반응값이 작을수록 좋음)', 'value': 'min'},
                        {'label': ' 망목 특성 (Target — 목표값에 가까울수록 좋음)', 'value': 'target'}
                    ],
                    value='max',
                    labelStyle={'display': 'block', 'marginBottom': '4px', 'cursor': 'pointer'}
                ),
                html.Div([
                    html.Label("목표값 (Target 선택 시 적용):", style={'fontWeight': 'bold', 'fontSize': '13px'}),
                    dcc.Input(
                        id='doe-target-val', type='number', value=90.0,
                        style={'width': '100%', 'padding': '6px 10px', 'marginTop': '4px', 'borderRadius': '5px', 'border': '1px solid #ccc'}
                    )
                ], style={'marginTop': '8px'})
            ], style={'width': '48%', 'display': 'inline-block', 'verticalAlign': 'top'})
        ], style={'padding': '15px', 'backgroundColor': '#f8f9fa', 'borderRadius': '8px', 'marginBottom': '15px'}),

        # 4. 분석 실행 버튼
        html.Button(
            'DOE 요인 분석 및 최적 조건 도출 실행',
            id='run-doe-btn',
            n_clicks=0,
            style={
                'width': '100%', 'padding': '12px', 'fontSize': '18px', 'fontWeight': 'bold',
                'backgroundColor': '#007BFF', 'color': 'white', 'border': 'none',
                'borderRadius': '5px', 'cursor': 'pointer'
            }
        ),

        # 5. 결과 출력 영역
        dcc.Loading(
            id="loading-doe",
            type="circle",
            children=[
                html.Div([
                    html.Button("📷 통계 결과 이미지로 다운로드", id="doe-download-btn", style={'display': 'none'})
                ], style={'marginTop': '15px'}),
                html.Div(id='doe-results-output', style={'marginTop': '15px', 'padding': '20px', 'backgroundColor': '#f9f9f9', 'borderRadius': '8px'}),
                dcc.Graph(id='doe-plot-graph', style={'marginTop': '15px'})
            ]
        )
    ]
)


# --- 콜백 1: 실험 계획표 템플릿 불러오기 ---
@dash.callback(
    Output('doe-data-input', 'value'),
    Input('doe-load-template-btn', 'n_clicks'),
    State('doe-template-select', 'value'),
    prevent_initial_call=True
)
def load_doe_template(n_clicks, tpl):
    if not n_clicks:
        return dash.no_update
    if tpl == 'ex_3f':
        return DEFAULT_DOE_DATA
    if tpl == 'ex_2f':
        return (
            "에칭시간\tRF파워\t식각률\n"
            "30\t100\t412\n30\t100\t418\n30\t100\t415\n"
            "60\t100\t485\n60\t100\t492\n60\t100\t488\n"
            "30\t200\t460\n30\t200\t466\n30\t200\t463\n"
            "60\t200\t572\n60\t200\t580\n60\t200\t576"
        )
    if tpl == 'tpl_2f':
        rows = ["인자A\t인자B\t반응값Y"]
        for r in range(2):
            for a, b in product([-1, 1], repeat=2):
                rows.append(f"{a}\t{b}\t{50 + 5*a + 3*b + r}")
        return "\n".join(rows)
    rows = ["인자A\t인자B\t인자C\t반응값Y"]
    for r in range(2):
        for a, b, c in product([-1, 1], repeat=3):
            rows.append(f"{a}\t{b}\t{c}\t{80 + 6*a + 3*b + 2*a*b + r}")
    return "\n".join(rows)


# --- 콜백 2: DOE 요인 분석 및 최적화 실행 ---
@dash.callback(
    [Output('doe-plot-graph', 'figure'),
     Output('doe-results-output', 'children'),
     Output('doe-download-store', 'data'),
     Output('doe-download-btn', 'style')],
    [Input('run-doe-btn', 'n_clicks')],
    [State('doe-data-input', 'value'),
     State('doe-model-order', 'value'),
     State('doe-alpha-select', 'value'),
     State('doe-opt-goal', 'value'),
     State('doe-target-val', 'value')]
)
def run_doe_analysis(n_clicks, data_str, max_order, alpha, opt_goal, target_val):
    if n_clicks == 0 or not data_str:
        empty_fig = go.Figure()
        empty_fig.update_layout(
            title="실험 데이터를 확인하고 'DOE 요인 분석 및 최적 조건 도출 실행' 버튼을 클릭하세요.",
            height=160,
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font={'color': '#888'},
            xaxis={'visible': False}, yaxis={'visible': False},
            annotations=[{'text': '3인자 완전요인 실험(온도·압력·시간 → 수율) 예제 데이터가 기본 입력되어 있습니다.', 'xref': 'paper', 'yref': 'paper', 'showarrow': False, 'font': {'size': 15, 'color': '#888'}}]
        )
        return empty_fig, "분석 대기 중... (상단의 'DOE 요인 분석 및 최적 조건 도출 실행' 버튼을 클릭하세요)", None, {'display': 'none'}

    alpha_val = float(alpha) if alpha is not None else 0.05
    conf_pct = (1.0 - alpha_val) * 100.0
    order = int(max_order) if max_order is not None else 2

    # 1. 입력 데이터 파싱
    lines = [ln.strip() for ln in data_str.strip().splitlines() if ln.strip()]
    if len(lines) < 5:
        return go.Figure(layout=dict(height=140, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', xaxis=dict(visible=False), yaxis=dict(visible=False))), html.Div("오류: 최소 4회 이상의 실험 행이 필요합니다.", style={'color': 'red', 'fontWeight': 'bold'}), None, {'display': 'none'}

    first_tokens = [t.strip() for t in re.split(r'[\t,;]+|\s+', lines[0]) if t.strip()]
    ncols = len(first_tokens)
    if ncols < 3 or ncols > 6:
        err = f"오류: 열 개수는 3개~6개(인자 2~5개 + 반응값 Y 1개)여야 합니다. (현재 {ncols}개 열 감지)"
        return go.Figure(layout=dict(height=140, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', xaxis=dict(visible=False), yaxis=dict(visible=False))), html.Div(err, style={'color': 'red', 'fontWeight': 'bold'}), None, {'display': 'none'}

    # 첫 줄 헤더 여부 판별
    try:
        [float(t) for t in first_tokens]
        col_names = [f"인자{i}" for i in range(1, ncols)] + ["반응값Y"]
        data_lines = lines
    except ValueError:
        col_names = first_tokens
        data_lines = lines[1:]

    num_rows = []
    for r_idx, ln in enumerate(data_lines, start=1):
        toks = [t.strip() for t in re.split(r'[\t,;]+|\s+', ln) if t.strip()]
        if len(toks) != ncols:
            err = f"오류 ({r_idx}행): 열 개수가 헤더({ncols}개)와 일치하지 않습니다."
            return go.Figure(layout=dict(height=140, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', xaxis=dict(visible=False), yaxis=dict(visible=False))), html.Div(err, style={'color': 'red', 'fontWeight': 'bold'}), None, {'display': 'none'}
        try:
            num_rows.append([float(t) for t in toks])
        except ValueError:
            err = f"오류 ({r_idx}행): 숫자가 아닌 값이 포함되어 있습니다. ('{ln}')"
            return go.Figure(layout=dict(height=140, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', xaxis=dict(visible=False), yaxis=dict(visible=False))), html.Div(err, style={'color': 'red', 'fontWeight': 'bold'}), None, {'display': 'none'}

    df = pd.DataFrame(num_rows, columns=col_names)
    factor_names = col_names[:-1]
    y_name = col_names[-1]
    k = len(factor_names)
    n_runs = len(df)
    y = df[y_name].to_numpy(dtype=float)

    # 2. 인자 코드화 (-1 ~ +1 스케일링)
    centers = {}
    half_ranges = {}
    coded_cols = {}
    for f_name in factor_names:
        col_v = df[f_name].to_numpy(dtype=float)
        f_min, f_max = float(np.min(col_v)), float(np.max(col_v))
        if f_max == f_min:
            err = f"오류: '{f_name}' 인자의 수준이 1개뿐입니다. 최소 2개 이상의 수준 변화가 필요합니다."
            return go.Figure(layout=dict(height=140, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', xaxis=dict(visible=False), yaxis=dict(visible=False))), html.Div(err, style={'color': 'red', 'fontWeight': 'bold'}), None, {'display': 'none'}
        c_val = (f_max + f_min) / 2.0
        h_val = (f_max - f_min) / 2.0
        centers[f_name] = c_val
        half_ranges[f_name] = h_val
        coded_cols[f_name] = (col_v - c_val) / h_val

    # 3. 설계 행렬 (주효과 및 2원 교호작용) 구성
    terms = [('Constant', ())]
    for i, f_name in enumerate(factor_names):
        terms.append((f_name, (i,)))

    interaction_candidates = []
    if order >= 2:
        for i, j in combinations(range(k), 2):
            interaction_candidates.append((f"{factor_names[i]} * {factor_names[j]}", (i, j)))

    # 오차 자유도(df_error >= 1)가 확보되도록 포함 가능한 교호작용 수 조절
    max_inter_allowed = max(0, n_runs - 1 - k - 1)
    if len(interaction_candidates) > max_inter_allowed:
        # 예비 상관 크기가 큰 교호작용부터 우선 포함하고 나머지는 오차항으로 풀링
        scored = []
        for t_name, idxs in interaction_candidates:
            vec = coded_cols[factor_names[idxs[0]]] * coded_cols[factor_names[idxs[1]]]
            scored.append((abs(float(np.dot(vec - np.mean(vec), y - np.mean(y)))), t_name, idxs))
        scored.sort(reverse=True)
        selected_inter = [(t_name, idxs) for _, t_name, idxs in scored[:max_inter_allowed]]
        pooled_note = " (비반복 실험으로 일부 교호작용이 오차항에 자동 풀링됨)"
    else:
        selected_inter = interaction_candidates
        pooled_note = ""

    terms.extend(selected_inter)

    X_cols = []
    for _, idxs in terms:
        if len(idxs) == 0:
            X_cols.append(np.ones(n_runs))
        elif len(idxs) == 1:
            X_cols.append(coded_cols[factor_names[idxs[0]]])
        else:
            X_cols.append(coded_cols[factor_names[idxs[0]]] * coded_cols[factor_names[idxs[1]]])

    X_mat = np.column_stack(X_cols)
    p_terms = X_mat.shape[1] - 1
    df_err = n_runs - p_terms - 1
    df_tot = n_runs - 1

    if df_err < 1:
        err = f"오류: 실험 횟수({n_runs}회)가 분석할 모형 항 수({p_terms}개)에 비해 부족하여 오차 자유도를 확보할 수 없습니다."
        return go.Figure(layout=dict(height=140, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', xaxis=dict(visible=False), yaxis=dict(visible=False))), html.Div(err, style={'color': 'red', 'fontWeight': 'bold'}), None, {'display': 'none'}

    xtx_inv = np.linalg.pinv(X_mat.T @ X_mat)
    beta = xtx_inv @ (X_mat.T @ y)
    y_hat = X_mat @ beta
    residuals = y - y_hat

    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    ss_err = float(np.sum(residuals ** 2))
    ss_model = max(0.0, ss_tot - ss_err)
    ms_model = ss_model / p_terms if p_terms > 0 else np.nan
    ms_err = ss_err / df_err
    s_err = np.sqrt(ms_err)

    f_model = ms_model / ms_err if ms_err > 0 else np.nan
    p_model = stats.f.sf(f_model, p_terms, df_err) if not np.isnan(f_model) else np.nan

    r_sq = (ss_model / ss_tot * 100.0) if ss_tot > 0 else 0.0
    r_sq_adj = max(0.0, (1.0 - (ms_err / (ss_tot / df_tot))) * 100.0) if ss_tot > 0 else 0.0

    # 각 항별 효과(Effect), 계수(Coef), SE, T, P, Adj SS 계산
    cov_beta = ms_err * xtx_inv
    se_beta = np.sqrt(np.maximum(0.0, np.diag(cov_beta)))
    t_crit = stats.t.ppf(1.0 - alpha_val / 2.0, df_err)

    coef_rows = []
    pareto_names, pareto_t_abs, pareto_sig = [], [], []
    ss_linear = 0.0
    ss_inter = 0.0
    df_linear = k
    df_inter_cnt = len(selected_inter)

    for idx_t, (t_name, idxs) in enumerate(terms):
        b_val = float(beta[idx_t])
        se_val = float(se_beta[idx_t])
        t_val = b_val / se_val if se_val > 0 else 0.0
        p_val = float(2.0 * stats.t.sf(abs(t_val), df_err))
        eff_val = 2.0 * b_val if idx_t > 0 else np.nan
        adj_ss_t = (t_val ** 2) * ms_err
        is_sig = (p_val < alpha_val) and (idx_t > 0)

        if len(idxs) == 1:
            ss_linear += adj_ss_t
        elif len(idxs) == 2:
            ss_inter += adj_ss_t

        if idx_t > 0:
            pareto_names.append(t_name)
            pareto_t_abs.append(abs(t_val))
            pareto_sig.append(is_sig)

        coef_rows.append(html.Tr([
            html.Td("상수항 (Constant)" if idx_t == 0 else t_name, style={'fontWeight': 'bold'}),
            html.Td(f"{eff_val:+.4f}" if idx_t > 0 else "-", style={'textAlign': 'right', 'fontWeight': 'bold'}),
            html.Td(f"{b_val:+.4f}", style={'textAlign': 'right'}),
            html.Td(f"{se_val:.4f}", style={'textAlign': 'right'}),
            html.Td(f"{t_val:+.3f}", style={'textAlign': 'right', 'fontWeight': 'bold'}),
            html.Td(f"{p_val:.4f}", style={'textAlign': 'right', 'fontWeight': 'bold', 'color': '#DC3545' if is_sig else '#333'}),
            html.Td("유의함 (핵심 인자)" if is_sig else ("-" if idx_t == 0 else "유의하지 않음"),
                    style={'textAlign': 'center', 'fontWeight': 'bold', 'color': '#DC3545' if is_sig else '#666'})
        ]))

    # 4. 반응 최적화 (Response Optimizer — 격자 탐색)
    grid_1d = np.linspace(-1.0, 1.0, 21)
    best_coded = None
    best_pred = None
    best_obj = None
    tgt = float(target_val) if target_val is not None else float(np.mean(y))

    for z_tuple in product(grid_1d, repeat=k):
        z_arr = np.array(z_tuple, dtype=float)
        x_vec = [1.0]
        for _, idxs in terms[1:]:
            if len(idxs) == 1:
                x_vec.append(z_arr[idxs[0]])
            else:
                x_vec.append(z_arr[idxs[0]] * z_arr[idxs[1]])
        y_p = float(np.dot(x_vec, beta))

        if opt_goal == 'max':
            obj = y_p
        elif opt_goal == 'min':
            obj = -y_p
        else:
            obj = -abs(y_p - tgt)

        if best_obj is None or obj > best_obj:
            best_obj = obj
            best_coded = z_arr
            best_pred = y_p
            best_x_vec = np.array(x_vec, dtype=float)

    se_opt_fit = float(s_err * np.sqrt(max(0.0, best_x_vec @ xtx_inv @ best_x_vec)))
    opt_ci = (best_pred - t_crit * se_opt_fit, best_pred + t_crit * se_opt_fit)
    opt_uncoded = {
        f_name: centers[f_name] + best_coded[i] * half_ranges[f_name]
        for i, f_name in enumerate(factor_names)
    }

    goal_label = {
        'max': f"망대 특성 ({y_name} 최대화)",
        'min': f"망소 특성 ({y_name} 최소화)",
        'target': f"망목 특성 ({y_name} 목표값 = {tgt:g})"
    }[opt_goal]

    # 유의한 항을 효과 크기(|T|) 순으로 정렬
    order_pareto = np.argsort(pareto_t_abs)[::-1]
    vital_few = [f"{pareto_names[i]} (|T|={pareto_t_abs[i]:.2f})" for i in order_pareto if pareto_sig[i]]

    border_color = '#28A745' if p_model < alpha_val else '#D97706'
    opt_setting_str = "  |  ".join([f"{fn} = {opt_uncoded[fn]:.4g}" for fn in factor_names])

    interpretation_div = html.Div([
        html.H4("🔍 DOE 분석 판정 및 최적 공정 조건 요약", style={'borderBottom': '2px solid #ddd', 'paddingBottom': '8px', 'fontWeight': 'bold', 'color': '#333'}),
        html.Div([
            html.P([
                html.B("🎯 추천 최적 공정 조건: "),
                html.Span(opt_setting_str, style={'fontWeight': 'bold', 'fontSize': '19px', 'color': '#0056b3'})
            ]),
            html.P([
                html.B(f"• 최적 조건에서의 예측 {y_name}: "),
                html.Span(f"{best_pred:.4f} ", style={'fontWeight': 'bold', 'fontSize': '19px', 'color': '#28A745'}),
                html.Span(f"({conf_pct:.0f}% CI: {opt_ci[0]:.4f} ~ {opt_ci[1]:.4f}, 목표: {goal_label})")
            ]),
            html.P([
                html.B("• 유의미한 핵심 인자 (Vital Few, 영향력 순): "),
                html.Span(", ".join(vital_few) if vital_few else "유의수준(α) 기준 통계적으로 유의한 인자가 없습니다.",
                          style={'fontWeight': 'bold', 'color': '#DC3545' if vital_few else '#666'})
            ]),
            html.P(f"• 모형 설명력: R-sq = {r_sq:.2f}%, R-sq(adj) = {r_sq_adj:.2f}%, 잔차 표준오차(S) = {s_err:.4f}{pooled_note}",
                   style={'marginBottom': '0', 'color': '#555'})
        ], style={'marginTop': '12px', 'lineHeight': '1.7'})
    ], style={'padding': '20px', 'backgroundColor': '#fff', 'border': f'3px solid {border_color}', 'borderRadius': '8px', 'marginTop': '20px'})

    # 리포트 구성
    stats_div = html.Div([
        html.H3(f"실험 계획법 (DOE: {y_name}) 분석 결과 보고서", style={'textAlign': 'center', 'color': '#0056b3', 'marginBottom': '20px'}),

        # 1. 코드화된 계수 및 효과 표
        html.H4("1. 코드화된 효과 및 회귀 계수 검정 (Coded Effects & Coefficients)", style={'borderBottom': '1px solid #ddd', 'paddingBottom': '5px'}),
        html.Table([
            html.Thead(html.Tr([
                html.Th("항 (Term)"),
                html.Th("효과 (Effect)", style={'textAlign': 'right'}),
                html.Th("계수 (Coef)", style={'textAlign': 'right'}),
                html.Th("표준오차 (SE Coef)", style={'textAlign': 'right'}),
                html.Th("T-Value", style={'textAlign': 'right'}),
                html.Th("P-Value", style={'textAlign': 'right'}),
                html.Th(f"유의성 (α={alpha_val})", style={'textAlign': 'center'})
            ])),
            html.Tbody(coef_rows)
        ], className="table table-bordered table-striped", style={'width': '100%', 'marginBottom': '20px'}),

        # 2. 분산분석표
        html.H4("2. 요인 분산분석표 (Analysis of Variance)", style={'borderBottom': '1px solid #ddd', 'paddingBottom': '5px'}),
        html.Table([
            html.Thead(html.Tr([
                html.Th("요인 (Source)"),
                html.Th("DF", style={'textAlign': 'center'}),
                html.Th("Adj SS", style={'textAlign': 'right'}),
                html.Th("Adj MS", style={'textAlign': 'right'}),
                html.Th("F-Value", style={'textAlign': 'right'}),
                html.Th("P-Value", style={'textAlign': 'right'})
            ])),
            html.Tbody([
                html.Tr([
                    html.Td("모형 (Model)", style={'fontWeight': 'bold'}),
                    html.Td(f"{p_terms}", style={'textAlign': 'center'}),
                    html.Td(f"{ss_model:.4f}", style={'textAlign': 'right'}),
                    html.Td(f"{ms_model:.4f}", style={'textAlign': 'right'}),
                    html.Td(f"{f_model:.3f}", style={'textAlign': 'right', 'fontWeight': 'bold'}),
                    html.Td(f"{p_model:.4f}", style={'textAlign': 'right', 'fontWeight': 'bold', 'color': '#0056b3'})
                ]),
                html.Tr([
                    html.Td("  • 선형 주효과 (Linear)"),
                    html.Td(f"{df_linear}", style={'textAlign': 'center'}),
                    html.Td(f"{ss_linear:.4f}", style={'textAlign': 'right'}),
                    html.Td(f"{ss_linear / df_linear:.4f}", style={'textAlign': 'right'}),
                    html.Td(f"{(ss_linear / df_linear) / ms_err:.3f}", style={'textAlign': 'right'}),
                    html.Td(f"{stats.f.sf((ss_linear / df_linear) / ms_err, df_linear, df_err):.4f}", style={'textAlign': 'right'})
                ]),
                html.Tr([
                    html.Td("  • 2원 교호작용 (2-Way Interactions)"),
                    html.Td(f"{df_inter_cnt}", style={'textAlign': 'center'}),
                    html.Td(f"{ss_inter:.4f}" if df_inter_cnt > 0 else "-", style={'textAlign': 'right'}),
                    html.Td(f"{ss_inter / df_inter_cnt:.4f}" if df_inter_cnt > 0 else "-", style={'textAlign': 'right'}),
                    html.Td(f"{(ss_inter / df_inter_cnt) / ms_err:.3f}" if df_inter_cnt > 0 else "-", style={'textAlign': 'right'}),
                    html.Td(f"{stats.f.sf((ss_inter / df_inter_cnt) / ms_err, df_inter_cnt, df_err):.4f}" if df_inter_cnt > 0 else "-", style={'textAlign': 'right'})
                ]),
                html.Tr([
                    html.Td("오차 (Error)"),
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
        ], className="table table-bordered", style={'width': '100%', 'marginBottom': '15px'}),

        interpretation_div
    ])

    # --- Plotly 2x2 DOE 4대 핵심 차트 ---
    # 주효과가 가장 큰 상위 2개 인자 선정 (교호작용도 및 등고선도에 사용)
    main_effects_abs = [abs(float(beta[i + 1])) for i in range(k)]
    top2 = np.argsort(main_effects_abs)[::-1][:2]
    f1_idx, f2_idx = int(top2[0]), int(top2[1])
    f1_name, f2_name = factor_names[f1_idx], factor_names[f2_idx]

    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            f"표준화 효과의 파레토 차트 (임계값 t = {t_crit:.2f})",
            f"주효과도 (Main Effects Plot for {y_name})",
            f"교호작용도 ({f1_name} × {f2_name})",
            f"반응 등고선도 ({f1_name} vs {f2_name} → {y_name})"
        ),
        vertical_spacing=0.14,
        horizontal_spacing=0.12
    )

    # (1, 1) Pareto Chart of Standardized Effects (|T-Value|)
    p_ord = np.argsort(pareto_t_abs)
    p_names_sorted = [pareto_names[i] for i in p_ord]
    p_vals_sorted = [pareto_t_abs[i] for i in p_ord]
    p_cols_sorted = ['#DC3545' if pareto_sig[i] else '#64748b' for i in p_ord]

    fig.add_trace(go.Bar(
        x=p_vals_sorted, y=p_names_sorted, orientation='h',
        marker_color=p_cols_sorted,
        text=[f"{v:.2f}" for v in p_vals_sorted], textposition='outside',
        name='|T-Value|', showlegend=False
    ), row=1, col=1)
    fig.add_vline(x=t_crit, line_dash="dash", line_color="#DC3545",
                  annotation_text=f"유의 기준 ({t_crit:.2f})", annotation_position="top right", row=1, col=1)
    fig.update_xaxes(title_text="표준화 효과 절대값 (|T-Value|)", row=1, col=1)

    # (1, 2) Main Effects Plot (각 인자별 수준 평균 변화)
    palette = ['#007BFF', '#28A745', '#FD7E14', '#6F42C1', '#E83E8C']
    for i, fn in enumerate(factor_names):
        grp = df.groupby(fn)[y_name].mean()
        x_lvls = [f"{fn}={v:g}" for v in grp.index]
        fig.add_trace(go.Scatter(
            x=x_lvls, y=grp.values, mode='lines+markers',
            name=f'{fn} 주효과',
            line=dict(color=palette[i % len(palette)], width=2.5),
            marker=dict(size=9)
        ), row=1, col=2)
    fig.add_hline(y=float(np.mean(y)), line_dash="dot", line_color="#888", row=1, col=2)
    fig.update_yaxes(title_text=f"평균 {y_name}", row=1, col=2)

    # (2, 1) Interaction Plot (상위 2개 인자 간 교호작용도)
    f2_levels = sorted(df[f2_name].unique())
    f1_levels = sorted(df[f1_name].unique())
    for idx_l, lv2 in enumerate(f2_levels):
        sub_df = df[df[f2_name] == lv2]
        means_f1 = [sub_df[sub_df[f1_name] == lv1][y_name].mean() for lv1 in f1_levels]
        fig.add_trace(go.Scatter(
            x=[f"{v:g}" for v in f1_levels], y=means_f1, mode='lines+markers',
            name=f"{f2_name}={lv2:g}",
            line=dict(color=palette[idx_l % len(palette)], width=2.5, dash='solid' if idx_l == 0 else 'dash'),
            marker=dict(size=9)
        ), row=2, col=1)
    fig.update_xaxes(title_text=f1_name, row=2, col=1)
    fig.update_yaxes(title_text=f"평균 {y_name}", row=2, col=1)

    # (2, 2) Contour Plot (나머지 인자는 최적 조건으로 고정한 상태에서 상위 2개 인자 등고선도)
    g1_coded = np.linspace(-1.0, 1.0, 35)
    g2_coded = np.linspace(-1.0, 1.0, 35)
    g1_uncoded = centers[f1_name] + g1_coded * half_ranges[f1_name]
    g2_uncoded = centers[f2_name] + g2_coded * half_ranges[f2_name]

    Z_surf = np.zeros((len(g2_coded), len(g1_coded)))
    for r_i, z2 in enumerate(g2_coded):
        for c_i, z1 in enumerate(g1_coded):
            z_vec = best_coded.copy()
            z_vec[f1_idx] = z1
            z_vec[f2_idx] = z2
            x_v = [1.0]
            for _, idxs in terms[1:]:
                if len(idxs) == 1:
                    x_v.append(z_vec[idxs[0]])
                else:
                    x_v.append(z_vec[idxs[0]] * z_vec[idxs[1]])
            Z_surf[r_i, c_i] = float(np.dot(x_v, beta))

    fig.add_trace(go.Contour(
        x=g1_uncoded, y=g2_uncoded, z=Z_surf,
        colorscale='YlGnBu', contours=dict(showlabels=True),
        showscale=False, name=y_name
    ), row=2, col=2)
    fig.add_trace(go.Scatter(
        x=[opt_uncoded[f1_name]], y=[opt_uncoded[f2_name]], mode='markers',
        marker=dict(color='#DC3545', size=14, symbol='star', line=dict(color='white', width=1.5)),
        name=f'최적점 ({opt_uncoded[f1_name]:.3g}, {opt_uncoded[f2_name]:.3g})'
    ), row=2, col=2)
    fig.update_xaxes(title_text=f1_name, row=2, col=2)
    fig.update_yaxes(title_text=f2_name, row=2, col=2)

    fig.update_layout(
        title_text=f"<b>실험 계획법 (DOE) — 파레토 · 주효과 · 교호작용 · 반응 등고선도</b>",
        title_x=0.5, height=880, plot_bgcolor='white',
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=60, r=40, t=90, b=50)
    )
    fig.update_xaxes(showgrid=True, gridcolor='#eee')
    fig.update_yaxes(showgrid=True, gridcolor='#eee')

    btn_style = {
        'display': 'inline-block', 'marginBottom': '10px', 'padding': '8px 15px',
        'backgroundColor': '#6C757D', 'color': 'white', 'border': 'none', 'borderRadius': '5px', 'cursor': 'pointer'
    }
    return fig, stats_div, stats_div, btn_style


@dash.callback(
    Output("doe-download-component", "data"),
    Input("doe-download-btn", "n_clicks"),
    State("doe-download-store", "data"),
    prevent_initial_call=True
)
def download_doe_report(n_clicks, component_dict):
    if not component_dict:
        return None
    inner_html = component_to_html(component_dict)
    html_content = f"""
    <html>
    <head>
        <meta charset="utf-8">
        <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css">
        <style>
            body {{ font-family: 'Malgun Gothic', 'Segoe UI', sans-serif; padding: 35px; background-color: white; width: 860px; }}
            .table th {{ background-color: #f1f3f5; }}
        </style>
    </head>
    <body>
        <div style="border: 1px solid #dee2e6; padding: 25px; border-radius: 8px; background-color: #fdfdfd;">
            {inner_html}
        </div>
    </body>
    </html>
    """
    hti = Html2Image()
    with tempfile.TemporaryDirectory() as _:
        output_name = "doe_report.png"
        hti.screenshot(html_str=html_content, save_as=output_name, size=(920, 1450))
        if os.path.exists(output_name):
            with open(output_name, "rb") as f:
                content = f.read()
            os.remove(output_name)
            return dcc.send_bytes(content, "doe_analysis_report.png")
    return None
