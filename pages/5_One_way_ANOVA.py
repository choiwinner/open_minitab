import dash
from dash import dcc, html, register_page
from dash.dependencies import Input, Output, State
import plotly.graph_objects as go
from plotly.subplots import make_subplots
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

register_page(__name__, path='/anova', name='일원 분산분석 (ANOVA)', title='일원 분산분석 (One-way ANOVA)')


def calc_games_howell(groups, alpha=0.05):
    """이분산(Welch's ANOVA)에 대응하는 Games-Howell 사후 다중 비교를 계산합니다."""
    k = len(groups)
    ns = [len(g) for g in groups]
    means = [float(np.mean(g)) for g in groups]
    vars_ = [float(np.var(g, ddof=1)) for g in groups]

    p_mat = np.ones((k, k), dtype=float)
    ci_low = np.zeros((k, k), dtype=float)
    ci_high = np.zeros((k, k), dtype=float)

    for i in range(k):
        for j in range(i + 1, k):
            diff = means[j] - means[i]
            v_i = vars_[i] / ns[i]
            v_j = vars_[j] / ns[j]
            se = np.sqrt(v_i + v_j)
            if se <= 1e-12:
                p_val = 1.0 if abs(diff) <= 1e-12 else 0.0
                lo, hi = diff, diff
            else:
                denom = (v_i ** 2) / max(1, ns[i] - 1) + (v_j ** 2) / max(1, ns[j] - 1)
                df_w = ((v_i + v_j) ** 2) / denom if denom > 1e-18 else float(ns[i] + ns[j] - 2)
                df_w = max(1.0, float(df_w))
                q_stat = abs(diff) * np.sqrt(2.0) / se
                p_val = float(stats.studentized_range.sf(q_stat, k, df_w))
                q_crit = float(stats.studentized_range.ppf(1.0 - alpha, k, df_w))
                margin = (q_crit / np.sqrt(2.0)) * se
                lo, hi = diff - margin, diff + margin
            p_mat[j, i] = p_mat[i, j] = p_val
            ci_low[j, i], ci_high[j, i] = lo, hi
            ci_low[i, j], ci_high[i, j] = -hi, -lo

    return p_mat, ci_low, ci_high


# --- Welch's ANOVA 계산 헬퍼 함수 ---
def calc_welch_anova(groups):
    """등분산을 가정하지 않는 Welch의 일원 분산분석 통계량(F, df1, df2, p)을 계산합니다."""
    k = len(groups)
    ns = np.array([len(g) for g in groups], dtype=float)
    means = np.array([np.mean(g) for g in groups], dtype=float)
    vars_ = np.array([np.var(g, ddof=1) for g in groups], dtype=float)
    if np.any(vars_ <= 0):
        return np.nan, k - 1, np.nan, np.nan
    weights = ns / vars_
    w_sum = np.sum(weights)
    weighted_mean = np.sum(weights * means) / w_sum

    # 분자 및 분모 보정항 계산
    term_num = np.sum(weights * (means - weighted_mean) ** 2) / (k - 1)
    lambda_val = 3.0 * np.sum(((1.0 - weights / w_sum) ** 2) / (ns - 1.0)) / (k ** 2 - 1.0)
    denom = 1.0 + (2.0 * (k - 2.0) / 3.0) * lambda_val
    f_welch = term_num / denom if denom > 0 else np.nan
    df1 = k - 1
    df2 = 1.0 / lambda_val if lambda_val > 0 else np.nan
    p_welch = stats.f.sf(f_welch, df1, df2) if not np.isnan(f_welch) and not np.isnan(df2) else np.nan
    return f_welch, df1, df2, p_welch


# --- 사후 검정 그룹 문자(A, B, C...) 할당 헬퍼 함수 (표준 최대 클리크 알고리즘) ---
def assign_tukey_letters(means, p_matrix, alpha):
    """
    평균 내림차순으로 정렬된 그룹들에 대해 유의차 없음(p >= alpha) 그래프의
    모든 최대 클리크(Maximal Clique)를 Bron-Kerbosch 알고리즘으로 구해 중복 없이 문자를 할당합니다.
    """
    k = len(means)
    order = list(np.argsort(-np.asarray(means, dtype=float)))
    rank_pos = {node: pos for pos, node in enumerate(order)}

    # 인접 리스트: p >= alpha (유의차 없음)인 쌍 연결
    adj = {i: set() for i in range(k)}
    for i in range(k):
        for j in range(i + 1, k):
            if float(p_matrix[i, j]) >= alpha:
                adj[i].add(j)
                adj[j].add(i)

    cliques = []

    def _bk(r_set, p_set, x_set):
        if not p_set and not x_set:
            cliques.append(sorted(r_set, key=lambda idx: rank_pos[idx]))
            return
        for v in list(p_set):
            _bk(r_set | {v}, p_set & adj[v], x_set & adj[v])
            p_set.remove(v)
            x_set.add(v)

    _bk(set(), set(range(k)), set())
    # 대표 평균(최고 순위 → 평균 내림차순) 순으로 클리크 정렬
    cliques.sort(key=lambda c: (min(rank_pos[i] for i in c), -np.mean([means[i] for i in c])))

    letters = ["" for _ in range(k)]
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    for c_idx, clique in enumerate(cliques):
        ch = alphabet[c_idx % len(alphabet)]
        for member in clique:
            if ch not in letters[member]:
                letters[member] += ch
    for i in range(k):
        if not letters[i]:
            letters[i] = "A"
    return letters


# --- 기본 예제 데이터 (설비 3대의 박막 두께 측정값) ---
DEFAULT_GROUPS = [
    ("설비 A", "100.2\n99.8\n100.5\n100.1\n99.9\n100.3\n99.7\n100.4\n100.0\n100.2"),
    ("설비 B", "101.5\n101.8\n101.2\n102.0\n101.6\n101.4\n101.9\n101.3\n101.7\n101.5"),
    ("설비 C", "99.9\n100.3\n99.6\n100.1\n99.8\n100.2\n100.0\n99.7\n100.4\n99.9"),
    ("설비 D (선택)", ""),
    ("설비 E (선택)", ""),
]

# --- 앱 레이아웃 ---
layout = html.Div(
    style={'fontFamily': 'Arial, sans-serif', 'maxWidth': '1000px', 'margin': 'auto', 'padding': '20px'},
    children=[
        dcc.Store(id='anova-download-store'),
        dcc.Download(id='anova-download-component'),

        html.H1("일원 분산분석 (One-way ANOVA)", style={'textAlign': 'center', 'color': '#333'}),
        html.P(
            "3개 이상(최대 5개) 그룹의 평균이 서로 같은지 한 번에 비교하고, Tukey 사후 검정으로 어느 그룹 간에 차이가 있는지 확인합니다. "
            "엑셀에서 각 그룹의 데이터 열을 복사해 붙여넣으세요. (비어 있는 그룹 칸은 자동으로 제외됩니다.)",
            style={'textAlign': 'center', 'color': '#555', 'marginBottom': '25px'}
        ),

        # 1. 그룹별 데이터 입력 영역 (최대 5개 그룹)
        html.Div([
            html.Div([
                dcc.Input(
                    id=f'anova-name-{i}',
                    type='text',
                    value=DEFAULT_GROUPS[i - 1][0],
                    placeholder=f'그룹 {i} 이름',
                    style={
                        'width': '100%', 'padding': '6px 8px', 'fontWeight': 'bold',
                        'marginBottom': '6px', 'borderRadius': '5px', 'border': '1px solid #bbb'
                    }
                ),
                dcc.Textarea(
                    id=f'anova-data-{i}',
                    value=DEFAULT_GROUPS[i - 1][1],
                    placeholder="한 줄에 숫자 하나씩 입력\n(비워두면 분석에서 제외)",
                    style={
                        'width': '100%', 'height': '165px', 'fontSize': '14px',
                        'borderRadius': '5px', 'border': '1px solid #ccc'
                    }
                )
            ], style={'flex': '1', 'minWidth': '170px'})
            for i in range(1, 6)
        ], style={'display': 'flex', 'gap': '10px', 'flexWrap': 'wrap', 'marginBottom': '20px'}),

        # 2. 분석 옵션 설정 영역
        html.Div([
            html.Div([
                html.Label("유의 수준 (α):", style={'fontWeight': 'bold'}),
                dcc.Slider(
                    id='anova-alpha-slider',
                    min=0.01, max=0.10, step=0.01, value=0.05,
                    marks={val: f'{val:.2f}' for val in [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10]},
                    tooltip={"placement": "bottom", "always_visible": True}
                )
            ], style={'width': '48%', 'display': 'inline-block', 'marginRight': '4%', 'verticalAlign': 'top'}),

            html.Div([
                html.Label("등분산 가정 방식:", style={'fontWeight': 'bold', 'display': 'block', 'marginBottom': '6px'}),
                dcc.RadioItems(
                    id='anova-var-mode',
                    options=[
                        {'label': ' 등분산 검정(Levene) 후 자동 선택 (권장)', 'value': 'auto'},
                        {'label': ' 일반 ANOVA (등분산 가정)', 'value': 'classic'},
                        {'label': " Welch's ANOVA (등분산 가정 안 함)", 'value': 'welch'}
                    ],
                    value='auto',
                    labelStyle={'display': 'block', 'marginBottom': '4px', 'cursor': 'pointer'}
                )
            ], style={'width': '48%', 'display': 'inline-block', 'verticalAlign': 'top'}),
        ], style={'padding': '15px', 'backgroundColor': '#f8f9fa', 'borderRadius': '8px', 'marginBottom': '15px'}),

        # 3. 분석 실행 버튼
        html.Button(
            '일원 분산분석 실행',
            id='run-anova-btn',
            n_clicks=0,
            style={
                'width': '100%', 'padding': '12px', 'fontSize': '18px', 'fontWeight': 'bold',
                'backgroundColor': '#007BFF', 'color': 'white', 'border': 'none',
                'borderRadius': '5px', 'cursor': 'pointer'
            }
        ),

        # 4. 결과 출력 영역
        dcc.Loading(
            id="loading-anova",
            type="circle",
            children=[
                html.Div([
                    html.Button(
                        "📷 통계 결과 이미지로 다운로드",
                        id="anova-download-btn",
                        style={'display': 'none'}
                    )
                ], style={'marginTop': '15px'}),
                html.Div(id='anova-results-output', style={'marginTop': '15px', 'padding': '20px', 'backgroundColor': '#f9f9f9', 'borderRadius': '8px'}),
                dcc.Graph(id='anova-plot-graph', style={'marginTop': '15px'})
            ]
        )
    ]
)


# --- 콜백: 분산분석 실행 ---
@dash.callback(
    [Output('anova-plot-graph', 'figure'),
     Output('anova-results-output', 'children'),
     Output('anova-download-store', 'data'),
     Output('anova-download-btn', 'style')],
    [Input('run-anova-btn', 'n_clicks'),
     Input('app-theme-store', 'data')],
    [State('anova-name-1', 'value'), State('anova-data-1', 'value'),
     State('anova-name-2', 'value'), State('anova-data-2', 'value'),
     State('anova-name-3', 'value'), State('anova-data-3', 'value'),
     State('anova-name-4', 'value'), State('anova-data-4', 'value'),
     State('anova-name-5', 'value'), State('anova-data-5', 'value'),
     State('anova-alpha-slider', 'value'),
     State('anova-var-mode', 'value')]
)
def run_anova_analysis(n_clicks, theme_data, n1, d1, n2, d2, n3, d3, n4, d4, n5, d5, alpha, var_mode):
    theme = str(theme_data or 'light')
    if not n_clicks:
        empty_fig = go.Figure()
        empty_fig.update_layout(
            title="그룹별 데이터를 입력하고 '일원 분산분석 실행' 버튼을 클릭하세요.",
            height=160,
            xaxis={'visible': False}, yaxis={'visible': False},
            annotations=[{'text': '기본 예제 데이터가 입력되어 있습니다. 버튼을 눌러 바로 실행해 보세요.', 'xref': 'paper', 'yref': 'paper', 'showarrow': False, 'font': {'size': 15}}]
        )
        return apply_plotly_theme(empty_fig, theme), "분석 대기 중... (상단의 '일원 분산분석 실행' 버튼을 클릭하세요)", None, {'display': 'none'}

    alpha_val = float(alpha) if alpha is not None else 0.05
    conf_level = (1.0 - alpha_val) * 100.0

    # 입력된 그룹 데이터 파싱 (헤더 자동 스킵 및 천단위 쉼표 지원)
    raw_inputs = [(n1, d1, 1), (n2, d2, 2), (n3, d3, 3), (n4, d4, 4), (n5, d5, 5)]
    group_names = []
    groups = []

    for g_name, g_str, idx in raw_inputs:
        if not g_str or not g_str.strip():
            continue
        clean_name = (g_name.strip() if g_name and g_name.strip() else f"그룹 {idx}").replace("(선택)", "").strip()
        try:
            vals = parse_numeric_text(g_str)
        except ValueError as e:
            err = f"오류: '{clean_name}' 파싱 실패 ({e})"
            return apply_plotly_theme(go.Figure(layout=dict(height=140, xaxis=dict(visible=False), yaxis=dict(visible=False))), theme), html.Div(err, style={'color': 'red', 'fontWeight': 'bold'}), None, {'display': 'none'}
        if len(vals) < 2:
            err = f"오류: '{clean_name}'의 데이터 개수가 부족합니다 ({len(vals)}개). 그룹당 최소 2개 이상의 데이터가 필요합니다."
            return apply_plotly_theme(go.Figure(layout=dict(height=140, xaxis=dict(visible=False), yaxis=dict(visible=False))), theme), html.Div(err, style={'color': 'red', 'fontWeight': 'bold'}), None, {'display': 'none'}
        group_names.append(clean_name)
        groups.append(np.array(vals, dtype=float))

    k = len(groups)
    if k < 2:
        err = "오류: 분산분석을 수행하려면 최소 2개(권장 3개) 이상의 그룹에 데이터를 입력해야 합니다."
        return apply_plotly_theme(go.Figure(layout=dict(height=140, xaxis=dict(visible=False), yaxis=dict(visible=False))), theme), html.Div(err, style={'color': 'red', 'fontWeight': 'bold'}), None, {'display': 'none'}

    # 1. 그룹별 기술통계량 및 정규성 검정
    all_data = np.concatenate(groups)
    n_total = len(all_data)
    grand_mean = np.mean(all_data)

    # 분산분석 제곱합 및 자유도 계산
    df_between = k - 1
    df_within = n_total - k
    df_total = n_total - 1

    ss_between = sum(len(g) * (np.mean(g) - grand_mean) ** 2 for g in groups)
    ss_within = sum(np.sum((g - np.mean(g)) ** 2) for g in groups)
    ss_total = ss_between + ss_within

    ms_between = ss_between / df_between if df_between > 0 else np.nan
    ms_within = ss_within / df_within if df_within > 0 else np.nan
    s_pooled = np.sqrt(ms_within) if ms_within >= 0 else np.nan

    f_stat, p_anova = stats.f_oneway(*groups)
    f_welch, w_df1, w_df2, p_welch = calc_welch_anova(groups)
    try:
        kw_stat, kw_p = stats.kruskal(*groups)
    except Exception:
        kw_stat, kw_p = np.nan, np.nan

    # 모형 요약 지표 (R-sq, R-sq(adj))
    r_sq = (ss_between / ss_total * 100.0) if ss_total > 0 else 0.0
    r_sq_adj = max(0.0, (1.0 - (ms_within / (ss_total / df_total))) * 100.0) if ss_total > 0 and df_total > 0 else 0.0

    # 등분산 검정 (Levene & Bartlett)
    levene_stat, levene_p = stats.levene(*groups)
    bartlett_stat, bartlett_p = stats.bartlett(*groups)
    equal_var = levene_p >= alpha_val

    if var_mode == 'classic':
        use_welch = False
        method_label = "일반 One-way ANOVA (등분산 가정)"
    elif var_mode == 'welch':
        use_welch = True
        method_label = "Welch's ANOVA (등분산 가정 안 함)"
    else:
        use_welch = not equal_var
        method_label = "일반 One-way ANOVA (등분산 만족 → 자동 선택)" if equal_var else "Welch's ANOVA (이분산 감지 → 자동 선택)"

    active_p = p_welch if (use_welch and not np.isnan(p_welch)) else p_anova
    active_f = f_welch if (use_welch and not np.isnan(f_welch)) else f_stat

    # 등분산 여부에 맞춘 사후 다중 비교 (등분산: Tukey HSD / 이분산 Welch: Games-Howell)
    means_list = [float(np.mean(g)) for g in groups]
    if use_welch:
        posthoc_name = "Games-Howell (이분산)"
        ph_p_mat, ph_ci_low, ph_ci_high = calc_games_howell(groups, alpha=alpha_val)
    else:
        posthoc_name = "Tukey HSD (등분산)"
        tukey_res = stats.tukey_hsd(*groups)
        tukey_ci = tukey_res.confidence_interval(confidence_level=1.0 - alpha_val)
        ph_p_mat = tukey_res.pvalue
        ph_ci_low = tukey_ci.low
        ph_ci_high = tukey_ci.high

    letters = assign_tukey_letters(means_list, ph_p_mat, alpha_val)

    # 그룹별 요약 테이블 행 구성 (Welch일 때는 개별 SD, Classic일 때는 합동 SD)
    summary_rows = []
    group_ci_lows, group_ci_highs = [], []
    normality_all_ok = True
    ci_basis_label = "개별 SD" if use_welch else "합동 SD"

    for i, (g_name, g) in enumerate(zip(group_names, groups)):
        n_i = len(g)
        m_i = np.mean(g)
        sd_i = np.std(g, ddof=1)
        if use_welch:
            se_i = sd_i / np.sqrt(n_i)
            t_crit = stats.t.ppf(1.0 - alpha_val / 2.0, max(1, n_i - 1))
        else:
            se_i = s_pooled / np.sqrt(n_i) if not np.isnan(s_pooled) else sd_i / np.sqrt(n_i)
            t_crit = stats.t.ppf(1.0 - alpha_val / 2.0, df_within)
        ci_l, ci_u = m_i - t_crit * se_i, m_i + t_crit * se_i
        group_ci_lows.append(ci_l)
        group_ci_highs.append(ci_u)

        if n_i >= 3:
            _, sh_p = stats.shapiro(g)
            sh_str = f"{sh_p:.4f} ({'정규' if sh_p >= alpha_val else '비정규'})"
            if sh_p < alpha_val:
                normality_all_ok = False
        else:
            sh_str = "N < 3"

        summary_rows.append(html.Tr([
            html.Td(g_name, style={'fontWeight': 'bold'}),
            html.Td(f"{n_i}", style={'textAlign': 'center'}),
            html.Td(f"{m_i:.4f}", style={'textAlign': 'right', 'fontWeight': 'bold'}),
            html.Td(f"{sd_i:.4f}", style={'textAlign': 'right'}),
            html.Td(f"({ci_l:.4f}, {ci_u:.4f})", style={'textAlign': 'center'}),
            html.Td(letters[i], style={'textAlign': 'center', 'fontWeight': 'bold', 'color': '#0056b3'}),
            html.Td(sh_str, style={'textAlign': 'center'})
        ]))

    # 사후 다중 비교 테이블 행 및 그래프용 데이터 구성
    tukey_rows = []
    pair_labels, pair_diffs, pair_lows, pair_highs, pair_sig = [], [], [], [], []
    sig_pairs_desc = []

    for i in range(k):
        for j in range(i + 1, k):
            diff_ji = means_list[j] - means_list[i]
            ci_l = float(ph_ci_low[j, i])
            ci_u = float(ph_ci_high[j, i])
            p_adj = float(ph_p_mat[j, i])
            is_sig = p_adj < alpha_val
            label = f"{group_names[j]} - {group_names[i]}"

            pair_labels.append(label)
            pair_diffs.append(diff_ji)
            pair_lows.append(ci_l)
            pair_highs.append(ci_u)
            pair_sig.append(is_sig)

            if is_sig:
                sig_pairs_desc.append(f"{group_names[j]} vs {group_names[i]} (차이: {diff_ji:+.4f}, P={p_adj:.4f})")

            tukey_rows.append(html.Tr([
                html.Td(label, style={'fontWeight': 'bold'}),
                html.Td(f"{diff_ji:+.4f}", style={'textAlign': 'right', 'fontWeight': 'bold'}),
                html.Td(f"({ci_l:+.4f}, {ci_u:+.4f})", style={'textAlign': 'center'}),
                html.Td(f"{p_adj:.4f}", style={'textAlign': 'right', 'fontWeight': 'bold', 'color': '#DC3545' if is_sig else '#333'}),
                html.Td("유의한 차이 있음" if is_sig else "차이 없음",
                        style={'textAlign': 'center', 'fontWeight': 'bold', 'color': '#DC3545' if is_sig else '#28A745'})
            ]))

    # 최종 판정 및 해석 박스 구성
    max_idx = int(np.argmax(means_list))
    min_idx = int(np.argmin(means_list))
    if active_p < alpha_val:
        border_color = '#DC3545'
        verdict_title = f"결론: 그룹 간 평균에 통계적으로 유의미한 차이가 있습니다. (P-Value = {active_p:.4f} < α = {alpha_val})"
        verdict_detail = [
            html.Li(f"적용된 검정: {method_label} (F = {active_f:.3f}, P = {active_p:.4f})"),
            html.Li(f"평균이 가장 높은 그룹은 '{group_names[max_idx]}' ({means_list[max_idx]:.4f}), 가장 낮은 그룹은 '{group_names[min_idx]}' ({means_list[min_idx]:.4f})입니다."),
            html.Li(f"Tukey 다중 비교 결과 유의한 차이가 확인된 쌍: {', '.join(sig_pairs_desc) if sig_pairs_desc else '개별 쌍에서는 경계선 수준'}"),
            html.Li("요약 표의 'Tukey 그룹 문자'가 서로 공유되지 않는 그룹끼리는 통계적으로 평균이 다릅니다.")
        ]
    else:
        border_color = '#28A745'
        verdict_title = f"결론: 그룹 간 평균 차이가 통계적으로 유의하지 않습니다. (P-Value = {active_p:.4f} ≥ α = {alpha_val})"
        verdict_detail = [
            html.Li(f"적용된 검정: {method_label} (F = {active_f:.3f}, P = {active_p:.4f})"),
            html.Li("관측된 그룹 간 평균 차이는 일상적인 산포(우연한 변동) 범위 내에 있으므로 모든 그룹의 평균이 같다는 귀무가설을 기각할 수 없습니다.")
        ]

    interpretation_div = html.Div([
        html.H4("🔍 일원 분산분석 최종 판정 및 실무 해석", style={'borderBottom': '2px solid #ddd', 'paddingBottom': '8px', 'fontWeight': 'bold', 'color': '#333'}),
        html.P(verdict_title, style={'fontWeight': 'bold', 'fontSize': '18px', 'color': border_color, 'marginTop': '12px'}),
        html.Ul(verdict_detail, style={'lineHeight': '1.7', 'marginBottom': '0'})
    ], style={'padding': '20px', 'backgroundColor': '#fff', 'border': f'3px solid {border_color}', 'borderRadius': '8px', 'marginTop': '20px'})

    # Minitab 스타일 리포트 구성
    stats_div = html.Div([
        html.H3("일원 분산분석 (One-way ANOVA) 결과 보고서", style={'textAlign': 'center', 'color': '#0056b3', 'marginBottom': '25px'}),

        # 1. 분산분석표 (ANOVA Table)
        html.H4("1. 분산분석표 (Analysis of Variance)", style={'borderBottom': '1px solid #ddd', 'paddingBottom': '5px'}),
        html.Table([
            html.Thead(html.Tr([
                html.Th("요인 (Source)"),
                html.Th("자유도 (DF)", style={'textAlign': 'center'}),
                html.Th("제곱합 (Adj SS)", style={'textAlign': 'right'}),
                html.Th("평균제곱 (Adj MS)", style={'textAlign': 'right'}),
                html.Th("F-값 (F-Value)", style={'textAlign': 'right'}),
                html.Th("P-값 (P-Value)", style={'textAlign': 'right'})
            ])),
            html.Tbody([
                html.Tr([
                    html.Td("그룹 (Factor)", style={'fontWeight': 'bold'}),
                    html.Td(f"{df_between}", style={'textAlign': 'center'}),
                    html.Td(f"{ss_between:.4f}", style={'textAlign': 'right'}),
                    html.Td(f"{ms_between:.4f}", style={'textAlign': 'right'}),
                    html.Td(f"{f_stat:.3f}", style={'textAlign': 'right', 'fontWeight': 'bold'}),
                    html.Td(f"{p_anova:.4f}", style={'textAlign': 'right', 'fontWeight': 'bold', 'color': '#0056b3'})
                ]),
                html.Tr([
                    html.Td("오차 (Error)"),
                    html.Td(f"{df_within}", style={'textAlign': 'center'}),
                    html.Td(f"{ss_within:.4f}", style={'textAlign': 'right'}),
                    html.Td(f"{ms_within:.4f}", style={'textAlign': 'right'}),
                    html.Td("-", style={'textAlign': 'right'}),
                    html.Td("-", style={'textAlign': 'right'})
                ]),
                html.Tr([
                    html.Td("합계 (Total)", style={'fontWeight': 'bold'}),
                    html.Td(f"{df_total}", style={'textAlign': 'center', 'fontWeight': 'bold'}),
                    html.Td(f"{ss_total:.4f}", style={'textAlign': 'right', 'fontWeight': 'bold'}),
                    html.Td("-", style={'textAlign': 'right'}),
                    html.Td("-", style={'textAlign': 'right'}),
                    html.Td("-", style={'textAlign': 'right'})
                ])
            ])
        ], className="table table-bordered table-striped", style={'width': '100%', 'marginBottom': '15px'}),

        # 모형 요약 및 등분산/Welch 검정 요약
        html.Div([
            html.Div([
                html.H5("모형 요약 및 비모수 검정 (Model Summary)", style={'borderBottom': '1px solid #ccc', 'paddingBottom': '4px'}),
                html.P(f"• 합동 표준편차 (S): {s_pooled:.4f}"),
                html.P(f"• 결정계수 (R-sq): {r_sq:.2f}%  |  수정 R-sq(adj): {r_sq_adj:.2f}%"),
                html.P(f"• Welch's ANOVA: F = {f_welch:.3f} (DF = {w_df1}, {w_df2:.2f}), P-Value = {p_welch:.4f}" if not np.isnan(f_welch) else "• Welch's ANOVA: 계산 불가"),
                html.P(f"• Kruskal-Wallis (비모수): H = {kw_stat:.3f} (DF = {df_between}), P-Value = {kw_p:.4f}" if not np.isnan(kw_stat) else "• Kruskal-Wallis: 계산 불가", style={'color': '#0284c7', 'fontWeight': 'bold'})
            ], style={'flex': '1', 'marginRight': '20px'}),
            html.Div([
                html.H5("등분산 검정 (Test for Equal Variances)", style={'borderBottom': '1px solid #ccc', 'paddingBottom': '4px'}),
                html.P(f"• Levene 검정: 통계량 = {levene_stat:.3f}, P-Value = {levene_p:.4f}"),
                html.P(f"• Bartlett 검정: 통계량 = {bartlett_stat:.3f}, P-Value = {bartlett_p:.4f}"),
                html.P(f"→ 판정: 그룹 간 분산이 {'동일함 (등분산 가정 만족)' if equal_var else '다름 (Welch ANOVA 권장)'}",
                       style={'fontWeight': 'bold', 'color': '#28A745' if equal_var else '#D97706'})
            ], style={'flex': '1'})
        ], style={'display': 'flex', 'marginBottom': '20px'}),

        # 2. 그룹별 기술통계량 및 사후 그룹 문자
        html.H4(f"2. 그룹별 기술통계량 및 {posthoc_name} 그룹화 ({conf_level:.0f}% CI)", style={'borderBottom': '1px solid #ddd', 'paddingBottom': '5px'}),
        html.Table([
            html.Thead(html.Tr([
                html.Th("그룹 (Factor)"),
                html.Th("N", style={'textAlign': 'center'}),
                html.Th("평균 (Mean)", style={'textAlign': 'right'}),
                html.Th("표준편차 (StDev)", style={'textAlign': 'right'}),
                html.Th(f"{conf_level:.0f}% 신뢰구간 ({ci_basis_label})", style={'textAlign': 'center'}),
                html.Th("그룹 문자", style={'textAlign': 'center'}),
                html.Th("정규성 (Shapiro P)", style={'textAlign': 'center'})
            ])),
            html.Tbody(summary_rows)
        ], className="table table-bordered", style={'width': '100%', 'marginBottom': '20px'}),

        # 3. 사후 검정 표
        html.H4(f"3. {posthoc_name} 사후 검정 (다중 비교, {conf_level:.0f}% 동시 신뢰구간)", style={'borderBottom': '1px solid #ddd', 'paddingBottom': '5px'}),
        html.Table([
            html.Thead(html.Tr([
                html.Th("비교 쌍 (차이 = 그룹 J - 그룹 I)"),
                html.Th("평균 차이", style={'textAlign': 'right'}),
                html.Th(f"{conf_level:.0f}% 동시 신뢰구간", style={'textAlign': 'center'}),
                html.Th("조정된 P-Value", style={'textAlign': 'right'}),
                html.Th("유의성 판정", style={'textAlign': 'center'})
            ])),
            html.Tbody(tukey_rows)
        ], className="table table-bordered", style={'width': '100%', 'marginBottom': '15px'}),

        interpretation_div
    ])

    # --- Plotly 2x2 진단 및 비교 그래프 생성 ---
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            f"그룹별 평균 및 {conf_level:.0f}% 신뢰구간 (Interval Plot)",
            "그룹별 분포 상자 수염 그림 (Box Plot)",
            f"Tukey {conf_level:.0f}% 동시 신뢰구간 (0 포함 시 차이 없음)",
            "잔차 정규 확률도 (Normal Probability Plot of Residuals)"
        ),
        vertical_spacing=0.14,
        horizontal_spacing=0.12
    )

    palette = ['#007BFF', '#28A745', '#FD7E14', '#6F42C1', '#E83E8C']

    # (1, 1) Interval Plot (개별 측정값 산점도 + 평균 및 신뢰구간 오차막대 + 전체 평균선)
    for i, (g_name, g) in enumerate(zip(group_names, groups)):
        fig.add_trace(go.Scatter(
            x=[g_name] * len(g), y=g, mode='markers',
            marker=dict(color=palette[i % len(palette)], size=7, opacity=0.45),
            name=f'{g_name} 개별값', showlegend=False
        ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=group_names,
        y=means_list,
        error_y=dict(
            type='data', symmetric=False,
            array=[u - m for m, u in zip(means_list, group_ci_highs)],
            arrayminus=[m - l for m, l in zip(means_list, group_ci_lows)],
            thickness=2, width=8, color='#0056b3'
        ),
        mode='lines+markers',
        line=dict(color='#0056b3', width=1.5, dash='dot'),
        marker=dict(size=11, color='#0056b3', symbol='diamond'),
        name='그룹 평균 및 CI', showlegend=False
    ), row=1, col=1)
    fig.add_hline(y=grand_mean, line_dash="dash", line_color="#dc3545",
                  annotation_text=f"전체 평균 ({grand_mean:.3f})", annotation_position="top right", row=1, col=1)
    fig.update_yaxes(title_text="측정값", row=1, col=1)

    # (1, 2) Box Plot
    for i, (g_name, g) in enumerate(zip(group_names, groups)):
        fig.add_trace(go.Box(
            y=g, name=g_name, boxmean=True,
            marker_color=palette[i % len(palette)], showlegend=False
        ), row=1, col=2)
    fig.update_yaxes(title_text="측정값", row=1, col=2)

    # (2, 1) Tukey Simultaneous CI Plot
    colors_tukey = ['#DC3545' if sig else '#28A745' for sig in pair_sig]
    for lbl, diff, l_val, u_val, col in zip(pair_labels, pair_diffs, pair_lows, pair_highs, colors_tukey):
        fig.add_trace(go.Scatter(
            x=[diff], y=[lbl],
            error_x=dict(type='data', symmetric=False, array=[u_val - diff], arrayminus=[diff - l_val], thickness=2, width=6, color=col),
            mode='markers',
            marker=dict(size=10, color=col, symbol='circle'),
            showlegend=False
        ), row=2, col=1)
    fig.add_vline(x=0, line_dash="dash", line_color="#333", annotation_text="차이 = 0", annotation_position="top", row=2, col=1)
    fig.update_xaxes(title_text="그룹 간 평균 차이", row=2, col=1)

    # (2, 2) 잔차 정규 확률도 (Residuals Q-Q Plot)
    residuals = np.concatenate([g - np.mean(g) for g in groups])
    prob_res = stats.probplot(residuals, dist="norm")
    theo_q, ord_res = prob_res[0][0], prob_res[0][1]
    slope, intercept, _ = prob_res[1]

    fig.add_trace(go.Scatter(
        x=theo_q, y=ord_res, mode='markers',
        marker=dict(color='#007BFF', size=7), name='잔차', showlegend=False
    ), row=2, col=2)
    fig.add_trace(go.Scatter(
        x=theo_q, y=slope * theo_q + intercept, mode='lines',
        line=dict(color='#DC3545', width=2, dash='dash'), name='정규 적합선', showlegend=False
    ), row=2, col=2)
    fig.update_xaxes(title_text="이론적 분위수 (Theoretical Quantiles)", row=2, col=2)
    fig.update_yaxes(title_text="잔차 (Residuals)", row=2, col=2)

    fig.update_layout(
        title_text=f"<b>일원 분산분석 (One-way ANOVA) & {posthoc_name} 다중 비교 진단 그래프</b>",
        title_x=0.5, height=850,
        margin=dict(l=50, r=40, t=80, b=50)
    )
    fig = apply_plotly_theme(fig, theme)

    btn_style = {
        'display': 'inline-block', 'marginBottom': '10px', 'padding': '8px 15px',
        'backgroundColor': '#6C757D', 'color': 'white', 'border': 'none', 'borderRadius': '5px', 'cursor': 'pointer'
    }
    return fig, stats_div, stats_div, btn_style


# --- 콜백: 리포트 다운로드 (안전 격리 PNG / 폐쇄망 HTML 폴백) ---
@dash.callback(
    Output("anova-download-component", "data"),
    Input("anova-download-btn", "n_clicks"),
    State("anova-download-store", "data"),
    State("anova-plot-graph", "figure"),
    prevent_initial_call=True
)
def download_anova_report(n_clicks, component_dict, fig_dict):
    if not n_clicks or not component_dict:
        return None
    inner_html = component_to_html(component_dict)
    png_bytes, _ = render_html_to_png_bytes(inner_html, width=880, height=1500)
    if png_bytes:
        return dcc.send_bytes(png_bytes, "one_way_anova_report.png")
    fig_obj = go.Figure(fig_dict) if fig_dict else None
    html_rep = build_offline_html_report("일원 분산분석 (One-way ANOVA) 보고서", inner_html, fig=fig_obj)
    return dict(content=html_rep, filename="one_way_anova_report.html")
