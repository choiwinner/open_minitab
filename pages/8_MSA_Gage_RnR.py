import dash
from dash import dcc, html, register_page
from dash.dependencies import Input, Output, State
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
import pandas as pd
from scipy import stats
import re

from omt_ui.common import (
    component_to_html,
    apply_plotly_theme,
    build_offline_html_report,
    render_html_to_png_bytes,
)

register_page(__name__, path='/msa', name='측정 시스템 (Gage R&R)', title='측정 시스템 분석 (Gage R&R)')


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


# R 관리도용 표준 상수표 (반복 횟수 n = 2 ~ 25에 따른 d2, D3, D4)
D_CONSTANTS = {
    2: (1.128, 0.000, 3.267),
    3: (1.693, 0.000, 2.575),
    4: (2.059, 0.000, 2.282),
    5: (2.326, 0.000, 2.114),
    6: (2.534, 0.000, 2.004),
    7: (2.704, 0.076, 1.924),
    8: (2.847, 0.136, 1.864),
    9: (2.970, 0.184, 1.816),
    10: (3.078, 0.223, 1.777),
    11: (3.173, 0.256, 1.744),
    12: (3.258, 0.283, 1.717),
    13: (3.336, 0.307, 1.693),
    14: (3.407, 0.328, 1.672),
    15: (3.472, 0.347, 1.653),
    16: (3.532, 0.363, 1.637),
    17: (3.588, 0.378, 1.622),
    18: (3.640, 0.391, 1.609),
    19: (3.689, 0.403, 1.597),
    20: (3.735, 0.415, 1.585),
    21: (3.778, 0.425, 1.575),
    22: (3.819, 0.435, 1.565),
    23: (3.858, 0.443, 1.557),
    24: (3.895, 0.452, 1.548),
    25: (3.931, 0.459, 1.541),
}

# 기본 예제 데이터 (부품 5개 × 측정자 3명 × 2회 반복 측정 = 30행)
DEFAULT_MSA_DATA = """Part_1\tOp_A\t10.02
Part_1\tOp_A\t10.05
Part_1\tOp_B\t10.01
Part_1\tOp_B\t10.04
Part_1\tOp_C\t10.03
Part_1\tOp_C\t10.06
Part_2\tOp_A\t10.45
Part_2\tOp_A\t10.48
Part_2\tOp_B\t10.44
Part_2\tOp_B\t10.47
Part_2\tOp_C\t10.46
Part_2\tOp_C\t10.49
Part_3\tOp_A\t10.82
Part_3\tOp_A\t10.85
Part_3\tOp_B\t10.80
Part_3\tOp_B\t10.83
Part_3\tOp_C\t10.84
Part_3\tOp_C\t10.86
Part_4\tOp_A\t11.20
Part_4\tOp_A\t11.22
Part_4\tOp_B\t11.18
Part_4\tOp_B\t11.21
Part_4\tOp_C\t11.21
Part_4\tOp_C\t11.24
Part_5\tOp_A\t11.65
Part_5\tOp_A\t11.68
Part_5\tOp_B\t11.63
Part_5\tOp_B\t11.66
Part_5\tOp_C\t11.67
Part_5\tOp_C\t11.69"""

layout = html.Div(
    style={'fontFamily': 'Arial, sans-serif', 'maxWidth': '1000px', 'margin': 'auto', 'padding': '20px'},
    children=[
        dcc.Store(id='msa-download-store'),
        dcc.Download(id='msa-download-component'),

        html.H1("측정 시스템 분석 - 교차형 Gage R&R (ANOVA Method)", style={'textAlign': 'center', 'color': '#333'}),
        html.P(
            "계측기 자체의 오차(반복성, Repeatability)와 측정자 간 편차(재현성, Reproducibility)가 전체 변동 및 공정 규격에서 차지하는 비중을 평가합니다. "
            "엑셀에서 [부품, 측정자, 측정값] 3개 열을 복사하여 아래 상자에 붙여넣으세요.",
            style={'textAlign': 'center', 'color': '#555', 'marginBottom': '25px'}
        ),

        # 1. 데이터 입력 영역
        html.Div([
            html.Label("측정 데이터 입력 (형식: 부품명 [탭/공백/콤마] 측정자명 [탭/공백/콤마] 측정값):",
                       style={'fontWeight': 'bold', 'display': 'block', 'marginBottom': '5px'}),
            html.P("첫 줄에 헤더(Part, Operator, Value 등)가 있어도 자동으로 인식하여 처리합니다.",
                   style={'fontSize': '12px', 'color': '#666', 'marginTop': '0px'}),
            dcc.Textarea(
                id='msa-data-input',
                value=DEFAULT_MSA_DATA,
                placeholder="예:\nPart_1\tOp_A\t10.02\nPart_1\tOp_A\t10.05\n...",
                style={'width': '100%', 'height': '210px', 'fontSize': '14px', 'fontFamily': 'monospace', 'borderRadius': '5px', 'border': '1px solid #ccc'}
            )
        ], style={'marginBottom': '20px'}),

        # 2. 규격 및 분석 옵션 영역
        html.Div([
            html.Div([
                html.Label("규격 하한 (LSL, 선택):", style={'fontWeight': 'bold'}),
                html.P("%Tolerance (P/T 비율) 계산에 사용됩니다.", style={'fontSize': '12px', 'color': '#666', 'margin': '2px 0'}),
                dcc.Input(id='msa-lsl-input', type='number', value=9.5,
                          style={'width': '100%', 'padding': '8px', 'borderRadius': '5px', 'border': '1px solid #ccc'})
            ], style={'width': '30%', 'display': 'inline-block', 'marginRight': '4%', 'verticalAlign': 'top'}),

            html.Div([
                html.Label("규격 상한 (USL, 선택):", style={'fontWeight': 'bold'}),
                html.P("LSL과 USL을 모두 입력하면 공차 대비 평가가 추가됩니다.", style={'fontSize': '12px', 'color': '#666', 'margin': '2px 0'}),
                dcc.Input(id='msa-usl-input', type='number', value=12.5,
                          style={'width': '100%', 'padding': '8px', 'borderRadius': '5px', 'border': '1px solid #ccc'})
            ], style={'width': '30%', 'display': 'inline-block', 'marginRight': '4%', 'verticalAlign': 'top'}),

            html.Div([
                html.Label("교호작용 풀링 유의수준 (α):", style={'fontWeight': 'bold'}),
                html.P("부품×측정자 P-값이 α 이상이면 오차항으로 풀링합니다.", style={'fontSize': '12px', 'color': '#666', 'margin': '2px 0'}),
                dcc.Dropdown(
                    id='msa-alpha-int',
                    options=[
                        {'label': '0.25 (Minitab 기본값)', 'value': 0.25},
                        {'label': '0.05 (엄격한 풀링 기준)', 'value': 0.05},
                        {'label': '풀링 안 함 (항상 교호작용 포함)', 'value': 1.0}
                    ],
                    value=0.25,
                    clearable=False
                )
            ], style={'width': '32%', 'display': 'inline-block', 'verticalAlign': 'top'})
        ], style={'padding': '15px', 'backgroundColor': '#f8f9fa', 'borderRadius': '8px', 'marginBottom': '15px'}),

        # 3. 실행 버튼
        html.Button(
            'Gage R&R 분석 실행',
            id='run-msa-btn',
            n_clicks=0,
            style={
                'width': '100%', 'padding': '12px', 'fontSize': '18px', 'fontWeight': 'bold',
                'backgroundColor': '#007BFF', 'color': 'white', 'border': 'none',
                'borderRadius': '5px', 'cursor': 'pointer'
            }
        ),

        # 4. 결과 출력 영역
        dcc.Loading(
            id="loading-msa",
            type="circle",
            children=[
                html.Div([
                    html.Button("📷 통계 결과 이미지로 다운로드", id="msa-download-btn", style={'display': 'none'})
                ], style={'marginTop': '15px'}),
                html.Div(id='msa-results-output', style={'marginTop': '15px', 'padding': '20px', 'backgroundColor': '#f9f9f9', 'borderRadius': '8px'}),
                dcc.Graph(id='msa-plot-graph', style={'marginTop': '15px'})
            ]
        )
    ]
)


@dash.callback(
    [Output('msa-plot-graph', 'figure'),
     Output('msa-results-output', 'children'),
     Output('msa-download-store', 'data'),
     Output('msa-download-btn', 'style')],
    [Input('run-msa-btn', 'n_clicks'),
     Input('app-theme-store', 'data')],
    [State('msa-data-input', 'value'),
     State('msa-lsl-input', 'value'),
     State('msa-usl-input', 'value'),
     State('msa-alpha-int', 'value')]
)
def run_msa_analysis(n_clicks, theme, data_str, lsl, usl, alpha_int):
    if not n_clicks or not data_str:
        empty_fig = _make_message_fig(
            "데이터를 확인하고 'Gage R&R 분석 실행' 버튼을 클릭하세요.",
            "표준 예제 데이터(부품 5개 × 측정자 3명 × 반복 2회)가 기본 입력되어 있습니다.",
            theme=theme,
            height=160,
        )
        return empty_fig, "분석 대기 중... (상단의 'Gage R&R 분석 실행' 버튼을 클릭하세요)", None, {'display': 'none'}

    # 1. 입력 데이터 파싱
    rows = []
    for idx, line in enumerate(data_str.strip().splitlines()):
        line_s = line.strip()
        if not line_s:
            continue
        tokens = [t.strip() for t in re.split(r'[\t,;]+|\s+', line_s) if t.strip()]
        if len(tokens) < 3:
            err = f"오류 ({idx + 1}행): 각 줄에는 [부품, 측정자, 측정값] 3개의 항목이 있어야 합니다. (입력된 내용: '{line_s}')"
            return _make_message_fig("입력 오류", err, theme=theme, height=140), html.Div(err, style={'color': 'red', 'fontWeight': 'bold'}), None, {'display': 'none'}
        try:
            val = float(tokens[2])
        except ValueError:
            # 첫 번째 줄이 헤더인 경우 건너뜀
            if idx == 0:
                continue
            err = f"오류 ({idx + 1}행): 세 번째 열(측정값)은 숫자여야 합니다. ('{tokens[2]}')"
            return _make_message_fig("입력 오류", err, theme=theme, height=140), html.Div(err, style={'color': 'red', 'fontWeight': 'bold'}), None, {'display': 'none'}
        rows.append((tokens[0], tokens[1], val))

    if len(rows) < 4:
        err = "오류: 유효한 측정 데이터가 부족합니다."
        return _make_message_fig("데이터 부족", err, theme=theme, height=140), html.Div(err, style={'color': 'red', 'fontWeight': 'bold'}), None, {'display': 'none'}

    df = pd.DataFrame(rows, columns=['Part', 'Operator', 'Value'])
    parts = list(dict.fromkeys(df['Part']))
    ops = list(dict.fromkeys(df['Operator']))
    a = len(parts)
    b = len(ops)

    if a < 2 or b < 2:
        err = f"오류: 교차형 Gage R&R 분석을 위해서는 최소 2개 이상의 부품(현재 {a}개)과 2명 이상의 측정자(현재 {b}명)가 필요합니다."
        return _make_message_fig("데이터 부족", err, theme=theme, height=140), html.Div(err, style={'color': 'red', 'fontWeight': 'bold'}), None, {'display': 'none'}

    # 균형 데이터(부품×측정자 셀별 반복 측정 횟수) 확인
    cell_counts = df.groupby(['Part', 'Operator'])['Value'].count()
    if len(cell_counts) < a * b or cell_counts.min() != cell_counts.max():
        err = "오류: 모든 (부품 × 측정자) 조합에 대해 동일한 횟수로 반복 측정된 균형 데이터가 필요합니다."
        return _make_message_fig("불균형 데이터 오류", err, theme=theme, height=140), html.Div(err, style={'color': 'red', 'fontWeight': 'bold'}), None, {'display': 'none'}

    n_rep = int(cell_counts.iloc[0])
    if n_rep < 2:
        err = "오류: 반복성(Repeatability)을 추정하려면 각 측정자가 같은 부품을 최소 2회 이상 반복 측정해야 합니다."
        return _make_message_fig("반복 횟수 부족", err, theme=theme, height=140), html.Div(err, style={'color': 'red', 'fontWeight': 'bold'}), None, {'display': 'none'}

    total_n = len(df)
    grand_mean = df['Value'].mean()

    # 2. 이원 분산분석 (Two-way ANOVA with Interaction) 제곱합 계산
    part_means = df.groupby('Part', sort=False)['Value'].mean()
    op_means = df.groupby('Operator', sort=False)['Value'].mean()
    cell_means = df.groupby(['Part', 'Operator'], sort=False)['Value'].mean()

    ss_part = float(b * n_rep * np.sum((part_means - grand_mean) ** 2))
    ss_op = float(a * n_rep * np.sum((op_means - grand_mean) ** 2))
    ss_total = float(np.sum((df['Value'] - grand_mean) ** 2))

    # 반복성(Equipment) 오차 제곱합
    df_with_cell = df.merge(cell_means.rename('CellMean'), on=['Part', 'Operator'])
    ss_rep = float(np.sum((df_with_cell['Value'] - df_with_cell['CellMean']) ** 2))
    ss_inter = max(0.0, ss_total - ss_part - ss_op - ss_rep)

    df_part = a - 1
    df_op = b - 1
    df_inter = (a - 1) * (b - 1)
    df_rep = a * b * (n_rep - 1)
    df_total = total_n - 1

    ms_part = ss_part / df_part
    ms_op = ss_op / df_op
    ms_inter = ss_inter / df_inter if df_inter > 0 else 0.0
    ms_rep = ss_rep / df_rep if df_rep > 0 else 0.0

    def _safe_f_p(ms_num, ms_den, df_num, df_den):
        """분모 MS가 0이고 분자 MS > 0인 경우 F=∞, P=0.0으로 정확히 판정합니다."""
        if df_num <= 0 or df_den <= 0:
            return np.nan, np.nan
        if ms_den > 0:
            fv = ms_num / ms_den
            return float(fv), float(stats.f.sf(fv, df_num, df_den))
        if ms_num > 0:
            return np.inf, 0.0
        return np.nan, 1.0

    def _fmt_f(val):
        if np.isinf(val):
            return "∞"
        return f"{val:.3f}" if not np.isnan(val) else "-"

    def _fmt_p(val):
        return f"{val:.4f}" if not np.isnan(val) else "-"

    # 풀링 전 (Full Model) F-값 및 P-값 계산 (ms_rep == 0 and ms_inter > 0 시 p_inter = 0.0 보장)
    f_inter, p_inter = _safe_f_p(ms_inter, ms_rep, df_inter, df_rep)
    f_part_full, p_part_full = _safe_f_p(ms_part, ms_inter, df_part, df_inter)
    f_op_full, p_op_full = _safe_f_p(ms_op, ms_inter, df_op, df_inter)

    alpha_cut = float(alpha_int) if alpha_int is not None else 0.25
    pooled_interaction = (p_inter >= alpha_cut) and (alpha_cut < 1.0)

    ss_rep_pooled, df_rep_pooled, ms_rep_pooled = None, None, None
    f_part_red, p_part_red, f_op_red, p_op_red = np.nan, np.nan, np.nan, np.nan

    if not pooled_interaction:
        # 교호작용 포함 모형 (Full Model)
        var_repeat = ms_rep
        var_inter = max(0.0, (ms_inter - ms_rep) / n_rep)
        var_op = max(0.0, (ms_op - ms_inter) / (a * n_rep))
        var_part = max(0.0, (ms_part - ms_inter) / (b * n_rep))
        model_note = f"교호작용 포함 모형(Full Model) 적용 (Part*Operator P = {p_inter:.4f} < {alpha_cut})" if alpha_cut < 1.0 else f"교호작용 포함 모형(Full Model) 적용 (풀링 안 함, Part*Operator P = {p_inter:.4f})"
    else:
        # 교호작용을 오차항에 풀링한 모형 (Reduced Model, Minitab 기본 α=0.25)
        ss_rep_pooled = ss_rep + ss_inter
        df_rep_pooled = df_rep + df_inter
        ms_rep_pooled = ss_rep_pooled / df_rep_pooled

        f_part_red, p_part_red = _safe_f_p(ms_part, ms_rep_pooled, df_part, df_rep_pooled)
        f_op_red, p_op_red = _safe_f_p(ms_op, ms_rep_pooled, df_op, df_rep_pooled)

        var_repeat = ms_rep_pooled
        var_inter = 0.0
        var_op = max(0.0, (ms_op - ms_rep_pooled) / (a * n_rep))
        var_part = max(0.0, (ms_part - ms_rep_pooled) / (b * n_rep))
        model_note = f"부품×측정자 교호작용이 유의하지 않아(P = {p_inter:.4f} ≥ {alpha_cut}) 오차항으로 풀링됨 (Reduced Model 적용)"

    var_reprod = var_op + var_inter
    var_grr = var_repeat + var_reprod
    var_total = var_grr + var_part

    # 규격 폭 (Tolerance) 확인
    tolerance = None
    if lsl is not None and usl is not None and float(usl) > float(lsl):
        tolerance = float(usl) - float(lsl)

    # 분산 성분 및 Gage Evaluation 행 계산 함수
    sources = [
        ("총 Gage R&R (Total Gage R&R)", var_grr, True),
        ("  • 반복성 (Repeatability, 계측기 변동)", var_repeat, False),
        ("  • 재현성 (Reproducibility, 측정자 변동)", var_reprod, False),
        ("      - 측정자 (Operator)", var_op, False),
        ("      - 부품 × 측정자 (Part * Operator)", var_inter, False),
        ("부품 간 변동 (Part-to-Part)", var_part, True),
        ("총 변동 (Total Variation)", var_total, True),
    ]

    var_rows = []
    eval_metrics = {}
    sd_total = np.sqrt(var_total) if var_total > 0 else 0.0

    for label, v_comp, is_bold in sources:
        pct_contrib = (v_comp / var_total * 100.0) if var_total > 0 else 0.0
        sd_val = np.sqrt(v_comp)
        sv_val = 6.0 * sd_val
        pct_sv = (sd_val / sd_total * 100.0) if sd_total > 0 else 0.0
        pct_tol = (sv_val / tolerance * 100.0) if tolerance else np.nan

        eval_metrics[label] = {
            'var': v_comp, 'contrib': pct_contrib, 'sd': sd_val,
            'sv': sv_val, 'pct_sv': pct_sv, 'pct_tol': pct_tol
        }

        row_style = {'fontWeight': 'bold', 'backgroundColor': '#f1f5f9'} if is_bold else {}
        var_rows.append(html.Tr([
            html.Td(label),
            html.Td(f"{v_comp:.6f}", style={'textAlign': 'right'}),
            html.Td(f"{pct_contrib:.2f}%", style={'textAlign': 'right'}),
            html.Td(f"{sd_val:.5f}", style={'textAlign': 'right'}),
            html.Td(f"{sv_val:.5f}", style={'textAlign': 'right'}),
            html.Td(f"{pct_sv:.2f}%", style={'textAlign': 'right', 'color': '#0056b3' if '총 Gage' in label else 'inherit'}),
            html.Td(f"{pct_tol:.2f}%" if not np.isnan(pct_tol) else "N/A",
                    style={'textAlign': 'right', 'color': '#0056b3' if '총 Gage' in label else 'inherit'})
        ], style=row_style))

    # 구별 범주 수 (ndc) 계산 (AIAG MSA 표준)
    sd_grr = np.sqrt(var_grr)
    sd_part = np.sqrt(var_part)
    ndc = int(np.floor(np.sqrt(2.0) * (sd_part / sd_grr))) if sd_grr > 0 else 999
    ndc = max(1, ndc)

    # AIAG 판정 기준 (%Study Var 및 %Tolerance)
    grr_pct_sv = eval_metrics["총 Gage R&R (Total Gage R&R)"]['pct_sv']
    grr_pct_tol = eval_metrics["총 Gage R&R (Total Gage R&R)"]['pct_tol']
    rep_pct_sv = eval_metrics["  • 반복성 (Repeatability, 계측기 변동)"]['pct_sv']
    reprod_pct_sv = eval_metrics["  • 재현성 (Reproducibility, 측정자 변동)"]['pct_sv']

    def judge_grr(pct):
        if np.isnan(pct):
            return "N/A", "규격 미입력", "#666"
        if pct < 10.0:
            return "우수 (< 10%)", f"매우 우수한 측정 시스템 ({pct:.2f}% < 10%)", "#28A745"
        elif pct <= 30.0:
            return "조건부 적합 (10~30%)", f"조건부 사용 가능 ({pct:.2f}%, 중요도·비용 고려하여 승인)", "#D97706"
        else:
            return "부적합 (> 30%)", f"측정 시스템 부적합 ({pct:.2f}% > 30%, 즉각 개선 필요)", "#DC3545"

    _, sv_desc, sv_color = judge_grr(grr_pct_sv)
    _, tol_desc, tol_color = judge_grr(grr_pct_tol)

    if rep_pct_sv >= reprod_pct_sv:
        cause_hint = f"오차의 주원인은 '반복성(계측기 내 변동: {rep_pct_sv:.1f}%)'입니다. 계측기 정밀도 점검, 지그/고정구 개선, 시료 위치 고정을 우선 검토하세요."
    else:
        cause_hint = f"오차의 주원인은 '재현성(측정자 간 변동: {reprod_pct_sv:.1f}%)'입니다. 측정자 간 측정 방법 표준화(SOP) 및 교육을 우선 검토하세요."

    interpretation_div = html.Div([
        html.H4("🔍 AIAG MSA 판정 기준 및 최종 해석", style={'borderBottom': '2px solid #ddd', 'paddingBottom': '8px', 'fontWeight': 'bold', 'color': '#333'}),
        html.Div([
            html.P([html.B("• 연구 변동 대비 (%Study Var 판정): "), html.Span(sv_desc, style={'fontWeight': 'bold', 'fontSize': '18px', 'color': sv_color})]),
            html.P([html.B("• 공정 규격 대비 (%Tolerance, P/T 판정): "), html.Span(tol_desc, style={'fontWeight': 'bold', 'fontSize': '18px', 'color': tol_color})]) if tolerance else None,
            html.P([
                html.B("• 구별 범주 수 (ndc): "),
                html.Span(f"{ndc}개 ", style={'fontWeight': 'bold', 'fontSize': '18px', 'color': '#28A745' if ndc >= 5 else '#DC3545'}),
                html.Span("(AIAG 권장 기준: 5개 이상 적합)" if ndc >= 5 else "(5개 미만 — 부품 간 차이를 구별하는 해상도가 부족합니다)")
            ]),
            html.P(f"💡 진단 가이드: {cause_hint}", style={'backgroundColor': '#f8fafc', 'padding': '10px 14px', 'borderRadius': '6px', 'marginBottom': '0'})
        ], style={'marginTop': '12px', 'lineHeight': '1.7'})
    ], style={'padding': '20px', 'backgroundColor': '#fff', 'border': f'3px solid {sv_color}', 'borderRadius': '8px', 'marginTop': '20px'})

    # ANOVA 표 헤더 공통 정의
    anova_header = html.Thead(html.Tr([
        html.Th("요인 (Source)"),
        html.Th("DF", style={'textAlign': 'center'}),
        html.Th("SS", style={'textAlign': 'right'}),
        html.Th("MS", style={'textAlign': 'right'}),
        html.Th("F-Value", style={'textAlign': 'right'}),
        html.Th("P-Value", style={'textAlign': 'right'})
    ]))

    # 풀링 전(Full Model) 이원 분산분석표 — 모든 F-값이 본 표의 MS 비율과 정확히 일치
    full_anova_table = html.Table([
        anova_header,
        html.Tbody([
            html.Tr([
                html.Td("부품 (Part)", style={'fontWeight': 'bold'}),
                html.Td(f"{df_part}", style={'textAlign': 'center'}),
                html.Td(f"{ss_part:.5f}", style={'textAlign': 'right'}),
                html.Td(f"{ms_part:.5f}", style={'textAlign': 'right'}),
                html.Td(_fmt_f(f_part_full), style={'textAlign': 'right', 'fontWeight': 'bold'}),
                html.Td(_fmt_p(p_part_full), style={'textAlign': 'right', 'fontWeight': 'bold'})
            ]),
            html.Tr([
                html.Td("측정자 (Operator)", style={'fontWeight': 'bold'}),
                html.Td(f"{df_op}", style={'textAlign': 'center'}),
                html.Td(f"{ss_op:.5f}", style={'textAlign': 'right'}),
                html.Td(f"{ms_op:.5f}", style={'textAlign': 'right'}),
                html.Td(_fmt_f(f_op_full), style={'textAlign': 'right', 'fontWeight': 'bold'}),
                html.Td(_fmt_p(p_op_full), style={'textAlign': 'right', 'fontWeight': 'bold'})
            ]),
            html.Tr([
                html.Td("부품 × 측정자 (Part * Operator)"),
                html.Td(f"{df_inter}", style={'textAlign': 'center'}),
                html.Td(f"{ss_inter:.5f}", style={'textAlign': 'right'}),
                html.Td(f"{ms_inter:.5f}", style={'textAlign': 'right'}),
                html.Td(_fmt_f(f_inter), style={'textAlign': 'right'}),
                html.Td(_fmt_p(p_inter), style={'textAlign': 'right'})
            ]),
            html.Tr([
                html.Td("반복성 (Repeatability)"),
                html.Td(f"{df_rep}", style={'textAlign': 'center'}),
                html.Td(f"{ss_rep:.5f}", style={'textAlign': 'right'}),
                html.Td(f"{ms_rep:.5f}", style={'textAlign': 'right'}),
                html.Td("-", style={'textAlign': 'right'}),
                html.Td("-", style={'textAlign': 'right'})
            ]),
            html.Tr([
                html.Td("합계 (Total)", style={'fontWeight': 'bold'}),
                html.Td(f"{df_total}", style={'textAlign': 'center', 'fontWeight': 'bold'}),
                html.Td(f"{ss_total:.5f}", style={'textAlign': 'right', 'fontWeight': 'bold'}),
                html.Td("-", style={'textAlign': 'right'}),
                html.Td("-", style={'textAlign': 'right'}),
                html.Td("-", style={'textAlign': 'right'})
            ])
        ])
    ], className="table table-bordered", style={'width': '100%', 'marginBottom': '20px'})

    anova_sections = []
    if not pooled_interaction:
        anova_sections.extend([
            html.H4("1. 이원 분산분석표 (교호작용 포함 모형, Full Model)", style={'borderBottom': '1px solid #ddd', 'paddingBottom': '5px'}),
            full_anova_table,
        ])
    else:
        # 풀링 후(Reduced Model) 이원 분산분석표 — 교호작용이 오차항에 합산된 최종 모형 F-값 일치
        reduced_anova_table = html.Table([
            anova_header,
            html.Tbody([
                html.Tr([
                    html.Td("부품 (Part)", style={'fontWeight': 'bold'}),
                    html.Td(f"{df_part}", style={'textAlign': 'center'}),
                    html.Td(f"{ss_part:.5f}", style={'textAlign': 'right'}),
                    html.Td(f"{ms_part:.5f}", style={'textAlign': 'right'}),
                    html.Td(_fmt_f(f_part_red), style={'textAlign': 'right', 'fontWeight': 'bold'}),
                    html.Td(_fmt_p(p_part_red), style={'textAlign': 'right', 'fontWeight': 'bold'})
                ]),
                html.Tr([
                    html.Td("측정자 (Operator)", style={'fontWeight': 'bold'}),
                    html.Td(f"{df_op}", style={'textAlign': 'center'}),
                    html.Td(f"{ss_op:.5f}", style={'textAlign': 'right'}),
                    html.Td(f"{ms_op:.5f}", style={'textAlign': 'right'}),
                    html.Td(_fmt_f(f_op_red), style={'textAlign': 'right', 'fontWeight': 'bold'}),
                    html.Td(_fmt_p(p_op_red), style={'textAlign': 'right', 'fontWeight': 'bold'})
                ]),
                html.Tr([
                    html.Td("반복성 (Repeatability, 교호작용 풀링됨)"),
                    html.Td(f"{df_rep_pooled}", style={'textAlign': 'center'}),
                    html.Td(f"{ss_rep_pooled:.5f}", style={'textAlign': 'right'}),
                    html.Td(f"{ms_rep_pooled:.5f}", style={'textAlign': 'right'}),
                    html.Td("-", style={'textAlign': 'right'}),
                    html.Td("-", style={'textAlign': 'right'})
                ]),
                html.Tr([
                    html.Td("합계 (Total)", style={'fontWeight': 'bold'}),
                    html.Td(f"{df_total}", style={'textAlign': 'center', 'fontWeight': 'bold'}),
                    html.Td(f"{ss_total:.5f}", style={'textAlign': 'right', 'fontWeight': 'bold'}),
                    html.Td("-", style={'textAlign': 'right'}),
                    html.Td("-", style={'textAlign': 'right'}),
                    html.Td("-", style={'textAlign': 'right'})
                ])
            ])
        ], className="table table-bordered", style={'width': '100%', 'marginBottom': '20px'})

        anova_sections.extend([
            html.H4("1-1. 풀링 전 이원 분산분석표 (교호작용 포함, Full Model)", style={'borderBottom': '1px solid #ddd', 'paddingBottom': '5px'}),
            full_anova_table,
            html.H4("1-2. 풀링 후 이원 분산분석표 (교호작용 제거, Reduced Model — 최종 적용)", style={'borderBottom': '1px solid #ddd', 'paddingBottom': '5px'}),
            reduced_anova_table,
        ])

    # 리포트 구성
    stats_div = html.Div([
        html.H3("측정 시스템 분석 (Crossed Gage R&R) 결과 보고서", style={'textAlign': 'center', 'color': '#0056b3', 'marginBottom': '25px'}),

        html.P(f"실험 구조: 부품 {a}개 × 측정자 {b}명 × 반복 {n_rep}회 (총 {total_n}회 측정)  |  {model_note}",
               style={'textAlign': 'center', 'color': '#555', 'fontWeight': 'bold', 'marginBottom': '20px'}),

        # 1. 이원 분산분석표 (Full / Reduced 구분 출력)
        *anova_sections,

        # 2. 분산 성분 및 Gage 평가 통합 표
        html.H4("2. Gage R&R 분산 성분 및 변동 평가 (Variance Components & Gage Evaluation)",
                style={'borderBottom': '1px solid #ddd', 'paddingBottom': '5px'}),
        html.Table([
            html.Thead(html.Tr([
                html.Th("변동 원천 (Source)"),
                html.Th("분산성분 (VarComp)", style={'textAlign': 'right'}),
                html.Th("기여율 (%Contrib)", style={'textAlign': 'right'}),
                html.Th("표준편차 (StdDev)", style={'textAlign': 'right'}),
                html.Th("연구변동 (6×SD)", style={'textAlign': 'right'}),
                html.Th("%Study Var (%SV)", style={'textAlign': 'right'}),
                html.Th("%Tolerance (P/T)", style={'textAlign': 'right'})
            ])),
            html.Tbody(var_rows)
        ], className="table table-bordered", style={'width': '100%', 'marginBottom': '15px'}),

        interpretation_div
    ])

    # --- Plotly 2x2 Gage R&R 4대 진단 차트 ---
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            "변동 성분 비교 (Components of Variation)",
            "부품 × 측정자 교호작용도 (Part * Operator Interaction)",
            "측정자별 범위 관리도 (R Chart by Operator)",
            "부품별 및 측정자별 측정값 분포 (By Part & Operator)"
        ),
        vertical_spacing=0.14,
        horizontal_spacing=0.12
    )

    # (1, 1) Components of Variation 막대그래프
    cat_keys = [
        ("총 Gage R&R", "총 Gage R&R (Total Gage R&R)"),
        ("반복성 (Repeat)", "  • 반복성 (Repeatability, 계측기 변동)"),
        ("재현성 (Reprod)", "  • 재현성 (Reproducibility, 측정자 변동)"),
        ("부품 간 (Part)", "부품 간 변동 (Part-to-Part)")
    ]
    x_cats = [k[0] for k in cat_keys]
    y_contrib = [eval_metrics[k[1]]['contrib'] for k in cat_keys]
    y_sv = [eval_metrics[k[1]]['pct_sv'] for k in cat_keys]

    fig.add_trace(go.Bar(x=x_cats, y=y_contrib, name='%Contribution', marker_color='#007BFF'), row=1, col=1)
    fig.add_trace(go.Bar(x=x_cats, y=y_sv, name='%Study Var', marker_color='#28A745'), row=1, col=1)
    if tolerance:
        y_tol = [eval_metrics[k[1]]['pct_tol'] for k in cat_keys]
        fig.add_trace(go.Bar(x=x_cats, y=y_tol, name='%Tolerance', marker_color='#FD7E14'), row=1, col=1)
    fig.add_hline(y=10, line_dash="dot", line_color="#28A745", row=1, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="#DC3545", row=1, col=1)
    fig.update_yaxes(title_text="백분율 (%)", row=1, col=1)

    # (1, 2) Part * Operator Interaction Plot
    palette = ['#007BFF', '#DC3545', '#28A745', '#6F42C1', '#FD7E14']
    for idx_op, op in enumerate(ops):
        op_part_means = [cell_means.loc[(p, op)] for p in parts]
        fig.add_trace(go.Scatter(
            x=parts, y=op_part_means, mode='lines+markers',
            name=f'측정자: {op}',
            line=dict(color=palette[idx_op % len(palette)], width=2),
            marker=dict(size=8)
        ), row=1, col=2)
    fig.update_yaxes(title_text="평균 측정값", row=1, col=2)

    # (2, 1) R Chart by Operator (측정 일관성 확인, n_rep=2~25 표준 상수표 사용)
    cell_ranges = df.groupby(['Operator', 'Part'], sort=False)['Value'].agg(lambda s: s.max() - s.min()).reset_index()
    r_bar = float(cell_ranges['Value'].mean())
    _, d3, d4 = D_CONSTANTS.get(n_rep, D_CONSTANTS[25])
    ucl_r = d4 * r_bar
    lcl_r = d3 * r_bar

    x_labels_r = [f"{r['Operator']}-{r['Part']}" for _, r in cell_ranges.iterrows()]
    fig.add_trace(go.Scatter(
        x=x_labels_r, y=cell_ranges['Value'], mode='lines+markers',
        line=dict(color='#0056b3', width=1.5),
        marker=dict(size=7, color=['#DC3545' if v > ucl_r else '#0056b3' for v in cell_ranges['Value']]),
        name='셀 범위 (R)', showlegend=False
    ), row=2, col=1)
    fig.add_hline(y=r_bar, line_color="#28A745", annotation_text=f"R-bar ({r_bar:.4f})", row=2, col=1)
    fig.add_hline(y=ucl_r, line_dash="dash", line_color="#DC3545", annotation_text=f"UCL ({ucl_r:.4f})", row=2, col=1)
    if lcl_r > 0:
        fig.add_hline(y=lcl_r, line_dash="dash", line_color="#DC3545", annotation_text=f"LCL ({lcl_r:.4f})", row=2, col=1)
    fig.update_yaxes(title_text="반복 측정 범위 (R)", row=2, col=1)

    # (2, 2) 부품별 측정값 분포 및 평균 연결선
    for p in parts:
        sub = df[df['Part'] == p]
        fig.add_trace(go.Scatter(
            x=[p] * len(sub), y=sub['Value'], mode='markers',
            marker=dict(color='#64748b', size=7, opacity=0.6),
            showlegend=False
        ), row=2, col=2)
    fig.add_trace(go.Scatter(
        x=parts, y=[part_means.loc[p] for p in parts], mode='lines+markers',
        line=dict(color='#0056b3', width=2),
        marker=dict(size=10, color='#0056b3', symbol='diamond'),
        name='부품별 평균', showlegend=False
    ), row=2, col=2)
    fig.update_yaxes(title_text="측정값", row=2, col=2)

    fig.update_layout(
        title_text="<b>측정 시스템 분석 (Gage R&R) 진단 차트</b>",
        title_x=0.5, height=860, barmode='group',
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=50, r=40, t=90, b=50)
    )
    fig.update_xaxes(showgrid=True)
    fig.update_yaxes(showgrid=True)
    apply_plotly_theme(fig, theme)

    btn_style = {
        'display': 'inline-block', 'marginBottom': '10px', 'padding': '8px 15px',
        'backgroundColor': '#6C757D', 'color': 'white', 'border': 'none', 'borderRadius': '5px', 'cursor': 'pointer'
    }
    stats_html = component_to_html(stats_div)
    return fig, stats_div, stats_html, btn_style


@dash.callback(
    Output("msa-download-component", "data"),
    Input("msa-download-btn", "n_clicks"),
    State("msa-download-store", "data"),
    prevent_initial_call=True
)
def download_msa_report(n_clicks, stats_html):
    if not n_clicks or not stats_html:
        return dash.no_update

    inner_html = stats_html if isinstance(stats_html, str) else component_to_html(stats_html)
    body_html = f'<div style="border:1px solid #dee2e6;padding:24px;border-radius:8px;background-color:#fdfdfd;">{inner_html}</div>'

    png_bytes, _err = render_html_to_png_bytes(body_html, width=920, height=1500)
    if png_bytes:
        return dcc.send_bytes(png_bytes, "msa_gage_rnr_report.png")

    # html2image 미설치 또는 캡처 불가 시 폐쇄망 호환 오프라인 HTML 보고서로 자동 폴백
    offline_html = build_offline_html_report("측정 시스템 분석 (Gage R&R) 보고서", inner_html)
    return dcc.send_string(offline_html, "msa_gage_rnr_report.html")
