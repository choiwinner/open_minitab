import dash
from dash import dcc, html, register_page, ctx, ALL
from dash.dependencies import Input, Output, State
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from itertools import combinations, product
import re
import io
from dash import no_update
from omt_stats.doe_design import analysis_ready_csv
from omt_ui.common import (
    apply_plotly_theme,
    build_offline_html_report,
    component_to_html,
    render_html_to_png_bytes,
)

register_page(
    __name__,
    path='/doe-analysis',
    name='DOE ② 결과 분석',
    title='실험 계획법 ② 실험 결과 분석 및 최적 조건 찾기'
)


def _split_doe_line(line: str, sep_mode: str):
    """구분자 우선순위(탭 → 쉼표/세미콜론 → 공백)에 따라 행을 분리하여 공백 포함 열 이름을 보호합니다."""
    if sep_mode == 'tab':
        return [t.strip() for t in line.split('\t') if t.strip() != '']
    if sep_mode == 'comma':
        return [t.strip() for t in re.split(r'[,;]+', line) if t.strip() != '']
    return [t.strip() for t in re.split(r'\s+', line.strip()) if t.strip() != '']


def _block_adj_ss(X_mat: np.ndarray, y: np.ndarray, ss_err_full: float, drop_indices: list) -> float:
    """비직교·불균형 설계에서도 정확한 Type III 부분 제곱합(Adj SS = SSE_reduced - SSE_full)을 계산합니다."""
    if not drop_indices:
        return 0.0
    keep_idx = [i for i in range(X_mat.shape[1]) if i not in drop_indices]
    X_red = X_mat[:, keep_idx]
    coef_red, _, _, _ = np.linalg.lstsq(X_red, y, rcond=None)
    ss_err_red = float(np.sum((y - X_red @ coef_red) ** 2))
    return max(0.0, ss_err_red - ss_err_full)


def _compute_lenth_stats(effects: np.ndarray, alpha: float = 0.05) -> dict:
    """포화 설계(df_err == 0)를 위한 Lenth(1989) PSE, ME, SME를 계산합니다."""
    m = len(effects)
    if m == 0:
        return {'s0': 0.0, 'pse': 0.0, 'me': np.inf, 'sme': np.inf, 'df': 1.0}
    abs_e = np.abs(effects)
    s0 = 1.5 * float(np.median(abs_e))
    if s0 <= 1e-12:
        return {'s0': 0.0, 'pse': 0.0, 'me': 0.0, 'sme': 0.0, 'df': max(1.0, m / 3.0)}
    trimmed = abs_e[abs_e < 2.5 * s0]
    pse = 1.5 * float(np.median(trimmed)) if len(trimmed) > 0 else s0
    df_lenth = max(1.0, m / 3.0)
    t_me = float(stats.t.ppf(1.0 - alpha / 2.0, df_lenth))
    gamma = 1.0 - (1.0 - alpha) ** (1.0 / m)
    t_sme = float(stats.t.ppf(1.0 - gamma / 2.0, df_lenth))
    return {
        's0': s0,
        'pse': pse,
        'me': t_me * pse,
        'sme': t_sme * pse,
        'df': df_lenth,
    }


def _optimize_doe_response(k: int, terms: list, beta: np.ndarray, opt_goal: str, tgt: float):
    """NumPy 벡터화 및 다중 시작점 L-BFGS-B로 2~8개 인자 공간에서 빠르고 정확하게 최적 조건을 탐색합니다."""
    def eval_matrix(Z: np.ndarray) -> np.ndarray:
        cols = [np.ones(Z.shape[0], dtype=float)]
        for _, t_kind, idxs in terms[1:]:
            if t_kind == 'linear':
                cols.append(Z[:, idxs[0]])
            elif t_kind == 'inter':
                cols.append(Z[:, idxs[0]] * Z[:, idxs[1]])
            elif t_kind == 'quad':
                cols.append(Z[:, idxs[0]] ** 2)
        return np.column_stack(cols)

    def eval_single(z_arr: np.ndarray) -> np.ndarray:
        x_v = [1.0]
        for _, t_kind, idxs in terms[1:]:
            if t_kind == 'linear':
                x_v.append(float(z_arr[idxs[0]]))
            elif t_kind == 'inter':
                x_v.append(float(z_arr[idxs[0]] * z_arr[idxs[1]]))
            elif t_kind == 'quad':
                x_v.append(float(z_arr[idxs[0]] ** 2))
        return np.array(x_v, dtype=float)

    def objective_loss(z_arr: np.ndarray) -> float:
        y_p = float(np.dot(eval_single(z_arr), beta))
        if opt_goal == 'max':
            return -y_p
        if opt_goal == 'min':
            return y_p
        return (y_p - tgt) ** 2

    if k <= 3:
        grid_1d = np.linspace(-1.0, 1.0, 25)
        mesh = np.meshgrid(*([grid_1d] * k), indexing='ij')
        Z_cand = np.column_stack([m.ravel() for m in mesh])
    else:
        rng = np.random.default_rng(42)
        # 꼭짓점 샘플 + 중심점 + 균등 무작위 샘플로 후보군 생성
        if k <= 6:
            corners = np.array(list(product([-1.0, 1.0], repeat=k)), dtype=float)
        else:
            corners = rng.choice([-1.0, 1.0], size=(256, k))
        rand_pts = rng.uniform(-1.0, 1.0, size=(4096, k))
        center_pt = np.zeros((1, k), dtype=float)
        Z_cand = np.vstack([center_pt, corners, rand_pts])

    X_cand = eval_matrix(Z_cand)
    y_cand = X_cand @ beta
    if opt_goal == 'max':
        losses = -y_cand
    elif opt_goal == 'min':
        losses = y_cand
    else:
        losses = (y_cand - tgt) ** 2

    top_idx = np.argsort(losses)[:12]
    best_z = Z_cand[top_idx[0]].copy()
    best_loss = float(losses[top_idx[0]])

    # 상위 후보에서 연속 공간 경계 제약 L-BFGS-B 정밀 최적화
    bounds = [(-1.0, 1.0)] * k
    for idx in top_idx:
        res = minimize(objective_loss, Z_cand[idx], method='L-BFGS-B', bounds=bounds)
        cand_z = np.clip(res.x, -1.0, 1.0)
        cand_loss = objective_loss(cand_z)
        if cand_loss < best_loss:
            best_loss = cand_loss
            best_z = cand_z

    best_x_vec = eval_single(best_z)
    best_pred = float(np.dot(best_x_vec, beta))
    return best_z, best_x_vec, best_pred, eval_single


# 기본 예제 데이터: 3인자(온도, 압력, 시간) 2수준 × 2반복 = 16런 수율(%) 실험 데이터
DEFAULT_DOE_DATA = """온도\t압력\t시간\t수율(%)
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


# =====================================================================
def build_glossary_box():
    """통계 용어를 현업 엔지니어 눈높이로 풀어쓴 용어 가이드입니다."""
    terms = [
        ("🎛️ 인자 (Factor)", "조절할 공정 조건", "설비에서 내가 직접 값을 바꿔볼 수 있는 항목입니다. (예: 온도, 압력, 시간, 코팅속도)"),
        ("📏 수준 (Level)", "테스트해 볼 세팅값", "각 공정 조건을 몇으로 놓고 실험할지 정한 '낮은 값'과 '높은 값'(필요 시 '중간값')입니다. (예: 150°C vs 200°C)"),
        ("🎯 반응값 (Y)", "측정할 품질 결과", "실험이 끝난 뒤 좋아졌는지 나빠졌는지 측정하는 결과치입니다. (예: 수율 %, 두께, 강도, 불량률)"),
        ("💪 단독 효과 (주효과)", "조건 하나만의 영향력", "다른 조건과 상관없이, 그 조건 하나를 낮은 값에서 높은 값으로 올렸을 때 결과가 평균 얼마나 변하는지 나타냅니다."),
        ("🤝 궁합 효과 (교호작용)", "두 조건이 만났을 때의 시너지", "예: '온도를 높이는 것은 압력도 함께 높을 때만 수율이 크게 오른다'처럼 두 조건이 서로 영향을 주고받는 현상입니다."),
        ("⛰️ 곡선 효과 (중심점/2차항)", "중간에 최고점이 있는가?", "온도를 올릴수록 무조건 수율이 오르는 직선이 아니라, 중간 온도(예: 180°C)에서 피크를 찍고 다시 떨어지는 곡선인지 확인합니다."),
    ]
    cards = []
    for badge, easy, desc in terms:
        cards.append(
            html.Div([
                html.Div([
                    html.Span(badge, style={'fontSize': '12px', 'fontWeight': 'bold', 'padding': '2px 8px', 'borderRadius': '999px', 'backgroundColor': '#dbeafe', 'color': '#1d4ed8'}),
                    html.Span(f" = {easy}", style={'fontWeight': '800', 'fontSize': '14px', 'marginLeft': '6px', 'color': '#0f172a'})
                ], style={'marginBottom': '6px'}),
                html.Div(desc, style={'fontSize': '12.5px', 'color': '#475569', 'lineHeight': '1.45'})
            ], style={'padding': '12px 14px', 'backgroundColor': '#ffffff', 'border': '1px solid #e2e8f0', 'borderRadius': '10px'})
        )

    return html.Details([
        html.Summary(
            "💡 [초보자 추천] 실험계획법(DOE) 어려운 용어, 현업 말로 1분 만에 이해하기 (클릭해서 펼치기/접기)",
            style={'fontWeight': 'bold', 'fontSize': '14px', 'color': '#1e40af', 'cursor': 'pointer', 'padding': '10px 14px'}
        ),
        html.Div(
            cards,
            style={'display': 'grid', 'gridTemplateColumns': 'repeat(auto-fit, minmax(280px, 1fr))', 'gap': '10px', 'padding': '12px 14px 14px'}
        )
    ], open=False, style={'backgroundColor': '#eff6ff', 'border': '1px solid #bfdbfe', 'borderRadius': '10px', 'marginBottom': '20px'})


layout = html.Div(
    style={'fontFamily': 'Pretendard, Noto Sans KR, Malgun Gothic, sans-serif', 'maxWidth': '1080px', 'margin': 'auto', 'padding': '16px 20px'},
    children=[
        dcc.Store(id='doe-download-store'),
        dcc.Store(id='doe-html-report-store'),
        dcc.Download(id='doe-download-component'),
        dcc.Download(id='doe-html-report-download'),

        # 상단 헤더
        html.Div([
            html.Span("📊 DOE ② 실험 결과 분석", className="ts-pill"),
            html.H1("실험 계획법 (DOE) — 결과 분석 & 최적화", style={'textAlign': 'center', 'color': '#0f172a', 'fontWeight': '800', 'marginTop': '10px', 'marginBottom': '8px'}),
            html.P(
                "실험 결과로부터 어떤 인자가 중요한지, 어떤 조건에서 최적의 품질이 나오는지 분석합니다. (실험 설계는 [DOE ① 실험 설계]에서 먼저 진행하세요.)",
                style={'textAlign': 'center', 'color': '#64748b', 'fontSize': '15px', 'marginBottom': '18px'}
            ),
        ], style={'textAlign': 'center'}),

        # 쉬운 용어 사전
        build_glossary_box(),

        # =================================================================
        # STEP 1: 실험 결과 불러오기 (설계 단계에서 받은 CSV 업로드)
        # =================================================================
        html.Div([
            html.Div([
                html.Span("STEP 1", style={'fontSize': '11px', 'fontWeight': '800', 'padding': '3px 9px', 'borderRadius': '999px', 'backgroundColor': '#2563eb', 'color': 'white', 'marginRight': '8px'}),
                html.Span("📂 실험 결과 불러오기", style={'fontSize': '18px', 'fontWeight': '800', 'color': '#0f172a'}),
            ], style={'paddingBottom': '12px', 'borderBottom': '2px solid #e2e8f0', 'marginBottom': '14px'}),
            html.P([
                "아직 실험 계획표가 없다면 먼저 ",
                dcc.Link("🧪 DOE ① 실험 설계 마법사", href='/doe-design', style={'fontWeight': 'bold'}),
                "에서 만드세요. 실험 후 결과(Y) 열을 채운 CSV/엑셀 파일을 올리면 아래 입력창에 자동 반영됩니다. 직접 붙여넣어도 됩니다.",
            ], style={'fontSize': '13.5px', 'color': '#475569', 'marginTop': '0'}),
            dcc.Upload(
                id='doe-upload',
                children=html.Div(["📥 여기에 결과가 채워진 CSV / XLSX 파일을 끌어다 놓거나 ", html.B("클릭해서 선택", style={'color': '#2563eb'})]),
                multiple=False,
                style={'padding': '18px', 'border': '2px dashed #94a3b8', 'borderRadius': '10px', 'textAlign': 'center',
                       'backgroundColor': '#f8fafc', 'cursor': 'pointer', 'fontSize': '14px'}
            ),
            html.Div(id='doe-upload-msg', style={'marginTop': '10px', 'fontSize': '13px', 'fontWeight': 'bold'}),
        ], style={'padding': '20px 22px', 'backgroundColor': '#ffffff', 'border': '1.5px solid #cbd5e1', 'borderRadius': '14px', 'marginBottom': '24px', 'boxShadow': '0 2px 10px rgba(15, 23, 42, 0.04)'}),

        # =================================================================
        # STEP 2: 실험 데이터 입력 및 최적 공정 조건 분석
        # =================================================================
        html.Div([
            html.Div([
                html.Div([
                    html.Span("STEP 2", style={'fontSize': '11px', 'fontWeight': '800', 'padding': '3px 9px', 'borderRadius': '999px', 'backgroundColor': '#059669', 'color': 'white', 'marginRight': '8px'}),
                    html.Span("📊 실험 결과 데이터 입력 및 최적 설비 세팅값 찾기", style={'fontSize': '18px', 'fontWeight': '800', 'color': '#0f172a'}),
                ])
            ], style={'display': 'flex', 'justifyContent': 'space-between', 'alignItems': 'center', 'flexWrap': 'wrap', 'gap': '8px', 'paddingBottom': '12px', 'borderBottom': '2px solid #e2e8f0', 'marginBottom': '16px'}),

            # 데이터 입력 영역
            html.Div([
                html.Label("실험 결과표 (첫 줄: 조건 이름들... 마지막 열은 반드시 측정 결과 Y):",
                           style={'fontWeight': 'bold', 'display': 'block', 'marginBottom': '4px', 'fontSize': '14px'}),
                html.P("STEP 1에서 업로드한 결과가 자동 입력됩니다. 직접 수정하거나 엑셀에서 복사(Ctrl+C)해 붙여넣어도 됩니다. (공정 조건 2~8개 지원)",
                       style={'fontSize': '12.5px', 'color': '#64748b', 'marginTop': '0px', 'marginBottom': '8px'}),
                dcc.Textarea(
                    id='doe-data-input',
                    value=DEFAULT_DOE_DATA,
                    style={'width': '100%', 'height': '220px', 'fontSize': '14px', 'fontFamily': 'Consolas, monospace', 'borderRadius': '8px', 'border': '1px solid #cbd5e1', 'padding': '10px'}
                )
            ], style={'marginBottom': '18px'}),

            # 분석 수준 및 최적화 목표 설정 영역 (쉬운 용어 적용)
            html.Div([
                html.Div([
                    html.Label("🔎 어디까지 분석할까요? (분석 모형 선택):", style={'fontWeight': 'bold', 'display': 'block', 'marginBottom': '6px', 'fontSize': '14px'}),
                    dcc.RadioItems(
                        id='doe-model-order',
                        options=[
                            {'label': ' 단독 효과 + 조건 간 궁합(시너지) + 곡선 피크(X²)까지 모두 분석 (권장)', 'value': 3},
                            {'label': ' 단독 효과 + 조건 간 궁합(2원 교호작용)까지 분석', 'value': 2},
                            {'label': ' 각 조건의 단독 효과(주효과)만 심플하게 분석', 'value': 1}
                        ],
                        value=3,
                        labelStyle={'display': 'block', 'marginBottom': '6px', 'fontSize': '13.5px', 'cursor': 'pointer'}
                    ),
                    html.Div([
                        html.Label("핵심 조건 판정 기준 (유의수준 α):", style={'fontWeight': 'bold', 'fontSize': '13px'}),
                        dcc.Dropdown(
                            id='doe-alpha-select',
                            options=[
                                {'label': '엄격하게 판정 (α = 0.01, 99% 신뢰수준)', 'value': 0.01},
                                {'label': '표준 기준으로 판정 (α = 0.05, 95% 신뢰수준 — 권장)', 'value': 0.05},
                                {'label': '넓게 후보 찾기 (α = 0.10, 90% 신뢰수준 — 초기 스크리닝용)', 'value': 0.10}
                            ],
                            value=0.05, clearable=False, style={'marginTop': '4px', 'fontSize': '13px'}
                        )
                    ], style={'marginTop': '10px'})
                ], style={'flex': '1.1', 'minWidth': '300px'}),

                html.Div([
                    html.Label("🎯 어떤 결과가 가장 좋은 결과인가요? (최적화 목표):", style={'fontWeight': 'bold', 'display': 'block', 'marginBottom': '6px', 'fontSize': '14px'}),
                    dcc.RadioItems(
                        id='doe-opt-goal',
                        options=[
                            {'label': ' 📈 클수록 좋음 (예: 수율, 강도, 접착력 최대화 — 망대 특성)', 'value': 'max'},
                            {'label': ' 📉 작을수록 좋음 (예: 불량률, 수축량, 편차 최소화 — 망소 특성)', 'value': 'min'},
                            {'label': ' 🎯 특정 목표값에 정확히 맞출수록 좋음 (망목 특성)', 'value': 'target'}
                        ],
                        value='max',
                        labelStyle={'display': 'block', 'marginBottom': '6px', 'fontSize': '13.5px', 'cursor': 'pointer'}
                    ),
                    html.Div([
                        html.Label("목표값 (위에서 '특정 목표값 맞추기' 선택 시 적용):", style={'fontWeight': 'bold', 'fontSize': '13px'}),
                        dcc.Input(
                            id='doe-target-val', type='number', value=95.0,
                            style={'width': '100%', 'padding': '6px 10px', 'marginTop': '4px', 'borderRadius': '6px', 'border': '1px solid #cbd5e1'}
                        )
                    ], style={'marginTop': '10px'})
                ], style={'flex': '1', 'minWidth': '280px'})
            ], style={'display': 'flex', 'gap': '20px', 'flexWrap': 'wrap', 'padding': '16px 18px', 'backgroundColor': '#f8fafc', 'borderRadius': '10px', 'border': '1px solid #e2e8f0', 'marginBottom': '16px'}),

            # 분석 실행 버튼
            html.Button(
                '🚀 실험 결과 분석 및 최적 공정 조건 찾기 실행',
                id='run-doe-btn',
                n_clicks=0,
                style={
                    'width': '100%', 'padding': '14px', 'fontSize': '17px', 'fontWeight': '800',
                    'backgroundColor': '#059669', 'color': 'white', 'border': 'none',
                    'borderRadius': '10px', 'cursor': 'pointer', 'boxShadow': '0 4px 12px rgba(5, 150, 105, 0.25)'
                }
            ),

            # 결과 출력 영역
            dcc.Loading(
                id="loading-doe",
                type="circle",
                children=[
                    html.Div([
                        html.Button("📥 독립 실행형 HTML 보고서 다운로드 (차트+표 통합)", id="doe-html-dl-btn", n_clicks=0, style={'display': 'none'}),
                        html.Button("📷 통계 요약 표 이미지(PNG) 다운로드", id="doe-download-btn", n_clicks=0, style={'display': 'none'})
                    ], style={'marginTop': '16px', 'display': 'flex', 'gap': '10px', 'flexWrap': 'wrap'}),
                    html.Div(id='doe-results-output', style={'marginTop': '15px', 'padding': '20px', 'backgroundColor': '#f9f9f9', 'borderRadius': '10px'}),
                    dcc.Graph(id='doe-plot-graph', style={'marginTop': '15px'})
                ]
            )
        ], style={'padding': '20px 22px', 'backgroundColor': '#ffffff', 'border': '1.5px solid #cbd5e1', 'borderRadius': '14px', 'boxShadow': '0 2px 10px rgba(15, 23, 42, 0.04)'})
    ]
)


# =====================================================================
# 5. 콜백: 설계 단계에서 만든 CSV/XLSX 결과 업로드 → 분석 입력창 반영
# =====================================================================
def _read_uploaded(contents, filename):
    import base64
    _, b64 = contents.split(',', 1)
    raw = base64.b64decode(b64)
    name = (filename or '').lower()
    if name.endswith(('.xlsx', '.xls')):
        return pd.read_excel(io.BytesIO(raw))
    for enc in ('utf-8-sig', 'cp949', 'utf-8'):
        try:
            return pd.read_csv(io.StringIO(raw.decode(enc)), sep=None, engine='python')
        except Exception:
            continue
    raise ValueError('파일을 읽을 수 없습니다. CSV(UTF-8/CP949) 또는 XLSX 형식인지 확인하세요.')


@dash.callback(
    Output('doe-data-input', 'value'),
    Output('doe-upload-msg', 'children'),
    Input('doe-upload', 'contents'),
    State('doe-upload', 'filename'),
    prevent_initial_call=True
)
def load_uploaded_results(contents, filename):
    ok, bad = {'color': '#059669'}, {'color': '#DC3545'}
    if not contents:
        return no_update, no_update
    try:
        df = _read_uploaded(contents, filename)
    except Exception as e:  # noqa: BLE001
        return no_update, html.Span(f"❌ {e}", style=bad)
    df = analysis_ready_csv(df)
    df = df.dropna(how='all')
    if df.shape[1] < 3:
        return no_update, html.Span("❌ 인자(2개 이상)와 결과(Y) 열이 필요합니다. 실험 설계 마법사에서 받은 CSV인지 확인하세요.", style=bad)
    if df.shape[1] > 9:
        return no_update, html.Span(f"❌ 인자가 {df.shape[1] - 1}개입니다. 분석은 인자 2~8개까지 지원합니다. 핵심 인자를 선별한 뒤 다시 실험하세요.", style=bad)
    y_col = df.columns[-1]
    n_before = len(df)
    df = df[pd.to_numeric(df[y_col], errors='coerce').notna()]
    if df.empty:
        return no_update, html.Span(f"❌ 결과 열 '{y_col}' 에 입력된 숫자가 없습니다. 실험 결과를 채운 뒤 다시 업로드하세요.", style=bad)
    try:
        df = df.apply(pd.to_numeric)
    except Exception:
        return no_update, html.Span("❌ 인자 열에 숫자가 아닌 값이 있습니다. 인자 값은 숫자만 지원합니다.", style=bad)
    df.columns = [re.sub(r'[\s,;]+', '_', str(c).strip()) for c in df.columns]
    text = df.to_csv(sep='\t', index=False, float_format='%.10g')
    msg = f"✅ '{filename}' 불러오기 완료: 인자 {df.shape[1] - 1}개, 결과 {len(df)}건"
    if len(df) < n_before:
        msg += f" (결과가 비어 있는 {n_before - len(df)}행 제외)"
    return text.strip(), html.Span(msg, style=ok)


# =====================================================================
# 7. 콜백 5: DOE 요인/곡선 분석 및 최적 조건 도출 실행
# =====================================================================
@dash.callback(
    Output('doe-plot-graph', 'figure'),
    Output('doe-results-output', 'children'),
    Output('doe-download-store', 'data'),
    Output('doe-html-report-store', 'data'),
    Output('doe-download-btn', 'style'),
    Output('doe-html-dl-btn', 'style'),
    Input('run-doe-btn', 'n_clicks'),
    Input('app-theme-store', 'data'),
    State('doe-data-input', 'value'),
    State('doe-model-order', 'value'),
    State('doe-alpha-select', 'value'),
    State('doe-opt-goal', 'value'),
    State('doe-target-val', 'value')
)
def run_doe_analysis(n_clicks, theme, data_str, max_order, alpha, opt_goal, target_val):
    hide_btn = {'display': 'none'}

    def _err_return(msg: str):
        ef = go.Figure(layout=dict(height=140, xaxis=dict(visible=False), yaxis=dict(visible=False)))
        apply_plotly_theme(ef, theme)
        return ef, html.Div(msg, style={'color': '#DC3545', 'fontWeight': 'bold'}), None, None, hide_btn, hide_btn

    if not n_clicks or not data_str:
        empty_fig = go.Figure()
        empty_fig.update_layout(
            title="위에서 실험표를 확인하고 '🚀 실험 결과 분석 및 최적 공정 조건 찾기 실행' 버튼을 클릭하세요.",
            height=170,
            xaxis={'visible': False}, yaxis={'visible': False},
            annotations=[{
                'text': '기본 예제(반도체 증착 온도·압력·시간 → 수율)가 입력되어 있습니다. 녹색 실행 버튼을 바로 눌러보세요!',
                'xref': 'paper', 'yref': 'paper', 'showarrow': False, 'font': {'size': 14.5}
            }]
        )
        apply_plotly_theme(empty_fig, theme)
        return empty_fig, "분석 대기 중... ('🚀 실험 결과 분석 및 최적 공정 조건 찾기 실행' 버튼을 클릭하세요)", None, None, hide_btn, hide_btn

    alpha_val = float(alpha) if alpha is not None else 0.05
    conf_pct = (1.0 - alpha_val) * 100.0
    order = int(max_order) if max_order is not None else 3

    # 1. 입력 데이터 파싱 (구분자 우선순위 적용 + 4런 무헤더 허용)
    lines = [ln.strip() for ln in data_str.strip().splitlines() if ln.strip()]
    if len(lines) < 4:
        return _err_return("오류: 분석을 수행하려면 최소 4회 이상의 실험 행이 필요합니다.")

    if '\t' in lines[0]:
        sep_mode = 'tab'
    elif (',' in lines[0]) or (';' in lines[0]):
        sep_mode = 'comma'
    else:
        sep_mode = 'space'

    first_tokens = _split_doe_line(lines[0], sep_mode)
    ncols = len(first_tokens)
    if ncols < 3 or ncols > 9:
        return _err_return(f"오류: 열 개수는 3개~9개(공정 조건 2~8개 + 측정 결과 Y 1개)여야 합니다. (현재 {ncols}개 열 감지)")

    # 첫 줄 헤더 여부 판별 (4런 무헤더 정상 지원)
    try:
        [float(t) for t in first_tokens]
        col_names = [f"조건{i}" for i in range(1, ncols)] + ["결과값Y"]
        data_lines = lines
    except ValueError:
        col_names = first_tokens
        data_lines = lines[1:]

    if len(data_lines) < 4:
        return _err_return(f"오류: 헤더를 제외한 실제 실험 행이 {len(data_lines)}개입니다. 최소 4회 이상의 실험 데이터가 필요합니다.")

    # 중복 열 이름 방지
    seen_cols = {}
    uniq_cols = []
    for cn in col_names:
        if cn in seen_cols:
            seen_cols[cn] += 1
            uniq_cols.append(f"{cn}_{seen_cols[cn]}")
        else:
            seen_cols[cn] = 1
            uniq_cols.append(cn)
    col_names = uniq_cols

    num_rows = []
    for r_idx, ln in enumerate(data_lines, start=1):
        toks = _split_doe_line(ln, sep_mode)
        if len(toks) != ncols:
            return _err_return(f"오류 ({r_idx}번째 실험 행): 열 개수({len(toks)}개)가 첫 줄({ncols}개)과 일치하지 않습니다.")
        try:
            vals = [float(t) for t in toks]
            if not all(np.isfinite(v) for v in vals):
                raise ValueError
            num_rows.append(vals)
        except ValueError:
            return _err_return(f"오류 ({r_idx}번째 실험 행): 숫자가 아닌 값이 포함되어 있습니다. ('{ln}')")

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
    unique_counts = {}
    for f_name in factor_names:
        col_v = df[f_name].to_numpy(dtype=float)
        f_min, f_max = float(np.min(col_v)), float(np.max(col_v))
        if f_max == f_min:
            return _err_return(f"오류: '{f_name}' 조건의 값이 모두 같습니다. 최소 2개 이상의 다른 세팅값(낮은 값/높은 값)이 필요합니다.")
        c_val = (f_max + f_min) / 2.0
        h_val = (f_max - f_min) / 2.0
        centers[f_name] = c_val
        half_ranges[f_name] = h_val
        coded_cols[f_name] = (col_v - c_val) / h_val
        unique_counts[f_name] = len(np.unique(np.round(col_v, 6)))

    # 3. 위계적 설계 행렬 구성 (Y-기반 데이터 스누핑 제거, 설계 행렬 Rank 기반 독립성 및 교락 추적)
    terms = [('Constant', 'const', ())]
    X_cols = [np.ones(n_runs)]

    aliased_notes = []
    omitted_df_notes = []

    def _find_alias_partner(vec: np.ndarray) -> str:
        v_norm = vec - np.mean(vec)
        v_std = float(np.linalg.norm(v_norm))
        if v_std < 1e-9:
            return "상수항"
        for t_idx in range(1, len(X_cols)):
            c_norm = X_cols[t_idx] - np.mean(X_cols[t_idx])
            c_std = float(np.linalg.norm(c_norm))
            if c_std > 1e-9:
                corr = abs(float(np.dot(v_norm, c_norm)) / (v_std * c_std))
                if corr > 0.999:
                    return terms[t_idx][0]
        return "기존 항들의 선형 결합"

    # 주효과(Linear) 먼저 위계적 편입
    for i, f_name in enumerate(factor_names):
        vec = coded_cols[f_name]
        cur_mat = np.column_stack(X_cols)
        test_mat = np.column_stack(X_cols + [vec])
        if len(X_cols) < n_runs and np.linalg.matrix_rank(test_mat, tol=1e-6) > np.linalg.matrix_rank(cur_mat, tol=1e-6):
            terms.append((f_name, 'linear', (i,)))
            X_cols.append(vec)
        else:
            aliased_notes.append(f"{f_name} ↔ {_find_alias_partner(vec)}")

    # 2원 교호작용 및 2차항(곡선) 위계적 순차 편입 (Y를 참조하지 않음!)
    candidate_extra = []
    if order >= 2:
        for i, j in combinations(range(k), 2):
            vec = coded_cols[factor_names[i]] * coded_cols[factor_names[j]]
            candidate_extra.append((f"{factor_names[i]} × {factor_names[j]}", 'inter', (i, j), vec))

    if order >= 3:
        for i, f_name in enumerate(factor_names):
            if unique_counts[f_name] >= 3:
                vec = coded_cols[f_name] ** 2
                if np.std(vec) > 1e-6:
                    candidate_extra.append((f"{f_name}² (곡선효과)", 'quad', (i, i), vec))

    for t_name, t_kind, idxs, vec in candidate_extra:
        cur_mat = np.column_stack(X_cols)
        test_mat = np.column_stack(X_cols + [vec])
        if np.linalg.matrix_rank(test_mat, tol=1e-6) <= np.linalg.matrix_rank(cur_mat, tol=1e-6):
            aliased_notes.append(f"{t_name} ↔ {_find_alias_partner(vec)}")
            continue
        if len(X_cols) >= n_runs:
            omitted_df_notes.append(t_name)
            continue
        terms.append((t_name, t_kind, idxs))
        X_cols.append(vec)

    X_mat = np.column_stack(X_cols)
    p_terms = X_mat.shape[1] - 1
    df_err = n_runs - p_terms - 1
    df_tot = n_runs - 1

    if p_terms < 1:
        return _err_return("오류: 추정 가능한 독립 모형 항이 없습니다. 인자 수준 조합을 확인해 주세요.")

    # 최소제곱 적합 (QR/SVD 기반 lstsq로 수치 안정성 확보)
    beta, _, _, _ = np.linalg.lstsq(X_mat, y, rcond=None)
    xtx_inv = np.linalg.pinv(X_mat.T @ X_mat)
    y_hat = X_mat @ beta
    residuals = y - y_hat

    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    ss_err = float(np.sum(residuals ** 2))
    ss_model = max(0.0, ss_tot - ss_err)

    is_saturated = (df_err == 0)

    coef_rows = []
    pareto_names, pareto_vals, pareto_sig, pareto_idxs = [], [], [], []
    easy_effect_bullets = []

    if is_saturated:
        # 포화 설계 (df_err == 0): Lenth's PSE / ME / SME 방법 적용
        eff_arr = np.array([
            2.0 * float(beta[idx_t]) if t_kind in ('linear', 'inter') else float(beta[idx_t])
            for idx_t, (_, t_kind, _) in enumerate(terms) if idx_t > 0
        ], dtype=float)
        lenth = _compute_lenth_stats(eff_arr, alpha=alpha_val)
        lenth_pse = lenth['pse']
        lenth_me = lenth['me']
        lenth_sme = lenth['sme']
        crit_line = lenth_me

        ms_model = ss_model / p_terms if p_terms > 0 else np.nan
        ms_err = np.nan
        s_err = np.nan
        f_model = np.nan
        p_model = np.nan
        r_sq = 100.0 if ss_tot > 0 else 0.0
        r_sq_adj = np.nan
        t_crit = np.nan

        for idx_t, (t_name, t_kind, idxs) in enumerate(terms):
            b_val = float(beta[idx_t])
            eff_val = 2.0 * b_val if t_kind in ('linear', 'inter') else (b_val if t_kind == 'quad' else np.nan)
            abs_eff = abs(eff_val) if not np.isnan(eff_val) else 0.0
            is_sig = (idx_t > 0) and (lenth_me > 0) and (abs_eff > lenth_me)
            is_strong = (idx_t > 0) and (lenth_sme > 0) and (abs_eff > lenth_sme)

            if t_kind == 'linear':
                fn = factor_names[idxs[0]]
                lo_v = centers[fn] - half_ranges[fn]
                hi_v = centers[fn] + half_ranges[fn]
                direction = "증가" if eff_val > 0 else "감소"
                sig_tag = "🔥 핵심 조건 (SME 초과)" if is_strong else ("🔥 유의 후보 (ME 초과)" if is_sig else "영향 작음")
                easy_effect_bullets.append(
                    (abs_eff, is_sig, f"[{sig_tag}] '{fn}' 조건을 {lo_v:g} → {hi_v:g}(으)로 높이면 평균 {y_name}이(가) {eff_val:+.3f}만큼 {direction}합니다 (Lenth |Effect|={abs_eff:.3f}, ME={lenth_me:.3f}).")
                )
            elif t_kind == 'inter' and is_sig:
                easy_effect_bullets.append(
                    (abs_eff, True, f"[🤝 시너지/궁합 유의 후보] '{t_name}' 조합 효과(|Effect|={abs_eff:.3f})가 Lenth 기준선(ME={lenth_me:.3f})을 초과합니다.")
                )
            elif t_kind == 'quad' and is_sig:
                fn = factor_names[idxs[0]]
                shape_txt = "산(∩) 모양 피크" if b_val < 0 else "골짜기(∪) 모양"
                easy_effect_bullets.append(
                    (abs_eff, True, f"[⛰️ 곡선 효과 유의 후보] '{fn}' 조건에 {shape_txt} 곡선 효과가 감지되었습니다(|Effect|={abs_eff:.3f}).")
                )

            if idx_t > 0:
                pareto_names.append(t_name)
                pareto_vals.append(abs_eff)
                pareto_sig.append(is_sig)
                pareto_idxs.append(idxs)

            kind_badge = {'const': '기준 평균', 'linear': '단독 효과', 'inter': '조건 궁합(교호작용)', 'quad': '곡선 피크(2차항)'}.get(t_kind, '')
            verdict_txt = ("⭐ 강하게 유의 (>SME)" if is_strong else ("✅ 유의 후보 (>ME)" if is_sig else ("-" if idx_t == 0 else "효과 미미함")))
            coef_rows.append(html.Tr([
                html.Td("상수항 (중심 기준값)" if idx_t == 0 else t_name, style={'fontWeight': 'bold'}),
                html.Td(kind_badge, style={'textAlign': 'center', 'fontSize': '12.5px', 'color': '#475569'}),
                html.Td(f"{eff_val:+.4f}" if not np.isnan(eff_val) else "-", style={'textAlign': 'right', 'fontWeight': 'bold'}),
                html.Td(f"{b_val:+.4f}", style={'textAlign': 'right'}),
                html.Td(f"PSE={lenth_pse:.4f}" if idx_t > 0 else "-", style={'textAlign': 'right'}),
                html.Td(f"{abs_eff / lenth_pse:.2f}" if (idx_t > 0 and lenth_pse > 0) else "-", style={'textAlign': 'right', 'fontWeight': 'bold'}),
                html.Td("Lenth 기준" if idx_t > 0 else "-", style={'textAlign': 'right', 'color': '#64748b'}),
                html.Td(verdict_txt, style={'textAlign': 'center', 'fontWeight': 'bold', 'color': '#DC3545' if is_sig else '#64748b'})
            ]))
    else:
        ms_model = ss_model / p_terms if p_terms > 0 else np.nan
        ms_err = max(1e-12, ss_err / df_err)
        s_err = np.sqrt(ms_err)
        f_model = ms_model / ms_err if ms_err > 0 else np.nan
        p_model = float(stats.f.sf(f_model, p_terms, df_err)) if not np.isnan(f_model) else np.nan
        r_sq = (ss_model / ss_tot * 100.0) if ss_tot > 0 else 0.0
        r_sq_adj = max(0.0, (1.0 - (ms_err / (ss_tot / df_tot))) * 100.0) if ss_tot > 0 else 0.0

        cov_beta = ms_err * xtx_inv
        se_beta = np.sqrt(np.maximum(1e-15, np.diag(cov_beta)))
        t_crit = float(stats.t.ppf(1.0 - alpha_val / 2.0, df_err))
        crit_line = t_crit

        for idx_t, (t_name, t_kind, idxs) in enumerate(terms):
            b_val = float(beta[idx_t])
            se_val = float(se_beta[idx_t])
            t_val = b_val / se_val if se_val > 0 else 0.0
            p_val = float(2.0 * stats.t.sf(abs(t_val), df_err))
            eff_val = 2.0 * b_val if t_kind in ('linear', 'inter') else (b_val if t_kind == 'quad' else np.nan)
            is_sig = (p_val < alpha_val) and (idx_t > 0)

            if t_kind == 'linear':
                fn = factor_names[idxs[0]]
                lo_v = centers[fn] - half_ranges[fn]
                hi_v = centers[fn] + half_ranges[fn]
                direction = "증가" if eff_val > 0 else "감소"
                sig_tag = "🔥 핵심 조건" if is_sig else "영향 작음"
                easy_effect_bullets.append(
                    (abs(t_val), is_sig, f"[{sig_tag}] '{fn}' 조건을 {lo_v:g} → {hi_v:g}(으)로 높이면 평균 {y_name}이(가) {eff_val:+.3f}만큼 {direction}합니다. (p={p_val:.4f})")
                )
            elif t_kind == 'inter' and is_sig:
                easy_effect_bullets.append(
                    (abs(t_val), True, f"[🤝 시너지/궁합 유의함] '{t_name}' 조합 효과가 뚜렷합니다(p={p_val:.4f}). 두 조건을 따로 정하지 말고 아래 등고선도에서 함께 세팅하세요.")
                )
            elif t_kind == 'quad' and is_sig:
                fn = factor_names[idxs[0]]
                shape_txt = "중간에서 가장 높아지는 산(∩) 모양 피크" if b_val < 0 else "중간에서 가장 낮아지는 골짜기(∪) 모양"
                easy_effect_bullets.append(
                    (abs(t_val), True, f"[⛰️ 곡선 효과 유의함] '{fn}' 조건은 직선이 아니라 {shape_txt} 특성이 뚜렷합니다(p={p_val:.4f}).")
                )

            if idx_t > 0:
                pareto_names.append(t_name)
                pareto_vals.append(abs(t_val))
                pareto_sig.append(is_sig)
                pareto_idxs.append(idxs)

            kind_badge = {'const': '기준 평균', 'linear': '단독 효과', 'inter': '조건 궁합(교호작용)', 'quad': '곡선 피크(2차항)'}.get(t_kind, '')
            coef_rows.append(html.Tr([
                html.Td("상수항 (중심 기준값)" if idx_t == 0 else t_name, style={'fontWeight': 'bold'}),
                html.Td(kind_badge, style={'textAlign': 'center', 'fontSize': '12.5px', 'color': '#475569'}),
                html.Td(f"{eff_val:+.4f}" if not np.isnan(eff_val) else "-", style={'textAlign': 'right', 'fontWeight': 'bold'}),
                html.Td(f"{b_val:+.4f}", style={'textAlign': 'right'}),
                html.Td(f"{se_val:.4f}", style={'textAlign': 'right'}),
                html.Td(f"{t_val:+.3f}", style={'textAlign': 'right', 'fontWeight': 'bold'}),
                html.Td(f"{p_val:.4f}", style={'textAlign': 'right', 'fontWeight': 'bold', 'color': '#DC3545' if is_sig else '#333'}),
                html.Td("✅ 핵심 유의함" if is_sig else ("-" if idx_t == 0 else "효과 미미함"),
                        style={'textAlign': 'center', 'fontWeight': 'bold', 'color': '#DC3545' if is_sig else '#64748b'})
            ]))

    # 4. 반응 최적화 (NumPy 벡터화 + 다중 시작점 L-BFGS-B — 8인자까지 즉시 계산)
    tgt = float(target_val) if target_val is not None else float(np.mean(y))
    best_coded, best_x_vec, best_pred, eval_x_vec = _optimize_doe_response(k, terms, beta, opt_goal, tgt)
    opt_uncoded = {
        f_name: centers[f_name] + best_coded[i] * half_ranges[f_name]
        for i, f_name in enumerate(factor_names)
    }

    if not is_saturated:
        h0 = max(0.0, float(best_x_vec @ xtx_inv @ best_x_vec))
        se_opt_fit = float(s_err * np.sqrt(h0))
        se_pred_single = float(s_err * np.sqrt(1.0 + h0))
        se_pred_conf3 = float(s_err * np.sqrt((1.0 / 3.0) + h0))
        opt_ci = (best_pred - t_crit * se_opt_fit, best_pred + t_crit * se_opt_fit)
        opt_pi_1 = (best_pred - t_crit * se_pred_single, best_pred + t_crit * se_pred_single)
        opt_pi_3 = (best_pred - t_crit * se_pred_conf3, best_pred + t_crit * se_pred_conf3)
    else:
        opt_ci = opt_pi_1 = opt_pi_3 = None

    goal_label = {
        'max': f"클수록 좋음 ({y_name} 최대화)",
        'min': f"작을수록 좋음 ({y_name} 최소화)",
        'target': f"목표값 맞춤 ({y_name} = {tgt:g})"
    }[opt_goal]

    # 핵심 인자 vs 영향이 작은 인자 분리 (인덱스 튜플 정확 매칭 — 부분문자열 오매칭 해결!)
    order_pareto = np.argsort(pareto_vals)[::-1]
    metric_lbl = "|Effect|" if is_saturated else "|T|"
    vital_few = [f"{pareto_names[i]} ({metric_lbl}={pareto_vals[i]:.2f})" for i in order_pareto if pareto_sig[i]]
    non_sig_factors = [
        fn for f_i, fn in enumerate(factor_names)
        if not any(pareto_sig[j] and (f_i in pareto_idxs[j]) for j in range(len(pareto_names)))
    ]

    easy_effect_bullets.sort(key=lambda x: x[0], reverse=True)

    border_color = '#059669' if (is_saturated and bool(vital_few)) or (not is_saturated and p_model < alpha_val) else '#D97706'
    opt_setting_chips = [
        html.Span(
            f"{fn} = {opt_uncoded[fn]:.4g}",
            style={
                'display': 'inline-block', 'padding': '6px 14px', 'marginRight': '8px', 'marginBottom': '6px',
                'backgroundColor': '#eff6ff', 'border': '1.5px solid #2563eb', 'borderRadius': '8px',
                'fontWeight': '800', 'fontSize': '16px', 'color': '#1d4ed8'
            }
        ) for fn in factor_names
    ]

    if non_sig_factors:
        cost_tip = f"영향이 미미한 조건({', '.join(non_sig_factors)})은 결과에 큰 차이를 주지 않으므로, 원가가 저렴하거나 작업 속도가 빠른 쪽으로 고정하셔도 좋습니다."
    else:
        cost_tip = "모든 공정 조건이 유의미한 영향을 미치고 있으므로 위 추천 세팅값을 정밀하게 유지·관리하세요."

    # 교락 및 자유도 안내 노트
    diag_notes = []
    if is_saturated:
        diag_notes.append(f"포화 설계(오차 자유도=0)이므로 Lenth's PSE 방법(PSE={lenth_pse:.4f}, ME={lenth_me:.4f}, SME={lenth_sme:.4f})으로 유의성을 판정했습니다. 정밀한 신뢰구간·예측구간 추정을 위해 반복 실험 또는 중심점 추가를 권장합니다.")
    if aliased_notes:
        diag_notes.append("교락(Alias)으로 모형에서 제외된 항: " + ", ".join(aliased_notes[:8]) + (f" 외 {len(aliased_notes)-8}건" if len(aliased_notes) > 8 else ""))
    if omitted_df_notes:
        diag_notes.append("실험 런 수 한계로 제외된 고차 항: " + ", ".join(omitted_df_notes[:6]) + (f" 외 {len(omitted_df_notes)-6}건" if len(omitted_df_notes) > 6 else ""))

    if not is_saturated:
        interval_detail = html.Span(
            f"({conf_pct:.0f}% 모평균 CI: {opt_ci[0]:.4f} ~ {opt_ci[1]:.4f}  |  단일 실험 PI: {opt_pi_1[0]:.4f} ~ {opt_pi_1[1]:.4f}  |  3회 확인실험 평균 PI: {opt_pi_3[0]:.4f} ~ {opt_pi_3[1]:.4f}  |  목표: {goal_label})",
            style={'fontSize': '13px', 'color': '#475569'}
        )
        action_guide_txt = (
            f"추천된 최적 조건({', '.join([f'{fn}={opt_uncoded[fn]:.4g}' for fn in factor_names])})으로 현장에서 3회 확인 실험(Confirmation Run)을 수행하여 "
            f"3회 평균이 확인실험 예측구간({opt_pi_3[0]:.3f}~{opt_pi_3[1]:.3f}) 안에 들어오는지(단일 측정치는 {opt_pi_1[0]:.3f}~{opt_pi_1[1]:.3f}) 검증하세요. {cost_tip}"
        )
        model_fit_summary = f"• 분석 모형 설명력: R-sq = {r_sq:.2f}%, 수정 R-sq(adj) = {r_sq_adj:.2f}%, 실험 오차 표준편차(S) = {s_err:.4f} (오차 자유도 df={df_err})"
    else:
        interval_detail = html.Span(
            f"(포화 설계: 오차 자유도=0으로 구간 추정 불가  |  목표: {goal_label})",
            style={'fontSize': '13px', 'color': '#b45309'}
        )
        action_guide_txt = (
            f"추천된 최적 조건({', '.join([f'{fn}={opt_uncoded[fn]:.4g}' for fn in factor_names])})에서 최소 3~5회 반복 확인 실험을 수행해 실제 재현성과 오차 산포를 검증하세요. {cost_tip}"
        )
        model_fit_summary = f"• 포화 설계 적합 완료 (추정 항 {p_terms}개 / 실험 {n_runs}회, Lenth PSE = {lenth_pse:.4f}, ME = {lenth_me:.4f}, SME = {lenth_sme:.4f})"

    interpretation_div = html.Div([
        html.H4("📌 한눈에 보는 결론 및 추천 설비 세팅 가이드", style={'borderBottom': '2px solid #e2e8f0', 'paddingBottom': '10px', 'fontWeight': '800', 'color': '#0f172a'}),
        html.Div([
            html.Div([
                html.Div("1️⃣ 추천 최적 공정 조건 (이렇게 세팅하세요):", style={'fontWeight': 'bold', 'fontSize': '14px', 'color': '#334155', 'marginBottom': '6px'}),
                html.Div(opt_setting_chips),
            ], style={'marginBottom': '12px'}),

            html.P([
                html.B(f"2️⃣ 위 조건으로 세팅했을 때 예상되는 {y_name}: "),
                html.Span(f"{best_pred:.4f} ", style={'fontWeight': '800', 'fontSize': '20px', 'color': '#059669'}),
                interval_detail
            ]),

            html.P([
                html.B("3️⃣ 결과를 좌우하는 핵심 조건 (영향력 순위): "),
                html.Span(
                    "  ›  ".join(vital_few) if vital_few else "현재 유의수준(α) 기준 통계적으로 뚜렷한 차이를 만든 조건이 없습니다.",
                    style={'fontWeight': 'bold', 'color': '#DC3545' if vital_few else '#64748b'}
                )
            ]),

            html.Div([
                html.B("4️⃣ 조건별 변화 쉬운 해설:"),
                html.Ul([
                    html.Li(txt, style={'fontWeight': 'bold' if is_s else 'normal', 'color': '#0f172a' if is_s else '#475569', 'marginBottom': '4px'})
                    for _, is_s, txt in easy_effect_bullets
                ], style={'marginTop': '6px', 'marginBottom': '10px', 'paddingLeft': '20px'})
            ]),

            html.Div([
                html.B("🛠️ 현장 엔지니어 다음 행동 가이드 (Action Plan): "),
                html.Span(action_guide_txt, style={'fontSize': '13.5px'})
            ], style={'padding': '12px 14px', 'backgroundColor': '#f0fdf4', 'border': '1px solid #bbf7d0', 'borderRadius': '8px', 'color': '#166534', 'marginBottom': '8px'}),

            *(
                [html.Div([html.Div("⚠️ " + dn, style={'marginBottom': '3px'}) for dn in diag_notes],
                          style={'padding': '10px 14px', 'backgroundColor': '#fffbeb', 'border': '1px solid #fcd34d', 'borderRadius': '8px', 'color': '#92400e', 'fontSize': '12.5px', 'marginBottom': '8px'})]
                if diag_notes else []
            ),

            html.P(model_fit_summary, style={'marginBottom': '0', 'fontSize': '12.5px', 'color': '#64748b'})
        ], style={'marginTop': '12px', 'lineHeight': '1.65'})
    ], style={'padding': '20px', 'backgroundColor': '#fff', 'border': f'2.5px solid {border_color}', 'borderRadius': '10px', 'marginBottom': '22px'})

    # 분산분석표 행 구성 (비직교 모형 블록별 Type III Partial F-검정 Adj SS 적용!)
    linear_idx_list = [idx_t for idx_t, (_, kind, _) in enumerate(terms) if kind == 'linear']
    inter_idx_list = [idx_t for idx_t, (_, kind, _) in enumerate(terms) if kind == 'inter']
    quad_idx_list = [idx_t for idx_t, (_, kind, _) in enumerate(terms) if kind == 'quad']

    df_linear = len(linear_idx_list)
    df_inter_cnt = len(inter_idx_list)
    df_quad_cnt = len(quad_idx_list)

    ss_linear = _block_adj_ss(X_mat, y, ss_err, linear_idx_list)
    ss_inter = _block_adj_ss(X_mat, y, ss_err, inter_idx_list)
    ss_quad = _block_adj_ss(X_mat, y, ss_err, quad_idx_list)

    def _f_and_p(ss_blk: float, df_blk: int):
        if is_saturated or df_blk <= 0 or np.isnan(ms_err) or ms_err <= 0:
            return "-", "-"
        f_v = (ss_blk / df_blk) / ms_err
        p_v = float(stats.f.sf(f_v, df_blk, df_err))
        return f"{f_v:.3f}", f"{p_v:.4f}"

    f_lin_s, p_lin_s = _f_and_p(ss_linear, df_linear)
    f_int_s, p_int_s = _f_and_p(ss_inter, df_inter_cnt)
    f_q_s, p_q_s = _f_and_p(ss_quad, df_quad_cnt)

    anova_rows = [
        html.Tr([
            html.Td("전체 분석 모형 (Model)", style={'fontWeight': 'bold'}),
            html.Td(f"{p_terms}", style={'textAlign': 'center'}),
            html.Td(f"{ss_model:.4f}", style={'textAlign': 'right'}),
            html.Td(f"{ms_model:.4f}" if not np.isnan(ms_model) else "-", style={'textAlign': 'right'}),
            html.Td(f"{f_model:.3f}" if not np.isnan(f_model) else "-", style={'textAlign': 'right', 'fontWeight': 'bold'}),
            html.Td(f"{p_model:.4f}" if not np.isnan(p_model) else "포화설계", style={'textAlign': 'right', 'fontWeight': 'bold', 'color': '#0056b3'})
        ]),
        html.Tr([
            html.Td("  • 단독 효과 블록 (Linear — Type III Adj SS)"),
            html.Td(f"{df_linear}", style={'textAlign': 'center'}),
            html.Td(f"{ss_linear:.4f}", style={'textAlign': 'right'}),
            html.Td(f"{ss_linear / df_linear:.4f}" if df_linear > 0 else "-", style={'textAlign': 'right'}),
            html.Td(f_lin_s, style={'textAlign': 'right'}),
            html.Td(p_lin_s, style={'textAlign': 'right'})
        ]),
        html.Tr([
            html.Td("  • 조건 간 궁합 블록 (2-Way Interactions — Type III Adj SS)"),
            html.Td(f"{df_inter_cnt}", style={'textAlign': 'center'}),
            html.Td(f"{ss_inter:.4f}" if df_inter_cnt > 0 else "-", style={'textAlign': 'right'}),
            html.Td(f"{ss_inter / df_inter_cnt:.4f}" if df_inter_cnt > 0 else "-", style={'textAlign': 'right'}),
            html.Td(f_int_s, style={'textAlign': 'right'}),
            html.Td(p_int_s, style={'textAlign': 'right'})
        ]),
    ]
    if df_quad_cnt > 0:
        anova_rows.append(
            html.Tr([
                html.Td("  • 곡선(피크) 효과 블록 (Quadratic — Type III Adj SS)"),
                html.Td(f"{df_quad_cnt}", style={'textAlign': 'center'}),
                html.Td(f"{ss_quad:.4f}", style={'textAlign': 'right'}),
                html.Td(f"{ss_quad / df_quad_cnt:.4f}", style={'textAlign': 'right'}),
                html.Td(f_q_s, style={'textAlign': 'right'}),
                html.Td(p_q_s, style={'textAlign': 'right'})
            ])
        )
    anova_rows.extend([
        html.Tr([
            html.Td("실험 오차 (Error — 반복 측정/잔차 변동)"),
            html.Td(f"{df_err}", style={'textAlign': 'center'}),
            html.Td(f"{ss_err:.4f}", style={'textAlign': 'right'}),
            html.Td(f"{ms_err:.4f}" if not np.isnan(ms_err) else "N/A (포화)", style={'textAlign': 'right'}),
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

    stats_div = html.Div([
        html.H3(f"실험 계획법 (DOE: {y_name}) 분석 결과 보고서", style={'textAlign': 'center', 'color': '#0f172a', 'fontWeight': '800', 'marginBottom': '18px'}),

        # 결론 요약 카드를 최상단에 배치
        interpretation_div,

        # 1. 효과 및 계수 검정표
        html.H4("1. 조건별 영향력(효과) 및 통계적 유의성 검정표", style={'borderBottom': '1px solid #ddd', 'paddingBottom': '6px', 'fontWeight': 'bold'}),
        html.P(
            "• '효과(Effect)'는 조건을 낮은 값(-1)에서 높은 값(+1)으로 바꿨을 때 결과(Y)가 변하는 평균 크기입니다. "
            + ("포화 설계(df_err=0)에서는 Lenth's PSE 기준선(ME/SME) 초과 여부로 핵심 조건을 판별합니다." if is_saturated else f"P-Value가 {alpha_val}보다 작으면 우연이 아닌 진짜 핵심 조건입니다."),
            style={'fontSize': '12.5px', 'color': '#64748b', 'marginBottom': '8px'}
        ),
        html.Table([
            html.Thead(html.Tr([
                html.Th("분석 항목 (Term)"),
                html.Th("구분", style={'textAlign': 'center'}),
                html.Th("영향 크기 (Effect)", style={'textAlign': 'right'}),
                html.Th("회귀 계수 (Coef)", style={'textAlign': 'right'}),
                html.Th("표준오차 / PSE", style={'textAlign': 'right'}),
                html.Th("|Effect|/PSE" if is_saturated else "T-통계량", style={'textAlign': 'right'}),
                html.Th("검정 기준" if is_saturated else "P-Value", style={'textAlign': 'right'}),
                html.Th(f"판정 (α={alpha_val})", style={'textAlign': 'center'})
            ])),
            html.Tbody(coef_rows)
        ], className="table table-bordered table-striped", style={'width': '100%', 'marginBottom': '20px'}),

        # 2. 분산분석표
        html.H4("2. 요인 분산분석표 (ANOVA — Type III Adj SS 모형 적합성 검증)", style={'borderBottom': '1px solid #ddd', 'paddingBottom': '6px', 'fontWeight': 'bold'}),
        html.Table([
            html.Thead(html.Tr([
                html.Th("변동 원천 (Source)"),
                html.Th("자유도 (DF)", style={'textAlign': 'center'}),
                html.Th("제곱합 (Adj SS)", style={'textAlign': 'right'}),
                html.Th("평균제곱 (Adj MS)", style={'textAlign': 'right'}),
                html.Th("F-비 (신호/잡음)", style={'textAlign': 'right'}),
                html.Th("P-Value", style={'textAlign': 'right'})
            ])),
            html.Tbody(anova_rows)
        ], className="table table-bordered", style={'width': '100%', 'marginBottom': '10px'})
    ])

    # =================================================================
    # Plotly 2x2 DOE 4대 핵심 차트 (포화 설계 시 (1,1)을 반정규도 Half-Normal Plot으로 자동 전환)
    # =================================================================
    linear_abs_map = {idxs[0]: abs(float(beta[idx_t])) for idx_t, (_, kind, idxs) in enumerate(terms) if kind == 'linear'}
    ranked_factors = sorted(range(k), key=lambda fi: linear_abs_map.get(fi, 0.0), reverse=True)
    f1_idx, f2_idx = int(ranked_factors[0]), int(ranked_factors[1])
    f1_name, f2_name = factor_names[f1_idx], factor_names[f2_idx]

    sub1_title = (
        f"① 반정규 확률도 (Half-Normal Plot, Lenth ME={crit_line:.2f})"
        if is_saturated else
        f"① 어떤 조건이 가장 중요한가? (영향력 파레토 차트, 기준={crit_line:.2f})"
    )

    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            sub1_title,
            f"② 조건을 바꾸면 {y_name}이(가) 어떻게 변하나? (주효과도)",
            f"③ 두 조건이 만나면 시너지가 나나? ({f1_name} × {f2_name} 궁합)",
            f"④ 어디가 최적 지점인가? ({f1_name} vs {f2_name} 등고선 지도)"
        ),
        vertical_spacing=0.14,
        horizontal_spacing=0.12
    )

    # (1, 1) Pareto Chart 또는 Half-Normal Probability Plot (포화 설계)
    p_ord = np.argsort(pareto_vals)
    p_names_sorted = [pareto_names[i] for i in p_ord]
    p_vals_sorted = [pareto_vals[i] for i in p_ord]
    p_cols_sorted = ['#DC3545' if pareto_sig[i] else '#64748b' for i in p_ord]

    if is_saturated:
        m_eff = len(p_vals_sorted)
        probs = (np.arange(1, m_eff + 1) - 0.5) / float(m_eff)
        half_norm_q = stats.norm.ppf(0.5 + 0.5 * probs)
        fig.add_trace(go.Scatter(
            x=p_vals_sorted, y=half_norm_q,
            mode='markers+text',
            text=p_names_sorted,
            textposition='top center',
            marker=dict(size=11, color=p_cols_sorted),
            name='|Effect| 반정규도', showlegend=False
        ), row=1, col=1)
        if lenth_me > 0:
            fig.add_vline(x=lenth_me, line_dash="dash", line_color="#DC3545",
                          annotation_text=f"Lenth ME ({lenth_me:.2f})", annotation_position="top right", row=1, col=1)
        if lenth_sme > 0:
            fig.add_vline(x=lenth_sme, line_dash="dot", line_color="#7c3aed",
                          annotation_text=f"SME ({lenth_sme:.2f})", annotation_position="bottom right", row=1, col=1)
        fig.update_xaxes(title_text="|효과 크기 (|Effect|)|", row=1, col=1)
        fig.update_yaxes(title_text="반정규 분위수 (Half-Normal Z)", row=1, col=1)
    else:
        fig.add_trace(go.Bar(
            x=p_vals_sorted, y=p_names_sorted, orientation='h',
            marker_color=p_cols_sorted,
            text=[f"{v:.2f}" for v in p_vals_sorted], textposition='outside',
            name='영향력(|T|)', showlegend=False
        ), row=1, col=1)
        fig.add_vline(x=crit_line, line_dash="dash", line_color="#DC3545",
                      annotation_text=f"핵심 판정 기준 ({crit_line:.2f})", annotation_position="top right", row=1, col=1)
        fig.update_xaxes(title_text="영향력 크기 (|T-Value|, 빨간 선을 넘으면 핵심 조건)", row=1, col=1)

    # (1, 2) Main Effects Plot
    palette = ['#2563eb', '#059669', '#ea580c', '#7c3aed', '#db2777', '#0891b2', '#65a30d', '#d97706']
    for i, fn in enumerate(factor_names):
        grp = df.groupby(fn)[y_name].mean()
        x_lvls = [f"{fn}={v:g}" for v in grp.index]
        fig.add_trace(go.Scatter(
            x=x_lvls, y=grp.values, mode='lines+markers',
            name=f'{fn} 변화',
            line=dict(color=palette[i % len(palette)], width=2.8),
            marker=dict(size=9)
        ), row=1, col=2)
    fig.add_hline(y=float(np.mean(y)), line_dash="dot", line_color="#888", row=1, col=2)
    fig.update_yaxes(title_text=f"평균 {y_name}", row=1, col=2)

    # (2, 1) Interaction Plot
    f2_levels = sorted(df[f2_name].unique())
    if len(f2_levels) > 5:
        f2_levels = list(np.linspace(min(f2_levels), max(f2_levels), 3))
    f1_grid_coded = np.linspace(-1.0, 1.0, 21)
    f1_grid_uncoded = centers[f1_name] + f1_grid_coded * half_ranges[f1_name]

    for idx_l, lv2 in enumerate(f2_levels):
        z2_val = (float(lv2) - centers[f2_name]) / half_ranges[f2_name]
        pred_line = []
        for z1_val in f1_grid_coded:
            z_vec = best_coded.copy()
            z_vec[f1_idx] = z1_val
            z_vec[f2_idx] = z2_val
            pred_line.append(float(np.dot(eval_x_vec(z_vec), beta)))
        fig.add_trace(go.Scatter(
            x=f1_grid_uncoded, y=pred_line, mode='lines',
            name=f"{f2_name}={lv2:g}",
            line=dict(color=palette[idx_l % len(palette)], width=2.5, dash='solid' if idx_l == 0 else ('dash' if idx_l == 1 else 'dot'))
        ), row=2, col=1)
    fig.update_xaxes(title_text=f"{f1_name} (두 선의 기울기가 다르고 교차할수록 궁합 효과가 큼)", row=2, col=1)
    fig.update_yaxes(title_text=f"예측 {y_name}", row=2, col=1)

    # (2, 2) Contour Plot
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
            Z_surf[r_i, c_i] = float(np.dot(eval_x_vec(z_vec), beta))

    fig.add_trace(go.Contour(
        x=g1_uncoded, y=g2_uncoded, z=Z_surf,
        colorscale='YlGnBu', contours=dict(showlabels=True),
        showscale=False, name=y_name
    ), row=2, col=2)
    fig.add_trace(go.Scatter(
        x=[opt_uncoded[f1_name]], y=[opt_uncoded[f2_name]], mode='markers',
        marker=dict(color='#DC3545', size=15, symbol='star', line=dict(color='white', width=1.5)),
        name=f'★ 추천 최적점 ({opt_uncoded[f1_name]:.3g}, {opt_uncoded[f2_name]:.3g})'
    ), row=2, col=2)
    fig.update_xaxes(title_text=f1_name, row=2, col=2)
    fig.update_yaxes(title_text=f2_name, row=2, col=2)

    fig.update_layout(
        title_text="<b>실험 계획법 (DOE) — 핵심 영향력 · 조건별 변화 · 궁합 · 최적 세팅 등고선도</b>",
        title_x=0.5, height=900,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=60, r=40, t=90, b=50)
    )
    fig.update_xaxes(showgrid=True)
    fig.update_yaxes(showgrid=True)

    # 오프라인 HTML 보고서용 라이트 차트 생성 후 화면용 테마 적용
    report_fig = go.Figure(fig)
    apply_plotly_theme(report_fig, "light")
    inner_html = component_to_html(stats_div)
    standalone_html = build_offline_html_report(f"DOE 실험계획법 분석 보고서 - {y_name}", inner_html, report_fig)

    apply_plotly_theme(fig, theme)

    img_btn_style = {
        'display': 'inline-block', 'padding': '9px 16px',
        'backgroundColor': '#475569', 'color': 'white', 'border': 'none', 'borderRadius': '7px', 'cursor': 'pointer', 'fontWeight': 'bold'
    }
    html_btn_style = {
        'display': 'inline-block', 'padding': '9px 16px',
        'backgroundColor': '#1d4ed8', 'color': 'white', 'border': 'none', 'borderRadius': '7px', 'cursor': 'pointer', 'fontWeight': 'bold'
    }
    return fig, stats_div, stats_div, standalone_html, img_btn_style, html_btn_style


# --- 콜백 6: 독립 실행형 HTML 보고서 다운로드 ---
@dash.callback(
    Output("doe-html-report-download", "data"),
    Input("doe-html-dl-btn", "n_clicks"),
    State("doe-html-report-store", "data"),
    prevent_initial_call=True
)
def download_doe_html_report(n_clicks, html_str):
    if not n_clicks or not html_str:
        return None
    return dict(content=html_str, filename="doe_analysis_report.html")


# --- 콜백 7: 이미지(PNG) 리포트 다운로드 (멀티유저 격리 + lazy import 안전 래퍼) ---
@dash.callback(
    Output("doe-download-component", "data"),
    Input("doe-download-btn", "n_clicks"),
    State("doe-download-store", "data"),
    prevent_initial_call=True
)
def download_doe_report(n_clicks, component_dict):
    if not n_clicks or not component_dict:
        return None
    inner_html = component_to_html(component_dict)
    png_bytes, _err = render_html_to_png_bytes(inner_html, width=940, height=1550)
    if png_bytes:
        return dcc.send_bytes(png_bytes, "doe_analysis_report.png")
    # html2image/브라우저 미설치 환경에서는 안전한 HTML 보고서로 폴백 다운로드
    fallback_html = build_offline_html_report("DOE 분석 요약 보고서", inner_html, None)
    return dict(content=fallback_html, filename="doe_analysis_summary.html")
