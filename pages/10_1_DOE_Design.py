"""실험 계획법(DOE) ① 실험 설계 마법사.

객관식 질문(목적 → 결과(Y) → 인자 → 자원 → 설계 방식 → 세부 옵션)에 답하면
실험 계획표(CSV)와 실험 절차 설명서를 만들어 줍니다. 설계 엔진: omt_stats/doe_design.py
"""
import io
import re

import dash
import numpy as np
import plotly.graph_objects as go
from dash import ALL, Input, Output, State, ctx, dash_table, dcc, html, no_update, register_page

from omt_stats.doe_design import (
    FACTOR_LETTERS, Factor, available_designs, build_design, build_procedure_markdown,
    power_report, recommend, roman, total_runs,
)
from omt_ui.common import apply_plotly_theme

register_page(
    __name__,
    path='/doe-design',
    name='DOE ① 실험 설계',
    title='실험 계획법 ① 실험 설계 마법사',
)

MAX_K = 8
TOTAL_STEPS = 8
STEP_TITLES = [
    '실험 목적', '결과(Y)', '인자 개수', '인자 설정',
    '실험 규모', '설계 방식', '세부 옵션', '완성·다운로드',
]

PRIMARY = '#2563eb'
BORDER = '1px solid var(--omt-border, #cbd5e1)'
CARD = {'padding': '12px 14px', 'border': BORDER, 'borderRadius': '10px', 'marginBottom': '8px',
        'backgroundColor': 'var(--omt-surface, #ffffff)', 'color': 'var(--omt-text, #0f172a)'}


def q_title(num, text, sub=None):
    kids = [html.Div(f'질문 {num}. {text}', style={'fontWeight': '800', 'fontSize': '17px', 'color': 'var(--omt-text, #0f172a)'})]
    if sub:
        kids.append(html.Div(sub, style={'fontSize': '13px', 'color': 'var(--omt-muted, #64748b)', 'marginTop': '4px'}))
    return html.Div(kids, style={'marginBottom': '14px'})


def opt_label(icon, title, desc, tech=None):
    """객관식 보기를 카드처럼 보여주는 라벨."""
    head = [html.Span(f'{icon} ', style={'fontSize': '16px'}), html.Span(title, style={'fontWeight': '800', 'fontSize': '14.5px', 'color': 'var(--omt-text, #0f172a)'})]
    if tech:
        head.append(html.Span(f'  {tech}', style={'fontSize': '11.5px', 'color': 'var(--omt-primary, #2563eb)', 'marginLeft': '6px'}))
    return html.Span([
        html.Span(head),
        html.Div(desc, style={'fontSize': '12.5px', 'color': 'var(--omt-muted, #64748b)', 'marginLeft': '24px', 'marginTop': '2px'}),
    ])


RADIO_STYLE = {'display': 'block', 'padding': '10px 14px', 'border': BORDER, 'borderRadius': '10px',
               'marginBottom': '8px', 'cursor': 'pointer', 'backgroundColor': 'var(--omt-surface, #ffffff)',
               'color': 'var(--omt-text, #0f172a)'}
INLINE_STYLE = {'display': 'inline-block', 'padding': '8px 18px', 'border': BORDER, 'borderRadius': '999px',
                'marginRight': '8px', 'marginBottom': '8px', 'cursor': 'pointer', 'fontWeight': 'bold',
                'backgroundColor': 'var(--omt-surface, #ffffff)', 'color': 'var(--omt-text, #0f172a)'}
INPUT_STYLE = {'padding': '7px 10px', 'borderRadius': '6px', 'border': BORDER, 'width': '100%', 'boxSizing': 'border-box'}


def btn(label, id_, color=PRIMARY, **extra):
    style = {'padding': '10px 20px', 'backgroundColor': color, 'color': 'white', 'border': 'none',
             'borderRadius': '8px', 'cursor': 'pointer', 'fontWeight': 'bold', 'fontSize': '14px'}
    style.update(extra)
    return html.Button(label, id=id_, n_clicks=0, style=style)


# ---------------------------------------------------------------------
# 단계별 패널
# ---------------------------------------------------------------------
def panel_goal():
    return html.Div([
        q_title(1, '이번 실험으로 무엇을 알고 싶으신가요?', '가장 가까운 것 하나를 고르세요. 잘 모르겠다면 "핵심 인자 찾기"부터 시작하는 것을 권장합니다.'),
        dcc.RadioItems(
            id='dd-goal', value='screening', labelStyle=RADIO_STYLE,
            options=[
                {'value': 'screening', 'label': opt_label('🔍', '후보가 많아요 — 핵심 인자만 빨리 골라내고 싶어요',
                                                        '적은 실험 횟수로 결과에 영향이 큰 인자를 걸러냅니다.', 'Screening · 부분요인/Plackett-Burman')},
                {'value': 'effects', 'label': opt_label('🎯', '인자 영향과 인자끼리의 궁합(교호작용)을 정확히 알고 싶어요',
                                                       '핵심 인자 2~5개를 꼼꼼하게 분석합니다.', 'Factorial · 완전/부분요인')},
                {'value': 'optimize', 'label': opt_label('⛰️', '최고 성능이 나오는 최적 조건(꼭짓점)을 찾고 싶어요',
                                                       '곡선(2차) 관계를 모형화해 최적점을 예측합니다.', 'RSM · 중심합성(CCD)/Box-Behnken')},
                {'value': 'explore', 'label': opt_label('🧭', '범위가 넓거나 복잡해서 먼저 고르게 훑어보고 싶어요',
                                                       '시뮬레이션·비선형 반응 탐색에 적합합니다.', 'Space-filling · 라틴 하이퍼큐브')},
            ]),
    ])


def panel_response():
    return html.Div([
        q_title(2, '무엇을 측정하고, 어떤 결과가 좋은 결과인가요?', '측정할 결과값(Y)의 이름과 목표 방향을 정해주세요.'),
        html.Div([
            html.Div([html.Label('실험 이름', style={'fontWeight': 'bold'}),
                      dcc.Input(id='dd-project', type='text', value='공정 최적화 실험', style=INPUT_STYLE)], style={'flex': '1.4', 'minWidth': '220px'}),
            html.Div([html.Label('결과(Y) 이름', style={'fontWeight': 'bold'}),
                      dcc.Input(id='dd-y-name', type='text', value='수율', style=INPUT_STYLE)], style={'flex': '1', 'minWidth': '140px'}),
            html.Div([html.Label('단위 (선택)', style={'fontWeight': 'bold'}),
                      dcc.Input(id='dd-y-unit', type='text', value='%', style=INPUT_STYLE)], style={'flex': '0.6', 'minWidth': '90px'}),
        ], style={'display': 'flex', 'gap': '12px', 'flexWrap': 'wrap', 'marginBottom': '16px'}),
        html.Div('어떤 결과가 가장 좋은가요?', style={'fontWeight': 'bold', 'marginBottom': '8px'}),
        dcc.RadioItems(
            id='dd-opt-goal', value='max', labelStyle=RADIO_STYLE,
            options=[
                {'value': 'max', 'label': opt_label('📈', '클수록 좋음', '수율, 강도, 접착력 등')},
                {'value': 'min', 'label': opt_label('📉', '작을수록 좋음', '불량률, 수축량, 편차 등')},
                {'value': 'target', 'label': opt_label('🎯', '목표값에 맞을수록 좋음', '두께, 치수, 저항값 등')},
            ]),
        html.Div([html.Label('목표값 (목표값에 맞추기를 선택한 경우)', style={'fontWeight': 'bold'}),
                  dcc.Input(id='dd-target', type='number', value=100, style={**INPUT_STYLE, 'maxWidth': '220px', 'display': 'block'})],
                 style={'marginTop': '6px'}),
    ])


def panel_k():
    return html.Div([
        q_title(3, '바꿔 볼 공정 조건(인자)은 몇 개인가요?', '온도, 압력, 시간처럼 직접 값을 바꿀 수 있는 조건의 개수입니다. 많을수록 실험이 커지므로 영향이 클 것 같은 조건만 고르세요.'),
        dcc.RadioItems(id='dd-k', value=3, labelStyle=INLINE_STYLE,
                       options=[{'value': i, 'label': f'{i}개'} for i in range(2, MAX_K + 1)]),
        html.Div(id='dd-k-hint', style={'marginTop': '10px', 'fontSize': '13px', 'color': '#475569'}),
    ])


def panel_factors():
    defaults = [('온도', '℃', 150, 200), ('압력', 'MPa', 2, 4), ('시간', 'min', 10, 20), ('속도', 'rpm', 50, 100),
                ('농도', '%', 1, 5), ('두께', 'mm', 1, 3), ('유량', 'L/min', 5, 15), ('전압', 'V', 10, 30)]
    head = html.Div([
        html.Div('', style={'width': '34px'}),
        html.Div('인자 이름', style={'flex': '1.3', 'fontWeight': 'bold', 'fontSize': '12.5px'}),
        html.Div('단위', style={'flex': '0.6', 'fontWeight': 'bold', 'fontSize': '12.5px'}),
        html.Div('낮은 값 (-1)', style={'flex': '1', 'fontWeight': 'bold', 'fontSize': '12.5px'}),
        html.Div('높은 값 (+1)', style={'flex': '1', 'fontWeight': 'bold', 'fontSize': '12.5px'}),
    ], style={'display': 'flex', 'gap': '10px', 'marginBottom': '6px'})
    rows = []
    for i, (nm, un, lo, hi) in enumerate(defaults):
        rows.append(html.Div(id={'type': 'dd-f-row', 'index': i}, style={'display': 'flex', 'gap': '10px', 'alignItems': 'center', 'marginBottom': '6px'}, children=[
            html.Div(FACTOR_LETTERS[i], style={'width': '34px', 'fontWeight': '800', 'color': PRIMARY, 'textAlign': 'center'}),
            dcc.Input(id={'type': 'dd-f-name', 'index': i}, type='text', value=nm, style={**INPUT_STYLE, 'flex': '1.3'}),
            dcc.Input(id={'type': 'dd-f-unit', 'index': i}, type='text', value=un, style={**INPUT_STYLE, 'flex': '0.6'}),
            dcc.Input(id={'type': 'dd-f-low', 'index': i}, type='number', value=lo, style={**INPUT_STYLE, 'flex': '1'}),
            dcc.Input(id={'type': 'dd-f-high', 'index': i}, type='number', value=hi, style={**INPUT_STYLE, 'flex': '1'}),
        ]))
    return html.Div([
        q_title(4, '각 인자의 이름과 [낮은 값 / 높은 값]을 입력하세요',
                '현재 설비에서 안전하게 실험 가능한 범위로, 너무 좁지도(효과가 안 보임) 너무 넓지도(위험) 않게 정하세요. 중간값은 자동 계산됩니다.'),
        head, html.Div(rows),
    ])


def panel_budget():
    return html.Div([
        q_title(5, '실험은 최대 몇 번까지 할 수 있나요?', '시간·비용·재료를 고려한 상한입니다. 이 한도를 넘지 않는 설계를 우선 추천해 드립니다.'),
        dcc.RadioItems(id='dd-budget', value=16, labelStyle=INLINE_STYLE, options=[
            {'value': 8, 'label': '8회 이하'}, {'value': 16, 'label': '16회 이하'}, {'value': 32, 'label': '32회 이하'},
            {'value': 64, 'label': '64회 이하'}, {'value': 128, 'label': '128회 이하'}, {'value': 0, 'label': '제한 없음'}]),
        html.Div(style={'height': '12px'}),
        q_title(6, '결과가 얼마나 크게 달라져야 "차이 있다"고 판단하고 싶으신가요?',
                '낮은 값 → 높은 값으로 바꿀 때의 변화량을 측정 산포(표준편차 σ)와 비교한 값입니다. 작은 차이도 잡으려면 더 많은 실험이 필요합니다.'),
        dcc.RadioItems(id='dd-effect', value=2.0, labelStyle=RADIO_STYLE, options=[
            {'value': 1.0, 'label': opt_label('🔬', '아주 작은 차이도 (σ의 1배)', '민감하게 탐지, 실험 횟수가 많이 필요')},
            {'value': 2.0, 'label': opt_label('⚖️', '보통 차이 (σ의 2배) — 권장', '대부분의 공정 실험에 적합')},
            {'value': 3.0, 'label': opt_label('📣', '확실히 큰 차이만 (σ의 3배)', '큰 효과만 빨리 확인')}]),
    ])


def panel_design():
    return html.Div([
        q_title(7, '실험 설계 방식을 선택하세요', '입력하신 조건에 맞는 설계 후보를 계산했습니다. ⭐ 추천을 기본으로 선택해 두었으니 그대로 진행하셔도 됩니다.'),
        html.Div(id='dd-design-note', style={'marginBottom': '8px'}),
        dcc.RadioItems(id='dd-design', options=[], value=None, labelStyle=RADIO_STYLE),
    ])


def panel_options():
    lab = {'fontWeight': 'bold', 'display': 'block', 'margin': '10px 0 6px'}
    return html.Div([
        q_title(8, '마지막으로 세부 옵션을 골라주세요', '잘 모르겠다면 기본 선택값을 그대로 두면 됩니다.'),
        html.Label('① 같은 조건을 몇 번 반복할까요?', style=lab),
        dcc.RadioItems(id='dd-reps', value=1, labelStyle=INLINE_STYLE, options=[
            {'value': 1, 'label': '1회 (최소 비용)'}, {'value': 2, 'label': '2회 (우연 오차 파악, 권장)'}, {'value': 3, 'label': '3회 (높은 신뢰도)'}]),
        html.Label('② 중간값(중심점) 실험을 넣을까요?  (곡선 효과 확인·오차 추정)', style=lab),
        dcc.RadioItems(id='dd-centers', value=-1, labelStyle=INLINE_STYLE, options=[
            {'value': -1, 'label': '자동 (권장)'}, {'value': 0, 'label': '넣지 않음'}, {'value': 3, 'label': '3회'}, {'value': 5, 'label': '5회'}]),
        html.Label('③ 실험을 나눠서 진행하나요?  (날짜·장비·작업자가 바뀌는 경우 블록으로 분리)', style=lab),
        dcc.RadioItems(id='dd-blocks', value=1, labelStyle=INLINE_STYLE, options=[
            {'value': 1, 'label': '한 번에 진행'}, {'value': 2, 'label': '2개 그룹으로 나눠서'}, {'value': 4, 'label': '4개 그룹으로 나눠서'}]),
        html.Label('④ 실행 순서를 섞을까요?  (시간 흐름·설비 상태 변화의 영향 방지)', style=lab),
        dcc.RadioItems(id='dd-random', value='yes', labelStyle=INLINE_STYLE, options=[
            {'value': 'yes', 'label': '무작위로 섞기 (권장)'}, {'value': 'no', 'label': '표준 순서대로'}]),
        html.Div([
            html.Div([html.Label('랜덤 시드 (같은 번호 → 같은 순서 재현)', style=lab),
                      dcc.Input(id='dd-seed', type='number', value=42, min=0, step=1, style={**INPUT_STYLE, 'maxWidth': '160px'})]),
            html.Div([html.Label('⑤ CSV에 코드값(-1/0/+1) 열도 포함할까요?', style=lab),
                      dcc.RadioItems(id='dd-coded', value='no', labelStyle=INLINE_STYLE,
                                     options=[{'value': 'no', 'label': '아니오'}, {'value': 'yes', 'label': '예'}])]),
        ], style={'display': 'flex', 'gap': '40px', 'flexWrap': 'wrap'}),
    ])


def panel_result():
    return html.Div([
        html.Div(id='dd-warn'),
        html.Div(id='dd-summary'),
        html.Div([
            btn('📥 실험 계획표 CSV 다운로드', 'dd-dl-csv-btn', '#0f766e'),
            btn('📄 실험 절차 설명서(MD) 다운로드', 'dd-dl-md-btn', '#7c3aed'),
            btn('📊 엑셀(계획표+설명서) 다운로드', 'dd-dl-xlsx-btn', '#b45309'),
            dcc.Link(html.Span('➡️ 실험 후 결과 분석하러 가기 (DOE ② 결과 분석)', style={
                'padding': '10px 20px', 'backgroundColor': '#059669', 'color': 'white', 'borderRadius': '8px',
                'fontWeight': 'bold', 'fontSize': '14px', 'display': 'inline-block'}), href='/doe-analysis'),
        ], style={'display': 'flex', 'gap': '10px', 'flexWrap': 'wrap', 'margin': '14px 0'}),
        html.H4('📋 실험 계획표 미리보기', style={'marginBottom': '6px'}),
        html.Div(id='dd-table'),
        html.H4('🗺️ 실험 조건 분포', style={'marginTop': '18px', 'marginBottom': '6px'}),
        dcc.Graph(id='dd-graph'),
        html.H4('📖 실험 진행 단계 설명서', style={'marginTop': '18px', 'marginBottom': '6px'}),
        html.Div(dcc.Markdown(id='dd-doc'), style={**CARD, 'padding': '4px 20px'}),
    ])


def glossary():
    terms = [
        ('인자(Factor)', '내가 바꿔 볼 공정 조건 (온도, 압력...)'),
        ('수준(Level)', '인자에 설정해 보는 값 (낮은 값/높은 값)'),
        ('반복(Replicate)', '같은 조건을 다시 처음부터 실험 → 우연 오차 크기를 알려줌'),
        ('중심점', '낮은·높은 값의 중간 조건 → 곡선 효과 확인'),
        ('랜덤화', '순서를 섞어 시간 흐름 영향을 분산'),
        ('블록', '날짜·장비처럼 통제 못 하는 변동을 나눠서 관리'),
        ('교락(Alias)', '실험을 줄인 대가로 서로 구분이 안 되게 섞인 효과'),
        ('해상도', '교락 정도 등급. III < IV < V (높을수록 정확)'),
    ]
    return html.Details([
        html.Summary('💡 어려운 용어 1분 정리 (클릭)', style={'cursor': 'pointer', 'fontWeight': 'bold', 'color': '#1e40af', 'padding': '10px 14px'}),
        html.Ul([html.Li([html.B(a + ': '), b]) for a, b in terms], style={'fontSize': '13px', 'padding': '0 14px 10px 34px'}),
    ], style={'backgroundColor': '#eff6ff', 'border': '1px solid #bfdbfe', 'borderRadius': '10px', 'marginBottom': '14px'})


PANELS = [panel_goal, panel_response, panel_k, panel_factors, panel_budget, panel_design, panel_options, panel_result]

layout = html.Div(
    style={'fontFamily': 'Pretendard, Noto Sans KR, Malgun Gothic, sans-serif', 'maxWidth': '1000px', 'margin': 'auto', 'padding': '16px 20px'},
    children=[
        dcc.Store(id='dd-step', data=1),
        dcc.Store(id='dd-result'),
        dcc.Download(id='dd-dl-csv'), dcc.Download(id='dd-dl-md'), dcc.Download(id='dd-dl-xlsx'),
        html.Div([
            html.Span('🧪 DOE ① 실험 설계', className='ts-pill'),
            html.H1('실험 설계 마법사', style={'color': '#0f172a', 'fontWeight': '800', 'margin': '10px 0 6px'}),
            html.P('질문에 차례로 답하면 목적에 맞는 실험 계획표(CSV)와 실험 진행 설명서가 만들어집니다. 실험을 마친 뒤에는 [DOE ② 결과 분석]에서 결과를 분석하세요.',
                   style={'color': '#64748b', 'fontSize': '14.5px'}),
        ], style={'textAlign': 'center'}),
        glossary(),
        html.Div(id='dd-handoff-banner'),
        html.Div(id='dd-progress', style={'marginBottom': '14px'}),
        html.Div([
            html.Div(p(), id={'type': 'dd-panel', 'n': i + 1}, style={'display': 'block' if i == 0 else 'none'})
            for i, p in enumerate(PANELS)
        ], style={'padding': '20px 22px', 'backgroundColor': '#f8fafc', 'border': '1.5px solid #cbd5e1', 'borderRadius': '14px'}),
        html.Div(id='dd-error', style={'color': '#dc2626', 'fontWeight': 'bold', 'margin': '10px 2px'}),
        html.Div([
            btn('← 이전', 'dd-prev', '#64748b', visibility='hidden'),
            btn('다음 →', 'dd-next'),
            btn('🔄 처음부터 다시 설계', 'dd-restart', '#64748b', display='none'),
        ], style={'display': 'flex', 'justifyContent': 'space-between', 'gap': '10px', 'marginTop': '10px'}),
    ])


# ---------------------------------------------------------------------
# 콜백: 단계 이동 / 검증
# ---------------------------------------------------------------------
def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


@dash.callback(
    Output('dd-step', 'data'),
    Output('dd-error', 'children'),
    Input('dd-next', 'n_clicks'),
    Input('dd-prev', 'n_clicks'),
    Input('dd-restart', 'n_clicks'),
    State('dd-step', 'data'),
    State('dd-goal', 'value'),
    State('dd-k', 'value'),
    State({'type': 'dd-f-name', 'index': ALL}, 'value'),
    State({'type': 'dd-f-low', 'index': ALL}, 'value'),
    State({'type': 'dd-f-high', 'index': ALL}, 'value'),
    State('dd-design', 'value'),
    State('dd-y-name', 'value'),
    prevent_initial_call=True,
)
def navigate(_n, _p, _r, step, goal, k, names, lows, highs, design, y_name):
    trig = ctx.triggered_id
    step = int(step or 1)
    if trig == 'dd-restart':
        return 1, ''
    if trig == 'dd-prev':
        return max(1, step - 1), ''
    if step >= TOTAL_STEPS:
        return step, ''
    err = ''
    if step == 2 and not (y_name or '').strip():
        err = '결과(Y) 이름을 입력해 주세요.'
    elif step == 3:
        if not available_designs(goal, int(k)):
            err = '선택한 목적에서는 이 인자 개수를 지원하지 않습니다. 최적점 탐색(곡선 실험)은 인자 2~6개까지 가능합니다. 인자 수를 줄이거나 다른 목적을 선택해 주세요.'
    elif step == 4:
        k = int(k)
        nm = [(names[i] or '').strip() for i in range(k)]
        if any(not n for n in nm):
            err = '모든 인자 이름을 입력해 주세요.'
        elif len(set(nm)) != k:
            err = '인자 이름이 중복되었습니다. 서로 다른 이름을 사용해 주세요.'
        else:
            for i in range(k):
                lo, hi = _num(lows[i]), _num(highs[i])
                if lo is None or hi is None:
                    err = f'인자 {nm[i]}의 낮은 값/높은 값을 숫자로 입력해 주세요.'
                    break
                if lo >= hi:
                    err = f'인자 {nm[i]}: 낮은 값은 높은 값보다 작아야 합니다.'
                    break
    elif step == 6 and not design:
        err = '설계 방식을 하나 선택해 주세요.'
    if err:
        return step, '⚠️ ' + err
    return step + 1, ''


@dash.callback(
    Output({'type': 'dd-panel', 'n': ALL}, 'style'),
    Output('dd-progress', 'children'),
    Output('dd-prev', 'style'),
    Output('dd-next', 'style'),
    Output('dd-restart', 'style'),
    Input('dd-step', 'data'),
)
def render_step(step):
    step = int(step or 1)
    panels = [{'display': 'block' if i + 1 == step else 'none'} for i in range(TOTAL_STEPS)]
    chips = []
    for i, t in enumerate(STEP_TITLES, 1):
        done, cur = i < step, i == step
        bg = PRIMARY if cur else ('#22c55e' if done else '#e2e8f0')
        col = 'white' if (cur or done) else '#64748b'
        chips.append(html.Div([
            html.Div('✓' if done else str(i), style={'width': '26px', 'height': '26px', 'borderRadius': '50%', 'backgroundColor': bg,
                                                     'color': col, 'display': 'flex', 'alignItems': 'center', 'justifyContent': 'center',
                                                     'fontWeight': 'bold', 'fontSize': '13px', 'margin': 'auto'}),
            html.Div(t, style={'fontSize': '11px', 'textAlign': 'center', 'marginTop': '4px', 'fontWeight': 'bold' if cur else 'normal',
                               'color': '#0f172a' if cur else '#64748b'}),
        ], style={'flex': '1'}))
    base = {'padding': '10px 20px', 'color': 'white', 'border': 'none', 'borderRadius': '8px', 'cursor': 'pointer',
            'fontWeight': 'bold', 'fontSize': '14px'}
    prev = {**base, 'backgroundColor': '#64748b', 'visibility': 'visible' if step > 1 else 'hidden'}
    nxt = {**base, 'backgroundColor': PRIMARY, 'display': 'none' if step >= TOTAL_STEPS else 'block'}
    nxt_label = nxt
    restart = {**base, 'backgroundColor': '#64748b', 'display': 'block' if step >= TOTAL_STEPS else 'none'}
    return panels, html.Div(chips, style={'display': 'flex', 'gap': '4px'}), prev, nxt_label, restart


@dash.callback(
    Output({'type': 'dd-f-row', 'index': ALL}, 'style'),
    Output('dd-k-hint', 'children'),
    Input('dd-k', 'value'),
    Input('dd-goal', 'value'),
)
def toggle_factor_rows(k, goal):
    k = int(k or 3)
    base = {'display': 'flex', 'gap': '10px', 'alignItems': 'center', 'marginBottom': '6px'}
    styles = [base if i < k else {**base, 'display': 'none'} for i in range(MAX_K)]
    hints = []
    if k >= 6:
        hints.append('인자가 6개 이상이면 먼저 "핵심 인자 찾기(스크리닝)" 설계로 줄인 뒤 다시 상세 실험하는 것이 효율적입니다.')
    if goal == 'optimize' and k >= 5:
        hints.append('곡선 실험은 인자가 많을수록 실험 횟수가 크게 늘어납니다. 가능하면 핵심 인자 2~3개로 줄이세요.')
    if k > 5:
        hints.append('참고: [DOE ② 결과 분석] 페이지에서도 최대 8개 인자까지 분석할 수 있습니다 (2차 곡면 모형은 충분한 실험 런 수 필요).')
    return styles, [html.Div('💡 ' + h) for h in hints]


@dash.callback(
    Output('dd-design', 'options'),
    Output('dd-design', 'value'),
    Output('dd-design-note', 'children'),
    Input('dd-step', 'data'),
    State('dd-goal', 'value'),
    State('dd-k', 'value'),
    State('dd-budget', 'value'),
    State('dd-design', 'value'),
)
def build_candidates(step, goal, k, budget, current):
    if int(step or 1) != 6:
        return no_update, no_update, no_update
    k = int(k)
    budget = int(budget or 0) or None
    opts = available_designs(goal, k)
    rec = recommend(opts, budget)
    out = []
    n_over = 0
    for o in opts:
        n = total_runs(o, 1, -1)
        over = budget is not None and o.base_runs > budget
        n_over += over
        tags = []
        if rec is not None and o.key == rec.key:
            tags.append(html.Span('⭐ 추천', style={'backgroundColor': '#fef08a', 'padding': '1px 8px', 'borderRadius': '999px', 'fontSize': '11.5px', 'fontWeight': 'bold', 'marginLeft': '8px'}))
        if over:
            tags.append(html.Span(f'⚠️ 한도 {budget}회 초과', style={'backgroundColor': '#fee2e2', 'color': '#b91c1c', 'padding': '1px 8px', 'borderRadius': '999px', 'fontSize': '11.5px', 'fontWeight': 'bold', 'marginLeft': '8px'}))
        res = f' · 해상도 {roman(o.resolution)}' if o.resolution and o.resolution < 90 else (' · 모든 효과 분리' if o.resolution == 99 else '')
        lines = [html.Div([html.Span(o.name, style={'fontWeight': '800', 'fontSize': '14.5px'}), *tags]),
                 html.Div(f'{o.tech}{res} · 기본 {o.base_runs}회 (중심점 포함 약 {n}회)', style={'fontSize': '12px', 'color': '#2563eb', 'margin': '2px 0'}),
                 html.Div(f'👍 {o.pros}', style={'fontSize': '12.5px', 'color': '#166534'})]
        if o.cons:
            lines.append(html.Div(f'⚠️ {o.cons}', style={'fontSize': '12.5px', 'color': '#92400e'}))
        out.append({'value': o.key, 'label': html.Span(lines)})
    valid = {o.key for o in opts}
    value = current if current in valid else (rec.key if rec else None)
    note = None
    if opts and n_over == len(opts):
        note = html.Div('⚠️ 모든 후보가 입력하신 실험 한도를 넘습니다. 가장 작은 설계를 추천으로 표시했으니, 한도를 늘리거나 인자 수를 줄이는 것을 고려해 보세요.',
                        style={'color': '#b45309', 'fontWeight': 'bold'})
    return out, value, note


# ---------------------------------------------------------------------
# 콜백: 설계표 생성
# ---------------------------------------------------------------------
def _collect_factors(k, names, units, lows, highs):
    return [Factor(str(names[i]).strip(), float(lows[i]), float(highs[i]), str(units[i] or '')) for i in range(int(k))]


def _figure(res, theme='light'):
    df = res.table
    k = len(res.factors)
    cols = [f.label for f in res.factors]
    pt = df['점유형(PtType)']
    names = {1: '기본점', 0: '중심점', -1: '축점'}
    colors = {1: '#2563eb', 0: '#f59e0b', -1: '#16a34a'}
    fig = go.Figure()
    for code in (1, 0, -1):
        sub = df[pt == code]
        if sub.empty:
            continue
        hover = sub['실행순서(RunOrder)'].map(lambda v: f'실행 {v}번')
        if k == 2:
            fig.add_trace(go.Scatter(x=sub[cols[0]], y=sub[cols[1]], mode='markers', name=names[code], text=hover,
                                     marker=dict(size=11, color=colors[code], line=dict(width=1, color='white'))))
        else:
            fig.add_trace(go.Scatter3d(x=sub[cols[0]], y=sub[cols[1]], z=sub[cols[2]], mode='markers', name=names[code], text=hover,
                                       marker=dict(size=5, color=colors[code])))
    title = '실험 점 분포' + (' (처음 3개 인자만 표시)' if k > 3 else '')
    is_dark = str(theme or 'light').lower() == 'dark'
    if k == 2:
        fig.update_layout(xaxis_title=cols[0], yaxis_title=cols[1])
    else:
        scene_bg = '#1f2937' if is_dark else '#f8fafc'
        grid_c = '#374151' if is_dark else '#e2e8f0'
        axis_style = dict(backgroundcolor=scene_bg, gridcolor=grid_c, showbackground=True)
        fig.update_layout(scene=dict(
            xaxis=dict(title=cols[0], **axis_style),
            yaxis=dict(title=cols[1], **axis_style),
            zaxis=dict(title=cols[2], **axis_style),
        ))
    fig.update_layout(title=title, height=460, margin=dict(l=10, r=10, t=50, b=10))
    apply_plotly_theme(fig, theme)
    return fig


def stat_card(label, value, sub=None, color='var(--omt-text, #0f172a)'):
    return html.Div([
        html.Div(label, style={'fontSize': '12px', 'color': 'var(--omt-muted, #64748b)'}),
        html.Div(value, style={'fontSize': '22px', 'fontWeight': '800', 'color': color}),
        html.Div(sub or '', style={'fontSize': '11.5px', 'color': 'var(--omt-muted, #64748b)'}),
    ], style={**CARD, 'flex': '1', 'minWidth': '140px', 'marginBottom': '0'})


@dash.callback(
    Output('dd-result', 'data'),
    Output('dd-summary', 'children'),
    Output('dd-warn', 'children'),
    Output('dd-table', 'children'),
    Output('dd-graph', 'figure'),
    Output('dd-doc', 'children'),
    Input('dd-step', 'data'),
    Input('app-theme-store', 'data'),
    State('dd-goal', 'value'),
    State('dd-project', 'value'),
    State('dd-y-name', 'value'),
    State('dd-y-unit', 'value'),
    State('dd-opt-goal', 'value'),
    State('dd-target', 'value'),
    State('dd-k', 'value'),
    State({'type': 'dd-f-name', 'index': ALL}, 'value'),
    State({'type': 'dd-f-unit', 'index': ALL}, 'value'),
    State({'type': 'dd-f-low', 'index': ALL}, 'value'),
    State({'type': 'dd-f-high', 'index': ALL}, 'value'),
    State('dd-effect', 'value'),
    State('dd-design', 'value'),
    State('dd-reps', 'value'),
    State('dd-centers', 'value'),
    State('dd-blocks', 'value'),
    State('dd-random', 'value'),
    State('dd-seed', 'value'),
    State('dd-coded', 'value'),
    State('dd-budget', 'value'),
)
def generate(step, theme, goal, project, y_name, y_unit, opt_goal, target, k, names, units, lows, highs, effect,
             design, reps, centers, blocks, random, seed, coded, budget):
    if int(step or 1) != TOTAL_STEPS:
        return (no_update,) * 6
    k = int(k)
    factors = _collect_factors(k, names, units, lows, highs)
    option = next((o for o in available_designs(goal, k) if o.key == design), None)
    if option is None:
        empty_f = go.Figure()
        apply_plotly_theme(empty_f, theme)
        return None, html.Div('설계 방식을 다시 선택해 주세요.'), None, None, empty_f, ''
    y = (y_name or '결과Y').strip()
    if (y_unit or '').strip():
        y = f'{y}({y_unit.strip()})'
    res = build_design(factors, option, reps=reps, centers=centers, blocks=blocks, randomize=(random == 'yes'),
                       seed=int(seed or 0), response=y, include_coded=(coded == 'yes'))
    pw = power_report(res, float(effect))
    md = build_procedure_markdown(res, goal, (project or '실험').strip(), opt_goal, _num(target), pw, float(effect))

    m = res.meta
    over = bool(int(budget or 0)) and m['n_runs'] > int(budget)
    cards = [
        stat_card('총 실험 횟수', f"{m['n_runs']}회", f"기본 {option.base_runs} × 반복 {m['reps']} + 중심점 {m['n_center']}",
                  '#b91c1c' if over else 'var(--omt-text, #0f172a)'),
        stat_card('설계 방식', option.name.split(' ')[0], option.tech.split(',')[0]),
    ]
    if 'alias' in m:
        cards.append(stat_card('해상도', roman(m['alias']['resolution']), '높을수록 효과가 덜 섞임'))
    if pw['power'] is not None:
        cards.append(stat_card(f'검출력 (σ의 {effect:g}배)', f"{pw['power'] * 100:.0f}%", f"80% 검출 최소효과 σ×{pw['mde']:.2f}",
                               '#15803d' if pw['power'] >= 0.8 else '#b45309'))
    else:
        cards.append(stat_card('검출력', '계산 불가', '오차 자유도 부족 → 반복/중심점 추가 권장', '#b45309'))
    summary = html.Div(cards, style={'display': 'flex', 'gap': '10px', 'flexWrap': 'wrap', 'marginBottom': '6px'})

    warns = list(m['warnings'])
    if over:
        warns.append(f"총 {m['n_runs']}회로 입력하신 한도({int(budget)}회)를 초과합니다. 반복·중심점을 줄이거나 설계를 바꿔 보세요.")
    if pw['power'] is not None and pw['power'] < 0.8:
        warns.append('검출력이 80% 미만입니다. 반복 횟수를 늘리면 작은 효과도 안정적으로 찾을 수 있습니다.')
    if 'alias' in m and m['alias']['alias_groups']:
        letters = ', '.join(f'{FACTOR_LETTERS[i]}={f.label}' for i, f in enumerate(factors))
        groups = ' / '.join('+'.join(g) for g in m['alias']['alias_groups'][:10])
        warns.append(f'교락(섞이는 효과) — {groups}  [{letters}]')
    warn_box = html.Div([html.Div('⚠️ ' + w, style={'marginBottom': '4px'}) for w in warns],
                        style={'backgroundColor': '#fffbeb', 'border': '1px solid #fcd34d', 'padding': '10px 14px', 'borderRadius': '10px',
                               'fontSize': '13px', 'color': '#92400e', 'marginBottom': '12px'}) if warns else None

    show = res.table.drop(columns=['작업지시'])
    table = dash_table.DataTable(
        data=show.to_dict('records'), columns=[{'name': c, 'id': c} for c in show.columns], page_size=12,
        style_table={'overflowX': 'auto'}, style_cell={'fontSize': '12.5px', 'padding': '6px 10px', 'textAlign': 'center'},
        style_header={'fontWeight': 'bold', 'backgroundColor': '#e2e8f0'})

    csv_text = res.table.to_csv(index=False)
    payload = {'csv': csv_text, 'md': md, 'name': re.sub(r'[^0-9A-Za-z가-힣_-]+', '_', (project or 'doe').strip()) or 'doe',
               'table': res.table.to_json(orient='split', force_ascii=False)}
    return payload, summary, warn_box, table, _figure(res, theme=theme), md


# ---------------------------------------------------------------------
# 콜백: 다운로드
# ---------------------------------------------------------------------
@dash.callback(Output('dd-dl-csv', 'data'), Input('dd-dl-csv-btn', 'n_clicks'), State('dd-result', 'data'), prevent_initial_call=True)
def dl_csv(n, data):
    if not n or not data:
        return no_update
    return dict(content='\ufeff' + data['csv'], filename=f"doe_design_{data['name']}.csv", type='text/csv;charset=utf-8')


@dash.callback(Output('dd-dl-md', 'data'), Input('dd-dl-md-btn', 'n_clicks'), State('dd-result', 'data'), prevent_initial_call=True)
def dl_md(n, data):
    if not n or not data:
        return no_update
    return dict(content=data['md'], filename=f"doe_procedure_{data['name']}.md", type='text/markdown;charset=utf-8')


@dash.callback(Output('dd-dl-xlsx', 'data'), Input('dd-dl-xlsx-btn', 'n_clicks'), State('dd-result', 'data'), prevent_initial_call=True)
def dl_xlsx(n, data):
    if not n or not data:
        return no_update
    import pandas as pd
    table = pd.read_json(io.StringIO(data['table']), orient='split')
    table = table.replace({np.nan: ''})
    doc = pd.DataFrame({'실험 진행 단계 설명서': data['md'].split('\n')})

    def write(buf):
        with pd.ExcelWriter(buf, engine='openpyxl') as xw:
            table.to_excel(xw, sheet_name='실험계획표', index=False)
            doc.to_excel(xw, sheet_name='절차설명서', index=False)
            xw.sheets['절차설명서'].column_dimensions['A'].width = 140
            for col in xw.sheets['실험계획표'].columns:
                xw.sheets['실험계획표'].column_dimensions[col[0].column_letter].width = 18
    return dcc.send_bytes(write, f"doe_design_{data['name']}.xlsx")


# ---------------------------------------------------------------------
# 콜백: AutoML 핵심 인자 핸드오프 수신
# ---------------------------------------------------------------------
@dash.callback(
    Output('dd-k', 'value'),
    Output('dd-goal', 'value'),
    Output('dd-y-name', 'value'),
    Output('dd-y-unit', 'value'),
    Output({'type': 'dd-f-name', 'index': ALL}, 'value'),
    Output({'type': 'dd-f-unit', 'index': ALL}, 'value'),
    Output({'type': 'dd-f-low', 'index': ALL}, 'value'),
    Output({'type': 'dd-f-high', 'index': ALL}, 'value'),
    Output('dd-handoff-banner', 'children'),
    Output('dd-step', 'data', allow_duplicate=True),
    Input('app-handoff-store', 'data'),
    State({'type': 'dd-f-name', 'index': ALL}, 'value'),
    State({'type': 'dd-f-unit', 'index': ALL}, 'value'),
    State({'type': 'dd-f-low', 'index': ALL}, 'value'),
    State({'type': 'dd-f-high', 'index': ALL}, 'value'),
    prevent_initial_call='initial_duplicate',
)
def receive_handoff(data, names, units, lows, highs):
    if not data or not data.get('factors'):
        raise dash.exceptions.PreventUpdate
    fl = data['factors'][:MAX_K]
    k = min(MAX_K, max(2, len(fl)))
    names, units, lows, highs = list(names), list(units), list(lows), list(highs)
    for i, f in enumerate(fl):
        names[i] = f.get('name', f'인자{i + 1}')
        units[i] = str(f.get('unit', '') or '')
        lows[i] = float(f.get('low', 0.0))
        highs[i] = float(f.get('high', 1.0))
    goal = 'optimize' if data.get('recommended_design') == 'rsm_ccd' and k <= 6 else ('effects' if k <= 4 else 'screening')
    y_unit = str(data.get('target_unit', '') or '')
    banner = html.Div(f"🤖 AutoML 핵심 인자 {k}개({', '.join(names[:k])})가 자동 입력되었습니다. 인자 범위와 단위를 확인하며 진행하세요.",
                      style={'backgroundColor': '#ecfdf5', 'border': '1px solid #6ee7b7', 'padding': '10px 14px', 'borderRadius': '10px',
                             'marginBottom': '12px', 'fontWeight': 'bold', 'color': '#065f46'})
    return k, goal, data.get('target_name', '반응치Y'), y_unit, names, units, lows, highs, banner, 4


@dash.callback(
    Output('app-handoff-store', 'data', allow_duplicate=True),
    Input('dd-handoff-banner', 'children'),
    prevent_initial_call=True,
)
def clear_handoff(_banner):
    """핸드오프 데이터를 한 번 반영한 뒤 비워서, 다음 방문 때 다시 덮어쓰지 않게 합니다."""
    return {}
