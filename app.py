# uv 가상환경(.venv) 기반 실행: .venv\Scripts\python.exe app.py
import socket
from dash import Dash, html, dcc, page_container, Input, Output, State, ALL, ctx, no_update
import dash_bootstrap_components as dbc

app = Dash(
    __name__,
    use_pages=True,
    suppress_callback_exceptions=True,
    external_stylesheets=[dbc.themes.BOOTSTRAP],
    external_scripts=['/assets/01_config.js', 'https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js']
)

# --- 카테고리별로 깔끔하게 정리된 내비게이션 메뉴 정의 ---
NAV_GROUPS = [
    ("시작하기", [
        ("/", "🧭", "분석 도구 선택"),
    ]),
    ("평균 차이 검정", [
        ("/1-one-sample-t-test", "🎯", "1-Sample t 검정"),
        ("/2-two-samples-t-test", "👬", "2-Sample t 검정"),
        ("/3-paired-samples-t-test", "🔄", "Paired t 검정"),
        ("/anova", "📊", "일원 분산분석 (ANOVA)"),
    ]),
    ("동등성 검정 (TOST)", [
        ("/1-4-one-sample-equivalence-test", "🎯", "1-Sample 동등성 검정"),
        ("/2-2-two-samples-equivalence-test", "🤝", "2-Sample 동등성 검정"),
    ]),
    ("분포 · 산포 · 비율 검정", [
        ("/variance-test", "📐", "분산(산포) 비교 검정"),
        ("/proportion-test", "🧮", "불량률(비율)·카이제곱"),
        ("/4-two-samples-ks-test", "〰️", "2-Sample KS 검정"),
        ("/1-3-outlier-test", "🚨", "이상점 검정 (Grubbs)"),
    ]),
    ("공정 · 측정 품질 (SPC/MSA)", [
        ("/spc", "📉", "SPC 관리도 (I-MR/Xbar)"),
        ("/7-capability-analysis", "🏭", "공정능력 분석 (Cpk)"),
        ("/msa", "📏", "측정 시스템 (Gage R&R)"),
    ]),
    ("관계 · 실험 최적화", [
        ("/regression", "📈", "상관 · 회귀 분석"),
        ("/doe", "🧪", "실험 계획법 (DOE)"),
    ]),
]

ALL_NAV_PATHS = [path for _, items in NAV_GROUPS for path, _, _ in items]


def build_sidebar():
    """카테고리별 내비게이션과 라이트/다크 테마 스위치가 포함된 사이드바를 생성합니다."""
    group_elements = []
    for group_title, items in NAV_GROUPS:
        links = []
        for path, icon, label in items:
            links.append(
                dcc.Link(
                    [
                        html.Span(icon, className="app-nav-icon"),
                        html.Span(label, className="app-nav-label"),
                    ],
                    href=path,
                    id={'type': 'app-nav-link', 'path': path},
                    className="app-nav-link"
                )
            )
        group_elements.append(
            html.Div([
                html.Div(group_title, className="app-nav-group-title"),
                html.Div(links, className="app-nav-group-list"),
            ], className="app-nav-group")
        )

    return html.Aside([
        # 상단 브랜드 영역
        html.Div([
            html.Div([
                html.Span("📊", className="app-brand-logo"),
                html.Div([
                    html.Div("Open Minitab", className="app-brand-title"),
                    html.Div("통계 분석 워크스페이스", className="app-brand-sub"),
                ])
            ], className="app-brand-row"),

            # 사용자 테마(라이트 / 다크 모드) 선택 스위치
            html.Div([
                html.Button(
                    "☀️ 라이트",
                    id={'type': 'app-theme-btn', 'mode': 'light'},
                    n_clicks=0,
                    className="app-theme-btn active",
                    title="밝은 화면 모드로 전환"
                ),
                html.Button(
                    "🌙 다크",
                    id={'type': 'app-theme-btn', 'mode': 'dark'},
                    n_clicks=0,
                    className="app-theme-btn",
                    title="어두운 화면 모드로 전환"
                ),
            ], className="app-theme-switch"),
        ], className="app-sidebar-header"),

        # 카테고리별 메뉴 목록
        html.Nav(group_elements, className="app-nav-container"),
    ], className="app-sidebar")


app.layout = html.Div([
    dcc.Location(id='app-url', refresh=False),
    dcc.Store(id='app-theme-store', data='light', storage_type='local'),
    build_sidebar(),
    html.Main(page_container, className="app-content"),
], id='app-root', className="app-root theme-light")


# --- 콜백 1: 현재 URL 경로에 맞춰 내비게이션 활성 항목 표시 ---
@app.callback(
    Output({'type': 'app-nav-link', 'path': ALL}, 'className'),
    Input('app-url', 'pathname')
)
def update_active_nav(pathname):
    current = pathname or "/"
    return [
        "app-nav-link active" if path == current else "app-nav-link"
        for path in ALL_NAV_PATHS
    ]


# --- 콜백 2: 라이트 / 다크 모드 선택 및 적용 ---
@app.callback(
    Output('app-theme-store', 'data'),
    Input({'type': 'app-theme-btn', 'mode': ALL}, 'n_clicks'),
    State('app-theme-store', 'data'),
    prevent_initial_call=True
)
def change_theme(_clicks, current_theme):
    trig = ctx.triggered_id
    if not trig or not ctx.triggered or not ctx.triggered[0]['value']:
        return no_update
    return trig['mode']


@app.callback(
    Output('app-root', 'className'),
    Output({'type': 'app-theme-btn', 'mode': ALL}, 'className'),
    Input('app-theme-store', 'data')
)
def apply_theme(theme):
    mode = 'dark' if theme == 'dark' else 'light'
    root_cls = f"app-root theme-{mode}"
    btn_classes = [
        "app-theme-btn active" if m == mode else "app-theme-btn"
        for m in ['light', 'dark']
    ]
    return root_cls, btn_classes


def get_port():
    """사용 가능한 로컬 포트를 자동으로 탐색합니다."""
    for port in range(8050, 8550):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(('localhost', port)) != 0:
                return port


if __name__ == '__main__':
    app.run(debug=True, port=get_port())
