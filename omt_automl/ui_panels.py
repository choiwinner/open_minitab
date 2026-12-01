# -*- coding: utf-8 -*-
"""
AutoML 9단계 위저드 UI 패널 및 공용 위젯 모듈 (omt_automl/ui_panels.py)

pages/20_AutoML_Workflow.py의 비대화를 해소하기 위해
1~9단계 레이아웃 패널과 공통 UI 헬퍼를 분리했습니다.
"""

from typing import Any, Dict, List, Optional
import pandas as pd
from dash import dash_table, dcc, html
import dash_bootstrap_components as dbc

from sample_data.automl_samples import SAMPLE_CATALOG


TOTAL_STEPS = 9
STEP_META = [
    (1, "데이터 불러오기", "📁"),
    (2, "전체 데이터 요약", "📋"),
    (3, "데이터 살펴보기", "🔎"),
    (4, "목표 정하기", "🎯"),
    (5, "전처리·나누기", "⚙️"),
    (6, "AI 학습하기", "🤖"),
    (7, "모델 선택·조정", "🏆"),
    (8, "성능 자세히 보기", "📈"),
    (9, "결과 활용·내보내기", "🚀"),
]

EASY_MODEL_CHOICES: List[Dict[str, str]] = [
    {"label": "LightGBM — 빠르고 정확해 가장 많이 쓰이는 모델 (추천)", "value": "GBM"},
    {"label": "XGBoost — 복잡한 규칙을 꼼꼼하게 잘 잡는 모델", "value": "XGB"},
    {"label": "CatBoost — 문자(범주) 열이 많을 때 특히 강한 모델", "value": "CAT"},
    {"label": "RandomForest — 데이터 튀는 값(노이즈)에 흔들리지 않는 안정형", "value": "RF"},
    {"label": "ExtraTrees — 여러 각도로 쪼개서 오차를 줄이는 트리 모델", "value": "XT"},
    {"label": "LinearModel — 가장 단순하고 빠른 직선 기준선 모델", "value": "LR"},
    {"label": "신경망 (Tabular ResNet/MLP + 범주 임베딩) — 비선형 곡선·고범주 심층 학습", "value": "NN_TORCH"},
    {"label": "이웃 비교 (KNN) — 비슷한 과거 사례를 찾아 예측", "value": "KNN"},
]

METRIC_OPTIONS: List[Dict[str, str]] = [
    {"label": "평균 오차 크기 (RMSE · 숫자 예측 기본)", "value": "root_mean_squared_error"},
    {"label": "평균 절대 오차 (MAE · 튀는 값 영향 줄임)", "value": "mean_absolute_error"},
    {"label": "설명력 점수 (R² · 1에 가까울수록 좋음)", "value": "r2"},
    {"label": "구별 능력 (ROC AUC · 둘 중 하나 분류 기본)", "value": "roc_auc"},
    {"label": "불량 탐지 집중 (PR AUC · 불균형 데이터 추천)", "value": "average_precision"},
    {"label": "정밀·재현 균형 (F1 점수)", "value": "f1"},
    {"label": "종류별 평균 균형 (F1 Macro · 여러 종류 분류)", "value": "f1_macro"},
    {"label": "전체 맞힌 비율 (Accuracy · 다중 분류 기본)", "value": "accuracy"},
]


def step_header(step_num: int, title: str, desc: str) -> html.Div:
    return html.Div([
        html.Div([
            dbc.Badge(f"{step_num}단계 / {TOTAL_STEPS}단계", color="primary", className="me-2 px-2 py-1"),
            html.Span(title, style={"fontSize": "1.22rem", "fontWeight": "800"}),
        ], className="mb-1"),
        html.P(desc, className="text-muted mb-3", style={"fontSize": "0.92rem"}),
    ])


def chart_guide(text: str) -> html.Div:
    return html.Div([html.B("📖 보는 법: "), html.Span(text)], className="automl-chart-guide")


def choice_card(icon: str, title: str, desc: str) -> html.Span:
    return html.Span([
        html.Span(f"{icon} {title}", style={"fontWeight": "800", "fontSize": "0.96rem"}),
        html.Div(desc, className="text-muted", style={"fontSize": "0.84rem", "marginLeft": "24px", "marginTop": "2px"}),
    ])


def kpi_box(title: str, value: str, sub: str = "") -> html.Div:
    return html.Div(
        className="automl-kpi-box",
        children=[
            html.Div(title, className="automl-kpi-title"),
            html.Div(value, className="automl-kpi-value"),
            html.Small(sub, className="text-muted") if sub else html.Div(),
        ],
    )


def make_datatable(
    df_in: pd.DataFrame,
    page_size: int = 8,
    sortable: bool = False,
    filterable: bool = False,
    style_data_conditional: Optional[List[Dict[str, Any]]] = None,
    columns_spec: Optional[List[Dict[str, str]]] = None,
) -> dash_table.DataTable:
    kwargs: Dict[str, Any] = {
        "data": df_in.to_dict("records"),
        "columns": columns_spec if columns_spec is not None else [{"name": str(c), "id": str(c)} for c in df_in.columns],
        "page_size": page_size,
        "style_table": {"overflowX": "auto"},
        "style_cell": {"textAlign": "center", "padding": "6px 10px", "fontSize": "12.5px"},
        "style_header": {"fontWeight": "bold"},
    }
    if sortable:
        kwargs["sort_action"] = "native"
    if filterable:
        kwargs["filter_action"] = "native"
    if style_data_conditional:
        kwargs["style_data_conditional"] = style_data_conditional
    return dash_table.DataTable(**kwargs)


def _build_ols_summary_guide_section() -> html.Details:
    """statsmodels OLS summary() 원문의 전체 항목 의미·관리 기준 수치·이탈 시 조치를 표로 제공합니다."""
    def _make_guide_table(title: str, rows: List[tuple]) -> html.Div:
        header = html.Thead(
            html.Tr([
                html.Th("항목명", style={"width": "18%"}),
                html.Th("쉬운 의미", style={"width": "22%"}),
                html.Th("일반 관리 기준 (권장 수치)", style={"width": "30%"}),
                html.Th("기준 이탈 시 해석 · 조치", style={"width": "30%"}),
            ])
        )
        body = html.Tbody([
            html.Tr([
                html.Td(html.Code(r[0], className="fw-bold")),
                html.Td(r[1]),
                html.Td(r[2], className="fw-semibold"),
                html.Td(r[3]),
            ])
            for r in rows
        ])
        return html.Div(
            className="mb-3",
            children=[
                html.Div(title, className="fw-bold small mb-1 text-primary"),
                dbc.Table(
                    [header, body],
                    bordered=True,
                    hover=True,
                    size="sm",
                    responsive=True,
                    className="mb-0",
                    style={"fontSize": "12px"},
                ),
            ],
        )

    sec1_rows = [
        ("Dep. Variable", "종속 변수 (목표 Y)", "분석 대상 확인용", "예측하려는 목표 열이 맞는지 확인"),
        ("Model / Method", "회귀 모형 / 추정 방식", "OLS / Least Squares", "잔차 제곱합 최소화 기반 다중 선형회귀"),
        ("Date / Time", "분석 실행 일시", "실행 시점 기록용", "최신 전처리 설정 반영 시각 확인"),
        ("Covariance Type", "공분산(표준오차) 추정 방식", "기본 nonrobust (등분산 가정)", "잔차 분산이 구간마다 크게 달라지면(나팔 모양) 해석 주의"),
        ("No. Observations", "학습 관측치 수 (n)", "독립 변수(k)당 최소 10~15행 이상 (n/k ≥ 10, 권장 ≥ 20)", "n/k < 10이면 과적합 위험 → 불필요한 변수 축소 필요"),
        ("Df Model", "모형 자유도 (k, 변수 수)", "관측치 대비 과도하지 않을 것 (k ≤ n / 10)", "One-Hot으로 k가 너무 커지면 Target 인코딩 검토"),
        ("Df Residuals", "잔차 자유도 (n - k - 1)", "권장 ≥ 30 (최소 ≥ 15)", "30 미만이면 검정력 저하, 15 미만이면 t·F 검정 신뢰도 급감"),
        ("R-squared", "결정계수 (R², 설명력)", "우수 ≥ 0.80 · 양호 0.60~0.80 · 보통 0.30~0.60 · 낮음 < 0.30", "< 0.30이면 선형 설명 한계 → 파생 변수 또는 6단계 비선형 모델 권장"),
        ("Adj. R-squared", "수정 결정계수 (변수 수 보정)", "R² - Adj.R² ≤ 0.03~0.05 이내 유지", "차이가 0.05 초과하면 불필요한 변수 과다 → p > 0.05 변수 제거"),
        ("F-statistic", "전체 모형 F-통계량", "클수록 우수 (자유도 충분 시 통상 ≥ 4~10 이상, Prob(F)와 병행)", "값이 1에 가까우면 독립 변수 전체가 Y를 거의 설명하지 못함"),
        ("Prob (F-statistic)", "전체 모형 F 검정 p-value", "매우 유의 < 0.01 · 유의 < 0.05 (관리 기준 < 0.05)", "≥ 0.05이면 회귀식 전체가 통계적으로 무의미 → 변수 재선정 필요"),
        ("Log-Likelihood", "로그 우도 (데이터 적합도)", "상대 비교 — 동일 데이터에서 클수록(0에 가까울수록) 우수", "단독 절대 기준 없음 (변수 조정 전/후 비교 지표)"),
        ("AIC", "Akaike 정보 기준", "상대 비교 — 작을수록 우수 (ΔAIC < 2 미미 / 4~7 뚜렷 / ≥ 10 압도적)", "변수 제거 후 AIC가 2 이상 감소하면 제거가 확실히 유리"),
        ("BIC", "Bayesian 정보 기준", "상대 비교 — 작을수록 우수 (ΔBIC < 2 미미 / 2~6 유의 / > 10 매우 강함)", "AIC보다 변수 수 패널티가 커서 간결한 모델 선택에 유리"),
    ]
    sec2_rows = [
        ("const", "절편 (Intercept)", "모든 입력이 0일 때 예측되는 Y 기준값", "전처리 스케일링 적용 시 평균 부근 Y값과 비슷한지 참고"),
        ("coef", "회귀 계수 (영향 크기·방향)", "도메인 상식과 부호(+/-) 일치, 비정상 폭증(> 10⁵) 없을 것", "부호가 현장 상식과 반대이거나 극단적으로 크면 다중공선성(VIF) 점검"),
        ("std err", "표준오차 (SE, 계수 흔들림)", "std err < |coef| / 2 (계수 크기의 50% 미만 권장)", "std err ≥ |coef|이면 추정 불확실성이 너무 커서 신뢰 곤란"),
        ("t", "t-통계량 (coef / std err)", "매우 유의 |t| ≥ 2.58 · 유의 |t| ≥ 1.96 (약 2.0 이상)", "|t| < 1.96이면 통계적으로 유의하지 않음 (p > 0.05)"),
        ("P>|t|", "개별 변수 p-value", "매우 유의 < 0.01 · 유의 < 0.05 · 경계 0.05~0.10", "> 0.05(특히 > 0.10)이면 통계적으로 유의하지 않으므로 제거 추천"),
        ("[0.025 / 0.975]", "95% 신뢰구간 (하한·상한)", "구간에 0 미포함 (하한·상한 부호 동일) · 폭이 좁을수록 안정", "구간에 0 포함(하한 음수·상한 양수) 시 p > 0.05 → 제거 검토"),
    ]
    sec3_rows = [
        ("Omnibus", "잔차 정규성 옴니버스 통계량", "< 5.99 (0에 가까울수록 정규분포에 근접)", "≥ 5.99이면 Prob(Omnibus) < 0.05로 정규성 이탈 신호"),
        ("Prob(Omnibus)", "Omnibus 검정 p-value", "양호 ≥ 0.05 (잔차가 정규분포를 따름)", "< 0.05이면 이상치·비선형성 점검 (단 n ≥ 200 대용량은 Skew/Kurtosis와 함께 판단)"),
        ("Skew", "잔차 왜도 (좌우 치우침)", "양호 |Skew| ≤ 0.5 · 주의 0.5~1.0 · 위험 > 1.0", "|Skew| > 1.0이면 한쪽 꼬리 쏠림 → 이상치 제거 또는 Y log1p 변환 검토"),
        ("Kurtosis", "잔차 첨도 (정규분포 기준 3.0)", "양호 2.0~4.0 (3.0 ± 1.0) · 주의 4.0~7.0 · 위험 > 7.0", "> 4.0(특히 > 7.0)이면 극단 이상치(Outlier) 존재 → 상위 오차 행 점검"),
        ("Durbin-Watson", "더빈-왓슨 자기상관 (0~4)", "이상적 1.8~2.2 · 양호 1.5~2.5 (완벽 독립 = 2.0)", "< 1.5(양의 자기상관: 시계열 추세 미반영 → 시간 분할 검토) / > 2.5(음의 자기상관)"),
        ("Jarque-Bera (JB)", "자크-베라 정규성 통계량", "< 5.99 (0에 가까울수록 정규분포에 근접)", "≥ 5.99이면 Prob(JB) < 0.05 (잔차 왜도·첨도 이탈)"),
        ("Prob(JB)", "JB 검정 p-value", "양호 ≥ 0.05 (잔차 정규성 가정 충족)", "< 0.05이면 이상치·Y 변환 확인 또는 6단계 트리/신경망 비선형 모델 비교"),
        ("Cond. No.", "조건수 (다중공선성 지수)", "양호 < 30 · 경미 30~100 · 주의 100~1,000 · 위험 > 1,000", "> 1,000이면 강한 다중공선성 → ① VIF 중복 변수 제거, 스케일링 또는 Ridge 권장"),
        ("Notes [1], [2]", "하단 주의 메모", "[1]만 표시되면 정상 · [2] 미출력 권장", "[2](강한 다중공선성/수치 문제 경고)가 뜨면 ① VIF 제거 및 스케일링 필수 점검"),
    ]
    return html.Details(
        id="automl-ols-guide-details",
        className="mt-2",
        children=[
            html.Summary(
                "📖 statsmodels OLS summary() 전체 항목 의미 & 일반 관리 기준 수치 가이드 펼쳐보기",
                className="small fw-bold text-success",
                style={"cursor": "pointer"},
            ),
            html.Div(
                className="p-2 rounded border mt-1",
                style={"backgroundColor": "var(--app-surface-sub, rgba(148,163,184,0.06))"},
                children=[
                    _make_guide_table("① 상단 표 — 모형 전체 요약 (적합도 · 자유도 · 정보 기준)", sec1_rows),
                    _make_guide_table("② 중단 표 — 독립 변수별 회귀 계수 및 유의성 검정", sec2_rows),
                    _make_guide_table("③ 하단 표 — 잔차 가정 진단 및 다중공선성 · Notes", sec3_rows),
                ],
            ),
        ],
    )


def metric_kr_name(key: str) -> str:
    return {
        "RMSE": "평균 오차 크기 (RMSE, 낮을수록 좋음)",
        "MAE": "평균 절대 오차 (MAE, 낮을수록 좋음)",
        "R2": "설명력 (R², 1에 가까울수록 좋음)",
        "MAPE(%)": "평균 오차 비율 (MAPE %, 낮을수록 좋음)",
        "ROC_AUC": "구별 능력 (ROC AUC, 1에 가까울수록 좋음)",
        "PR_AUC": "정밀·재현 면적 (PR AUC, 1에 가까울수록 좋음)",
        "F1_Score": "균형 점수 (F1, 높을수록 좋음)",
        "Accuracy": "전체 맞힌 비율 (정확도, 높을수록 좋음)",
        "F1_Macro": "종류별 평균 점수 (F1 Macro, 높을수록 좋음)",
    }.get(key, key)


def build_panel_step1() -> html.Div:
    return html.Div([
        step_header(1, "어떤 데이터로 AI 모델을 만들까요?", "내장 샘플 데이터로 바로 체험하거나, 가지고 계신 CSV·엑셀 파일을 올려 주세요."),
        dcc.RadioItems(
            id="automl-source-mode",
            value="sample",
            labelClassName="automl-choice-inline",
            options=[
                {"label": "📦 내장 샘플 데이터 쓰기", "value": "sample"},
                {"label": "📁 내 PC 파일 올리기 (CSV / Excel)", "value": "upload"},
                {"label": "📋 엑셀에서 복사해 붙여넣기", "value": "paste"},
            ],
            className="mb-3",
        ),
        html.Div(
            id="automl-source-sample-box",
            className="automl-subcard",
            children=[
                dbc.Label("원하는 현장 샘플 데이터를 고르세요 (고르면 바로 불러옵니다)", className="fw-bold mb-1"),
                dbc.InputGroup([
                    dcc.Dropdown(
                        id="automl-sample-select",
                        options=[{"label": v["name"], "value": k} for k, v in SAMPLE_CATALOG.items()],
                        value="semi_thickness_reg",
                        clearable=False,
                        style={"flex": "1"},
                    ),
                    dbc.Button("다시 불러오기", id="automl-btn-load-sample", color="primary"),
                ]),
                html.Small(id="automl-sample-desc", className="text-muted d-block mt-2"),
            ],
        ),
        html.Div(
            id="automl-source-upload-box",
            className="automl-subcard",
            style={"display": "none"},
            children=[
                dbc.Label("CSV 또는 Excel(.xlsx) 파일을 올려주세요", className="fw-bold mb-2"),
                dcc.Upload(
                    id="automl-upload-data",
                    children=html.Div(["여기로 파일을 끌어다 놓거나 ", html.B("클릭해서 파일 고르기", className="text-primary")]),
                    style={
                        "width": "100%", "padding": "24px 12px", "borderWidth": "2px",
                        "borderStyle": "dashed", "borderRadius": "10px", "textAlign": "center", "cursor": "pointer",
                    },
                    multiple=False,
                ),
            ],
        ),
        html.Div(
            id="automl-source-paste-box",
            className="automl-subcard",
            style={"display": "none"},
            children=[
                dbc.Label("엑셀에서 첫 줄(항목 이름) 포함해서 복사(Ctrl+C)한 뒤 아래에 붙여넣고 적용을 누르세요", className="fw-bold mb-2"),
                dbc.Textarea(id="automl-paste-textarea", rows=5, placeholder="온도\t압력\t수율\n180\t3.0\t95.2\n..."),
                dbc.Button("붙여넣은 표 적용하기", id="automl-btn-apply-paste", color="primary", size="sm", className="mt-2"),
            ],
        ),
        html.Div(id="automl-data-status-msg", className="my-2"),
        html.Div(id="automl-step1-kpi", className="my-3"),
        dcc.Graph(id="automl-step1-missing-graph", config={"displaylogo": False, "responsive": True}),
        chart_guide("초록색은 빈칸이 전혀 없는 깨끗한 항목이고, 주황/빨간색은 빈칸이 있는 항목입니다. 빈칸이 너무 많은 항목은 5단계에서 뺄 수 있습니다."),
        html.Details(
            open=True,
            className="mb-3",
            children=[
                html.Summary("📋 불러온 데이터 미리보기 (앞 10줄)", className="fw-bold mb-2", style={"cursor": "pointer"}),
                html.Div(id="automl-step1-preview-table"),
            ],
        ),
        html.Details(
            open=False,
            className="automl-subcard",
            children=[
                html.Summary("📝 (선택 사항) 데이터 설명 · 컬럼 사전 입력 — 비워두어도 그대로 진행됩니다", className="fw-bold", style={"cursor": "pointer"}),
                html.Small(
                    "공정 배경이나 컬럼의 물리적 의미·단위를 적어두면 5단계 AI 피처 엔지니어링과 9단계 AI 심층 분석 리포트의 전문성이 크게 높아집니다. (외부 AI 호출 시에도 원본 데이터 행은 전송되지 않으며, 여기에 입력한 설명과 집계 통계만 전송됩니다.)",
                    className="text-muted d-block mt-2 mb-2",
                ),
                dbc.Label("전체 데이터 / 공정 설명 (선택)", className="small fw-bold mb-1"),
                dbc.Textarea(
                    id="automl-meta-dataset-desc",
                    rows=2,
                    placeholder="예: 보스턴 지역 주택 가격(CMEDV) 예측 데이터 또는 반도체 PECVD 증착 공정 박막 두께 품질 데이터",
                    className="mb-3",
                ),
                dbc.Row(
                    className="g-2 align-items-end mb-2",
                    children=[
                        dbc.Col(md=4, children=[
                            dbc.Label("컬럼 설명 초안 자동 작성 엔진 (선택)", className="small fw-bold mb-1"),
                            dcc.Dropdown(
                                id="automl-meta-draft-mode",
                                options=[
                                    {"label": "📐 오프라인 규칙 초안 (API 불필요)", "value": "off"},
                                    {"label": "✨ Google Gemini API", "value": "gemini"},
                                    {"label": "🏢 사내 LLM", "value": "internal"},
                                ],
                                value="off",
                                clearable=False,
                            ),
                        ]),
                        dbc.Col(md=4, children=[
                            dbc.Label("API Key (환경변수/설정파일 사용 시 비움)", className="small fw-bold mb-1"),
                            dbc.Input(id="automl-meta-draft-key", type="password", placeholder="선택 입력", size="sm"),
                        ]),
                        dbc.Col(md=4, children=[
                            dbc.Button("🤖 컬럼 설명 초안 채우기", id="automl-btn-draft-meta", color="secondary", outline=True, size="sm", className="w-100 fw-bold"),
                        ]),
                    ],
                ),
                html.Div(id="automl-meta-draft-msg", className="small mb-2"),
                dbc.Label("컬럼별 의미 · 단위 사전 (셀을 클릭해 직접 입력·수정 가능)", className="small fw-bold mb-1"),
                dash_table.DataTable(
                    id="automl-meta-col-table",
                    columns=[
                        {"name": "컬럼명", "id": "column", "editable": False},
                        {"name": "타입", "id": "dtype", "editable": False},
                        {"name": "설명 (물리적·업무적 의미)", "id": "desc", "editable": True},
                        {"name": "단위", "id": "unit", "editable": True},
                    ],
                    data=[],
                    editable=True,
                    page_size=12,
                    style_table={"overflowX": "auto"},
                    style_header={
                        "backgroundColor": "var(--app-surface-sub, #f1f5f9)",
                        "color": "var(--app-text, #0f172a)",
                        "fontWeight": "700",
                        "fontSize": "12px",
                    },
                    style_cell={
                        "backgroundColor": "var(--app-surface, #ffffff)",
                        "color": "var(--app-text, #0f172a)",
                        "fontSize": "12px",
                        "padding": "6px 8px",
                        "textAlign": "left",
                        "border": "1px solid var(--app-border, #e2e8f0)",
                        "maxWidth": "340px",
                        "whiteSpace": "normal",
                    },
                ),
            ],
        ),
    ])


def build_panel_step_overview() -> html.Div:
    """2단계: 전체 데이터 요약 (df.info, df.isnull().sum, df.describe, 결측 패턴·중복·상수열·0값 비율)."""
    return html.Div([
        step_header(
            2,
            "전체 데이터를 한눈에 점검해 볼까요?",
            "각 항목을 개별로 살펴보기 전에 전체 데이터의 자료형(df.info), 결측치(df.isnull().sum), 전체 기술통계량(df.describe), 결측 패턴 및 중복·상수열·0값 비율을 한꺼번에 확인합니다.",
        ),
        # 전체 데이터 핵심 KPI 6종
        html.Div(id="automl-overview-kpi", className="mb-3"),
        # 자동 품질 점검 알림 (고결측 · 중복행 · 상수열 · 0값 과다 등)
        html.Div(id="automl-overview-alerts", className="mb-3"),

        # 1) df.info() + df.isnull().sum() 통합 컬럼 요약표
        html.Div(
            className="automl-subcard mb-3",
            children=[
                html.H6("🧬 1) 전체 컬럼 구조 · 자료형(Dtype) · 결측치 종합표 (df.info + df.isnull().sum)", className="fw-bold mb-1"),
                html.Small(
                    "열 머리글을 클릭해 결측 수·결측률·고유값 수·0값 비율 순으로 정렬하거나, 필터 입력창에서 컬럼명을 바로 검색할 수 있습니다.",
                    className="text-muted d-block mb-2",
                ),
                html.Div(id="automl-overview-info-table"),
                html.Details(
                    className="mt-2",
                    children=[
                        html.Summary("💻 원본 pandas df.info() 출력 텍스트 펼쳐보기", className="small fw-bold text-primary", style={"cursor": "pointer"}),
                        html.Pre(id="automl-overview-df-info-raw", className="automl-code-pre"),
                    ],
                ),
            ],
        ),

        # 2) df.describe() 전체 기술통계량 (수치형 + 문자/범주형)
        html.Div(
            className="automl-subcard mb-3",
            children=[
                dbc.Row(
                    align="center",
                    className="g-2 mb-2",
                    children=[
                        dbc.Col(
                            md=6,
                            children=[
                                html.H6("📊 2) 전체 기술통계량 한꺼번에 보기 (df.describe)", className="fw-bold mb-0"),
                                html.Small("수치형 전체 통계(count · mean · std · min · 25% · 50% · 75% · max · 0값)와 문자/범주형 통계를 함께 제공합니다.", className="text-muted"),
                            ],
                        ),
                        dbc.Col(
                            md=6,
                            className="text-md-end",
                            children=dcc.RadioItems(
                                id="automl-overview-describe-layout",
                                value="rows",
                                labelClassName="automl-choice-inline",
                                options=[
                                    {"label": "행=컬럼 (정렬·검색 추천)", "value": "rows"},
                                    {"label": "열=컬럼 (pandas describe 원형)", "value": "pandas"},
                                ],
                            ),
                        ),
                    ],
                ),
                html.Div("📈 수치형 컬럼 전체 기술통계량", className="small fw-bold mb-1"),
                html.Div(id="automl-overview-num-describe-table", className="mb-3"),
                html.Hr(className="my-3"),
                html.Div("🏷️ 문자 · 범주 · 날짜형 컬럼 전체 기술통계량 (count · unique · top · freq)", className="small fw-bold mb-1"),
                html.Div(id="automl-overview-cat-describe-table"),
            ],
        ),

        # 3) 결측치 패턴 시각화 (df.isnull().sum 막대 + 행 위치별 매트릭스)
        html.Div(
            className="automl-subcard mb-3",
            children=[
                html.H6("🧩 3) 전체 결측치 현황 및 발생 패턴 시각화", className="fw-bold mb-2"),
                dcc.Graph(id="automl-overview-missing-pattern-graph", config={"displaylogo": False, "responsive": True}),
                chart_guide(
                    "왼쪽은 컬럼별 결측 개수와 비율(df.isnull().sum)이고, 오른쪽 매트릭스는 어느 행 구간에 결측이 몰려 있는지·여러 열이 동시에 비는지(빨간색)를 한눈에 보여줍니다."
                ),
            ],
        ),

        # 4) Dtype 분포 · 0값 비율 · 중복행/상수열 상세 점검
        html.Div(
            className="automl-subcard",
            children=[
                html.H6("🔍 4) Dtype 구성 · 0값(Zero) 비율 · 중복행 및 상수열 상세 점검", className="fw-bold mb-2"),
                dcc.Graph(id="automl-overview-dtype-zero-graph", config={"displaylogo": False, "responsive": True}),
                chart_guide(
                    "왼쪽은 전체 컬럼의 Pandas Dtype 구성을, 오른쪽은 수치형 열의 0값 및 결측 비율을 보여줍니다. 0값이 유독 많은 열은 실제 0인지 미측정 대체값인지 확인하세요."
                ),
                html.Div(id="automl-overview-quality-details", className="mt-2"),
            ],
        ),
    ])


def build_panel_step2() -> html.Div:
    return html.Div([
        step_header(3, "각 항목의 분포와 관계를 자세히 살펴볼까요?", "전체 요약에 이어, 개별 항목의 분포 모양과 두 항목 사이의 관계를 인터랙티브 그래프로 확인합니다."),
        html.Div(id="automl-step2-summary", className="mb-3"),
        html.Div(
            className="automl-subcard mb-3",
            children=[
                dbc.Row(
                    align="center",
                    className="g-2 mb-2",
                    children=[
                        dbc.Col(md=5, children=html.H6("📊 1) 항목 하나씩 값 분포 보기", className="fw-bold mb-0")),
                        dbc.Col(md=7, children=dcc.Dropdown(id="automl-eda-col", placeholder="살펴볼 항목을 고르세요", clearable=False)),
                    ],
                ),
                html.Div(
                    id="automl-eda-dist-controls",
                    className="mb-2",
                    children=[
                        dbc.Row(
                            className="g-2 align-items-end mb-2",
                            children=[
                                dbc.Col(md=3, children=[
                                    dbc.Label("히스토그램 Bin 설정", className="small fw-bold mb-1"),
                                    dcc.Dropdown(
                                        id="automl-eda-dist-bin-mode",
                                        options=[
                                            {"label": "자동 최적화 (권장)", "value": "auto"},
                                            {"label": "직접 Bin 수 지정", "value": "custom"},
                                        ],
                                        value="auto",
                                        clearable=False,
                                    ),
                                ]),
                                dbc.Col(md=5, children=[
                                    dbc.Label("Bin 수 조절 (직접 지정 시 적용: 5 ~ 100개)", className="small fw-bold mb-1"),
                                    html.Div(
                                        className="pt-1 px-1",
                                        children=dcc.Slider(
                                            id="automl-eda-dist-bins",
                                            min=5,
                                            max=100,
                                            step=1,
                                            value=25,
                                            marks={5: "5", 20: "20", 40: "40", 60: "60", 80: "80", 100: "100"},
                                            tooltip={"placement": "bottom", "always_visible": True},
                                            disabled=True,
                                        ),
                                    ),
                                ]),
                                dbc.Col(md=4, children=[
                                    dbc.Label("보기 범위 / 스케일", className="small fw-bold mb-1"),
                                    dcc.Dropdown(
                                        id="automl-eda-dist-scale",
                                        options=[
                                            {"label": "전체 범위 (선형)", "value": "linear"},
                                            {"label": "핵심 구간 확대 (IQR 1.5배)", "value": "trim_iqr"},
                                            {"label": "핵심 구간 확대 (1% ~ 99%)", "value": "trim_p99"},
                                            {"label": "로그 변환 보기 (치우친 분포)", "value": "log"},
                                        ],
                                        value="linear",
                                        clearable=False,
                                    ),
                                ]),
                            ],
                        ),
                        dbc.Row(
                            className="g-2 align-items-center",
                            children=[
                                dbc.Col(md=12, children=[
                                    html.Span("분석 오버레이: ", className="small fw-bold me-2"),
                                    dbc.Checklist(
                                        id="automl-eda-dist-overlays",
                                        options=[
                                            {"label": "KDE 밀도 곡선", "value": "kde"},
                                            {"label": "정규분포 기준선", "value": "normal"},
                                            {"label": "IQR 사분위·이상치 경계", "value": "iqr_fence"},
                                        ],
                                        value=["kde"],
                                        inline=True,
                                        className="d-inline-block small",
                                    ),
                                ]),
                            ],
                        ),
                    ],
                ),
                html.Div(id="automl-eda-col-stats", className="mb-2"),
                dcc.Graph(id="automl-eda-dist-graph", config={"displaylogo": False, "responsive": True}),
                chart_guide("평균(빨강 점선)과 중앙값(초록 점선)이 크게 벌어지면 한쪽으로 치우친 분포입니다. Bin 수를 조절하거나 '핵심 구간 확대 · 로그 변환'을 켜면 극단치에 숨어 있던 본체 분포가 선명하게 드러납니다."),
            ],
        ),
        html.Div(
            className="automl-subcard mb-3",
            children=[
                html.H6("📦 2) 그룹별 세부 박스플롯 분석 (범주별 수치 분포 비교)", className="fw-bold mb-2"),
                dbc.Row(
                    className="g-2 mb-2 align-items-end",
                    children=[
                        dbc.Col(md=3, children=[
                            dbc.Label("수치 항목 (분포 값)", className="small fw-bold mb-1"),
                            dcc.Dropdown(id="automl-eda-box-num", placeholder="수치 항목 선택", clearable=False),
                        ]),
                        dbc.Col(md=3, children=[
                            dbc.Label("그룹 항목 (범주·구간)", className="small fw-bold mb-1"),
                            dcc.Dropdown(id="automl-eda-box-grp", placeholder="그룹(범주) 항목 선택", clearable=False),
                        ]),
                        dbc.Col(md=3, children=[
                            dbc.Label("그룹 정렬 기준", className="small fw-bold mb-1"),
                            dcc.Dropdown(
                                id="automl-eda-box-sort",
                                options=[
                                    {"label": "원본 순서 유지", "value": "original"},
                                    {"label": "중앙값 높은 순 (내림차순)", "value": "median_desc"},
                                    {"label": "중앙값 낮은 순 (오름차순)", "value": "median_asc"},
                                    {"label": "평균 높은 순", "value": "mean_desc"},
                                    {"label": "데이터 건수 많은 순", "value": "count_desc"},
                                    {"label": "그룹 이름 순 (가나다/ABC)", "value": "name_asc"},
                                ],
                                value="original",
                                clearable=False,
                            ),
                        ]),
                        dbc.Col(md=3, children=[
                            dbc.Label("배치 방향", className="small fw-bold mb-1"),
                            dcc.Dropdown(
                                id="automl-eda-box-orient",
                                options=[
                                    {"label": "가로형 (수평 · 그룹 많을 때 추천)", "value": "h"},
                                    {"label": "세로형 (수직 · 소수 그룹 비교)", "value": "v"},
                                ],
                                value="h",
                                clearable=False,
                            ),
                        ]),
                    ],
                ),
                dbc.Row(
                    className="g-2 mb-2 align-items-end",
                    children=[
                        dbc.Col(md=3, children=[
                            dbc.Label("표시 그룹 수", className="small fw-bold mb-1"),
                            dcc.Dropdown(
                                id="automl-eda-box-limit",
                                options=[
                                    {"label": "전체 모두 표시 (최대 200개)", "value": "all"},
                                    {"label": "상·하위 각 15개 (극단 그룹 비교)", "value": "extremes30"},
                                    {"label": "상위 15개", "value": "top15"},
                                    {"label": "상위 30개", "value": "top30"},
                                    {"label": "상위 50개", "value": "top50"},
                                ],
                                value="all",
                                clearable=False,
                            ),
                        ]),
                        dbc.Col(md=5, children=[
                            dbc.Label("특정 그룹 키워드 강조/검색 (쉼표로 복수 입력)", className="small fw-bold mb-1"),
                            dbc.Input(
                                id="automl-eda-box-search",
                                placeholder="예: Boston 또는 Boston, Cambridge (입력 후 Enter)",
                                size="sm",
                                debounce=True,
                            ),
                        ]),
                        dbc.Col(md=4, children=[
                            dbc.Label("검색 적용 방식", className="small fw-bold mb-1"),
                            dcc.Dropdown(
                                id="automl-eda-box-search-mode",
                                options=[
                                    {"label": "🔍 일치 그룹 강조 (나머지와 통계 비교)", "value": "highlight"},
                                    {"label": "✂️ 일치 그룹만 필터링해서 보기", "value": "filter"},
                                ],
                                value="highlight",
                                clearable=False,
                            ),
                        ]),
                    ],
                ),
                dbc.Row(
                    className="g-2 mb-2 align-items-center",
                    children=[
                        dbc.Col(md=12, children=[
                            html.Span("표시 옵션: ", className="small fw-bold me-2"),
                            dbc.Checklist(
                                id="automl-eda-box-opts",
                                options=[
                                    {"label": "전체 평균·중앙값 기준선", "value": "ref_lines"},
                                    {"label": "이상치 점 표시", "value": "outliers"},
                                    {"label": "모든 데이터 점 겹쳐 보기", "value": "all_points"},
                                    {"label": "평균(◇) 표시", "value": "boxmean"},
                                ],
                                value=["ref_lines", "outliers", "boxmean"],
                                inline=True,
                                className="d-inline-block small",
                            ),
                        ]),
                    ],
                ),
                html.Div(id="automl-eda-box-info", className="small mb-2"),
                html.Div(
                    style={
                        "maxHeight": "760px",
                        "overflowY": "auto",
                        "borderRadius": "8px",
                    },
                    children=dcc.Graph(id="automl-eda-box-graph", config={"displaylogo": False, "responsive": True}),
                ),
                html.Details(
                    className="mt-2",
                    children=[
                        html.Summary("📋 그룹별 세부 통계표 펼쳐보기 (건수 · 평균 · 중앙값 · Q1/Q3 · IQR · 이상치 수)", className="small fw-bold", style={"cursor": "pointer"}),
                        html.Div(id="automl-eda-box-table", className="mt-2"),
                    ],
                ),
                chart_guide("범주가 많은 항목(예: 도시별·설비별)은 가로형으로 전체를 한눈에 비교할 수 있습니다. 키워드(예: Boston)를 입력하면 일치 그룹을 강조하고 나머지 그룹과의 중앙값 차이 및 통계적 유의성(Mann-Whitney U)을 자동 검정합니다."),
            ],
        ),
        html.Div(
            className="automl-subcard mb-3",
            children=[
                html.H6("🔗 3) 숫자 항목끼리의 관계 지도 (상관 히트맵)", className="fw-bold mb-2"),
                dbc.Row(
                    className="g-2 mb-2 align-items-end",
                    children=[
                        dbc.Col(md=3, children=[
                            dbc.Label("⭐ 관심 컬럼 (기준 항목)", className="small fw-bold mb-1"),
                            dcc.Dropdown(
                                id="automl-eda-corr-focus",
                                options=[{"label": "(없음 — 기본 순서)", "value": "(없음)"}],
                                value="(없음)",
                                clearable=False,
                            ),
                        ]),
                        dbc.Col(md=3, children=[
                            dbc.Label("관심 컬럼 배치 위치", className="small fw-bold mb-1"),
                            dcc.Dropdown(
                                id="automl-eda-corr-pos",
                                options=[
                                    {"label": "⬆️ 맨 위 (첫 행·첫 열)", "value": "top"},
                                    {"label": "⬇️ 맨 아래 (마지막 행·마지막 열)", "value": "bottom"},
                                ],
                                value="top",
                                clearable=False,
                            ),
                        ]),
                        dbc.Col(md=3, children=[
                            dbc.Label("나머지 컬럼 정렬", className="small fw-bold mb-1"),
                            dcc.Dropdown(
                                id="automl-eda-corr-sort",
                                options=[
                                    {"label": "관심 컬럼과 상관(|r|) 높은 순", "value": "corr"},
                                    {"label": "원본 열 순서 유지", "value": "original"},
                                ],
                                value="corr",
                                clearable=False,
                            ),
                        ]),
                        dbc.Col(md=3, children=[
                            dbc.Label("상관계수 계산 방식", className="small fw-bold mb-1"),
                            dcc.Dropdown(
                                id="automl-eda-corr-method",
                                options=[
                                    {"label": "Pearson (선형 상관)", "value": "pearson"},
                                    {"label": "Spearman (순위·단조 상관)", "value": "spearman"},
                                ],
                                value="pearson",
                                clearable=False,
                            ),
                        ]),
                    ],
                ),
                dbc.Row(
                    className="g-2 mb-2",
                    children=[
                        dbc.Col(md=12, children=[
                            dbc.Label("표시할 숫자 컬럼 필터 (비워두면 전체 자동 표시 · 최대 30개)", className="small fw-bold mb-1"),
                            dcc.Dropdown(
                                id="automl-eda-corr-cols",
                                options=[],
                                value=[],
                                multi=True,
                                placeholder="비워두면 모든 숫자 컬럼을 표시합니다. 특정 컬럼만 모아 보려면 여기서 선택하세요.",
                            ),
                        ]),
                    ],
                ),
                html.Div(id="automl-eda-corr-info", className="small mb-2"),
                dcc.Graph(id="automl-eda-corr-graph", config={"displaylogo": False, "responsive": True}),
                chart_guide("1에 가까운 진한 빨간색은 두 항목이 같이 올라가고, -1에 가까운 진한 파란색은 반대로 움직인다는 뜻입니다. 관심 컬럼을 고르면 맨 위 또는 맨 아래에 고정해 나머지 변수와의 관계를 한눈에 비교할 수 있습니다."),
            ],
        ),
        html.Div(
            className="automl-subcard",
            children=[
                html.H6("🔎 4) 두 항목을 직접 골라서 관계 그려보기", className="fw-bold mb-2"),
                dbc.Row(
                    className="g-2 mb-2",
                    children=[
                        dbc.Col(md=4, children=[dbc.Label("가로축 (X)", className="small fw-bold mb-1"), dcc.Dropdown(id="automl-eda-x", clearable=False)]),
                        dbc.Col(md=4, children=[dbc.Label("세로축 (Y)", className="small fw-bold mb-1"), dcc.Dropdown(id="automl-eda-y", clearable=False)]),
                        dbc.Col(md=4, children=[dbc.Label("색상 구분 (선택)", className="small fw-bold mb-1"), dcc.Dropdown(id="automl-eda-color", value="(없음)", clearable=False)]),
                    ],
                ),
                dcc.Graph(id="automl-eda-scatter-graph", config={"displaylogo": False, "responsive": True}),
                chart_guide("가로축 값이 바뀔 때 세로축 값이 어떤 모양(직선/곡선/그룹 차이)으로 움직이는지 눈으로 확인해 보세요."),
            ],
        ),
        html.Details(
            className="mt-3",
            children=[
                html.Summary("📋 모든 항목 요약표 펼쳐보기 (빈칸 수, 서로 다른 값 개수, 대표값)", className="fw-bold", style={"cursor": "pointer"}),
                html.Div(id="automl-step2-col-table", className="mt-2"),
            ],
        ),
    ])


def build_panel_step3() -> html.Div:
    return html.Div([
        step_header(4, "무엇을 예측하고 싶으신가요?", "AI가 맞혀야 할 정답 항목(Y)과 문제 방식을 고르면, 데이터 상태를 자동으로 점검해 드립니다."),
        dbc.Row(
            className="g-3 mb-3",
            children=[
                dbc.Col(
                    md=5,
                    children=html.Div(
                        className="automl-subcard h-100",
                        children=[
                            dbc.Label("질문 1. 예측하려는 값 (결과 Y)을 고르세요", className="fw-bold mb-2"),
                            dcc.Dropdown(id="automl-target-col", placeholder="결과 열 선택", clearable=False, className="mb-3"),
                            html.Div(
                                id="automl-step3-spec-box",
                                children=[
                                    dbc.Label("합격 기준 범위가 있다면 입력하세요 (선택 사항)", className="fw-bold small mb-1"),
                                    dbc.Row(
                                        className="g-2",
                                        children=[
                                            dbc.Col(md=6, children=dbc.Input(id="automl-input-lsl", type="number", placeholder="하한 기준 (LSL)", size="sm")),
                                            dbc.Col(md=6, children=dbc.Input(id="automl-input-usl", type="number", placeholder="상한 기준 (USL)", size="sm")),
                                        ],
                                    ),
                                    html.Small("입력하면 분포 그래프에 합격 기준선이 표시됩니다.", className="text-muted d-block mt-1"),
                                ],
                            ),
                        ],
                    ),
                ),
                dbc.Col(
                    md=7,
                    children=html.Div(
                        className="automl-subcard h-100",
                        children=[
                            dbc.Label("질문 2. 어떤 방식의 예측 문제인가요?", className="fw-bold mb-2"),
                            dcc.RadioItems(
                                id="automl-problem-type",
                                value="auto",
                                labelClassName="automl-choice-item",
                                options=[
                                    {"value": "auto", "label": choice_card("🔍", "자동으로 알맞게 고르기 (추천)", "데이터 값을 보고 숫자 예측인지 분류인지 자동 판단합니다.")},
                                    {"value": "regression", "label": choice_card("📈", "숫자(수치) 맞추기 (회귀)", "예: 박막 두께 100.5nm, 수율 94.2%, 가격 예측")},
                                    {"value": "binary", "label": choice_card("⚖️", "둘 중 하나 고르기 (이진 분류)", "예: 양품 vs 불량, 정상 vs 이상, 합격 vs 불합격")},
                                    {"value": "multiclass", "label": choice_card("🗂️", "여러 종류 중 하나 고르기 (다중 분류)", "예: 정상 / 과열 / 진동불량 / 윤활부족 중 분류")},
                                ],
                            ),
                        ],
                    ),
                ),
            ],
        ),
        html.Div(id="automl-diag-kpi-row", className="mb-3"),
        html.Div(id="automl-step3-alerts", className="mb-3"),
        dbc.Row(
            className="g-3",
            children=[
                dbc.Col(
                    lg=6,
                    children=html.Div(
                        className="automl-subcard",
                        children=[
                            dcc.Graph(id="automl-step3-target-graph", config={"displaylogo": False, "responsive": True}),
                            chart_guide("예측하려는 값이 고르게 분포해 있는지 봅니다. 분류 문제에서 한쪽 비율이 너무 작으면(예: 10% 미만) 다음 단계에서 자동 보정을 추천합니다."),
                        ],
                    ),
                ),
                dbc.Col(
                    lg=6,
                    children=html.Div(
                        className="automl-subcard",
                        children=[
                            dcc.Graph(id="automl-step3-relation-graph", config={"displaylogo": False, "responsive": True}),
                            chart_guide("파란 막대가 길수록 결과(Y)를 맞히는 데 도움 되는 항목입니다. 빨간 막대는 결과와 너무 똑같아서 정답 유출(누수)이 의심되는 항목입니다."),
                        ],
                    ),
                ),
            ],
        ),
    ])


def build_panel_step4() -> html.Div:
    return html.Div([
        step_header(
            5,
            "데이터 전처리 · 다중공선성(VIF) 점검 · Train/Test 분할",
            "머신러닝 핵심 준비 3단계(① 불필요·중복 변수 정리 & VIF 점검 → ② 수치 스케일링·범주 인코딩 → ③ 누수 없는 Train/Test 층화 분할)를 원리와 함께 설정합니다.",
        ),
        # ---------------------------------------------------------
        # 섹션 A: 데이터 정리 & 독립 변수 다중공선성(VIF) 진단
        # ---------------------------------------------------------
        html.Div(
            className="automl-subcard mb-3",
            children=[
                html.H6("🧹 ① 데이터 정리 및 다중공선성(VIF) 점검", className="fw-bold mb-2"),
                dbc.Row(
                    className="g-3 mb-2",
                    children=[
                        dbc.Col(
                            lg=6,
                            children=[
                                dbc.Label("질문 1. 학습에서 제외할 열을 고르세요 (ID·정답 유출 열은 자동 선택됨)", className="fw-bold small mb-1"),
                                dcc.Dropdown(id="automl-prep-drop-cols", multi=True, placeholder="제외할 열이 없으면 비워두세요", className="mb-2"),
                                html.Div(id="automl-prep-drop-reasons", className="small text-muted mb-2"),
                                dbc.Label("질문 1-2. 0/1 문자형(·bool) 독립 변수 → 초반 숫자 변환", className="fw-bold small mb-1 mt-2"),
                                dcc.Dropdown(
                                    id="automl-prep-bin-num-cols",
                                    multi=True,
                                    placeholder="0/1 문자형(·bool) 열이 감지되면 자동 선택됩니다",
                                    className="mb-1",
                                ),
                                html.Div(id="automl-prep-bin-num-info", className="small text-muted mb-1"),
                                dbc.Checklist(
                                    id="automl-prep-skip-bin-scale",
                                    options=[{"label": "0/1 이진 수치 변수는 스케일링 제외 (0/1 값 그대로 유지)", "value": "skip_bin"}],
                                    value=[],
                                    className="small",
                                ),
                            ],
                        ),
                        dbc.Col(
                            lg=6,
                            children=[
                                dbc.Label("질문 2. 중복 행 및 빈칸(결측치) 처리 방식", className="fw-bold small mb-1"),
                                dbc.Row(
                                    className="g-2 mb-2",
                                    children=[
                                        dbc.Col(md=6, children=[
                                            html.Small("똑같이 중복된 행", className="text-muted d-block mb-1"),
                                            dcc.RadioItems(
                                                id="automl-prep-dedup",
                                                value="drop",
                                                labelClassName="automl-choice-inline",
                                                options=[
                                                    {"label": "지우기 (추천)", "value": "drop"},
                                                    {"label": "유지", "value": "keep"},
                                                ],
                                            ),
                                            html.Div(id="automl-prep-dedup-info", className="small text-muted mt-1"),
                                        ]),
                                        dbc.Col(md=6, children=[
                                            html.Small("빈칸(결측치) 행 처리", className="text-muted d-block mb-1"),
                                            dcc.RadioItems(
                                                id="automl-prep-missing",
                                                value="impute",
                                                labelClassName="automl-choice-inline",
                                                options=[
                                                    {"label": "자동 대치 (추천)", "value": "impute"},
                                                    {"label": "행 제외", "value": "drop"},
                                                ],
                                            ),
                                        ]),
                                    ],
                                ),
                                dbc.Row(
                                    className="g-2 align-items-center",
                                    children=[
                                        dbc.Col(md=6, children=[
                                            dbc.Label("수치형 결측 대치 기준 (Fold 내부)", className="small fw-bold mb-1"),
                                            dcc.Dropdown(
                                                id="automl-prep-imputer",
                                                options=[
                                                    {"label": "중앙값(Median) 대치 (이상치 안전 · 추천)", "value": "median"},
                                                    {"label": "평균(Mean) 대치 (정규분포 적합)", "value": "mean"},
                                                ],
                                                value="median",
                                                clearable=False,
                                            ),
                                        ]),
                                        dbc.Col(md=6, children=[
                                            dbc.Checklist(
                                                id="automl-prep-miss-ind",
                                                options=[{"label": "결측 여부 0/1 플래그 열 추가 (누락 자체도 신호일 때)", "value": "add_ind"}],
                                                value=[],
                                                className="small mt-3",
                                            ),
                                        ]),
                                    ],
                                ),
                            ],
                        ),
                    ],
                ),
                html.Hr(className="my-2"),
                dbc.Row(
                    className="g-2 align-items-end mb-2",
                    children=[
                        dbc.Col(md=5, children=[
                            html.Div("📐 독립 변수 다중공선성(VIF) 자동 진단", className="fw-bold small"),
                            html.Small(
                                "VIF는 한 독립 변수가 다른 변수들의 조합과 얼마나 중복되는지 보여줍니다. VIF ≥ 10이면 중복성이 심각하므로 제외를 검토하세요.",
                                className="text-muted",
                            ),
                        ]),
                        dbc.Col(md=3, children=[
                            dbc.Label("다중공선성 경고 기준 (VIF)", className="small fw-bold mb-1"),
                            dcc.Dropdown(
                                id="automl-prep-vif-threshold",
                                options=[
                                    {"label": "VIF ≥ 5 (엄격 · 회귀 해석 중심)", "value": 5},
                                    {"label": "VIF ≥ 10 (표준 기준 · 권장)", "value": 10},
                                    {"label": "VIF ≥ 15 (완화 기준)", "value": 15},
                                ],
                                value=10,
                                clearable=False,
                            ),
                        ]),
                        dbc.Col(md=4, children=[
                            dbc.Button(
                                "🧹 VIF 기준 초과 중복 변수 자동 제외하기",
                                id="automl-btn-drop-vif",
                                color="warning",
                                outline=True,
                                size="sm",
                                className="w-100 fw-bold",
                            ),
                        ]),
                    ],
                ),
                html.Div(id="automl-step4-vif-alert", className="mb-2"),
                dcc.Graph(id="automl-step4-vif-graph", config={"displaylogo": False, "responsive": True}),
                html.Details(
                    className="mt-2",
                    children=[
                        html.Summary("📋 독립 변수별 VIF 상세 진단표 펼쳐보기 (VIF · 허용도 1/VIF · 최강 짝 변수 · 가이드)", className="small fw-bold", style={"cursor": "pointer"}),
                        html.Div(id="automl-step4-vif-table", className="mt-2"),
                    ],
                ),
            ],
        ),
        # ---------------------------------------------------------
        # 섹션 B: 수치형 스케일링(Scaler) & 범주형 인코딩(Encoder)
        # ---------------------------------------------------------
        html.Div(
            className="automl-subcard mb-3",
            children=[
                html.H6("⚙️ ② 데이터 전처리: 수치형 스케일링(Scaler) & 범주형 인코딩(Encoder)", className="fw-bold mb-1"),
                html.Small(
                    "🎓 모든 스케일러와 인코더는 학습 시 CV Fold 내부의 Train Data에서만 학습(fit)되어 데이터 누수(Data Leakage)를 0%로 차단합니다.",
                    className="text-muted d-block mb-2",
                ),
                html.Div(id="automl-prep-rec-banner", className="mb-3"),
                dbc.Row(
                    className="g-3 mb-3",
                    children=[
                        dbc.Col(
                            lg=6,
                            children=[
                                dbc.Label("질문 3. 수치형 변수 스케일러 (Scaler) 선택", className="fw-bold small mb-1"),
                                dcc.Dropdown(
                                    id="automl-prep-scaler",
                                    options=[
                                        {"label": "⭐ 데이터 맞춤 자동 추천 (Auto · 기본)", "value": "auto"},
                                        {"label": "StandardScaler — 평균 0 · 표준편차 1 (정규분포 표준)", "value": "standard"},
                                        {"label": "RobustScaler — 중앙값 · IQR 기반 (이상치 강건)", "value": "robust"},
                                        {"label": "MinMaxScaler — 0 ~ 1 범위 압축 (경계 명확·신경망)", "value": "minmax"},
                                        {"label": "MaxAbsScaler — [-1, 1] 압축 · 0 위치 보존 (희소 데이터)", "value": "maxabs"},
                                        {"label": "Yeo-Johnson — 강한 치우침(왜도) 정규화 멱변환", "value": "yeo_johnson"},
                                        {"label": "QuantileTransformer — 분위수 기반 정규화 (극단치 완화)", "value": "quantile"},
                                        {"label": "적용 안 함 (None · 트리 모델 단독일 때)", "value": "none"},
                                    ],
                                    value="auto",
                                    clearable=False,
                                    className="mb-2",
                                ),
                                html.Div(id="automl-prep-scaler-guide", className="small"),
                            ],
                        ),
                        dbc.Col(
                            lg=6,
                            children=[
                                dbc.Row(
                                    className="g-2 mb-2",
                                    children=[
                                        dbc.Col(md=8, children=[
                                            dbc.Label("질문 4. 범주형(문자형) 변수 인코딩 기법 선택", className="fw-bold small mb-1"),
                                            dcc.Dropdown(
                                                id="automl-prep-encoder",
                                                options=[
                                                    {"label": "⭐ 카디널리티 맞춤 자동 추천 (≤15 One-Hot / >15 Target)", "value": "auto"},
                                                    {"label": "One-Hot 인코딩 — 범주별 0/1 열 생성 (저범주 표준)", "value": "onehot"},
                                                    {"label": "Target 인코딩 — Out-of-Fold 스무딩 평균 (고범주 강력)", "value": "target"},
                                                    {"label": "Frequency 인코딩 — 등장 비율(%) 치환 (누수 위험 없음)", "value": "frequency"},
                                                    {"label": "Binary 인코딩 — 2진 비트 열 압축 (고범주 차원 절감)", "value": "binary"},
                                                    {"label": "Ordinal 인코딩 — 정수 번호 매핑 (트리·서열형)", "value": "ordinal"},
                                                ],
                                                value="auto",
                                                clearable=False,
                                            ),
                                        ]),
                                        dbc.Col(md=4, children=[
                                            dbc.Label("One-Hot 최대 범주 수", className="fw-bold small mb-1"),
                                            dcc.Dropdown(
                                                id="automl-prep-max-cats",
                                                options=[
                                                    {"label": "상위 16개", "value": 16},
                                                    {"label": "상위 32개 (기본)", "value": 32},
                                                    {"label": "상위 64개", "value": 64},
                                                    {"label": "전체 유지 (최대 500)", "value": 500},
                                                ],
                                                value=32,
                                                clearable=False,
                                            ),
                                        ]),
                                    ],
                                ),
                                html.Div(id="automl-prep-encoder-guide", className="small"),
                            ],
                        ),
                    ],
                ),
                html.Hr(className="my-2"),
                dbc.Row(
                    className="g-2 align-items-end mb-2",
                    children=[
                        dbc.Col(md=5, children=[
                            dbc.Label("👀 스케일링 전/후 분포 비교 미리볼 수치 변수", className="small fw-bold mb-1"),
                            dcc.Dropdown(id="automl-prep-preview-col", placeholder="수치형 변수를 고르세요", clearable=False),
                        ]),
                        dbc.Col(md=7, children=html.Div(id="automl-prep-dim-info", className="small")),
                    ],
                ),
                dcc.Graph(id="automl-step4-scaler-preview-graph", config={"displaylogo": False, "responsive": True}),
                html.Hr(className="my-3"),
                dbc.Row(
                    className="g-2 align-items-center mb-2",
                    children=[
                        dbc.Col(md=7, children=[
                            html.Div("🔎 전처리 전 / 후 데이터(Head) 직접 비교 (Train Data 기준 · 누수 0%)", className="fw-bold small"),
                            html.Small(
                                "0/1 숫자 변환·결측 대치·스케일링·범주 인코딩·채택된 파생변수가 적용되기 전과 후의 실제 행 값을 눈으로 비교합니다.",
                                className="text-muted",
                            ),
                        ]),
                        dbc.Col(md=2, children=[
                            dcc.Dropdown(
                                id="automl-prep-head-n",
                                options=[
                                    {"label": "앞 5행 비교", "value": 5},
                                    {"label": "앞 10행 비교", "value": 10},
                                ],
                                value=5,
                                clearable=False,
                            ),
                        ]),
                        dbc.Col(md=3, children=html.Div(id="automl-prep-head-summary", className="small text-md-end")),
                    ],
                ),
                dbc.Tabs(
                    active_tab="prep-head-split",
                    children=[
                        dbc.Tab(
                            label="🔀 전 / 후 한눈에 비교",
                            tab_id="prep-head-split",
                            className="pt-2",
                            children=[
                                html.Div("📥 전처리 전 (Raw Train Head)", className="small fw-bold text-primary mb-1"),
                                html.Div(id="automl-prep-head-before", className="mb-3"),
                                html.Div("⚙️ 전처리 후 (Transformed Train Head · 실제 모델 입력값)", className="small fw-bold text-success mb-1"),
                                html.Div(id="automl-prep-head-after"),
                            ],
                        ),
                    ],
                ),
            ],
        ),
        # ---------------------------------------------------------
        # 섹션 B-2 (선택 사항): 피처 엔지니어링 (일반 규칙 / AI 도메인 + CV 검증)
        # ---------------------------------------------------------
        html.Details(
            open=False,
            className="automl-subcard mb-3",
            children=[
                html.Summary("🧪 (선택 사항) 파생 변수 생성 (피처 엔지니어링) & 3-Fold CV 검증 — 기본: 사용 안 함", className="fw-bold", style={"cursor": "pointer"}),
                html.Small(
                    "🎓 기존 변수들의 비율·곱·차이·로그·그룹 평균 편차 같은 파생 변수를 자동으로 제안받고, Train 데이터 3-Fold CV 점수가 실제로 오른 변수만 골라 학습에 추가할 수 있습니다. 사용하지 않아도 그대로 다음 단계로 진행됩니다.",
                    className="text-muted d-block mt-2 mb-2",
                ),
                dbc.Row(
                    className="g-2 align-items-end mb-2",
                    children=[
                        dbc.Col(md=6, children=[
                            dbc.Label("피처 엔지니어링 방식 선택", className="small fw-bold mb-1"),
                            dcc.Dropdown(
                                id="automl-fe-mode",
                                options=[
                                    {"label": "사용 안 함 (원본 변수만 사용 · 기본)", "value": "off"},
                                    {"label": "📐 일반 통계·규칙 기반 자동 피처 엔지니어링 (오프라인 · API 불필요)", "value": "rule"},
                                    {"label": "🤖 AI 도메인 기반 피처 엔지니어링 (Gemini / 사내 LLM · 실패 시 일반 폴백)", "value": "ai"},
                                ],
                                value="off",
                                clearable=False,
                            ),
                        ]),
                        dbc.Col(md=4, children=[
                            dbc.Button(
                                "🧪 파생 변수 후보 생성 & CV 검증 실행",
                                id="automl-btn-run-fe",
                                color="primary",
                                size="sm",
                                className="w-100 fw-bold",
                                disabled=True,
                            ),
                        ]),
                        dbc.Col(md=2, children=[
                            dbc.Button(
                                "선택 해제",
                                id="automl-btn-clear-fe",
                                color="secondary",
                                outline=True,
                                size="sm",
                                className="w-100",
                            ),
                        ]),
                    ],
                ),
                html.Div(
                    id="automl-fe-rule-box",
                    style={"display": "none"},
                    className="mb-2 p-2 rounded border",
                    children=[
                        dbc.Row(
                            className="g-2 align-items-end",
                            children=[
                                dbc.Col(md=9, children=[
                                    dbc.Label("📐 생성할 일반 파생 변수 종류 (AI 폴백·하이브리드에도 동일 적용)", className="small fw-bold mb-1"),
                                    dbc.Checklist(
                                        id="automl-fe-rule-kinds",
                                        options=[
                                            {"label": "분포 변환 (log1p·√)", "value": "dist"},
                                            {"label": "비선형 2차항 (x²)", "value": "poly"},
                                            {"label": "상호작용 (비율·곱·차이)", "value": "interact"},
                                            {"label": "범주 그룹 평균 대비 편차", "value": "group"},
                                        ],
                                        value=["dist", "poly", "interact", "group"],
                                        inline=True,
                                        className="small",
                                    ),
                                ]),
                                dbc.Col(md=3, children=[
                                    dbc.Label("최대 후보 수", className="small fw-bold mb-1"),
                                    dcc.Dropdown(
                                        id="automl-fe-max-cands",
                                        options=[{"label": f"{n}개", "value": n} for n in (5, 8, 10, 15)],
                                        value=10,
                                        clearable=False,
                                    ),
                                ]),
                            ],
                        ),
                        html.Small(
                            "🎓 학습 포인트: 분포 변환은 치우친 변수를 고르게 펴 선형·신경망 모델을 돕고, 상호작용·그룹 편차는 트리 모델이 찾기 어려운 '조합 효과'를 직접 알려줍니다. "
                            "후보가 많을수록 CV 검증 시간이 늘어납니다.",
                            className="text-muted d-block mt-1",
                        ),
                    ],
                ),
                html.Div(
                    id="automl-fe-ai-box",
                    style={"display": "none"},
                    className="mb-2 p-2 rounded border",
                    children=[
                        dbc.Row(
                            className="g-2 align-items-end",
                            children=[
                                dbc.Col(md=4, children=[
                                    dbc.Label("AI 제안 엔진", className="small fw-bold mb-1"),
                                    dcc.Dropdown(
                                        id="automl-fe-llm-engine",
                                        options=[
                                            {"label": "Google Gemini API", "value": "gemini"},
                                            {"label": "사내 LLM (/v1/chat/completions)", "value": "internal"},
                                            {"label": "Antigravity SDK (GEMINI_API_KEY 할당량)", "value": "antigravity"},
                                        ],
                                        value="gemini",
                                        clearable=False,
                                    ),
                                ]),
                                dbc.Col(md=4, children=[
                                    dbc.Label("API Key (환경변수/설정 사용 시 비움)", className="small fw-bold mb-1"),
                                    dbc.Input(id="automl-fe-llm-apikey", type="password", placeholder="비워두면 GEMINI_API_KEY 자동 사용", size="sm"),
                                ]),
                                dbc.Col(md=4, children=[
                                    dbc.Label("모델명 (선택)", className="small fw-bold mb-1"),
                                    dbc.Input(id="automl-fe-llm-model", placeholder="기본값: gemini-2.5-flash", size="sm"),
                                ]),
                            ],
                        ),
                        html.Div(
                            id="automl-fe-llm-url-wrap",
                            style={"display": "none"},
                            className="mt-2",
                            children=[
                                dbc.Label("사내 LLM 엔드포인트 URL (비우면 config/llm_config.json 값 사용)", className="small fw-bold mb-1"),
                                dbc.Input(id="automl-fe-llm-url", placeholder="예: http://llm.company.local:8000/v1/chat/completions", size="sm"),
                            ],
                        ),
                        dbc.Row(
                            className="g-2 align-items-center mt-2",
                            children=[
                                dbc.Col(md=8, children=dbc.Checklist(
                                    id="automl-fe-ai-merge",
                                    options=[{"label": " AI 제안 + 일반 통계·규칙 후보를 함께 검증 (하이브리드 · 권장)", "value": "merge"}],
                                    value=["merge"],
                                    switch=True,
                                    className="small fw-semibold",
                                )),
                                dbc.Col(md=4, children=dbc.Button(
                                    "🔍 AI에 전송될 내용 미리보기",
                                    id="automl-btn-fe-preview",
                                    color="info",
                                    outline=True,
                                    size="sm",
                                    className="w-100",
                                )),
                            ],
                        ),
                        html.Div(id="automl-fe-prompt-preview", className="mt-2"),
                        html.Small(
                            "🔒 보안 안내: 임의 파이썬 코드는 실행하지 않으며 허용된 수식(비율·곱·차이·로그·그룹편차)만 검증해 계산합니다. 원본 행은 전송되지 않고 1단계 설명과 집계 통계만 전달됩니다. "
                            "AI 연결이 안 되면 자동으로 일반 통계·규칙 기반 후보로 전환됩니다.",
                            className="text-muted d-block mt-1",
                        ),
                    ],
                ),
                dcc.Loading(
                    type="circle",
                    children=[
                        html.Div(id="automl-fe-status-msg", className="mb-2"),
                        html.Div(
                            id="automl-fe-adopt-wrap",
                            style={"display": "none"},
                            children=[
                                dbc.Label("✅ 학습에 최종 반영할 파생 변수 선택 (CV가 개선된 항목만 자동 체크됨)", className="small fw-bold mb-1"),
                                dbc.Checklist(id="automl-fe-adopted-checklist", options=[], value=[], className="small mb-2"),
                                html.Div(id="automl-fe-eval-table", className="mt-2"),
                            ],
                        ),
                    ],
                ),
            ],
        ),
        # ---------------------------------------------------------
        # 섹션 C: Train Data / Test Data 분할 (분류 stratify 지원)
        # ---------------------------------------------------------
        html.Div(
            className="automl-subcard mb-3",
            children=[
                html.H6("✂️ ③ Train Data / Test Data 분할 (분류 문제 stratify 층화 분할 지원)", className="fw-bold mb-2"),
                dbc.Row(
                    className="g-3 mb-2",
                    children=[
                        dbc.Col(
                            lg=5,
                            children=[
                                dbc.Label("질문 5. 몇 %를 Test Data(검증용)로 나눌까요?", className="fw-bold small mb-1"),
                                html.Small("모델이 정답을 미리 외우지 않도록 일부를 Test Data로 떼어두고 마지막 성능 평가에만 사용합니다.", className="text-muted d-block mb-2"),
                                dcc.RadioItems(
                                    id="automl-prep-test-size",
                                    value=0.2,
                                    labelClassName="automl-choice-inline",
                                    options=[
                                        {"label": "Test Data 10%", "value": 0.1},
                                        {"label": "Test Data 20% (추천)", "value": 0.2},
                                        {"label": "Test Data 30%", "value": 0.3},
                                        {"label": "Test Data 40%", "value": 0.4},
                                    ],
                                    className="mb-2",
                                ),
                                html.Div(id="automl-step4-stratify-note", className="small mt-2"),
                            ],
                        ),
                        dbc.Col(
                            lg=7,
                            children=[
                                dbc.Label("질문 6. 데이터를 어떤 방식으로 나눌까요?", className="fw-bold small mb-1"),
                                dcc.RadioItems(
                                    id="automl-prep-split-method",
                                    value="auto",
                                    labelClassName="automl-choice-item",
                                    options=[
                                        {"value": "auto", "label": choice_card("⭐", "데이터에 맞게 자동 선택 (추천)", "분류는 stratify(비율 유지), 시간/묶음이 감지되면 그에 맞게 나눕니다.")},
                                        {"value": "stratified", "label": choice_card("⚖️", "비율 유지 층화 분할 (stratify=y · 분류 강력 추천)", "양품/불량 등 정답 클래스 비중이 Train과 Test에 똑같이 유지되도록 나눕니다.")},
                                        {"value": "random", "label": choice_card("🎲", "무작위로 고르게 섞어서 나누기 (Random)", "회귀 문제의 가장 일반적인 분할 방식입니다.")},
                                        {"value": "time", "label": choice_card("🕒", "시간 순서대로 최근 데이터를 Test Data로", "과거를 Train Data, 최근 데이터를 Test Data로 나누어 검증합니다.")},
                                        {"value": "group", "label": choice_card("📦", "묶음(Lot·배치) 단위로 통째로 나누기", "같은 생산 묶음이 Train Data와 Test Data에 겹치지 않게 합니다.")},
                                    ],
                                ),
                            ],
                        ),
                    ],
                ),
            ],
        ),
        html.Div(id="automl-step4-kpi", className="mb-3"),
        dcc.Graph(id="automl-step4-split-graph", config={"displaylogo": False, "responsive": True}),
        chart_guide("분류 모델에서 '층화 분할(stratify=y)'을 적용하면 오른쪽 그래프의 Train Data(파란색)와 Test Data(초록색) 클래스 비율(%)이 거의 동일하게 유지됩니다."),
        html.Details(
            className="mb-3",
            children=[
                html.Summary("📋 정리된 학습 대상 데이터 미리보기 (앞 5줄)", className="fw-bold", style={"cursor": "pointer"}),
                html.Div(id="automl-step4-preview", className="mt-2"),
            ],
        ),
        # ---------------------------------------------------------
        # 섹션 D (회귀 문제 전용 · 버튼 클릭 실행): 학습 전 LinearRegression & statsmodels OLS 유의성 검정
        # ---------------------------------------------------------
        html.Div(
            id="automl-pre-linreg-wrap",
            className="automl-subcard mb-0",
            children=[
                dbc.Row(
                    className="g-2 align-items-end mb-2",
                    children=[
                        dbc.Col(md=7, children=[
                            html.H6("📈 ④ (학습 전 사전 탐색 · 회귀 전용) LinearRegression & statsmodels OLS 유의성 검정", className="fw-bold mb-1"),
                            html.Small(
                                "🎓 본격 AutoML 학습 전에 Train Data로 다중 선형회귀(LinearRegression + statsmodels OLS)를 적합해 "
                                "독립 변수별 회귀 계수(coef), p-value 유의성 검정(p > 0.05 제거 추천), 실제값 vs 예측값 비교 리포트를 확인합니다.",
                                className="text-muted d-block",
                            ),
                        ]),
                        dbc.Col(md=5, className="text-md-end", children=[
                            dbc.Button(
                                "📈 사전 LinearRegression & 유의성 검정 실행",
                                id="automl-btn-run-pre-linreg",
                                color="primary",
                                size="sm",
                                className="fw-bold",
                            ),
                        ]),
                    ],
                ),
                dbc.Row(
                    id="automl-pre-linreg-controls",
                    className="g-2 align-items-end mb-2",
                    style={"display": "none"},
                    children=[
                        dbc.Col(md=5, children=[
                            dbc.Label("계수 표시 기준", className="small fw-bold mb-1"),
                            dcc.RadioItems(
                                id="automl-pre-linreg-coef-mode",
                                value="preprocessed",
                                labelClassName="automl-choice-inline",
                                options=[
                                    {"label": "📏 전처리 기준 coef", "value": "preprocessed"},
                                    {"label": "⚖️ 표준화 계수 (Beta)", "value": "standardized"},
                                ],
                            ),
                        ]),
                        dbc.Col(md=4, children=[
                            dbc.Label("coef 그래프 · 표 정렬 방식", className="small fw-bold mb-1"),
                            dcc.Dropdown(
                                id="automl-pre-linreg-sort",
                                options=[
                                    {"label": "⬇️ 내림차순 (+ 큰 값 → - 큰 값)", "value": "desc"},
                                    {"label": "⬆️ 오름차순 (- 큰 값 → + 큰 값)", "value": "asc"},
                                    {"label": "📋 원본 순서 (org)", "value": "org"},
                                    {"label": "🔥 영향력 크기순 (|값|)", "value": "abs"},
                                ],
                                value="desc",
                                clearable=False,
                            ),
                        ]),
                        dbc.Col(md=3, children=[
                            dbc.Label("표시 변수 수", className="small fw-bold mb-1"),
                            dcc.Dropdown(
                                id="automl-pre-linreg-topn",
                                options=[
                                    {"label": "상위 15개 표시", "value": 15},
                                    {"label": "상위 25개 표시 (기본)", "value": 25},
                                    {"label": "전체 변수 모두 표시", "value": 0},
                                ],
                                value=25,
                                clearable=False,
                            ),
                        ]),
                    ],
                ),
                dcc.Loading(
                    type="circle",
                    children=[
                        html.Div(id="automl-pre-linreg-status", className="mb-2"),
                        # p > 0.05 비유의 변수 강조 경고 및 원클릭 제외 버튼 영역
                        html.Div(
                            id="automl-pre-linreg-nonsig-wrap",
                            style={"display": "none"},
                            className="mb-2",
                            children=[
                                dbc.Row(
                                    className="g-2 align-items-center",
                                    children=[
                                        dbc.Col(md=8, children=html.Div(id="automl-pre-linreg-nonsig-alert")),
                                        dbc.Col(md=4, children=dbc.Button(
                                            "🧹 유의하지 않은 변수(p > 0.05) 제외 목록에 추가",
                                            id="automl-btn-drop-nonsig",
                                            color="danger",
                                            outline=True,
                                            size="sm",
                                            className="w-100 fw-bold",
                                        )),
                                    ],
                                ),
                            ],
                        ),
                        html.Div(id="automl-pre-linreg-kpi", className="mb-2"),
                        html.Div(
                            id="automl-pre-linreg-result-wrap",
                            style={"display": "none"},
                            children=[
                                # 1) coef 가로 막대 시각화 (responsive=False로 height: 0px 붕괴·겹침 완전 차단)
                                dcc.Graph(
                                    id="automl-pre-linreg-graph",
                                    responsive=False,
                                    config={"displaylogo": False},
                                    style={"width": "100%"},
                                ),
                                chart_guide(
                                    "파란 막대(+)는 값이 커질수록 Y가 올라가는 방향, 빨간 막대(-)는 내려가는 방향입니다. "
                                    "흐리게 표시되고 주황색 테두리가 쳐진 막대(p>0.05)는 통계적으로 유의하지 않아 제거를 검토할 독립 변수입니다."
                                ),
                                # 2) Train(또는 Test) 순서별 실제값 vs 선형회귀 예측값 비교 그래프
                                html.Hr(className="my-3"),
                                dbc.Row(
                                    className="g-2 align-items-end mb-2",
                                    children=[
                                        dbc.Col(md=12, children=html.H6("🎯 실제값 vs 선형회귀 예측값 순서 비교 그래프", className="fw-bold small mb-1")),
                                        dbc.Col(md=4, children=[
                                            dbc.Label("비교 데이터 선택", className="small text-muted mb-1 d-block"),
                                            dcc.RadioItems(
                                                id="automl-pre-linreg-seq-split",
                                                value="train",
                                                labelClassName="automl-choice-inline",
                                                options=[
                                                    {"label": "📘 Train", "value": "train"},
                                                    {"label": "📗 Test", "value": "test"},
                                                ],
                                            ),
                                        ]),
                                        dbc.Col(md=4, children=[
                                            dbc.Label("그래프 표시 형태", className="small text-muted mb-1 d-block"),
                                            dcc.RadioItems(
                                                id="automl-pre-linreg-seq-style",
                                                value="scatter",
                                                labelClassName="automl-choice-inline",
                                                options=[
                                                    {"label": "🔵 산점도", "value": "scatter"},
                                                    {"label": "📈 선 연결", "value": "line"},
                                                ],
                                            ),
                                        ]),
                                        dbc.Col(md=4, children=[
                                            dbc.Label("실제값 정렬 기준 (추세 확인)", className="small text-muted mb-1 d-block"),
                                            dcc.Dropdown(
                                                id="automl-pre-linreg-seq-sort",
                                                value="asc",
                                                clearable=False,
                                                options=[
                                                    {"label": "⬆️ 실제값 오름차순 (낮음 → 높음)", "value": "asc"},
                                                    {"label": "⬇️ 실제값 내림차순 (높음 → 낮음)", "value": "desc"},
                                                    {"label": "📋 원본 순서 (org)", "value": "org"},
                                                ],
                                            ),
                                        ]),
                                    ],
                                ),
                                dcc.Graph(
                                    id="automl-pre-linreg-seq-graph",
                                    responsive=False,
                                    config={"displaylogo": False},
                                    style={"width": "100%"},
                                ),
                                chart_guide(
                                    "실제값 오름차순/내림차순으로 정렬하면 실제값 변화 추세에 따라 선형회귀 예측값이 저·중·고 구간에서 얼마나 잘 따라가는지 한눈에 보입니다. "
                                    "원본 순서(org)로 바꾸면 데이터 입력/시간 순 흐름을 확인할 수 있으며, 마우스를 올리면 원본 행 순번(#N)도 함께 표시됩니다."
                                ),
                                # 3) statsmodels OLS 유의성 검정 리포트 & 강조 표
                                html.Hr(className="my-3"),
                                html.Div(id="automl-pre-linreg-sm-report", className="mb-2"),
                                html.Div(id="automl-pre-linreg-table", className="mt-2 mb-2"),
                                html.Details(
                                    className="mt-2",
                                    children=[
                                        html.Summary("📋 실제값 vs 선형회귀 예측값 비교표 (선택 정렬 기준 앞 30건)", className="small fw-bold", style={"cursor": "pointer"}),
                                        html.Div(id="automl-pre-linreg-seq-table", className="mt-2"),
                                    ],
                                ),
                                html.Details(
                                    className="mt-2",
                                    children=[
                                        html.Summary("📄 statsmodels OLS summary() 원문 통계 리포트 펼쳐보기", className="small fw-bold text-primary", style={"cursor": "pointer"}),
                                        html.Pre(
                                            id="automl-pre-linreg-sm-summary",
                                            className="small p-2 rounded border mt-1 mb-0",
                                            style={"maxHeight": "340px", "overflowY": "auto", "whiteSpace": "pre", "fontFamily": "Consolas, 'Courier New', monospace"},
                                        ),
                                    ],
                                ),
                                _build_ols_summary_guide_section(),
                            ],
                        ),
                    ],
                ),
            ],
        ),
    ])


def build_panel_step5() -> html.Div:
    return html.Div([
        step_header(6, "이제 AI 모델들을 학습시켜 볼까요?", "학습 강도를 고른 뒤 버튼을 누르면, LightGBM·XGBoost·CatBoost 등 여러 실제 ML 모델이 교차검증으로 경쟁합니다."),
        dbc.Row(
            className="g-3 mb-3",
            children=[
                dbc.Col(
                    lg=6,
                    children=html.Div(
                        className="automl-subcard h-100",
                        children=[
                            dbc.Label("질문 1. 어떤 강도로 학습할까요?", className="fw-bold mb-2"),
                            dcc.RadioItems(
                                id="automl-train-mode",
                                value="balanced",
                                labelClassName="automl-choice-item",
                                options=[
                                    {"value": "fast", "label": choice_card("⚡", "빠르게 훑어보기 (가장 빠름)", "대표 모델 4가지를 3번씩 교차검증해 빠르게 확인합니다.")},
                                    {"value": "balanced", "label": choice_card("⚖️", "균형 있게 학습하기 (⭐ 추천)", "주요 6개 모델 + 5등분 교차검증 + 앙상블 합치기를 실행합니다.")},
                                    {"value": "accurate", "label": choice_card("🏆", "가장 정밀하게 학습하기", "전체 모델 + 세부 설정 자동 최적화(튜닝) + 앙상블 합치기를 실행합니다.")},
                                ],
                            ),
                            html.Hr(className="my-2"),
                            dbc.Label("질문 2. 데이터 맞춤 자동 보정 기능", className="fw-bold mb-1"),
                            dbc.Checklist(
                                id="automl-cfg-adv-flags",
                                options=[
                                    {"label": " 세부 설정 자동 최적화(튜닝) 함께 실행", "value": "hpo"},
                                    {"label": " 소수 데이터(불량 등) 가중치 보정", "value": "balance_weight"},
                                    {"label": " 분류 판정 기준선(Threshold) 자동 최적화", "value": "calibrate_th"},
                                    {"label": " 양의 왜도(오른쪽 꼬리) 숫자(Y) 로그 변환 보정", "value": "log1p"},
                                ],
                                value=["calibrate_th"],
                                className="small",
                            ),
                        ],
                    ),
                ),
                dbc.Col(
                    lg=6,
                    children=html.Div(
                        className="automl-subcard h-100",
                        children=[
                            dbc.Label("질문 3. 비교해 볼 AI 모델 고르기 (기본 추천이 선택되어 있습니다)", className="fw-bold mb-2"),
                            dbc.Checklist(
                                id="automl-cfg-models",
                                options=EASY_MODEL_CHOICES,
                                value=["GBM", "CAT", "XGB", "RF", "XT", "LR"],
                                className="small",
                            ),
                        ],
                    ),
                ),
            ],
        ),
        html.Details(
            className="automl-subcard mb-3",
            children=[
                html.Summary("⚙️ 전문가 세부 설정 더보기 (필요할 때만 열어보세요)", className="fw-bold", style={"cursor": "pointer"}),
                dbc.Row(
                    className="g-2 mt-2",
                    children=[
                        dbc.Col(md=3, children=[dbc.Label("실험 이름", className="small fw-bold"), dbc.Input(id="automl-cfg-exp-name", value="AI_품질예측_실험", size="sm")]),
                        dbc.Col(md=2, children=[dbc.Label("담당자", className="small fw-bold"), dbc.Input(id="automl-cfg-owner", value="품질기술팀", size="sm")]),
                        dbc.Col(md=4, children=[dbc.Label("채점 기준 (평가지표)", className="small fw-bold"), dcc.Dropdown(id="automl-cfg-metric", options=METRIC_OPTIONS, value="root_mean_squared_error", clearable=False)]),
                        dbc.Col(md=3, children=[dbc.Label("프리셋", className="small fw-bold"), dcc.Dropdown(id="automl-cfg-presets", options=[
                            {"label": "best_quality", "value": "best_quality"},
                            {"label": "high_quality", "value": "high_quality"},
                            {"label": "good_quality", "value": "good_quality"},
                            {"label": "medium_quality", "value": "medium_quality"},
                        ], value="high_quality", clearable=False)]),
                        dbc.Col(md=3, children=[dbc.Label("교차검증 횟수 (K-Fold)", className="small fw-bold"), dcc.Dropdown(id="automl-cfg-bag-folds", options=[{"label": f"{k}회", "value": k} for k in (3, 5, 8)], value=5, clearable=False)]),
                        dbc.Col(md=3, children=[dbc.Label("앙상블 합치기", className="small fw-bold"), dcc.Dropdown(id="automl-cfg-stack-levels", options=[{"label": "사용 안 함", "value": 0}, {"label": "사용 (L2 앙상블)", "value": 1}], value=1, clearable=False)]),
                        dbc.Col(md=3, children=[dbc.Label("연산 장치", className="small fw-bold"), dcc.Dropdown(id="automl-cfg-device", options=[{"label": "자동 선택", "value": "auto"}, {"label": "CPU 전용", "value": "cpu"}, {"label": "GPU 우선 (실패 시 CPU)", "value": "gpu"}], value="auto", clearable=False)]),
                        dbc.Col(md=3, children=[dbc.Label("최대 시간 (초)", className="small fw-bold"), dbc.Input(id="automl-cfg-time-limit", type="number", value=120, min=10, max=1800, size="sm")]),
                    ],
                ),
                html.Hr(className="my-3"),
                html.Div("🧠 신경망(MLP · Tabular ResNet) 세부 아키텍처 설정", className="small fw-bold mb-1"),
                html.Small(
                    "위 모델 목록에서 '신경망(NN_TORCH)'을 체크했을 때 적용됩니다. 회귀 타깃 자동 표준화 · AdamW · Cosine LR · 조기 종료가 기본 활성화됩니다.",
                    className="text-muted d-block mb-2",
                ),
                dbc.Row(
                    className="g-2",
                    children=[
                        dbc.Col(md=3, children=[
                            dbc.Label("네트워크 구조", className="small fw-bold"),
                            dcc.Dropdown(
                                id="automl-nn-arch",
                                options=[
                                    {"label": "Tabular ResNet 잔차 블록 (추천)", "value": "resnet"},
                                    {"label": "표준 Dense MLP", "value": "mlp"},
                                ],
                                value="resnet",
                                clearable=False,
                            ),
                        ]),
                        dbc.Col(md=3, children=[
                            dbc.Label("은닉층 크기", className="small fw-bold"),
                            dcc.Dropdown(
                                id="automl-nn-hidden",
                                options=[
                                    {"label": "(64, 32) — 경량 소표본용", "value": "64,32"},
                                    {"label": "(128, 64) — 균형 표준 (추천)", "value": "128,64"},
                                    {"label": "(192, 128) — 고용량", "value": "192,128"},
                                    {"label": "(256, 128, 64) — 3층 심층", "value": "256,128,64"},
                                ],
                                value="128,64",
                                clearable=False,
                            ),
                        ]),
                        dbc.Col(md=3, children=[
                            dbc.Label("활성화 함수", className="small fw-bold"),
                            dcc.Dropdown(
                                id="automl-nn-act",
                                options=[
                                    {"label": "SiLU / Swish (추천)", "value": "silu"},
                                    {"label": "GELU", "value": "gelu"},
                                    {"label": "ReLU", "value": "relu"},
                                ],
                                value="silu",
                                clearable=False,
                            ),
                        ]),
                        dbc.Col(md=3, children=[
                            dbc.Label("정규화 층", className="small fw-bold"),
                            dcc.Dropdown(
                                id="automl-nn-norm",
                                options=[
                                    {"label": "LayerNorm (소표본 안정 · 추천)", "value": "layernorm"},
                                    {"label": "BatchNorm1d", "value": "batchnorm"},
                                    {"label": "사용 안 함", "value": "none"},
                                ],
                                value="layernorm",
                                clearable=False,
                            ),
                        ]),
                        dbc.Col(md=3, children=[
                            dbc.Label("Dropout 비율", className="small fw-bold"),
                            dcc.Dropdown(
                                id="automl-nn-dropout",
                                options=[
                                    {"label": "0.0 (미적용)", "value": 0.0},
                                    {"label": "0.10 (약함)", "value": 0.1},
                                    {"label": "0.15 (균형 · 추천)", "value": 0.15},
                                    {"label": "0.25 (과적합 강한 억제)", "value": 0.25},
                                ],
                                value=0.15,
                                clearable=False,
                            ),
                        ]),
                        dbc.Col(md=3, children=[
                            dbc.Label("회귀 손실 함수", className="small fw-bold"),
                            dcc.Dropdown(
                                id="automl-nn-loss",
                                options=[
                                    {"label": "Huber (이상치 강건 · 추천)", "value": "huber"},
                                    {"label": "MSE (평균제곱오차)", "value": "mse"},
                                ],
                                value="huber",
                                clearable=False,
                            ),
                        ]),
                        dbc.Col(md=3, children=[
                            dbc.Label("시드 앙상블 수", className="small fw-bold"),
                            dcc.Dropdown(
                                id="automl-nn-ensemble",
                                options=[
                                    {"label": "1개 (가장 빠름)", "value": 1},
                                    {"label": "3개 평균 (균형 · 추천)", "value": 3},
                                    {"label": "5개 평균 (고정밀)", "value": 5},
                                ],
                                value=3,
                                clearable=False,
                            ),
                        ]),
                        dbc.Col(md=3, children=[
                            dbc.Label("범주형 임베딩", className="small fw-bold"),
                            dcc.Dropdown(
                                id="automl-nn-cat-emb",
                                options=[
                                    {"label": "사용 (고범주 임베딩 · 추천)", "value": "yes"},
                                    {"label": "미사용 (5단계 인코딩 사용)", "value": "no"},
                                ],
                                value="yes",
                                clearable=False,
                            ),
                        ]),
                    ],
                ),
            ],
        ),
        html.Div(id="automl-linter-box", className="mb-3"),
        dbc.Button(
            "🚀 AI 모델 학습 시작하기 (여러 모델 한 번에 비교)",
            id="automl-btn-train",
            color="success",
            size="lg",
            className="w-100 fw-bold py-3 mb-3",
        ),
        # 비동기 백그라운드 학습 진행률 표시 영역
        html.Div(
            id="automl-train-progress-wrap",
            style={"display": "none"},
            className="automl-subcard mb-3",
            children=[
                html.Div(id="automl-train-progress-msg", className="small fw-bold mb-2"),
                dbc.Progress(id="automl-train-progress-bar", value=0, striped=True, animated=True, color="success", style={"height": "22px"}),
            ],
        ),
        html.Div(id="automl-exec-banner", className="mb-3"),
        dcc.Graph(id="automl-step5-quick-lb-graph", config={"displaylogo": False, "responsive": True}),
    ])


def build_panel_step6() -> html.Div:
    return html.Div([
        step_header(7, "가장 마음에 드는 AI 모델을 고르고, 세부 조정을 해볼까요?", "여러 모델의 점수와 속도를 비교해 최종 모델을 고르고, 원하면 세부 설정을 자동으로 더 가다듬을 수 있습니다."),
        dbc.Row(
            className="g-3 mb-3",
            children=[
                dbc.Col(
                    lg=6,
                    children=html.Div(
                        className="automl-subcard",
                        children=[
                            dcc.Graph(id="automl-leaderboard-graph", config={"displaylogo": False, "responsive": True}),
                            chart_guide("막대가 오른쪽으로 길수록 점수가 높고 똑똑한 모델입니다. 교차검증(CV) 점수와 Test Data 점수가 비슷할수록 믿을 수 있습니다."),
                        ],
                    ),
                ),
                dbc.Col(
                    lg=6,
                    children=html.Div(
                        className="automl-subcard",
                        children=[
                            dcc.Graph(id="automl-speed-graph", config={"displaylogo": False, "responsive": True}),
                            chart_guide("왼쪽 위에 있을수록 '정확하면서도 빠른' 모델입니다. 점수가 거의 같다면 앙상블보다 가벼운 단일 모델이 현장에 쓰기 좋습니다."),
                        ],
                    ),
                ),
            ],
        ),
        html.Div(id="automl-tost-banner", className="mb-3"),
        html.Div(
            className="automl-subcard mb-3",
            children=[
                dbc.Row(
                    align="center",
                    className="mb-2",
                    children=[
                        dbc.Col(md=8, children=html.H6("📋 모델별 전체 성적표", className="fw-bold mb-0")),
                        dbc.Col(md=4, className="text-md-end", children=dbc.Button("📥 성적표 CSV 다운로드", id="automl-btn-dl-lb", color="secondary", outline=True, size="sm")),
                    ],
                ),
                html.Div(id="automl-leaderboard-table-div"),
            ],
        ),
        dbc.Row(
            className="g-3 mb-3",
            children=[
                dbc.Col(
                    md=6,
                    children=html.Div(
                        className="automl-subcard h-100",
                        children=[
                            dbc.Label("질문 1. 최종적으로 사용할 AI 모델을 고르세요", className="fw-bold mb-2"),
                            dcc.Dropdown(id="automl-select-model", placeholder="모델을 고르세요", clearable=False, className="mb-2"),
                            dbc.Button("✅ 이 모델을 최종 모델로 선택하기", id="automl-btn-confirm-model", color="primary", className="w-100 fw-bold"),
                            html.Div(id="automl-select-model-msg", className="mt-2 small"),
                        ],
                    ),
                ),
                dbc.Col(
                    md=6,
                    children=html.Div(
                        className="automl-subcard h-100",
                        children=[
                            dbc.Label("질문 2. 고른 모델의 세부 설정을 자동으로 더 다듬어 볼까요? (튜닝)", className="fw-bold mb-2"),
                            html.P("교차검증(CV) 점수를 기준으로 여러 조합을 탐색하며, 성능이 개선될 때만 안전하게 모델을 교체합니다.", className="text-muted small mb-2"),
                            dbc.Button("🔧 선택한 모델 세부 조정(튜닝) 실행 & 전후 비교", id="automl-btn-run-tune", color="warning", className="w-100 fw-bold"),
                            html.Div(id="automl-tune-status-msg", className="mt-2 small"),
                        ],
                    ),
                ),
            ],
        ),
        dcc.Loading(
            type="circle",
            children=html.Div(
                id="automl-tune-result-wrap",
                style={"display": "none"},
                className="automl-subcard",
                children=[
                    dbc.Row(
                        align="center",
                        className="mb-2",
                        children=[
                            dbc.Col(md=8, children=html.H6("🔧 세부 설정 조정 전(Before) vs 조정 후(After) 비교 리포트", className="fw-bold mb-0")),
                            dbc.Col(md=4, className="text-md-end", children=dbc.Button("📥 설정 변화표 CSV 다운로드", id="automl-btn-dl-params", color="secondary", outline=True, size="sm")),
                        ],
                    ),
                    html.Div(id="automl-tune-kpi-row", className="mb-3"),
                    dcc.Graph(id="automl-tune-compare-graph", config={"displaylogo": False, "responsive": True}),
                    chart_guide("조정 후(초록색)가 조정 전(회색)보다 오차가 0선에 더 가깝거나 분류 점수가 높다면 튜닝 효과가 있는 것입니다."),
                    html.Div(id="automl-tune-params-table", className="mt-2"),
                ],
            ),
        ),
    ])


def build_panel_step7() -> html.Div:
    return html.Div([
        step_header(8, "선택한 모델의 실력을 여러 그래프로 자세히 확인해 보세요", "Test Data에 대해 모델이 얼마나 잘 맞혔는지, 어디서 틀렸는지 4가지 그래프와 표로 점검합니다."),
        html.Div(id="automl-step7-banner", className="mb-3"),
        html.Div(id="automl-step7-kpi", className="mb-3"),
        html.Div(
            className="automl-subcard mb-3",
            children=[
                dbc.Row(
                    align="center",
                    className="g-2",
                    children=[
                        dbc.Col(md=6, children=[
                            dbc.Label("그래프 보는 방식 고르기", className="fw-bold small mb-1"),
                            dcc.RadioItems(
                                id="automl-eval-view-mode",
                                value="all",
                                labelClassName="automl-choice-inline",
                                options=[
                                    {"label": "📊 모든 그래프 한눈에 보기", "value": "all"},
                                    {"label": "🔍 그래프 하나만 크게 보기", "value": "single"},
                                ],
                            ),
                        ]),
                        dbc.Col(md=6, id="automl-eval-single-wrap", style={"display": "none"}, children=[
                            dbc.Label("크게 볼 그래프 고르기", className="fw-bold small mb-1"),
                            dcc.Dropdown(
                                id="automl-eval-single-pick",
                                value=1,
                                clearable=False,
                                options=[
                                    {"label": "1번 그래프 (실제 vs 예측 / 맞힘·틀림 표)", "value": 1},
                                    {"label": "2번 그래프 (오차 패턴 / 종류별 성적표)", "value": 2},
                                    {"label": "3번 그래프 (오차 분포 / 구별력 ROC 곡선)", "value": 3},
                                    {"label": "4번 그래프 (데이터 양에 따른 실력 변화 · 학습 곡선)", "value": 4},
                                    {"label": "5번 그래프 (순서별 실제값 vs AI 예측값 비교 · 회귀)", "value": 5},
                                ],
                            ),
                        ]),
                        dbc.Col(md=12, id="automl-eval-seq-style-wrap", style={"display": "none"}, children=[
                            dbc.Row(
                                className="g-2 align-items-end pt-1 border-top",
                                children=[
                                    dbc.Col(md=6, children=[
                                        dbc.Label("5번 순서 비교 그래프 형태 (회귀 전용)", className="fw-bold small mb-1 d-block"),
                                        dcc.RadioItems(
                                            id="automl-eval-seq-style",
                                            value="scatter",
                                            labelClassName="automl-choice-inline",
                                            options=[
                                                {"label": "🔵 산점도", "value": "scatter"},
                                                {"label": "📈 선 연결", "value": "line"},
                                            ],
                                        ),
                                    ]),
                                    dbc.Col(md=6, children=[
                                        dbc.Label("5번 순서 비교 그래프 실제값 정렬 기준 (추세 확인)", className="fw-bold small mb-1 d-block"),
                                        dcc.Dropdown(
                                            id="automl-eval-seq-sort",
                                            value="asc",
                                            clearable=False,
                                            options=[
                                                {"label": "⬆️ 실제값 오름차순 (낮음 → 높음)", "value": "asc"},
                                                {"label": "⬇️ 실제값 내림차순 (높음 → 낮음)", "value": "desc"},
                                                {"label": "📋 원본 순서 (org)", "value": "org"},
                                            ],
                                        ),
                                    ]),
                                ],
                            ),
                        ]),
                    ],
                ),
            ],
        ),
        # 전체 보기 그리드 뷰와 단일 확대 뷰를 DOM상 완전 분리해 Plotly responsive 0px 축소 사라짐 버그 차단
        html.Div(
            id="automl-eval-grid-wrap",
            style={"display": "block"},
            children=dcc.Loading(
                type="circle",
                children=[
                    dbc.Row(
                        className="g-3",
                        children=[
                            dbc.Col(id="automl-eval-col-1", lg=6, children=html.Div(className="automl-subcard", children=[
                                dcc.Graph(id="automl-eval-fig-1", responsive=False, config={"displaylogo": False}, style={"width": "100%"}),
                                html.Div(id="automl-eval-guide-1"),
                            ])),
                            dbc.Col(id="automl-eval-col-2", lg=6, children=html.Div(className="automl-subcard", children=[
                                dcc.Graph(id="automl-eval-fig-2", responsive=False, config={"displaylogo": False}, style={"width": "100%"}),
                                html.Div(id="automl-eval-guide-2"),
                            ])),
                            dbc.Col(id="automl-eval-col-3", lg=6, children=html.Div(className="automl-subcard", children=[
                                dcc.Graph(id="automl-eval-fig-3", responsive=False, config={"displaylogo": False}, style={"width": "100%"}),
                                html.Div(id="automl-eval-guide-3"),
                            ])),
                            dbc.Col(id="automl-eval-col-4", lg=6, children=html.Div(className="automl-subcard", children=[
                                dcc.Graph(id="automl-eval-fig-4", responsive=False, config={"displaylogo": False}, style={"width": "100%"}),
                                html.Div(id="automl-eval-guide-4"),
                            ])),
                            dbc.Col(id="automl-eval-col-5", lg=12, style={"display": "none"}, children=html.Div(className="automl-subcard", children=[
                                dcc.Graph(id="automl-eval-fig-5", responsive=False, config={"displaylogo": False}, style={"width": "100%"}),
                                html.Div(id="automl-eval-guide-5"),
                            ])),
                        ],
                    ),
                ],
            ),
        ),
        html.Div(
            id="automl-eval-single-view-wrap",
            style={"display": "none"},
            className="automl-subcard",
            children=[
                dcc.Graph(
                    id="automl-eval-single-fig",
                    responsive=False,
                    config={"displaylogo": False},
                    style={"width": "100%"},
                ),
                html.Div(id="automl-eval-single-guide"),
            ],
        ),
        html.Div(
            id="automl-eval-nn-card",
            style={"display": "none"},
            className="automl-subcard mt-3",
            children=[
                html.H6("🧠 신경망(Tabular ResNet / MLP) 학습 수렴 진단 & Epoch별 손실 곡선", className="fw-bold mb-2"),
                html.Div(id="automl-eval-nn-badges", className="mb-2"),
                dcc.Graph(id="automl-eval-nn-loss-graph", config={"displaylogo": False, "responsive": True}),
                chart_guide("파란선(학습 손실)과 초록선(검증 손실)이 함께 내려가다가 검증 손실이 더 이상 줄지 않으면 조기 종료(Early Stopping)가 작동하며, 빨간 점선(Best Epoch) 시점의 최적 가중치를 자동 복원합니다."),
            ],
        ),
        html.Div(
            className="automl-subcard mt-3",
            children=[
                dbc.Row(
                    align="center",
                    className="mb-2",
                    children=[
                        dbc.Col(md=8, children=html.H6("📋 Test Data 실제값 vs AI 예측값 상세표", className="fw-bold mb-0")),
                        dbc.Col(md=4, className="text-md-end", children=dbc.Button("📥 Test Data 예측 결과 CSV 받기", id="automl-btn-dl-eval-csv", color="primary", outline=True, size="sm")),
                    ],
                ),
                html.Div(id="automl-step7-pred-table"),
            ],
        ),
    ])


def build_panel_step8() -> html.Div:
    return html.Div([
        step_header(9, "만든 모델을 실무에 바로 활용해 보세요!", "어떤 요인이 가장 중요했는지 그래프로 확인하고, 새 데이터 예측·모델 파일·보고서 다운로드 및 실험계획법(DOE) 연계를 실행합니다."),
        # 8-1. 핵심 영향 요인 & 변화 곡선
        dbc.Row(
            className="g-3 mb-3",
            children=[
                dbc.Col(
                    lg=6,
                    children=html.Div(
                        className="automl-subcard h-100",
                        children=[
                            html.H6("🔍 1) 결과에 가장 큰 영향을 준 요인 순위 (10회 순열 중요도 + FDR 보정)", className="fw-bold mb-2"),
                            dcc.Graph(id="automl-explain-fi-graph", config={"displaylogo": False, "responsive": True}),
                            chart_guide("막대가 길수록 예측 결과에 큰 영향을 주는 핵심 요인입니다. 파란색은 우연이 아니라 통계적으로 확실한(FDR 보정 유의) 요인입니다."),
                        ],
                    ),
                ),
                dbc.Col(
                    lg=6,
                    children=html.Div(
                        className="automl-subcard h-100",
                        children=[
                            html.H6("📈 2) 요인 값을 바꾸면 예측 결과가 어떻게 달라질까?", className="fw-bold mb-2"),
                            dbc.Row(
                                className="g-2 mb-2",
                                children=[
                                    dbc.Col(md=6, children=[dbc.Label("살펴볼 1번 요인", className="small fw-bold mb-1"), dcc.Dropdown(id="automl-pdp-feat1", clearable=False)]),
                                    dbc.Col(md=6, children=[dbc.Label("함께 볼 2번 요인 (등고선용, 선택)", className="small fw-bold mb-1"), dcc.Dropdown(id="automl-pdp-feat2", value="(없음)", clearable=False)]),
                                ],
                            ),
                            dcc.Graph(id="automl-explain-pdp-graph", config={"displaylogo": False, "responsive": True}),
                            chart_guide("1번 요인이 커질수록 결과가 올라가는지, 중간에서 꺾이는지 봅니다. 2번 요인을 고르면 두 조건이 만나는 등고선 지도도 같이 그려집니다."),
                        ],
                    ),
                ),
            ],
        ),
        # 8-2. 새 데이터로 바로 예측해 보기
        html.Div(
            className="automl-subcard mb-3",
            children=[
                html.H6("🧪 3) 새로운 데이터로 바로 예측해 보기", className="fw-bold mb-2"),
                dbc.Row(
                    className="g-3 align-items-end mb-2",
                    children=[
                        dbc.Col(md=4, children=[
                            dbc.Label("실행 방식 고르기", className="small fw-bold mb-1"),
                            dcc.RadioItems(
                                id="automl-test-mode",
                                value="compare",
                                labelClassName="automl-choice-inline",
                                options=[
                                    {"label": "예측만 하기", "value": "pred_only"},
                                    {"label": "실제 정답과 비교 채점하기", "value": "compare"},
                                ],
                            ),
                        ]),
                        dbc.Col(md=5, children=[
                            dbc.Label("새 데이터 올리기 (CSV / XLSX)", className="small fw-bold mb-1"),
                            dcc.Upload(
                                id="automl-test-upload",
                                children=html.Div(["새 데이터 파일 끌어다 놓기 또는 ", html.B("클릭 선택", className="text-primary")]),
                                style={
                                    "width": "100%", "padding": "8px 10px", "borderWidth": "1px",
                                    "borderStyle": "dashed", "borderRadius": "8px", "textAlign": "center", "cursor": "pointer",
                                },
                                multiple=False,
                            ),
                        ]),
                        dbc.Col(md=3, children=[
                            dbc.Button("🧪 Test Data로 바로 체험", id="automl-btn-test-sample", color="secondary", outline=True, className="w-100"),
                        ]),
                    ],
                ),
                html.Div(id="automl-test-upload-msg", className="small mb-2"),
                html.Div(id="automl-test-metrics-div", className="mb-2"),
                html.Div(id="automl-test-result-table", className="mb-2"),
                dbc.Button("📥 예측 결과 CSV 다운로드", id="automl-btn-dl-test-csv", color="primary", outline=True, size="sm", style={"display": "none"}),
            ],
        ),
        # 8-3. 다운로드 & 다음 단계로 연계
        dbc.Row(
            className="g-3 mb-3",
            children=[
                dbc.Col(
                    lg=6,
                    children=html.Div(
                        className="automl-subcard h-100",
                        children=[
                            html.H6("📥 4) 모델 저장 및 종합 보고서 내려받기", className="fw-bold mb-2"),
                            dbc.Row(
                                className="g-2 mb-2",
                                children=[
                                    dbc.Col(md=5, children=[
                                        dbc.Label("저장할 모델 별칭 (선택)", className="small fw-bold mb-1"),
                                        dbc.Input(
                                            id="automl-save-model-alias",
                                            placeholder="예: 보스턴주택_v1 (비우면 실험명 사용)",
                                            size="sm",
                                        ),
                                    ]),
                                    dbc.Col(md=7, children=[
                                        dbc.Label("모델 메모 / 버전 설명 (선택)", className="small fw-bold mb-1"),
                                        dbc.Input(
                                            id="automl-save-model-memo",
                                            placeholder="예: 11월 공정 데이터, 파생변수 2종 적용",
                                            size="sm",
                                        ),
                                    ]),
                                ],
                            ),
                            html.Div(
                                className="d-flex flex-wrap gap-2",
                                children=[
                                    dbc.Button("💾 학습된 모델 파일 저장 (.pkl)", id="automl-btn-dl-pkl", color="dark", size="sm"),
                                    dbc.Button("🌐 HTML 보고서 (그래프 포함)", id="automl-btn-dl-html", color="primary", size="sm"),
                                    dbc.Button("📊 엑셀 보고서 (.xlsx)", id="automl-btn-dl-excel", color="success", size="sm"),
                                    dbc.Button("📄 요약 문서 (.md)", id="automl-btn-dl-md", color="secondary", size="sm"),
                                    dbc.Button("⚙️ 설정 파일 (.json)", id="automl-btn-dl-json", color="secondary", outline=True, size="sm"),
                                ],
                            ),
                            html.Small(
                                "💡 저장된 .pkl 모델에는 선택 모델·전처리·파생변수·기준 성능 메모가 함께 포함되며, '모델 불러오기 · Test 평가' 메뉴에서 다시 불러와 외부 Test Data를 평가하거나 순수 sklearn 코드를 확인할 수 있습니다.",
                                className="text-muted d-block mt-2",
                            ),
                        ],
                    ),
                ),
                dbc.Col(
                    lg=6,
                    children=html.Div(
                        className="automl-subcard h-100",
                        children=[
                            html.H6("🔗 5) 다음 단계로 이어서 하기", className="fw-bold mb-2"),
                            html.Div(
                                className="d-flex flex-wrap gap-2",
                                children=[
                                    dbc.Button("🧪 저장 모델 불러오기 · Test 평가", href="/automl/evaluate", color="primary", size="sm"),
                                    dbc.Button("🎯 최적 조건 찾아보기 (What-If 역설계)", href="/automl/predict", color="info", size="sm"),
                                    dbc.Button("🧪 핵심 요인으로 실험 설계(DOE)하기", id="automl-btn-handoff-doe", color="warning", size="sm"),
                                    dbc.Button("🗂️ 과거 실험과 성능 비교하기", href="/automl/experiments", color="secondary", outline=True, size="sm"),
                                ],
                            ),
                            html.Div(id="automl-handoff-msg", className="mt-2"),
                        ],
                    ),
                ),
            ],
        ),
        # 8-4. 접이식 한국어 자동 해설 & AI 자문
        html.Details(
            className="automl-subcard mb-2",
            open=True,
            children=[
                html.Summary("📑 자동 작성된 종합 분석 보고서 읽어보기 (클릭해서 접기/펼치기)", className="fw-bold", style={"cursor": "pointer"}),
                html.Div(className="automl-narrative-box mt-2", children=dcc.Markdown(id="automl-narrative-md")),
            ],
        ),
        html.Details(
            className="automl-subcard",
            open=True,
            children=[
                html.Summary("🤖 AI 엔지니어링 자문에게 결과 물어보기 (클릭해서 접기/펼치기)", className="fw-bold", style={"cursor": "pointer"}),
                dbc.Row(
                    className="g-2 mt-2 mb-2 align-items-end",
                    children=[
                        dbc.Col(md=4, children=[
                            dbc.Label("자문 엔진 선택", className="small fw-bold mb-1"),
                            dcc.Dropdown(
                                id="automl-llm-mode",
                                options=[
                                    {"label": "내장 규칙 기반 해설 (오프라인)", "value": "off"},
                                    {"label": "🚀 Antigravity SDK (GEMINI_API_KEY 할당량)", "value": "antigravity"},
                                    {"label": "Google Gemini API (API Key)", "value": "gemini"},
                                    {"label": "사내 LLM 엔드포인트", "value": "internal"},
                                ],
                                value="off",
                                clearable=False,
                            ),
                        ]),
                        dbc.Col(md=8, children=[
                            dbc.Label("추가 질문 (선택 사항)", className="small fw-bold mb-1"),
                            dbc.Input(id="automl-llm-question", placeholder="예: 불량을 줄이려면 어느 조건부터 바꿀까요?", size="sm"),
                        ]),
                    ],
                ),
                html.Div(
                    id="automl-llm-agy-box",
                    style={"display": "none"},
                    className="mb-2",
                    children=[
                        dbc.Row(
                            className="g-2 align-items-end",
                            children=[
                                dbc.Col(md=7, children=[
                                    dbc.Label("Antigravity 모델 선택 (실제 호출 가능한 목록 자동 조회)", className="small fw-bold mb-1"),
                                    dcc.Dropdown(
                                        id="automl-agy-model",
                                        options=[{"label": "⭐ 자동 선택 (SDK 기본값)", "value": "auto"}],
                                        value="auto",
                                        clearable=False,
                                        placeholder="호출 가능한 모델을 불러오는 중...",
                                    ),
                                ]),
                                dbc.Col(md=5, children=[
                                    dbc.Button("🔄 호출 가능한 모델 불러오기", id="automl-btn-fetch-agy-models", color="secondary", outline=True, size="sm", className="w-100"),
                                ]),
                            ],
                        ),
                        html.Div(
                            id="automl-agy-custom-wrap",
                            style={"display": "none"},
                            className="mt-2",
                            children=dbc.Input(id="automl-agy-model-custom", placeholder="호출할 모델 ID 직접 입력", size="sm"),
                        ),
                        html.Div(id="automl-agy-status-msg", className="small mt-1"),
                    ],
                ),
                html.Div(
                    id="automl-llm-gemini-box",
                    style={"display": "none"},
                    className="mb-2",
                    children=[
                        dbc.Row(
                            className="g-2 align-items-end",
                            children=[
                                dbc.Col(md=4, children=[
                                    dbc.Label("Google Gemini API Key", className="small fw-bold mb-1"),
                                    dbc.Input(id="automl-llm-apikey", type="password", placeholder="AIza... (환경변수 GEMINI_API_KEY 사용 시 비워도 됨)", size="sm"),
                                ]),
                                dbc.Col(md=5, children=[
                                    dbc.Label("Gemini 모델 선택 (실제 호출 가능한 목록)", className="small fw-bold mb-1"),
                                    dcc.Dropdown(
                                        id="automl-gemini-model",
                                        options=[],
                                        value=None,
                                        clearable=False,
                                        placeholder="'호출 가능한 모델 불러오기' 클릭 또는 모드 선택 시 자동 조회",
                                    ),
                                ]),
                                dbc.Col(md=3, children=[
                                    dbc.Button("🔄 호출 가능한 모델 불러오기", id="automl-btn-fetch-gemini-models", color="secondary", outline=True, size="sm", className="w-100"),
                                ]),
                            ],
                        ),
                        html.Div(
                            id="automl-gemini-custom-wrap",
                            style={"display": "none"},
                            className="mt-2",
                            children=dbc.Input(id="automl-gemini-model-custom", placeholder="호출할 모델 ID 직접 입력", size="sm"),
                        ),
                        html.Div(id="automl-gemini-fetch-msg", className="small mt-1"),
                    ],
                ),
                html.Div(
                    id="automl-llm-internal-box",
                    style={"display": "none"},
                    className="mb-2",
                    children=dbc.Row(
                        className="g-2",
                        children=[
                            dbc.Col(md=5, children=[
                                dbc.Label("사내 LLM URL (/v1/chat/completions)", className="small fw-bold mb-1"),
                                dbc.Input(id="automl-internal-url", value="http://localhost:8000/v1/chat/completions", size="sm"),
                            ]),
                            dbc.Col(md=4, children=[
                                dbc.Label("모델 이름", className="small fw-bold mb-1"),
                                dbc.Input(id="automl-internal-model", value="qwen2.5-72b-instruct", size="sm"),
                            ]),
                            dbc.Col(md=3, children=[
                                dbc.Label("API Key (선택)", className="small fw-bold mb-1"),
                                dbc.Input(id="automl-internal-apikey", type="password", placeholder="없으면 비움", size="sm"),
                            ]),
                        ],
                    ),
                ),
                html.Div(
                    className="d-flex flex-wrap align-items-center gap-2 mb-2",
                    children=[
                        dbc.Button("🤖 AI 해설 생성하기", id="automl-btn-ask-llm", color="primary", size="sm"),
                        html.Label(
                            htmlFor="automl-copy-prompt-btn",
                            className="btn btn-outline-secondary btn-sm d-inline-flex align-items-center gap-1 mb-0",
                            style={"cursor": "pointer"},
                            children=[
                                dcc.Clipboard(
                                    id="automl-copy-prompt-btn",
                                    target_id="automl-prompt-preview-text",
                                    title="분석 요약 프롬프트를 클립보드에 복사",
                                    style={"display": "inline-block"},
                                ),
                                html.Span("📋 분석 요약 프롬프트 복사 (Antigravity / Gemini 웹 붙여넣기용)"),
                            ],
                        ),
                    ],
                ),
                html.Details(
                    className="mb-2",
                    children=[
                        html.Summary("📝 전송·복사되는 프롬프트 미리보기 (원본 데이터 미포함 · 클릭)", className="small text-muted fw-semibold", style={"cursor": "pointer"}),
                        html.Pre(
                            id="automl-prompt-preview-text",
                            children="먼저 6단계에서 AI 모델 학습을 완료하면 요약 프롬프트가 자동으로 생성됩니다.",
                            style={
                                "maxHeight": "260px",
                                "overflowY": "auto",
                                "fontSize": "12px",
                                "padding": "10px 12px",
                                "borderRadius": "8px",
                                "border": "1px solid var(--app-border, #cbd5e1)",
                                "backgroundColor": "var(--app-surface, #ffffff)",
                                "whiteSpace": "pre-wrap",
                                "marginTop": "6px",
                            },
                        ),
                    ],
                ),
                dcc.Loading(
                    type="circle",
                    children=[
                        html.Div(id="automl-llm-status", className="mb-2"),
                        html.Div(
                            className="automl-narrative-box",
                            children=dcc.Markdown(id="automl-llm-output-md", children="위에서 엔진(오프라인 / Gemini / 사내 LLM)을 고르고 **[🤖 AI 해설 생성하기]** 버튼을 눌러 보세요."),
                        ),
                    ],
                ),
            ],
        ),
    ])


def build_all_panels() -> List[html.Div]:
    return [
        build_panel_step1(),
        build_panel_step_overview(),
        build_panel_step2(),
        build_panel_step3(),
        build_panel_step4(),
        build_panel_step5(),
        build_panel_step6(),
        build_panel_step7(),
        build_panel_step8(),
    ]
