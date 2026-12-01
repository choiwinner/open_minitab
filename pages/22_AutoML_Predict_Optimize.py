# -*- coding: utf-8 -*-
"""
AutoML 실시간 What-If 시뮬레이터, 최적 공정 조건 역설계 및 배치 예측 페이지 (pages/22_AutoML_Predict_Optimize.py)
경로: /automl/predict

개선 사항:
- 12개 초과 피처 접이식 확장으로 전체 피처 What-If 지원
- artifact.target_stats 기반 기본 Target / LSL / USL 자동 산출
- 다중 분류 역설계 대상 클래스(target_class) 드롭다운 추가
- feature_importance 전달로 핵심 인자 기반 DOE 핸드오프 및 수치 인자 2개 미만 경고
- ppm_expected 표시 및 배치 예측 다중분류 최대 확률/예외 안전 처리
"""

import base64
import io
from typing import Any, Dict, List, Optional
import dash
from dash import ALL, Input, Output, State, callback, ctx, dash_table, dcc, html
import dash_bootstrap_components as dbc
import numpy as np
import pandas as pd

from omt_automl.registry import (
    get_experiment_bundle,
    list_experiments,
    load_experiment_artifact,
    load_experiment_dataframe,
)
from omt_automl.optimization import (
    build_optimization_figure,
    optimize_process_conditions,
    run_whatif_prediction,
)


dash.register_page(
    __name__,
    path="/automl/predict",
    name="AutoML 예측·공정최적화",
    title="AutoML 실시간 시뮬레이터 및 공정 역설계 - Open Minitab",
)


def _build_whatif_card(f_col: str, f_info: Dict[str, Any]) -> dbc.Col:
    if f_info.get("type") == "numeric":
        f_min = round(float(f_info.get("min", 0.0)), 3)
        f_max = round(float(f_info.get("max", 1.0)), 3)
        f_med = round(float(f_info.get("median", 0.5)), 3)
        return dbc.Col(
            md=3,
            className="mb-2",
            children=html.Div(
                className="automl-subcard py-2 px-3 mb-0",
                children=[
                    dbc.Label(f"{f_col} [{f_min} ~ {f_max}]", className="small fw-bold mb-1"),
                    dbc.Input(
                        id={"type": "whatif-input", "col": f_col},
                        type="number",
                        value=f_med,
                        step="any",
                        size="sm",
                    ),
                ],
            ),
        )
    cats = f_info.get("categories", ["기본값"]) or ["기본값"]
    return dbc.Col(
        md=3,
        className="mb-2",
        children=html.Div(
            className="automl-subcard py-2 px-3 mb-0",
            children=[
                dbc.Label(f"{f_col} (범주형)", className="small fw-bold mb-1"),
                dcc.Dropdown(
                    id={"type": "whatif-input", "col": f_col},
                    options=[{"label": str(c), "value": str(c)} for c in cats],
                    value=str(f_info.get("default", cats[0])),
                    clearable=False,
                ),
            ],
        ),
    )


def layout() -> html.Div:
    return dbc.Container(
        fluid=True,
        className="py-3",
        children=[
            dcc.Store(id="pred-opt-store", storage_type="memory"),
            dcc.Download(id="pred-batch-download"),

            html.Div(
                className="automl-hero-banner",
                children=[
                    dbc.Row(
                        align="center",
                        children=[
                            dbc.Col(
                                md=8,
                                children=[
                                    html.H3("🎯 AutoML 공정 What-If 시뮬레이터 & 최적 레시피 역설계", className="fw-bold mb-1"),
                                    html.P(
                                        "학습된 챔피언 모델을 대리 모델(Surrogate)로 활용하여 공정 인자 변화에 따른 실시간 품질을 시뮬레이션하고, "
                                        "목표 품질(Cpk 극대화 / 불량률 최소화 / 특정 클래스 확률 최적화)을 달성하는 최적 공정 조건을 역추적합니다.",
                                        className="mb-0 opacity-90",
                                    ),
                                ],
                            ),
                            dbc.Col(
                                md=4,
                                className="text-md-end mt-3 mt-md-0",
                                children=[
                                    dbc.ButtonGroup([
                                        dbc.Button("🤖 AutoML 학습 워크플로우", href="/automl", color="light", size="sm", outline=True),
                                        dbc.Button("🗂️ 실험 이력 비교", href="/automl/experiments", color="light", size="sm", outline=True),
                                        dbc.Button("🧪 실험계획법(DOE)", href="/doe-design", color="warning", size="sm"),
                                    ]),
                                ],
                            ),
                        ],
                    ),
                ],
            ),

            # 0. 사용할 학습 완료 실험 모델 선택
            html.Div(
                className="automl-card",
                children=[
                    dbc.Row(
                        className="g-2 align-items-end",
                        children=[
                            dbc.Col(
                                md=9,
                                children=[
                                    dbc.Label("📌 시뮬레이션 및 최적화에 사용할 학습 완료 모델(실험) 선택", className="fw-bold"),
                                    dcc.Dropdown(id="pred-exp-select", placeholder="학습 완료된 실험을 선택하세요"),
                                ],
                            ),
                            dbc.Col(
                                md=3,
                                children=[
                                    dbc.Button("🔄 실험 목록 새로고침", id="pred-btn-refresh-exp", color="secondary", outline=True, className="w-100"),
                                ],
                            ),
                        ],
                    ),
                ],
            ),

            # 1. 실시간 What-If 시뮬레이터
            html.Div(
                className="automl-card",
                children=[
                    html.H5("1️⃣ 실시간 What-If 공정 조건 시뮬레이터 (단일 레시피 검증)", className="fw-bold mb-2"),
                    html.Small("아래 공정 인자 값을 변경하면 학습된 앙상블 모델의 예측값과 95% 예측 불확실성 구간, 외삽 여부가 즉시 계산됩니다.", className="text-muted d-block mb-3"),
                    html.Div(id="pred-whatif-inputs-div"),
                    html.Div(id="pred-whatif-result-div", className="mt-3"),
                ],
            ),

            # 2. 최적 공정 조건 역설계 (Inverse Optimization) & 예상 Cpk 시뮬레이션
            html.Div(
                className="automl-card",
                children=[
                    dbc.Row(
                        align="center",
                        className="mb-3",
                        children=[
                            dbc.Col(
                                md=7,
                                children=[
                                    html.H5("2️⃣ 최적 공정 조건 역설계 (Inverse Optimization) & 예상 Cpk 시뮬레이션", className="fw-bold mb-0"),
                                ],
                            ),
                            dbc.Col(
                                md=5,
                                className="text-md-end",
                                children=[
                                    dbc.Button(
                                        "🧪 최적 레시피 주변으로 확인 실험계획법(DOE) 설계하러 가기",
                                        id="pred-btn-handoff-doe",
                                        color="warning",
                                        size="sm",
                                        className="fw-bold",
                                    ),
                                ],
                            ),
                        ],
                    ),
                    html.Div(id="pred-doe-handoff-msg"),
                    dbc.Row(
                        className="g-2 align-items-end mb-3",
                        children=[
                            dbc.Col(
                                md=3,
                                children=[
                                    dbc.Label("최적화 목적 (Goal)", className="fw-bold small"),
                                    dcc.Dropdown(
                                        id="pred-opt-goal",
                                        options=[
                                            {"label": "🎯 목표값 수렴 (Target Value)", "value": "target"},
                                            {"label": "⬆️ 반응치/목표확률 최대화 (Maximize)", "value": "maximize"},
                                            {"label": "⬇️ 반응치/불량확률 최소화 (Minimize)", "value": "minimize"},
                                        ],
                                        value="target",
                                        clearable=False,
                                    ),
                                ],
                            ),
                            dbc.Col(
                                id="pred-opt-class-wrap",
                                md=2,
                                style={"display": "none"},
                                children=[
                                    dbc.Label("대상 클래스 (분류)", className="fw-bold small"),
                                    dcc.Dropdown(id="pred-opt-target-class", clearable=False),
                                ],
                            ),
                            dbc.Col(
                                md=2,
                                children=[
                                    dbc.Label("목표 수렴값 (Target)", className="fw-bold small"),
                                    dbc.Input(id="pred-opt-target", type="number", value=100.0, size="sm"),
                                ],
                            ),
                            dbc.Col(
                                md=1,
                                children=[
                                    dbc.Label("하한 (LSL)", className="fw-bold small"),
                                    dbc.Input(id="pred-opt-lsl", type="number", value=95.0, size="sm"),
                                ],
                            ),
                            dbc.Col(
                                md=1,
                                children=[
                                    dbc.Label("상한 (USL)", className="fw-bold small"),
                                    dbc.Input(id="pred-opt-usl", type="number", value=105.0, size="sm"),
                                ],
                            ),
                            dbc.Col(
                                md=3,
                                children=[
                                    dbc.Button(
                                        "🎯 최적 공정 조건 탐색 실행",
                                        id="pred-btn-run-opt",
                                        color="primary",
                                        className="w-100 fw-bold",
                                    ),
                                ],
                            ),
                        ],
                    ),
                    dcc.Loading(
                        type="circle",
                        children=html.Div(id="pred-opt-output-div"),
                    ),
                ],
            ),

            # 3. 대량 데이터 배치(Batch) 예측
            html.Div(
                className="automl-card",
                children=[
                    html.H5("3️⃣ 대량 데이터 배치(Batch) 예측 및 결과 다운로드", className="fw-bold mb-2"),
                    dbc.Row(
                        className="g-3 align-items-center",
                        children=[
                            dbc.Col(
                                md=6,
                                children=[
                                    dcc.Upload(
                                        id="pred-batch-upload",
                                        children=html.Div([
                                            "예측할 신규 공정 데이터 파일(CSV/Excel)을 드래그하거나 ",
                                            html.B("클릭하여 업로드"),
                                        ]),
                                        style={
                                            "width": "100%",
                                            "height": "44px",
                                            "lineHeight": "42px",
                                            "borderWidth": "1px",
                                            "borderStyle": "dashed",
                                            "borderRadius": "8px",
                                            "textAlign": "center",
                                            "cursor": "pointer",
                                        },
                                        multiple=False,
                                    ),
                                ],
                            ),
                            dbc.Col(
                                md=6,
                                children=[
                                    dbc.Button(
                                        "📥 현재 실험의 샘플 데이터(상위 50행)로 배치 예측 결과 CSV 즉시 다운로드",
                                        id="pred-btn-sample-batch",
                                        color="success",
                                        outline=True,
                                        className="w-100 fw-bold",
                                    ),
                                ],
                            ),
                        ],
                    ),
                    html.Div(id="pred-batch-preview-div", className="mt-3"),
                ],
            ),
        ],
    )


@callback(
    Output("pred-exp-select", "options"),
    Output("pred-exp-select", "value"),
    Input("pred-btn-refresh-exp", "n_clicks"),
)
def load_experiment_dropdown(_n_clicks: Optional[int]):
    exps = list_experiments(limit=100)
    if not exps:
        return [], None
    opts = [
        {
            "label": f"[{r['created_at']}] {r['exp_name']} | 타깃: {r['target_col']} ({r['problem_type']}) | 챔피언: {r['champion_model']}",
            "value": r["exp_id"],
        }
        for r in exps
    ]
    return opts, opts[0]["value"]


@callback(
    Output("pred-whatif-inputs-div", "children"),
    Output("pred-opt-goal", "value"),
    Output("pred-opt-target", "value"),
    Output("pred-opt-lsl", "value"),
    Output("pred-opt-usl", "value"),
    Output("pred-opt-class-wrap", "style"),
    Output("pred-opt-target-class", "options"),
    Output("pred-opt-target-class", "value"),
    Input("pred-exp-select", "value"),
)
def build_whatif_controls(exp_id: Optional[str]):
    hide = {"display": "none"}
    if not exp_id:
        return dbc.Alert("먼저 [AutoML 통합 분석] 페이지에서 모델을 학습해 주세요.", color="info"), "target", 100.0, 95.0, 105.0, hide, [], None

    artifact = load_experiment_artifact(exp_id)
    if artifact is None:
        return dbc.Alert("실험 아티팩트를 불러올 수 없습니다.", color="warning"), "target", 100.0, 95.0, 105.0, hide, [], None

    primary_ui = [_build_whatif_card(c, artifact.feature_ranges.get(c, {})) for c in artifact.feature_cols[:12]]
    extra_cols = artifact.feature_cols[12:]
    whatif_children: List[Any] = [dbc.Row(className="g-2", children=primary_ui)]
    if extra_cols:
        extra_ui = [_build_whatif_card(c, artifact.feature_ranges.get(c, {})) for c in extra_cols]
        whatif_children.append(
            html.Details(
                className="mt-2",
                children=[
                    html.Summary(f"➕ 추가 공정 인자 {len(extra_cols)}개 더 보기 (전체 {len(artifact.feature_cols)}개 피처 시뮬레이션)", className="small fw-bold text-primary", style={"cursor": "pointer"}),
                    dbc.Row(className="g-2 mt-1", children=extra_ui),
                ],
            )
        )

    ptype = artifact.cfg.problem_type
    if ptype == "regression":
        t_stats = getattr(artifact, "target_stats", {}) or {}
        t_med = float(t_stats.get("median", t_stats.get("mean", 100.0)))
        t_std = float(t_stats.get("std", 1.0)) or 1.0
        lsl_v = artifact.cfg.lsl if artifact.cfg.lsl is not None else round(float(t_stats.get("q10", t_med - 2.0 * t_std)), 3)
        usl_v = artifact.cfg.usl if artifact.cfg.usl is not None else round(float(t_stats.get("q90", t_med + 2.0 * t_std)), 3)
        t_v = round(0.5 * (float(lsl_v) + float(usl_v)) if (artifact.cfg.lsl is not None and artifact.cfg.usl is not None) else t_med, 3)
        return html.Div(whatif_children), "target", t_v, lsl_v, usl_v, hide, [], None

    labels = list(getattr(artifact, "class_labels", []) or [])
    cls_opts = [{"label": str(lb), "value": str(lb)} for lb in labels]
    if ptype == "binary":
        pos_lbl = getattr(artifact, "positive_class", None) or (labels[1] if len(labels) == 2 else (labels[0] if labels else None))
        return html.Div(whatif_children), "minimize", 0.0, 0.0, 0.1, {"display": "block"}, cls_opts, pos_lbl

    # 다중 분류: 기본 첫 번째(또는 정상) 클래스 최대화 선택 가능
    default_cls = next((lb for lb in labels if any(k in str(lb).lower() for k in ("정상", "normal", "ok", "good"))), labels[0] if labels else None)
    return html.Div(whatif_children), "maximize", 1.0, 0.8, 1.0, {"display": "block"}, cls_opts, default_cls


@callback(
    Output("pred-whatif-result-div", "children"),
    Input({"type": "whatif-input", "col": ALL}, "value"),
    State({"type": "whatif-input", "col": ALL}, "id"),
    State("pred-exp-select", "value"),
)
def update_live_whatif_prediction(values: List[Any], ids: List[Dict[str, str]], exp_id: Optional[str]):
    if not exp_id or not ids:
        return html.Div()
    artifact = load_experiment_artifact(exp_id)
    if artifact is None:
        return html.Div()

    input_map = {item["col"]: val for item, val in zip(ids, values)}
    res = run_whatif_prediction(artifact, input_map)

    extrap_alerts = [
        dbc.Alert(f"⚠️ {w}", color="warning", className="py-1 mb-1 small")
        for w in res.get("extrapolation_warnings", [])
    ]

    return html.Div([
        html.Div(
            className="automl-kpi-box mb-2",
            children=[
                html.Div(f"실시간 예측 결과 (타깃: {artifact.cfg.target} | 모델: {artifact.best_model_name})", className="automl-kpi-title"),
                html.Div(res.get("display_text", "-"), className="automl-kpi-value"),
            ],
        ),
        html.Div(extrap_alerts),
    ])


@callback(
    Output("pred-opt-store", "data"),
    Output("pred-opt-output-div", "children"),
    Input("pred-btn-run-opt", "n_clicks"),
    Input("pred-exp-select", "value"),
    Input("app-theme-store", "data"),
    State("pred-opt-goal", "value"),
    State("pred-opt-target", "value"),
    State("pred-opt-lsl", "value"),
    State("pred-opt-usl", "value"),
    State("pred-opt-target-class", "value"),
)
def run_inverse_process_optimization(
    _n_clicks: Optional[int],
    exp_id: Optional[str],
    theme_data: Optional[str],
    goal: str,
    target_val: Optional[float],
    lsl_val: Optional[float],
    usl_val: Optional[float],
    target_class: Optional[str],
):
    theme = str(theme_data or "light")
    if not exp_id:
        return {}, html.Div()
    artifact = load_experiment_artifact(exp_id)
    bundle = get_experiment_bundle(exp_id)
    if artifact is None:
        return {}, html.Div()

    fi_list = bundle["summary"].get("feature_importance", []) if bundle else None
    opt_res = optimize_process_conditions(
        artifact=artifact,
        goal=goal or "target",
        target_val=float(target_val) if target_val is not None else None,
        lsl=float(lsl_val) if lsl_val is not None else None,
        usl=float(usl_val) if usl_val is not None else None,
        target_class=target_class,
        feature_importance=fi_list,
    )
    fig = build_optimization_figure(opt_res, theme=theme)

    cap = opt_res.get("predicted_capability", {})
    cand_rows = []
    for c in opt_res.get("top_candidates", []):
        r = {
            "추천 순위": f"#{c['rank']}",
            "예측 반응값": c["predicted_response"],
            "불확실성(±σ)": c["uncertainty_std"],
        }
        r.update(c.get("conditions", {}))
        cand_rows.append(r)

    ppm_v = cap.get("ppm_expected", cap.get("ppm_total", 0.0)) or 0.0
    cap_text = (
        f"예상 Cp = {cap.get('cp', '-')}, 예상 Cpk = {cap.get('cpk', '-')} | 예상 불량률 = {ppm_v:,.1f} PPM"
        if cap.get("cpk") is not None
        else f"예상 평균 반응/확률 = {cap.get('mean', '-')}"
    )
    cls_note = f" (대상 클래스: '{opt_res.get('target_class')}')" if opt_res.get("target_class") else ""

    ui = html.Div([
        dbc.Alert(
            [
                html.B(f"✅ 최적 공정 레시피 역설계 완료{cls_note}! "),
                html.Span(f"기존 중앙값 예측치({opt_res['baseline_prediction']}) → 최적 레시피 예측치({opt_res['best_prediction']}) | {cap_text}"),
            ],
            color="success",
            className="py-2 mb-3",
        ),
        dcc.Graph(figure=fig, config={"displaylogo": False, "responsive": True}),
        html.H6("🏆 추천 최적 공정 조건 후보 Top 5 레시피", className="fw-bold mt-3 mb-2"),
        dash_table.DataTable(
            data=cand_rows,
            columns=[{"name": k, "id": k} for k in (cand_rows[0].keys() if cand_rows else ["추천 순위"])],
            style_table={"overflowX": "auto"},
            style_cell={"textAlign": "center", "padding": "6px", "fontSize": "12px"},
        ),
    ])
    return opt_res, ui


@callback(
    Output("app-handoff-store", "data", allow_duplicate=True),
    Output("pred-doe-handoff-msg", "children"),
    Input("pred-btn-handoff-doe", "n_clicks"),
    State("pred-opt-store", "data"),
    State("pred-exp-select", "value"),
    prevent_initial_call=True,
)
def handoff_optimized_recipe_to_doe(
    n_clicks: Optional[int],
    opt_res: Optional[Dict[str, Any]],
    exp_id: Optional[str],
):
    if not n_clicks or not opt_res:
        return dash.no_update, dash.no_update

    factors = opt_res.get("doe_handoff_factors", [])
    if len(factors) < 2:
        return dash.no_update, dbc.Alert(
            f"⚠️ 실험계획법(DOE)은 최소 2개 이상의 연속형(숫자) 공정 인자가 필요합니다. (현재 수치형 인자 {len(factors)}개)",
            color="warning",
            className="py-2",
        )

    bundle = get_experiment_bundle(exp_id) if exp_id else None
    target_name = bundle["summary"].get("target", "반응치") if bundle else "반응치"

    payload = {
        "source": "automl_optimizer",
        "exp_id": exp_id,
        "target_name": target_name,
        "target_unit": "",
        "recommended_design": "rsm_ccd" if len(factors) <= 4 else "full",
        "factors": factors,
    }
    msg = dbc.Alert(
        [
            html.B(f"✅ 최적 공정 레시피 중심점 기반 핵심 인자 {len(factors)}개 수준(Low/Center/High)이 실험계획법(DOE) 마법사로 전달되었습니다! "),
            dcc.Link("👉 여기를 클릭하여 실험계획법(DOE) 마법사로 이동하세요", href="/doe-design", className="fw-bold ms-2"),
        ],
        color="success",
        className="py-2",
    )
    return payload, msg


@callback(
    Output("pred-batch-preview-div", "children"),
    Output("pred-batch-download", "data"),
    Input("pred-batch-upload", "contents"),
    Input("pred-btn-sample-batch", "n_clicks"),
    State("pred-batch-upload", "filename"),
    State("pred-exp-select", "value"),
    prevent_initial_call=True,
)
def run_batch_prediction_and_download(
    upload_contents: Optional[str],
    _n_sample_clicks: Optional[int],
    filename: Optional[str],
    exp_id: Optional[str],
):
    if not exp_id:
        return dbc.Alert("먼저 실험 모델을 선택해 주세요.", color="warning"), dash.no_update

    artifact = load_experiment_artifact(exp_id)
    if artifact is None:
        return dbc.Alert("모델 아티팩트를 찾을 수 없습니다.", color="danger"), dash.no_update

    trig = ctx.triggered_id
    try:
        if trig == "pred-batch-upload" and upload_contents:
            _, content_string = upload_contents.split(",", 1)
            decoded = base64.b64decode(content_string)
            if filename and filename.lower().endswith((".xls", ".xlsx")):
                df_in = pd.read_excel(io.BytesIO(decoded))
            else:
                df_in = None
                for enc in ("utf-8-sig", "utf-8", "cp949"):
                    try:
                        df_in = pd.read_csv(io.StringIO(decoded.decode(enc)))
                        break
                    except UnicodeDecodeError:
                        continue
                if df_in is None:
                    raise ValueError("CSV 인코딩(UTF-8/CP949)을 판별할 수 없습니다.")
        else:
            df_saved = load_experiment_dataframe(exp_id)
            if df_saved is None:
                return dbc.Alert("샘플 데이터를 찾을 수 없습니다.", color="warning"), dash.no_update
            df_in = df_saved.head(50).copy()

        out_df = df_in.copy()
        out_df["AutoML_예측값"] = artifact.predict(df_in)
        out_df["예측불확실성_Std"] = np.round(artifact.predict_uncertainty_std(df_in), 4)
        if artifact.cfg.problem_type == "binary":
            out_df["양성_불량_확률"] = np.round(artifact.predict_proba(df_in), 4)
        elif artifact.cfg.problem_type == "multiclass":
            prob_mat = np.asarray(artifact.predict_proba(df_in), dtype=float)
            if prob_mat.ndim == 2:
                out_df["최대_예측확률"] = np.round(np.max(prob_mat, axis=1), 4)

        preview_rows = out_df.head(10).to_dict("records")
        preview_table = dash_table.DataTable(
            data=preview_rows,
            columns=[{"name": str(k), "id": str(k)} for k in out_df.columns[:12]],
            style_table={"overflowX": "auto"},
            style_cell={"textAlign": "center", "padding": "6px", "fontSize": "12px"},
        )
        csv_str = out_df.to_csv(index=False, encoding="utf-8-sig")
        dl_payload = dict(content=csv_str, filename=f"{exp_id}_batch_predictions.csv")

        return (
            html.Div([
                dbc.Alert(f"✅ 총 {len(out_df):,}행 배치 예측 완료 (상위 10행 미리보기)", color="success", className="py-2 mb-2"),
                preview_table,
            ]),
            dl_payload,
        )
    except Exception as e:
        return dbc.Alert(f"❌ 배치 예측 중 오류가 발생했습니다: {e}", color="danger"), dash.no_update
