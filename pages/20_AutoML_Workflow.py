# -*- coding: utf-8 -*-
"""
Open Minitab × AutoML 쉬운 9단계 예측 모델 만들기 마법사 (pages/20_AutoML_Workflow.py)
경로: /automl

개선 사항:
- 1~9단계 UI 패널을 omt_automl/ui_panels.py로 분리해 유지보수성 확보
- 2단계 '전체 데이터 요약' 신설 (df.info, df.isnull().sum, df.describe, 결측 패턴 매트릭스, 중복·상수열·0값 진단)
- 서버 측 Parquet 세션 캐시(omt_automl/session_cache.py) 도입으로 대용량 데이터 JSON 브라우저 왕복 제거
- 4→6단계 건너뛰기 시에도 자동 제외열(ID/상수/누수) 및 분할 기준 자동 적용
- 6단계 백그라운드 스레드 학습 + 실시간 진행률 바 + 예외 안전 처리
- 7단계 모델 확정 시 순열 중요도 동시 갱신 및 CV 미개선 시 기존 모델 보존 안내
- 8단계 Lazy 로딩 + 서버 LRU 캐시로 테마 변경·이전 단계에서의 불필요한 재계산 제거
- 9단계 float 타깃 정규화 채점, 다중분류 확률 표시, DOE 핸드오프 수치 인자 검증
"""

import base64
import copy
import io
import json
import os
from typing import Any, Dict, List, Optional

import dash
from dash import ALL, Input, Output, State, callback, clientside_callback, ctx, dcc, html, no_update
import dash_bootstrap_components as dbc
import numpy as np
import pandas as pd

from sample_data.automl_samples import SAMPLE_CATALOG, generate_sample_dataframe
from omt_automl.schemas import ExperimentConfig
from omt_automl.device_manager import detect_device_status
from omt_automl.stat_diagnosis import build_dataset_overview, profile_and_diagnose_dataframe
from omt_automl.advisor import (
    generate_pre_recommendations,
    get_default_search_spaces,
    lint_and_estimate_config,
)
from omt_automl.engine_runner import (
    _extract_holdout_split,
    ENCODER_GUIDE_META,
    SCALER_GUIDE_META,
    TabularPreprocessor,
    _normalize_target_str,
    analyze_multicollinearity_vif,
    build_preprocessing_head_comparison,
    coerce_binary_cols_to_numeric,
    compute_detailed_metrics,
    compute_learning_curve,
    compute_permutation_importance,
    detect_binary_numeric_string_cols,
    evaluate_model_metrics,
    recommend_preprocessing_plan,
    run_pre_training_linear_regression,
    split_train_test,
    tune_model_and_compare,
)
from omt_automl.registry import (
    get_experiment_bundle,
    load_experiment_artifact,
    load_experiment_dataframe,
    update_experiment_selection,
)
from omt_automl.session_cache import (
    get_cached_eval,
    get_training_job,
    invalidate_eval_cache,
    load_session_df,
    save_session_df,
    set_cached_eval,
    start_training_job,
)
from omt_automl.ui_panels import (
    STEP_META,
    TOTAL_STEPS,
    build_all_panels,
    chart_guide,
    kpi_box,
    make_datatable,
    metric_kr_name,
)
from omt_automl.plots import (
    build_diagnosis_figure,
    build_eda_correlation_heatmap,
    build_eda_distribution_figure,
    build_eda_grouped_boxplot_figure,
    build_eda_scatter_figure,
    build_eval_actual_vs_pred_figure,
    build_eval_class_report_figure,
    build_eval_confusion_matrix_figure,
    build_eval_error_hist_figure,
    build_eval_learning_curve_figure,
    build_eval_residuals_figure,
    build_eval_roc_pr_figure,
    build_evaluation_figure,
    build_explanation_figure,
    build_feature_importance_bar_figure,
    build_feature_target_relation_figure,
    build_leaderboard_figure,
    build_missing_overview_figure,
    build_model_compare_bar_figure,
    build_nn_loss_curve_figure,
    build_overview_dtype_and_zeros_figure,
    build_overview_missing_pattern_figure,
    build_pdp_single_figure,
    build_pre_linear_coef_figure,
    build_scaler_preview_figure,
    build_sequence_actual_vs_pred_figure,
    build_speed_accuracy_figure,
    build_split_comparison_figure,
    build_target_overview_figure,
    build_tuning_comparison_figure,
    build_vif_analysis_figure,
    get_eda_numeric_columns,
    prepare_eda_correlation_matrix,
    summarize_grouped_boxplot,
)
from omt_automl.reporting import (
    build_excel_report_bytes,
    build_markdown_summary,
    build_standalone_html_report,
    generate_korean_narrative,
)
from omt_automl.feature_engineering import (
    build_ai_fe_prompt,
    draft_column_descriptions_with_ai,
    evaluate_fe_candidates_cv,
    generate_ai_fe_candidates,
    generate_rule_based_candidates,
    op_kind_label,
)
from omt_automl.llm_assist import (
    build_sanitized_prompt,
    check_antigravity_sdk_status,
    generate_ai_engineering_commentary,
    list_available_antigravity_models,
    list_available_gemini_models,
)
from omt_automl.model_eval import serialize_model_artifact_bytes


dash.register_page(
    __name__,
    path="/automl",
    name="AutoML 통합 분석",
    title="쉬운 AutoML 모델 만들기 (9단계 마법사) - Open Minitab",
)


def _read_tabular_bytes(raw: bytes, filename: str) -> pd.DataFrame:
    name = (filename or "").lower()
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(raw))
    for enc in ("utf-8-sig", "utf-8", "cp949"):
        try:
            return pd.read_csv(io.StringIO(raw.decode(enc)), sep=None, engine="python")
        except Exception:
            continue
    raise ValueError("파일을 읽을 수 없습니다. CSV(UTF-8/CP949) 또는 Excel(.xlsx) 파일인지 확인해 주세요.")


def _load_df_from_store(store_data: Optional[Dict[str, Any]]) -> Optional[pd.DataFrame]:
    """경량 session_id 기반 스토어(및 레거시 json 폴백)에서 DataFrame을 안전하게 복원합니다."""
    if not isinstance(store_data, dict):
        return None
    sid = store_data.get("session_id")
    if sid:
        return load_session_df(sid)
    if store_data.get("df"):
        try:
            return pd.read_json(io.StringIO(store_data["df"]), orient="split")
        except Exception:
            return None
    return None


def _build_safe_fallback_clean(df: pd.DataFrame, diag: Dict[str, Any]):
    """5단계를 거치지 않고 4→6단계로 바로 점프했을 때도 ID/상수/누수열과 분할 기준을 안전하게 자동 적용합니다."""
    target_col = diag["target_col"]
    ptype = diag.get("problem_type", "regression")
    leak_cols = set(diag.get("leakage_suspects", []))
    id_or_const = {
        p["column"]
        for p in diag.get("column_profiles", [])
        if p.get("role") in ("id", "ignore") and p.get("column") != target_col
    }
    drop_set = {c for c in (leak_cols | id_or_const) if c in df.columns and c != target_col}
    work = df.drop(columns=list(drop_set)).dropna(subset=[target_col]).drop_duplicates().reset_index(drop=True)

    group_col, time_col = None, None
    for p in diag.get("column_profiles", []):
        if p.get("role") == "group" and p["column"] in work.columns and group_col is None:
            group_col = p["column"]
        if p.get("role") == "time" and p["column"] in work.columns and time_col is None:
            time_col = p["column"]

    t_diag = diag.get("target_diagnosis", {})
    if ptype != "regression":
        split_m = "stratified"
    elif t_diag.get("spc_drift", {}).get("has_drift") and time_col:
        split_m = "time"
    elif group_col:
        split_m = "group"
    else:
        split_m = "random"
    return work, split_m, 0.2, group_col, time_col


# ---------------------------------------------------------------------
# 전체 레이아웃
# ---------------------------------------------------------------------
def layout() -> html.Div:
    dev = detect_device_status()
    step_buttons = []
    for s_num, s_name, s_icon in STEP_META:
        step_buttons.append(
            html.Button(
                id={"type": "automl-wiz-step-btn", "step": s_num},
                n_clicks=0,
                className="automl-step-btn" + (" active" if s_num == 1 else ""),
                children=[
                    html.Div(str(s_num), className="automl-step-circle"),
                    html.Div(f"{s_icon} {s_name}"),
                ],
            )
        )

    panels = build_all_panels()

    return dbc.Container(
        fluid=True,
        className="py-3",
        children=[
            # 경량 상태 저장소 및 다운로드/폴링 채널
            dcc.Store(id="automl-step-store", data=1, storage_type="memory"),
            dcc.Store(id="automl-raw-df-store", storage_type="memory"),
            dcc.Store(id="automl-clean-df-store", storage_type="memory"),
            dcc.Store(id="automl-diag-store", storage_type="memory"),
            dcc.Store(id="automl-recs-store", storage_type="memory"),
            dcc.Store(id="automl-train-job-store", data=None, storage_type="memory"),
            dcc.Store(id="automl-active-exp-id", storage_type="session"),
            dcc.Store(id="automl-selected-model-store", data={}, storage_type="memory"),
            dcc.Store(id="automl-tuning-cache-store", data={}, storage_type="memory"),
            dcc.Store(id="automl-test-pred-store", data=None, storage_type="memory"),
            dcc.Store(id="automl-domain-meta-store", data={}, storage_type="memory"),
            dcc.Store(id="automl-fe-candidates-store", data=[], storage_type="memory"),
            dcc.Store(id="automl-pre-linreg-store", data=None, storage_type="memory"),
            dcc.Interval(id="automl-train-poll-interval", interval=600, disabled=True),
            dcc.Download(id="automl-dl-lb-file"),
            dcc.Download(id="automl-dl-params-file"),
            dcc.Download(id="automl-dl-eval-file"),
            dcc.Download(id="automl-dl-test-file"),
            dcc.Download(id="automl-download-file"),

            # 상단 배너
            html.Div(
                className="automl-hero-banner",
                children=[
                    dbc.Row(
                        align="center",
                        children=[
                            dbc.Col(
                                md=8,
                                children=[
                                    html.H3("🤖 쉬운 AutoML 예측 모델 만들기 (9단계 마법사)", className="fw-bold mb-1"),
                                    html.P(
                                        "데이터 불러오기 → 전체 데이터 요약(info·결측치·describe) → 개별 탐색 → 목표 정하기 → 데이터 정리 → 실제 ML 엔진 학습 → 모델 선택·조정 → 성능 검증 → 실무 활용",
                                        className="mb-0 opacity-90",
                                    ),
                                ],
                            ),
                            dbc.Col(
                                md=4,
                                className="text-md-end mt-3 mt-md-0",
                                children=dbc.ButtonGroup([
                                    dbc.Button("🧪 모델 불러오기·평가", href="/automl/evaluate", color="light", size="sm", outline=True),
                                    dbc.Button("🗂️ 과거 실험 비교", href="/automl/experiments", color="light", size="sm", outline=True),
                                    dbc.Button("🎯 조건 역설계", href="/automl/predict", color="light", size="sm", outline=True),
                                    dbc.Button("🧪 실험 설계(DOE)", href="/doe-design", color="warning", size="sm"),
                                ]),
                            ),
                        ],
                    ),
                ],
            ),

            # 연산 장치 간략 상태
            html.Div(
                className="automl-subcard d-flex flex-wrap justify-content-between align-items-center gap-2 py-2 mb-3",
                children=[
                    html.Div([
                        dbc.Badge("🟢 GPU 사용 가능" if dev.cuda_available else "🖥️ CPU 안전 모드", color="success" if dev.cuda_available else "secondary", className="me-2"),
                        html.Span(dev.status_badge_text, className="small fw-semibold"),
                    ]),
                    html.Small(f"사용 코어: {dev.allocated_cpus}/{dev.cpu_count} vCPU", className="text-muted"),
                ],
            ),

            # 9단계 진행 표시줄 (클릭 이동 지원)
            html.Div(step_buttons, className="automl-stepper"),

            # 현재 단계 본문 카드 (9개 패널 모두 렌더링 후 display 전환으로 입력 유지)
            html.Div(
                className="automl-card",
                children=[
                    html.Div(p, id={"type": "automl-wiz-panel", "step": idx}, style={"display": "block" if idx == 1 else "none"})
                    for idx, p in enumerate(panels, start=1)
                ],
            ),

            # 이동 에러/안내 메시지 및 이전·다음 버튼
            html.Div(id="automl-nav-msg", className="mb-2"),
            html.Div(
                className="d-flex justify-content-between align-items-center mb-4",
                children=[
                    dbc.Button("← 이전 단계", id="automl-wiz-prev", color="secondary", outline=True),
                    html.Div(id="automl-wiz-step-indicator", className="fw-bold text-muted small"),
                    dbc.Button("다음 단계 →", id="automl-wiz-next", color="primary", className="fw-bold px-4"),
                ],
            ),
        ],
    )


# =====================================================================
# 콜백 1: 단계 이동 & 표시 전환
# =====================================================================
@callback(
    Output("automl-step-store", "data"),
    Output("automl-nav-msg", "children"),
    Input("automl-wiz-next", "n_clicks"),
    Input("automl-wiz-prev", "n_clicks"),
    Input({"type": "automl-wiz-step-btn", "step": ALL}, "n_clicks"),
    State("automl-step-store", "data"),
    State("automl-raw-df-store", "data"),
    State("automl-target-col", "value"),
    State("automl-active-exp-id", "data"),
    prevent_initial_call=True,
)
def navigate_wizard_step(_next_c, _prev_c, _chip_clicks, cur_step, raw_store, target_col, exp_id):
    cur = int(cur_step or 1)
    trig = ctx.triggered_id

    if trig == "automl-wiz-prev":
        return max(1, cur - 1), ""

    if trig == "automl-wiz-next":
        target_step = min(TOTAL_STEPS, cur + 1)
    elif isinstance(trig, dict) and trig.get("type") == "automl-wiz-step-btn":
        target_step = int(trig.get("step", cur))
    else:
        return no_update, no_update

    has_raw = bool(raw_store and (raw_store.get("session_id") or raw_store.get("df")))
    if target_step >= 2 and not has_raw:
        return cur, dbc.Alert("⚠️ 먼저 1단계에서 데이터를 불러와 주세요.", color="warning", className="py-2 mb-0")
    if target_step >= 5 and not target_col:
        return cur, dbc.Alert("⚠️ 먼저 4단계에서 예측하려는 값(결과 Y)을 골라 주세요.", color="warning", className="py-2 mb-0")
    if target_step >= 7 and not exp_id:
        return cur, dbc.Alert("⚠️ 7단계 이후는 6단계에서 'AI 모델 학습 시작하기'를 완료한 뒤 볼 수 있습니다.", color="warning", className="py-2 mb-0")

    return target_step, ""


@callback(
    Output({"type": "automl-wiz-panel", "step": ALL}, "style"),
    Output({"type": "automl-wiz-step-btn", "step": ALL}, "className"),
    Output("automl-wiz-prev", "style"),
    Output("automl-wiz-next", "style"),
    Output("automl-wiz-step-indicator", "children"),
    Input("automl-step-store", "data"),
)
def render_wizard_visibility(step):
    cur = int(step or 1)
    panel_styles = [{"display": "block" if i == cur else "none"} for i in range(1, TOTAL_STEPS + 1)]
    btn_classes = []
    for i in range(1, TOTAL_STEPS + 1):
        cls = "automl-step-btn"
        if i == cur:
            cls += " active"
        elif i < cur:
            cls += " done"
        btn_classes.append(cls)

    prev_style = {"visibility": "visible" if cur > 1 else "hidden"}
    next_style = {"display": "inline-block" if cur < TOTAL_STEPS else "none"}
    cur_name = next((name for num, name, _ in STEP_META if num == cur), "")
    indicator = f"현재 {cur} / {TOTAL_STEPS} 단계 : {cur_name}"
    return panel_styles, btn_classes, prev_style, next_style, indicator


# =====================================================================
# 콜백 2: 1단계 — 데이터 소스 모드 전환 & 데이터 불러오기 (Parquet 캐시)
# =====================================================================
@callback(
    Output("automl-source-sample-box", "style"),
    Output("automl-source-upload-box", "style"),
    Output("automl-source-paste-box", "style"),
    Input("automl-source-mode", "value"),
)
def toggle_source_mode(mode):
    show, hide = {"display": "block"}, {"display": "none"}
    return (
        show if mode == "sample" else hide,
        show if mode == "upload" else hide,
        show if mode == "paste" else hide,
    )


@callback(
    Output("automl-sample-desc", "children"),
    Input("automl-sample-select", "value"),
)
def show_sample_description(sample_key):
    meta = SAMPLE_CATALOG.get(sample_key or "semi_thickness_reg", {})
    return meta.get("desc", "")


@callback(
    Output("automl-raw-df-store", "data"),
    Output("automl-data-status-msg", "children"),
    Output("automl-step1-kpi", "children"),
    Output("automl-step1-missing-graph", "figure"),
    Output("automl-step1-preview-table", "children"),
    Input("automl-sample-select", "value"),
    Input("automl-btn-load-sample", "n_clicks"),
    Input("automl-upload-data", "contents"),
    Input("automl-btn-apply-paste", "n_clicks"),
    Input("app-theme-store", "data"),
    State("automl-upload-data", "filename"),
    State("automl-paste-textarea", "value"),
    State("automl-raw-df-store", "data"),
)
def load_step1_dataset(
    sample_key, _n_sample, upload_contents, _n_paste, theme_data, filename, paste_text, current_raw
):
    theme = str(theme_data or "light")
    trig = ctx.triggered_id

    if trig == "app-theme-store" and current_raw:
        df_existing = _load_df_from_store(current_raw)
        if df_existing is not None:
            fig = build_missing_overview_figure(df_existing, theme=theme)
            return no_update, no_update, no_update, fig, no_update

    target_val, lsl_val, usl_val = None, None, None
    source_label = ""
    try:
        if trig == "automl-upload-data" and upload_contents:
            _, b64 = upload_contents.split(",", 1)
            df = _read_tabular_bytes(base64.b64decode(b64), filename or "upload.csv")
            source_label = f"올린 파일: {filename}"
        elif trig == "automl-btn-apply-paste" and paste_text and paste_text.strip():
            sep = "\t" if "\t" in paste_text else ","
            df = pd.read_csv(io.StringIO(paste_text.strip()), sep=sep)
            source_label = "붙여넣은 데이터"
        else:
            df, meta = generate_sample_dataframe(sample_key or "semi_thickness_reg")
            target_val = meta.get("target")
            lsl_val = meta.get("lsl")
            usl_val = meta.get("usl")
            source_label = f"내장 샘플: {meta.get('name', '샘플')}"

        if df is None or df.empty:
            raise ValueError("데이터에 행이 없습니다.")

        df.columns = [str(c).strip() for c in df.columns]
        if not target_val or target_val not in df.columns:
            target_val = df.columns[-1]

        sid = save_session_df(df, prefix="raw")
        n_num = sum(1 for c in df.columns if pd.api.types.is_numeric_dtype(df[c]))
        n_cat = len(df.columns) - n_num
        n_miss = int(df.isna().sum().sum())

        kpi = dbc.Row(
            className="g-2",
            children=[
                dbc.Col(md=3, children=kpi_box("전체 데이터 줄 수", f"{len(df):,} 행")),
                dbc.Col(md=3, children=kpi_box("전체 항목(열) 수", f"{len(df.columns)} 개")),
                dbc.Col(md=3, children=kpi_box("숫자 / 문자 항목", f"숫자 {n_num} · 문자 {n_cat}")),
                dbc.Col(md=3, children=kpi_box("전체 빈칸 수", f"{n_miss:,} 칸", "빈칸이 많아도 5단계에서 처리 가능")),
            ],
        )
        msg = dbc.Alert(
            f"✅ [{source_label}] 불러오기 완료! ({len(df):,}행 × {len(df.columns)}열, 서버 고속 캐시 적용) — [다음 단계 →]를 눌러 전체 데이터 요약(df.info · 결측치 · df.describe)을 확인하세요.",
            color="success",
            className="py-2 mb-0",
        )
        fig = build_missing_overview_figure(df, theme=theme)
        preview = make_datatable(df.head(10), page_size=10)
        payload = {
            "session_id": sid,
            "n_rows": int(len(df)),
            "n_cols": int(len(df.columns)),
            "columns": [str(c) for c in df.columns],
            "target": target_val,
            "lsl": lsl_val,
            "usl": usl_val,
            "source": source_label,
        }
        return payload, msg, kpi, fig, preview
    except Exception as e:
        err = dbc.Alert(f"❌ 데이터를 불러오지 못했습니다: {e}", color="danger", className="py-2 mb-0")
        return no_update, err, no_update, no_update, no_update


# =====================================================================
# 콜백 2-B: 2단계 — 전체 데이터 요약 (df.info, df.isnull().sum, df.describe, 결측 패턴·중복·상수열·0값)
# =====================================================================
def _build_num_describe_widget(ov: Dict[str, Any], layout_mode: str) -> Any:
    """수치형 df.describe() 테이블 위젯을 행=컬럼 또는 pandas 원형(열=컬럼)으로 생성합니다."""
    if layout_mode == "pandas":
        df_desc = ov.get("numeric_describe_pandas_df")
        if df_desc is None or df_desc.empty:
            return dbc.Alert("ℹ️ 수치형 컬럼이 없어 수치 기술통계량을 계산할 수 없습니다.", color="secondary", className="py-2 mb-0 small")
        return make_datatable(df_desc, page_size=15, sortable=False, filterable=False)

    df_desc = ov.get("numeric_describe_rows_df")
    if df_desc is None or df_desc.empty:
        return dbc.Alert("ℹ️ 수치형 컬럼이 없어 수치 기술통계량을 계산할 수 없습니다.", color="secondary", className="py-2 mb-0 small")
    return make_datatable(df_desc, page_size=15, sortable=True, filterable=True)


@callback(
    Output("automl-overview-kpi", "children"),
    Output("automl-overview-alerts", "children"),
    Output("automl-overview-info-table", "children"),
    Output("automl-overview-df-info-raw", "children"),
    Output("automl-overview-num-describe-table", "children"),
    Output("automl-overview-cat-describe-table", "children"),
    Output("automl-overview-missing-pattern-graph", "figure"),
    Output("automl-overview-dtype-zero-graph", "figure"),
    Output("automl-overview-quality-details", "children"),
    Input("automl-raw-df-store", "data"),
    Input("automl-overview-describe-layout", "value"),
    Input("app-theme-store", "data"),
)
def populate_step2_overview(raw_store, desc_layout, theme_data):
    theme = str(theme_data or "light")
    trig = ctx.triggered_id
    trig_ids = (
        set(ctx.triggered_prop_ids.values())
        if getattr(ctx, "triggered_prop_ids", None)
        else ({trig} if trig else set())
    )
    df = _load_df_from_store(raw_store)

    if df is None or df.empty:
        e_miss = build_overview_missing_pattern_figure(pd.DataFrame(), theme=theme)
        e_dt = build_overview_dtype_and_zeros_figure(pd.DataFrame(), theme=theme)
        return html.Div(), html.Div(), html.Div(), "", html.Div(), html.Div(), e_miss, e_dt, html.Div()

    # 오직 테마만 단독 전환된 경우 차트 2개만 즉시 다시 그림
    if trig_ids == {"app-theme-store"}:
        fig_miss = build_overview_missing_pattern_figure(df, theme=theme)
        fig_dt = build_overview_dtype_and_zeros_figure(df, theme=theme)
        return (no_update,) * 6 + (fig_miss, fig_dt, no_update)

    ov = build_dataset_overview(df)
    layout_mode = str(desc_layout or "rows")

    # 오직 수치형 describe 보기 방식만 단독 전환된 경우 해당 표만 갱신
    if trig_ids == {"automl-overview-describe-layout"}:
        num_tbl = _build_num_describe_widget(ov, layout_mode)
        return (no_update,) * 4 + (num_tbl,) + (no_update,) * 4

    # 1) 핵심 KPI 6종 (3×2 그리드)
    const_cnt = len(ov["constant_cols"])
    qconst_cnt = len(ov["quasi_constant_cols"])
    const_sub_list = (ov["constant_cols"] + ov["quasi_constant_cols"])[:3]
    const_sub = ", ".join(const_sub_list) if const_sub_list else "상수·준상수열 없음"

    kpi_ui = dbc.Row(
        className="g-2",
        children=[
            dbc.Col(md=4, children=kpi_box(
                "데이터 크기 · 메모리 (df.shape)",
                f"{ov['n_rows']:,}행 × {ov['n_cols']}열",
                f"메모리 사용량: {ov['memory_text']}",
            )),
            dbc.Col(md=4, children=kpi_box(
                "자료형 구성 (df.info Dtype)",
                f"{len(ov['dtype_counts'])}개 자료형",
                ov["dtype_summary_text"],
            )),
            dbc.Col(md=4, children=kpi_box(
                "전체 결측치 (df.isnull().sum)",
                f"{ov['total_missing']:,}칸 ({ov['missing_pct']:.2f}%)",
                f"결측 포함 열: {len(ov['cols_with_missing'])}개 / 고결측(≥30%): {len(ov['high_missing_cols'])}개",
            )),
            dbc.Col(md=4, children=kpi_box(
                "완전 중복 행 (duplicated)",
                f"{ov['dup_count']:,}건 ({ov['dup_pct']:.2f}%)",
                "중복 행 없음 (깨끗함)" if ov["dup_count"] == 0 else "5단계에서 중복 행 자동 제거 가능",
            )),
            dbc.Col(md=4, children=kpi_box(
                "상수 · 준상수열 (변동 없음)",
                f"상수 {const_cnt} · 준상수 {qconst_cnt}개",
                const_sub,
            )),
            dbc.Col(md=4, children=kpi_box(
                "수치형 0값(Zero) 현황",
                f"{ov['overall_zero_pct']:.2f}% ({ov['total_zero_cells']:,}칸)",
                f"0값 포함 {len(ov['cols_with_zeros'])}열 · 30% 이상 {len(ov['high_zero_cols'])}열",
            )),
        ],
    )

    # 2) 자동 데이터 품질 알림
    alerts_ui = html.Div([
        dbc.Alert(a["text"], color=a["level"], className="py-2 mb-2")
        for a in ov.get("quality_alerts", [])
    ])

    # 3) df.info() + df.isnull().sum() 통합 테이블
    info_cond = [
        {
            "if": {"filter_query": "{결측 수 (isnull)} > 0", "column_id": "결측 수 (isnull)"},
            "fontWeight": "bold",
            "borderLeft": "3px solid #f59e0b",
        },
        {
            "if": {"filter_query": "{결측률(%)} >= 30", "column_id": "결측률(%)"},
            "fontWeight": "bold",
            "borderLeft": "3px solid #ef4444",
        },
        {
            "if": {"filter_query": "{상태 요약} contains '상수' || {상태 요약} contains '고결측' || {상태 요약} contains '전체 결측'", "column_id": "상태 요약"},
            "fontWeight": "bold",
        },
    ]
    info_table = make_datatable(
        ov["info_missing_df"],
        page_size=15,
        sortable=True,
        filterable=True,
        style_data_conditional=info_cond,
    )

    # 4) df.describe() 수치형 + 범주형 테이블
    num_desc_tbl = _build_num_describe_widget(ov, layout_mode)
    cat_df = ov["categorical_describe_df"]
    if cat_df is None or cat_df.empty:
        cat_desc_tbl = dbc.Alert("ℹ️ 문자 · 범주 · 날짜형 컬럼이 없습니다. (모든 컬럼이 수치형입니다.)", color="secondary", className="py-2 mb-0 small")
    else:
        cat_desc_tbl = make_datatable(cat_df, page_size=12, sortable=True, filterable=True)

    # 5) 결측치 패턴 & Dtype/0값 시각화
    fig_miss = build_overview_missing_pattern_figure(df, theme=theme)
    fig_dt = build_overview_dtype_and_zeros_figure(df, theme=theme)

    # 6) 중복행 · 상수열 · 0값 과다 상세 요약 패널
    def _badge_row(label: str, items: List[str], color: str, empty_msg: str) -> html.Div:
        if not items:
            return html.Div([
                html.Span(f"{label}: ", className="fw-bold small me-1"),
                html.Span(empty_msg, className="small text-muted"),
            ], className="mb-1")
        badges = [dbc.Badge(c, color=color, className="me-1 mb-1") for c in items[:20]]
        if len(items) > 20:
            badges.append(dbc.Badge(f"외 {len(items) - 20}개", color="secondary", className="mb-1"))
        return html.Div([html.Span(f"{label} ({len(items)}개): ", className="fw-bold small me-1")] + badges, className="mb-1")

    detail_children: List[Any] = [
        _badge_row("🚨 고결측 열 (≥30%)", ov["high_missing_cols"] + ov["all_missing_cols"], "danger", "없음"),
        _badge_row("⚠️ 상수열 (고유값 ≤ 1)", ov["constant_cols"], "warning", "없음"),
        _badge_row("🔎 준상수열 (단일값 ≥ 99%)", ov["quasi_constant_cols"], "info", "없음"),
        _badge_row("0️⃣ 0값 과다 수치열 (≥30%)", ov["high_zero_cols"], "secondary", "없음"),
    ]
    if ov["dup_count"] > 0 and not ov["dup_sample_df"].empty:
        detail_children.append(
            html.Details(
                className="mt-2",
                children=[
                    html.Summary(
                        f"📑 중복 행 미리보기 펼쳐보기 (중복 {ov['dup_count']:,}건 · 최대 20행 표시)",
                        className="small fw-bold text-warning",
                        style={"cursor": "pointer"},
                    ),
                    html.Div(make_datatable(ov["dup_sample_df"], page_size=10), className="mt-2"),
                ],
            )
        )
    else:
        detail_children.append(html.Div("✅ 완전히 중복된 행이 없습니다 (0건).", className="small text-success fw-semibold mt-1"))

    quality_details_ui = html.Div(detail_children, className="pt-1")

    return (
        kpi_ui,
        alerts_ui,
        info_table,
        ov["df_info_text"],
        num_desc_tbl,
        cat_desc_tbl,
        fig_miss,
        fig_dt,
        quality_details_ui,
    )


# =====================================================================
# 콜백 3: 3단계 — 데이터 살펴보기 (개별 분포 · 세부 박스플롯 · 상관 히트맵 · 두 항목 관계 EDA)
# =====================================================================
@callback(
    Output("automl-eda-col", "options"),
    Output("automl-eda-col", "value"),
    Output("automl-eda-box-num", "options"),
    Output("automl-eda-box-num", "value"),
    Output("automl-eda-box-grp", "options"),
    Output("automl-eda-box-grp", "value"),
    Output("automl-eda-box-search", "value"),
    Output("automl-eda-x", "options"),
    Output("automl-eda-x", "value"),
    Output("automl-eda-y", "options"),
    Output("automl-eda-y", "value"),
    Output("automl-eda-color", "options"),
    Output("automl-eda-color", "value"),
    Output("automl-eda-corr-focus", "options"),
    Output("automl-eda-corr-focus", "value"),
    Output("automl-eda-corr-cols", "options"),
    Output("automl-eda-corr-cols", "value"),
    Output("automl-step2-col-table", "children"),
    Output("automl-step2-summary", "children"),
    Input("automl-raw-df-store", "data"),
)
def populate_step2_eda(raw_store):
    df = _load_df_from_store(raw_store)
    default_focus_opts = [{"label": "(없음 — 기본 순서)", "value": "(없음)"}]
    if df is None or df.empty:
        return (
            [], None,
            [], None,
            [], None,
            "",
            [], None,
            [], None,
            [], "(없음)",
            default_focus_opts, "(없음)",
            [], [],
            html.Div(), html.Div(),
        )

    cols = [str(c) for c in df.columns]
    opts = [{"label": c, "value": c} for c in cols]
    color_opts = [{"label": "(색상 구분 없음)", "value": "(없음)"}] + opts

    # 요약표·히트맵·배너가 모두 동일한 숫자형 컬럼 기준(bool 제외)을 사용하도록 통일
    num_info = get_eda_numeric_columns(df)
    all_num_cols = num_info["all_numeric"]
    valid_corr_cols = num_info["valid"]
    cont_num_cols = [c for c in valid_corr_cols if df[c].nunique(dropna=True) > 2] or valid_corr_cols

    target_hint = (raw_store or {}).get("target") or cols[-1]
    default_col = target_hint if target_hint in cols else cols[0]
    default_x = cont_num_cols[0] if cont_num_cols else cols[0]
    default_y = target_hint if target_hint in cols else (cont_num_cols[1] if len(cont_num_cols) >= 2 else cols[-1])
    if default_x == default_y and len(cols) >= 2:
        default_x = next((c for c in cols if c != default_y), cols[0])

    # 세부 박스플롯용 수치 항목 및 그룹(범주·이산) 항목 옵션 구성
    box_num_opts = [{"label": f"{c} ({df[c].dtype})", "value": c} for c in valid_corr_cols]
    raw_target_hint = (raw_store or {}).get("target")
    default_box_num = (
        raw_target_hint
        if (raw_target_hint and raw_target_hint in valid_corr_cols)
        else (cont_num_cols[0] if cont_num_cols else (valid_corr_cols[0] if valid_corr_cols else None))
    )

    cat_candidates = []
    disc_num_candidates = []
    other_candidates = []
    for c in cols:
        s = df[c]
        uniq = int(s.nunique(dropna=True))
        if uniq < 2:
            continue
        is_num_c = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
        if not is_num_c and uniq <= 200:
            cat_candidates.append((c, uniq))
        elif is_num_c and uniq <= 30:
            disc_num_candidates.append((c, uniq))
        else:
            other_candidates.append((c, uniq))

    ordered_grp_candidates = cat_candidates + disc_num_candidates + other_candidates
    box_grp_opts = [{"label": f"{c} ({u}개 그룹)", "value": c} for c, u in ordered_grp_candidates]
    default_box_grp = None
    for c, _u in ordered_grp_candidates:
        if c != default_box_num:
            default_box_grp = c
            break
    if default_box_grp is None and ordered_grp_candidates:
        default_box_grp = ordered_grp_candidates[0][0]

    # 상관 히트맵 관심 컬럼 및 필터 옵션 (dtype 함께 표시)
    corr_col_opts = [{"label": f"{c} ({df[c].dtype})", "value": c} for c in valid_corr_cols]
    focus_opts = default_focus_opts + corr_col_opts
    default_focus = raw_target_hint if (raw_target_hint and raw_target_hint in valid_corr_cols) else "(없음)"

    summary_rows = []
    n_rows = max(1, len(df))
    for c in cols:
        s = df[c]
        miss = int(s.isna().sum())
        uniq = int(s.nunique(dropna=True))
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s) and s.dropna().shape[0] > 0:
            kind = f"숫자 ({s.dtype})"
            rep = f"평균 {s.mean():.2f} (범위 {s.min():.2f} ~ {s.max():.2f})"
        else:
            kind = "문자/범주"
            top_v = s.dropna().astype(str).mode()
            rep = f"가장 많음: {top_v.iloc[0]}" if len(top_v) > 0 else "-"
        summary_rows.append({
            "항목 이름": c,
            "종류": kind,
            "빈칸 수": f"{miss:,} ({miss / n_rows * 100:.1f}%)",
            "서로 다른 값 수": f"{uniq:,}",
            "값 요약": rep,
        })

    col_table = make_datatable(pd.DataFrame(summary_rows), page_size=10)
    summary_banner = dbc.Alert(
        f"📊 총 {len(df):,}개 줄, {len(cols)}개 항목(숫자 {len(all_num_cols)}개 · 상관 분석 가능 {len(valid_corr_cols)}개)을 살펴보고 있습니다. 궁금한 항목을 바꿔가며 분포와 관계를 확인하세요.",
        color="info",
        className="py-2 mb-0",
    )
    return (
        opts, default_col,
        box_num_opts, default_box_num,
        box_grp_opts, default_box_grp,
        "",
        opts, default_x,
        opts, default_y,
        color_opts, "(없음)",
        focus_opts, default_focus,
        corr_col_opts, [],
        col_table, summary_banner,
    )


@callback(
    Output("automl-eda-corr-graph", "figure"),
    Output("automl-eda-corr-info", "children"),
    Input("automl-raw-df-store", "data"),
    Input("app-theme-store", "data"),
    Input("automl-eda-corr-focus", "value"),
    Input("automl-eda-corr-pos", "value"),
    Input("automl-eda-corr-sort", "value"),
    Input("automl-eda-corr-method", "value"),
    Input("automl-eda-corr-cols", "value"),
)
def update_step2_corr_heatmap(raw_store, theme_data, focus_col, focus_pos, sort_mode, method, selected_cols):
    theme = str(theme_data or "light")
    df = _load_df_from_store(raw_store)
    if df is None or df.empty:
        return build_eda_correlation_heatmap(pd.DataFrame(), theme=theme), ""

    eff_focus = None if (not focus_col or focus_col == "(없음)") else str(focus_col)
    sort_by_focus = str(sort_mode or "corr") != "original"
    pos_clean = "bottom" if str(focus_pos or "top") == "bottom" else "top"
    method_clean = "spearman" if str(method or "pearson") == "spearman" else "pearson"
    sel_list = [str(c) for c in (selected_cols or [])] if selected_cols else None

    prep = prepare_eda_correlation_matrix(
        df=df,
        selected_cols=sel_list,
        focus_col=eff_focus,
        focus_position=pos_clean,
        sort_by_focus=sort_by_focus,
        method=method_clean,
        max_auto_cols=30,
    )
    fig = build_eda_correlation_heatmap(
        df=df,
        theme=theme,
        selected_cols=sel_list,
        focus_col=eff_focus,
        focus_position=pos_clean,
        sort_by_focus=sort_by_focus,
        method=method_clean,
        max_auto_cols=30,
        prepared=prep,
    )

    shown = prep["shown_cols"]
    valid = prep["valid_cols"]
    const_cols = prep["constant_or_empty"]
    omitted = prep["omitted_cols"]
    float_cnt = sum(1 for c in shown if pd.api.types.is_float_dtype(df[c]))
    int_cnt = sum(1 for c in shown if pd.api.types.is_integer_dtype(df[c]))

    badges = [
        dbc.Badge(
            f"표시 중: {len(shown)} / {len(valid)}개 (실수 float {float_cnt}개 · 정수 int {int_cnt}개)",
            color="primary",
            className="me-2 mb-1 px-2 py-1",
        )
    ]
    if prep["focus_col"]:
        pos_kr = "맨 위(첫 행·첫 열)" if pos_clean == "top" else "맨 아래(마지막 행·마지막 열)"
        sort_kr = "상관 |r| 높은 순" if sort_by_focus else "원본 열 순서"
        badges.append(
            dbc.Badge(
                f"⭐ 기준 '{prep['focus_col']}' → {pos_kr} · {sort_kr}",
                color="warning",
                text_color="dark",
                className="me-2 mb-1 px-2 py-1",
            )
        )
    if prep["sampled"]:
        badges.append(
            dbc.Badge(
                "⚡ 대용량 5,000행 무작위 표본 기준",
                color="secondary",
                className="me-2 mb-1 px-2 py-1",
            )
        )
    if omitted:
        preview_omitted = ", ".join(str(c) for c in omitted[:5]) + (" 외" if len(omitted) > 5 else "")
        badges.append(
            dbc.Badge(
                f"ℹ️ 30개 초과로 자동 생략 {len(omitted)}개 ({preview_omitted}) — 위 필터에서 직접 선택 가능",
                color="info",
                text_color="dark",
                className="me-2 mb-1 px-2 py-1",
            )
        )
    if const_cols:
        preview_const = ", ".join(str(c) for c in const_cols[:5]) + (" 외" if len(const_cols) > 5 else "")
        badges.append(
            dbc.Badge(
                f"⚠️ 값 변화 없음(상수/결측) 제외 {len(const_cols)}개: {preview_const}",
                color="secondary",
                className="me-2 mb-1 px-2 py-1",
            )
        )

    return fig, html.Div(badges, className="d-flex flex-wrap align-items-center")


@callback(
    Output("automl-eda-dist-bins", "disabled"),
    Input("automl-eda-dist-bin-mode", "value"),
)
def toggle_step2_dist_bin_slider(bin_mode):
    return str(bin_mode or "auto") != "custom"


@callback(
    Output("automl-eda-dist-graph", "figure"),
    Output("automl-eda-col-stats", "children"),
    Output("automl-eda-dist-controls", "style"),
    Input("automl-eda-col", "value"),
    Input("app-theme-store", "data"),
    Input("automl-eda-dist-bin-mode", "value"),
    Input("automl-eda-dist-bins", "value"),
    Input("automl-eda-dist-scale", "value"),
    Input("automl-eda-dist-overlays", "value"),
    State("automl-raw-df-store", "data"),
)
def update_step2_dist(col_name, theme_data, bin_mode, n_bins, scale_mode, overlays, raw_store):
    theme = str(theme_data or "light")
    df = _load_df_from_store(raw_store)
    hide = {"display": "none"}
    show = {"display": "block"}
    if df is None or not col_name or col_name not in df.columns:
        return build_eda_distribution_figure(pd.DataFrame(), "", theme=theme), "", hide

    s = df[col_name].dropna()
    is_num = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
    is_hist_target = is_num and (s.nunique() > 10 or (pd.api.types.is_float_dtype(s) and s.nunique() > 2))

    fig = build_eda_distribution_figure(
        df=df,
        col_name=col_name,
        theme=theme,
        bin_mode=bin_mode or "auto",
        n_bins=n_bins,
        scale_mode=scale_mode or "linear",
        overlays=overlays or [],
    )

    miss_cnt = int(df[col_name].isna().sum())
    if s.empty:
        stats_ui = html.Small("비어 있지 않은 값이 없습니다.", className="text-muted")
    elif is_num:
        arr = pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
        if len(arr) == 0:
            stats_ui = html.Small("유한한 숫자 값이 없습니다.", className="text-muted")
        else:
            mean_v = float(np.mean(arr))
            med_v = float(np.median(arr))
            std_v = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
            q1_v, q3_v = [float(x) for x in np.percentile(arr, [25, 75])]
            iqr_v = q3_v - q1_v
            n_out = int(np.sum((arr < q1_v - 1.5 * iqr_v) | (arr > q3_v + 1.5 * iqr_v))) if iqr_v > 0 else 0
            out_pct = n_out / max(1, len(arr)) * 100.0
            skew_v = float(pd.Series(arr).skew()) if len(arr) >= 3 and std_v > 0 else 0.0
            if not np.isfinite(skew_v):
                skew_v = 0.0

            badges = [
                dbc.Badge(f"평균 {mean_v:.3f}", color="danger", className="me-1 mb-1 px-2 py-1"),
                dbc.Badge(f"중앙값 {med_v:.3f}", color="success", className="me-1 mb-1 px-2 py-1"),
                dbc.Badge(f"표준편차 {std_v:.3f}", color="primary", className="me-1 mb-1 px-2 py-1"),
                dbc.Badge(f"IQR(Q1~Q3) {q1_v:.3f} ~ {q3_v:.3f}", color="secondary", className="me-1 mb-1 px-2 py-1"),
                dbc.Badge(f"최소~최대 {float(np.min(arr)):.3f} ~ {float(np.max(arr)):.3f}", color="secondary", className="me-1 mb-1 px-2 py-1"),
                dbc.Badge(f"빈칸 {miss_cnt:,}건", color="secondary", className="me-1 mb-1 px-2 py-1"),
                dbc.Badge(
                    f"IQR 이상치 {n_out:,}건 ({out_pct:.1f}%)",
                    color="warning" if out_pct >= 5.0 else "info",
                    text_color="dark",
                    className="me-1 mb-1 px-2 py-1",
                ),
            ]
            if abs(skew_v) >= 1.0:
                dir_txt = "우측" if skew_v > 0 else "좌측"
                badges.append(
                    dbc.Badge(
                        f"⚠️ 강한 {dir_txt} 치우침 (왜도 {skew_v:+.2f}) · 로그/핵심구간 확대 추천",
                        color="warning",
                        text_color="dark",
                        className="me-1 mb-1 px-2 py-1",
                    )
                )
            elif abs(skew_v) >= 0.5:
                dir_txt = "우측" if skew_v > 0 else "좌측"
                badges.append(
                    dbc.Badge(
                        f"ℹ️ 완만한 {dir_txt} 치우침 (왜도 {skew_v:+.2f})",
                        color="info",
                        text_color="dark",
                        className="me-1 mb-1 px-2 py-1",
                    )
                )
            else:
                badges.append(
                    dbc.Badge(
                        f"✅ 비교적 대칭 분포 (왜도 {skew_v:+.2f})",
                        color="success",
                        className="me-1 mb-1 px-2 py-1",
                    )
                )
            stats_ui = html.Div(badges, className="d-flex flex-wrap align-items-center")
    else:
        top = s.astype(str).value_counts().head(3)
        top_str = ", ".join(f"{k}({v}건)" for k, v in top.items())
        stats_ui = html.Div(
            [
                dbc.Badge(f"서로 다른 종류 {s.nunique():,}개", color="primary", className="me-1 mb-1 px-2 py-1"),
                dbc.Badge(f"상위 항목: {top_str}", color="info", text_color="dark", className="me-1 mb-1 px-2 py-1"),
                dbc.Badge(f"빈칸 {miss_cnt:,}건", color="secondary", className="me-1 mb-1 px-2 py-1"),
            ],
            className="d-flex flex-wrap align-items-center",
        )
    return fig, stats_ui, (show if is_hist_target else hide)


@callback(
    Output("automl-eda-box-graph", "figure"),
    Output("automl-eda-box-info", "children"),
    Output("automl-eda-box-table", "children"),
    Input("automl-raw-df-store", "data"),
    Input("app-theme-store", "data"),
    Input("automl-eda-box-num", "value"),
    Input("automl-eda-box-grp", "value"),
    Input("automl-eda-box-sort", "value"),
    Input("automl-eda-box-orient", "value"),
    Input("automl-eda-box-limit", "value"),
    Input("automl-eda-box-search", "value"),
    Input("automl-eda-box-search-mode", "value"),
    Input("automl-eda-box-opts", "value"),
)
def update_step2_grouped_boxplot(
    raw_store,
    theme_data,
    num_col,
    group_col,
    sort_by,
    orientation,
    limit_mode,
    search_kw,
    search_mode,
    box_opts,
):
    theme = str(theme_data or "light")
    df = _load_df_from_store(raw_store)
    if df is None or df.empty or not num_col or not group_col or num_col not in df.columns or group_col not in df.columns:
        empty_fig = build_eda_grouped_boxplot_figure(pd.DataFrame(), None, None, theme=theme)
        return empty_fig, "", html.Div()

    prep = summarize_grouped_boxplot(
        df=df,
        num_col=num_col,
        group_col=group_col,
        sort_by=sort_by or "original",
        limit_mode=limit_mode or "all",
        search_keyword=search_kw or "",
        search_mode=search_mode or "highlight",
    )
    fig = build_eda_grouped_boxplot_figure(
        df=df,
        num_col=num_col,
        group_col=group_col,
        theme=theme,
        orientation=orientation or "h",
        sort_by=sort_by or "original",
        limit_mode=limit_mode or "all",
        search_keyword=search_kw or "",
        search_mode=search_mode or "highlight",
        options=box_opts if box_opts is not None else [],
        prepared=prep,
    )

    sum_df = prep["summary_df"]
    if sum_df.empty:
        warn = dbc.Badge(
            f"⚠️ 검색 조건('{search_kw}')에 일치하는 그룹이 없습니다.",
            color="warning",
            text_color="dark",
            className="px-2 py-1",
        )
        return fig, warn, html.Div()

    top_row = sum_df.sort_values(by=["중앙값", "평균"], ascending=False).iloc[0]
    bot_row = sum_df.sort_values(by=["중앙값", "평균"], ascending=True).iloc[0]

    badges = [
        dbc.Badge(
            f"표시 그룹: {len(prep['ordered_groups']):,} / {prep['total_groups']:,}개",
            color="primary",
            className="me-1 mb-1 px-2 py-1",
        ),
        dbc.Badge(
            f"전체 중앙값 {prep['overall_median']:.2f} · 평균 {prep['overall_mean']:.2f}",
            color="secondary",
            className="me-1 mb-1 px-2 py-1",
        ),
        dbc.Badge(
            f"▲ 최고 중앙값: {top_row['그룹명']} ({top_row['중앙값']:.2f})",
            color="success",
            className="me-1 mb-1 px-2 py-1",
        ),
        dbc.Badge(
            f"▼ 최저 중앙값: {bot_row['그룹명']} ({bot_row['중앙값']:.2f})",
            color="danger",
            className="me-1 mb-1 px-2 py-1",
        ),
    ]

    kw_p = prep["kw_p_value"]
    if kw_p is not None:
        p_txt = "< 0.0001" if kw_p < 1e-4 else f"= {kw_p:.4f}"
        is_sig = kw_p < 0.05
        badges.append(
            dbc.Badge(
                f"{'✅ 그룹 간 차이 유의함' if is_sig else 'ℹ️ 그룹 간 차이 미미'} (Kruskal-Wallis p {p_txt})",
                color="info" if is_sig else "secondary",
                text_color="dark" if is_sig else "white",
                className="me-1 mb-1 px-2 py-1",
            )
        )

    hi_cmp = prep["highlight_compare"]
    if hi_cmp:
        mw_p = hi_cmp["p_value"]
        mw_txt = ""
        if mw_p is not None:
            mw_txt = f" · Mann-Whitney p {'< 0.0001' if mw_p < 1e-4 else f'= {mw_p:.4f}'}"
        badges.append(
            dbc.Badge(
                f"🔍 '{hi_cmp['keyword']}' 강조({hi_cmp['n_groups_in']}개 그룹 · {hi_cmp['n_rows_in']}건) "
                f"중앙값 {hi_cmp['median_in']:.2f} vs 나머지({hi_cmp['n_groups_out']}개 · {hi_cmp['n_rows_out']}건) "
                f"중앙값 {hi_cmp['median_out']:.2f}{mw_txt}",
                color="warning",
                text_color="dark",
                className="me-1 mb-1 px-2 py-1",
            )
        )

    if prep["capped"]:
        badges.append(
            dbc.Badge(
                "ℹ️ 그룹이 200개를 초과해 상위 200개만 표시했습니다. 검색 필터를 활용해 보세요.",
                color="secondary",
                className="me-1 mb-1 px-2 py-1",
            )
        )

    table_ui = make_datatable(sum_df, page_size=15)
    return fig, html.Div(badges, className="d-flex flex-wrap align-items-center"), table_ui


@callback(
    Output("automl-eda-scatter-graph", "figure"),
    Input("automl-eda-x", "value"),
    Input("automl-eda-y", "value"),
    Input("automl-eda-color", "value"),
    Input("app-theme-store", "data"),
    State("automl-raw-df-store", "data"),
)
def update_step2_scatter(x_col, y_col, color_col, theme_data, raw_store):
    theme = str(theme_data or "light")
    df = _load_df_from_store(raw_store)
    if df is None or df.empty:
        return build_eda_scatter_figure(pd.DataFrame(), None, None, theme=theme)
    return build_eda_scatter_figure(df, x_col, y_col, color_col=color_col, theme=theme)


# =====================================================================
# 콜백 4: 4단계 — 목표 설정 & 데이터 건강 진단
# =====================================================================
@callback(
    Output("automl-target-col", "options"),
    Output("automl-target-col", "value"),
    Output("automl-input-lsl", "value"),
    Output("automl-input-usl", "value"),
    Input("automl-raw-df-store", "data"),
)
def init_step3_target_options(raw_store):
    if not raw_store:
        return [], None, None, None
    cols = raw_store.get("columns")
    if not cols:
        df = _load_df_from_store(raw_store)
        if df is None or df.empty:
            return [], None, None, None
        cols = [str(c) for c in df.columns]
    opts = [{"label": c, "value": c} for c in cols]
    t = raw_store.get("target")
    if t not in cols:
        t = cols[-1]
    return opts, t, raw_store.get("lsl"), raw_store.get("usl")


@callback(
    Output("automl-diag-store", "data"),
    Output("automl-recs-store", "data"),
    Output("automl-step3-spec-box", "style"),
    Output("automl-diag-kpi-row", "children"),
    Output("automl-step3-alerts", "children"),
    Output("automl-step3-target-graph", "figure"),
    Output("automl-step3-relation-graph", "figure"),
    Output("automl-prep-drop-cols", "options"),
    Output("automl-prep-drop-cols", "value"),
    Output("automl-prep-drop-reasons", "children"),
    Output("automl-prep-bin-num-cols", "options"),
    Output("automl-prep-bin-num-cols", "value"),
    Output("automl-prep-bin-num-info", "children"),
    Output("automl-cfg-metric", "value"),
    Output("automl-cfg-adv-flags", "value"),
    Output("automl-cfg-exp-name", "value"),
    Input("automl-raw-df-store", "data"),
    Input("automl-target-col", "value"),
    Input("automl-problem-type", "value"),
    Input("automl-input-lsl", "value"),
    Input("automl-input-usl", "value"),
    Input("app-theme-store", "data"),
)
def run_step3_diagnosis(raw_store, target_col, ptype_sel, lsl_val, usl_val, theme_data):
    theme = str(theme_data or "light")
    df = _load_df_from_store(raw_store)
    if df is None or df.empty or not target_col:
        empty_t = build_target_overview_figure(pd.DataFrame(), "", "regression", theme=theme)
        empty_r = build_feature_target_relation_figure({}, theme=theme)
        return {}, [], {"display": "block"}, html.Div(), html.Div(), empty_t, empty_r, [], [], "", [], [], "", "root_mean_squared_error", ["calibrate_th"], "AI_품질예측_실험"

    if target_col not in df.columns:
        target_col = str(df.columns[-1])

    ptype_arg = None if ptype_sel == "auto" else ptype_sel
    diag = profile_and_diagnose_dataframe(
        df,
        target_col=target_col,
        problem_type=ptype_arg,
        lsl=float(lsl_val) if lsl_val is not None else None,
        usl=float(usl_val) if usl_val is not None else None,
    )
    recs, rec_cfg = generate_pre_recommendations(diag)
    recs_dicts = [r.to_dict() if hasattr(r, "to_dict") else r for r in recs]

    ptype = diag["problem_type"]
    ptype_easy = {
        "regression": "📈 숫자(수치) 맞추기 (회귀)",
        "binary": "⚖️ 둘 중 하나 고르기 (이진 분류)",
        "multiclass": "🗂️ 여러 종류 고르기 (다중 분류)",
    }.get(ptype, ptype)

    sig_cnt = sum(1 for r in diag.get("feature_screening", []) if r.get("is_significant"))
    leak_cols = diag.get("leakage_suspects", [])

    kpi_row = dbc.Row(
        className="g-2",
        children=[
            dbc.Col(md=3, children=kpi_box("판별된 문제 방식", ptype_easy, f"예측 대상: {target_col}")),
            dbc.Col(md=3, children=kpi_box("데이터 건강 점수", f"{diag['health_score']}점 / 100점", "점수가 높을수록 깨끗한 데이터")),
            dbc.Col(md=3, children=kpi_box("도움이 되는 핵심 열", f"{sig_cnt} 개", "결과와 관련성이 확인된 항목")),
            dbc.Col(md=3, children=kpi_box("정답 유출 의심 열", f"⚠️ {len(leak_cols)} 개" if leak_cols else "✅ 없음", ", ".join(leak_cols) if leak_cols else "안전함")),
        ],
    )

    alerts = []
    if leak_cols:
        alerts.append(dbc.Alert(
            f"🚨 [주의: 정답 미리 알려주는 열 발견] '{', '.join(leak_cols)}' 열은 결과({target_col})와 너무 똑같아서(상관 ≥ 0.94) 시험 정답지 유출과 같습니다. 5단계에서 자동으로 빼두었습니다.",
            color="danger", className="py-2 mb-2",
        ))
    id_or_const = [p["column"] for p in diag.get("column_profiles", []) if p["role"] in ("id", "ignore") and p["column"] != target_col]
    if id_or_const:
        alerts.append(dbc.Alert(
            f"🧹 [분석에 쓸모없는 열 자동 제외] '{', '.join(id_or_const)}' 열은 고유 번호(ID)이거나 값이 모두 같아 5단계에서 자동으로 빼두었습니다.",
            color="info", className="py-2 mb-2",
        ))
    t_diag = diag.get("target_diagnosis", {})
    if ptype == "binary" and t_diag.get("is_imbalanced"):
        mr = float(t_diag.get("minority_ratio", 0.0)) * 100.0
        alerts.append(dbc.Alert(
            f"⚖️ [데이터 비율 쏠림 알림] 적은 쪽 비율이 {mr:.1f}%로 낮습니다. 6단계에서 '소수 데이터 가중치 보정'을 자동으로 켜 두었습니다.",
            color="warning", className="py-2 mb-2",
        ))
    if ptype == "regression":
        cap = t_diag.get("capability", {})
        if cap.get("available") and cap.get("cpk") is not None:
            ppm_val = cap.get("ppm_expected", cap.get("ppm_total", 0.0)) or 0.0
            alerts.append(dbc.Alert(
                f"📏 [입력한 합격 기준 분석] 현재 공정능력 지수 Cpk = {cap['cpk']:.2f} (예상 기준 이탈 {ppm_val:,.0f} PPM)",
                color="secondary", className="py-2 mb-2",
            ))

    spec_style = {"display": "block" if ptype == "regression" else "none"}
    fig_t = build_target_overview_figure(df, target_col, ptype, lsl=lsl_val, usl=usl_val, theme=theme)
    fig_r = build_feature_target_relation_figure(diag, theme=theme)

    drop_opts = [{"label": c, "value": c} for c in df.columns if c != target_col]
    auto_drop = sorted(list(set(id_or_const + leak_cols)))
    reason_lines = []
    for p in diag.get("column_profiles", []):
        c = p["column"]
        if c in auto_drop:
            r_txt = "정답 유출 의심" if c in leak_cols else p.get("reason", "학습 불필요")
            reason_lines.append(f"• {c}: {r_txt}")
        elif p["role"] in ("group", "time"):
            reason_lines.append(f"• {c}: 데이터 나누기 기준으로만 활용 (모델 학습에는 자동 제외)")
    reasons_ui = html.Div([html.Div(line) for line in reason_lines]) if reason_lines else "자동 제외 추천 열이 없습니다."

    # 양의 왜도(skew > 1.2) 및 최솟값 >= 0일 때만 log1p 권장 (음의 왜도 제외!)
    adv_flags = ["calibrate_th"]
    if rec_cfg.sample_weight_strategy == "balance_weight":
        adv_flags.append("balance_weight")
    skew_v = float(t_diag.get("descriptive", {}).get("skew", 0.0))
    min_v = float(t_diag.get("descriptive", {}).get("min", 0.0))
    if ptype == "regression" and skew_v > 1.2 and min_v >= 0.0:
        adv_flags.append("log1p")

    # 0/1 문자형(·bool) 독립 변수 자동 감지 및 초반 숫자 변환 후보 목록 구성
    auto_bin_num = detect_binary_numeric_string_cols(df, target_col=target_col)
    auto_bin_set = set(auto_bin_num)
    bin_num_opts = [
        {
            "label": f"{'⭐ 0/1 감지 · ' if c in auto_bin_set else ''}{c} ({df[c].dtype})",
            "value": c,
        }
        for c in df.columns
        if c != target_col and (not pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c]))
    ]
    if auto_bin_num:
        bin_num_info = html.Span(
            f"✅ 0/1 문자형(·bool) 독립 변수 {len(auto_bin_num)}개({', '.join(auto_bin_num[:5])})를 자동 감지해 전처리 초반 숫자 변환 대상으로 선택했습니다.",
            className="text-success fw-semibold",
        )
    else:
        bin_num_info = "ℹ️ 현재 데이터에서 0/1 형태의 문자형(·bool) 독립 변수가 감지되지 않았습니다."

    return (
        diag,
        recs_dicts,
        spec_style,
        kpi_row,
        html.Div(alerts),
        fig_t,
        fig_r,
        drop_opts,
        auto_drop,
        reasons_ui,
        bin_num_opts,
        auto_bin_num,
        bin_num_info,
        rec_cfg.eval_metric,
        adv_flags,
        f"{target_col}_예측모델",
    )


# =====================================================================
# 콜백 5: 5단계 — 데이터 정리 · VIF 다중공선성 · 전처리(Scaler/Encoder) · Train/Test 분할
# =====================================================================
def _build_edu_guide_box(meta: Dict[str, str], accent_color: str = "#3b82f6") -> html.Div:
    """ML 입문 엔지니어를 위한 전처리 기법 원리·활용·주의 학습 카드를 생성합니다."""
    return html.Div(
        style={
            "borderLeft": f"4px solid {accent_color}",
            "padding": "10px 12px",
            "borderRadius": "8px",
            "backgroundColor": "var(--app-surface-sub, rgba(148,163,184,0.10))",
        },
        children=[
            html.Div(f"🎓 {meta.get('name', '')}", className="fw-bold mb-1"),
            html.Div([html.Strong("• 원리: "), meta.get("principle", "")], className="mb-1"),
            html.Div([html.Strong("• 언제 쓰나요?: "), meta.get("when", "")], className="mb-1"),
            html.Div([html.Strong("• 주의할 점: "), meta.get("caution", "")], className="text-muted"),
        ],
    )


@callback(
    Output("automl-clean-df-store", "data"),
    Output("automl-prep-dedup-info", "children"),
    Output("automl-step4-vif-alert", "children"),
    Output("automl-step4-vif-graph", "figure"),
    Output("automl-step4-vif-table", "children"),
    Output("automl-btn-drop-vif", "disabled"),
    Output("automl-prep-rec-banner", "children"),
    Output("automl-prep-preview-col", "options"),
    Output("automl-prep-preview-col", "value"),
    Output("automl-prep-dim-info", "children"),
    Output("automl-step4-stratify-note", "children"),
    Output("automl-step4-kpi", "children"),
    Output("automl-step4-split-graph", "figure"),
    Output("automl-step4-preview", "children"),
    Input("automl-raw-df-store", "data"),
    Input("automl-diag-store", "data"),
    Input("automl-prep-drop-cols", "value"),
    Input("automl-prep-bin-num-cols", "value"),
    Input("automl-prep-skip-bin-scale", "value"),
    Input("automl-prep-dedup", "value"),
    Input("automl-prep-missing", "value"),
    Input("automl-prep-imputer", "value"),
    Input("automl-prep-miss-ind", "value"),
    Input("automl-prep-vif-threshold", "value"),
    Input("automl-prep-scaler", "value"),
    Input("automl-prep-encoder", "value"),
    Input("automl-prep-max-cats", "value"),
    Input("automl-prep-test-size", "value"),
    Input("automl-prep-split-method", "value"),
    Input("app-theme-store", "data"),
    State("automl-prep-preview-col", "value"),
)
def run_step4_preprocessing(
    raw_store,
    diag,
    drop_cols,
    bin_to_num_cols,
    skip_bin_flags,
    dedup_mode,
    missing_mode,
    imputer_mode,
    miss_ind_flags,
    vif_threshold,
    scaler_mode,
    encoder_mode,
    max_onehot_cats,
    test_size,
    split_method,
    theme_data,
    cur_preview_col,
):
    theme = str(theme_data or "light")
    df = _load_df_from_store(raw_store)
    empty_split = build_split_comparison_figure(pd.DataFrame(), pd.DataFrame(), "", "regression", theme=theme)
    empty_vif = build_vif_analysis_figure({}, theme=theme)
    if df is None or df.empty or not diag or not diag.get("target_col"):
        return (
            None, "", html.Div(), empty_vif, html.Div(), True,
            html.Div(), [], None, html.Div(), html.Div(),
            html.Div(), empty_split, html.Div(),
        )

    target_col = diag["target_col"]
    ptype = diag.get("problem_type", "regression")
    n_orig = len(df)
    dup_cnt = int(df.duplicated().sum())

    drop_set = {c for c in (drop_cols or []) if c in df.columns and c != target_col}
    work = df.drop(columns=list(drop_set)).copy()
    work = work.dropna(subset=[target_col]).reset_index(drop=True)

    if dedup_mode == "drop":
        work = work.drop_duplicates().reset_index(drop=True)
    if missing_mode == "drop":
        work = work.dropna().reset_index(drop=True)

    # 전처리 전 원본 Head 비교용 스냅샷 보관 후, 초반에 0/1 문자형(·bool) 독립 변수를 수치형으로 변환
    work_before_bin = work.copy()
    bin_num_cols = [c for c in (bin_to_num_cols or []) if c in work.columns and c != target_col]
    skip_bin_scale = "skip_bin" in (skip_bin_flags or [])
    if bin_num_cols:
        work = coerce_binary_cols_to_numeric(work, bin_num_cols)

    eff_split = split_method or "auto"
    group_col, time_col = None, None
    for p in diag.get("column_profiles", []):
        if p["role"] == "group" and p["column"] in work.columns and group_col is None:
            group_col = p["column"]
        if p["role"] == "time" and p["column"] in work.columns and time_col is None:
            time_col = p["column"]

    if eff_split == "auto":
        t_diag = diag.get("target_diagnosis", {})
        if ptype != "regression":
            eff_split = "stratified"
        elif t_diag.get("spc_drift", {}).get("has_drift") and time_col:
            eff_split = "time"
        elif group_col:
            eff_split = "group"
        else:
            eff_split = "random"

    if len(work) < 12:
        warn = dbc.Alert("❌ 정리 후 남은 데이터가 12줄 미만이어서 학습할 수 없습니다. 삭제 옵션을 완화해 주세요.", color="danger")
        return (
            None, f"중복 행: {dup_cnt}건", html.Div(), empty_vif, html.Div(), True,
            html.Div(), [], None, html.Div(), html.Div(),
            warn, empty_split, html.Div(),
        )

    # 1) 독립 변수 다중공선성(VIF) 분석 (학습에 참여하는 열 기준)
    vif_thr = float(vif_threshold or 10.0)
    excl_for_model = {c for c in (group_col, time_col) if c and c in work.columns and c != target_col}
    model_work = work.drop(columns=list(excl_for_model)) if excl_for_model else work
    vif_res = analyze_multicollinearity_vif(model_work, target_col=target_col, threshold=vif_thr)
    vif_fig = build_vif_analysis_figure(vif_res, theme=theme)
    vif_df = vif_res["vif_df"]
    vif_table = make_datatable(vif_df, page_size=10) if not vif_df.empty else html.Small("수치형 독립 변수가 2개 미만이어서 VIF를 계산하지 않았습니다.", className="text-muted")

    high_vif_cols = vif_res["high_vif_cols"]
    rec_vif_drops = vif_res["recommended_drop_cols"]
    elim_steps = vif_res["elimination_steps"]
    if high_vif_cols:
        steps_txt = " → ".join(elim_steps[:4]) + (" ..." if len(elim_steps) > 4 else "")
        vif_alert = dbc.Alert(
            [
                html.Div(
                    f"⚠️ 다중공선성(VIF ≥ {vif_thr:g}) 독립 변수 {len(high_vif_cols)}개 감지: {', '.join(high_vif_cols[:6])}"
                    + (" 외" if len(high_vif_cols) > 6 else ""),
                    className="fw-bold mb-1",
                ),
                html.Div(
                    f"💡 가이드: 이 변수들은 다른 독립 변수와 정보가 강하게 겹칩니다. 한꺼번에 모두 빼면 정보가 과도하게 줄어들므로, "
                    f"VIF가 가장 높은 변수부터 하나씩 제거해 재계산한 결과 [{', '.join(rec_vif_drops)}] 만 제외해도 나머지의 VIF가 {vif_thr:g} 미만으로 안정됩니다.",
                    className="small mb-1",
                ),
                html.Small(f"• 반복 제거 시뮬레이션: {steps_txt}", className="d-block"),
                html.Small("• 참고: 선형(Ridge/LR)·해석 중심 모델에서는 제거가 유리하며, 트리 앙상블(LightGBM/XGBoost/CatBoost)에서는 예측력 영향이 상대적으로 작습니다.", className="d-block"),
            ],
            color="warning",
            className="py-2 mb-0",
        )
        vif_btn_disabled = len(rec_vif_drops) == 0
    elif not vif_df.empty:
        vif_alert = dbc.Alert(
            f"✅ 현재 선택된 수치형 독립 변수들의 다중공선성이 양호합니다 (최대 VIF = {vif_res['max_vif']:.2f} < {vif_thr:g}).",
            color="success",
            className="py-2 mb-0 small fw-semibold",
        )
        vif_btn_disabled = True
    else:
        vif_alert = html.Div()
        vif_btn_disabled = True

    # 2) 데이터 기반 전처리 자동 추천 분석
    prep_rec = recommend_preprocessing_plan(model_work, target_col=target_col, problem_type=ptype)
    rec_sc_name = SCALER_GUIDE_META.get(prep_rec["recommended_scaler"], {}).get("name", prep_rec["recommended_scaler"])
    rec_en_name = ENCODER_GUIDE_META.get(prep_rec["recommended_encoder"], {}).get("name", prep_rec["recommended_encoder"])
    rec_banner = dbc.Alert(
        [
            html.Div("🧭 내 데이터 맞춤 전처리 추천 리포트 (기본값 '자동 추천' 선택 시 그대로 적용됩니다)", className="fw-bold small mb-1"),
            html.Div([html.Strong(f"• 수치형 추천 → {rec_sc_name}: "), prep_rec["scaler_reason"]], className="small mb-1"),
            html.Div([html.Strong(f"• 범주형 추천 → {rec_en_name}: "), prep_rec["encoder_reason"]], className="small"),
        ],
        color="info",
        className="py-2 mb-0",
    )

    # 3) Train / Test 분할 실행 (분류 stratified 시 sklearn train_test_split(stratify=y) 적용)
    sc_val = str(scaler_mode or "auto")
    imp_val = str(imputer_mode or "median")
    add_miss_ind = "add_ind" in (miss_ind_flags or [])
    enc_val = str(encoder_mode or "auto")
    max_cats_val = int(max_onehot_cats or 32)

    tmp_cfg = ExperimentConfig(
        target=target_col,
        problem_type=ptype,
        split_method=eff_split,
        test_size=float(test_size or 0.2),
        group_col=group_col,
        time_col=time_col,
        ignore_columns=list(drop_set),
        numeric_scaler=sc_val,
        numeric_imputer=imp_val,
        add_missing_indicator=add_miss_ind,
        categorical_encoder=enc_val,
        max_onehot_categories=max_cats_val,
    )
    train_df, test_df, split_desc = split_train_test(work, tmp_cfg)

    # 4) Train 분할 데이터에만 경량 fit하여 실제 전처리 변환 차원 요약 산출 (누수 0%)
    feature_cols = [c for c in model_work.columns if c != target_col]
    num_feat_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(work[c]) and not pd.api.types.is_bool_dtype(work[c])]
    preview_opts = [{"label": f"{c} ({work[c].dtype})", "value": c} for c in num_feat_cols]
    # 기존 선택 컬럼이 유효하면 유지, 아니면 치우침/이상치가 큰 대표 컬럼을 우선 제안
    priority_num = [c for c, _ in (prep_rec.get("skewed_cols") or []) + (prep_rec.get("outlier_cols") or []) if c in num_feat_cols]
    default_preview = (
        cur_preview_col
        if (cur_preview_col and cur_preview_col in num_feat_cols)
        else (priority_num[0] if priority_num else (num_feat_cols[0] if num_feat_cols else None))
    )

    if ptype == "regression":
        y_tr_preview = pd.to_numeric(train_df[target_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        n_cls_preview = 1
    else:
        cats_y = sorted(train_df[target_col].astype(str).unique().tolist())
        ymap = {v: i for i, v in enumerate(cats_y)}
        y_tr_preview = np.array([ymap.get(str(v), 0) for v in train_df[target_col]], dtype=int)
        n_cls_preview = max(2, len(cats_y))

    preview_prep = TabularPreprocessor(
        max_categories=max_cats_val,
        numeric_scaler=sc_val,
        numeric_imputer=imp_val,
        add_missing_indicator=add_miss_ind,
        categorical_encoder=enc_val,
        problem_type=ptype,
        n_classes=n_cls_preview,
        random_seed=42,
        binary_str_to_num_cols=bin_num_cols,
        skip_binary_scaling=skip_bin_scale,
    )
    preview_prep.fit(train_df, feature_cols, y=y_tr_preview)
    p_sum = preview_prep.get_summary()

    dim_badges = [
        dbc.Badge(
            f"입력 {len(feature_cols)}개 열 → 변환 후 {p_sum['output_dim']}차원",
            color="primary",
            className="me-1 mb-1 px-2 py-1",
        ),
        dbc.Badge(
            f"실제 적용 Scaler: {p_sum['numeric_scaler_resolved']}",
            color="success",
            className="me-1 mb-1 px-2 py-1",
        ),
        dbc.Badge(
            f"실제 적용 Encoder: {p_sum['categorical_encoder_resolved']}",
            color="info",
            text_color="dark",
            className="me-1 mb-1 px-2 py-1",
        ),
    ]
    if bin_num_cols:
        dim_badges.append(
            dbc.Badge(
                f"0/1 숫자 변환 {len(bin_num_cols)}열",
                color="secondary",
                className="me-1 mb-1 px-2 py-1",
            )
        )
    if skip_bin_scale and p_sum.get("unscaled_binary_cols"):
        dim_badges.append(
            dbc.Badge(
                f"0/1 스케일링 제외 {len(p_sum['unscaled_binary_cols'])}열",
                color="dark",
                className="me-1 mb-1 px-2 py-1",
            )
        )
    if p_sum["missing_indicator_count"] > 0:
        dim_badges.append(
            dbc.Badge(
                f"결측 플래그 +{p_sum['missing_indicator_count']}열",
                color="secondary",
                className="me-1 mb-1 px-2 py-1",
            )
        )
    if sc_val == "none":
        dim_badges.append(
            dbc.Badge(
                "⚠️ 스케일링 미적용 · 선형/신경망/KNN 모델 주의",
                color="warning",
                text_color="dark",
                className="me-1 mb-1 px-2 py-1",
            )
        )
    dim_info_ui = html.Div(dim_badges, className="d-flex flex-wrap align-items-center")

    # 5) 분류 stratify 상태 가이드 배너
    if ptype != "regression":
        if eff_split == "stratified":
            strat_note = dbc.Alert(
                "⚖️ 분류 모델 층화 분할(stratify=y) 적용 중: Train과 Test의 정답 클래스 비율(%)이 동일하게 유지됩니다.",
                color="success",
                className="py-2 mb-0 small fw-semibold",
            )
        else:
            strat_note = dbc.Alert(
                f"⚠️ 현재 '{eff_split}' 분할이 선택되었습니다. 분류 모델에서는 소수 클래스가 Test에 누락되지 않도록 '비율 유지 층화 분할(stratify=y)' 사용을 권장합니다.",
                color="warning",
                className="py-2 mb-0 small fw-semibold",
            )
    else:
        strat_note = dbc.Alert(
            f"ℹ️ 회귀(수치 예측) 문제 · 적용 분할: {split_desc}",
            color="secondary",
            className="py-2 mb-0 small",
        )

    n_features = len(feature_cols)
    kpi = dbc.Row(
        className="g-2",
        children=[
            dbc.Col(md=3, children=kpi_box("정리 전 → 정리 후", f"{n_orig:,}행 → {len(work):,}행", f"제외 열 {len(drop_set)}개")),
            dbc.Col(md=3, children=kpi_box("입력 열 → 전처리 차원", f"{n_features}열 → {p_sum['output_dim']}차원", f"{p_sum['numeric_scaler_resolved']} / {p_sum['categorical_encoder_resolved']}")),
            dbc.Col(md=3, children=kpi_box("Train Data (학습용)", f"{len(train_df):,} 행", split_desc)),
            dbc.Col(md=3, children=kpi_box("Test Data (검증용)", f"{len(test_df):,} 행", f"전체의 {len(test_df) / len(work) * 100:.0f}%")),
        ],
    )
    fig = build_split_comparison_figure(train_df, test_df, target_col, ptype, theme=theme)
    preview = make_datatable(work.head(5), page_size=5)
    clean_sid = save_session_df(work, prefix="clean")
    before_bin_sid = save_session_df(work_before_bin, prefix="prebin")
    payload = {
        "session_id": clean_sid,
        "before_bin_session_id": before_bin_sid,
        "n_rows": int(len(work)),
        "drop_cols": list(drop_set),
        "binary_str_to_num_cols": bin_num_cols,
        "skip_binary_scaling": skip_bin_scale,
        "split_method": eff_split,
        "test_size": float(test_size or 0.2),
        "group_col": group_col,
        "time_col": time_col,
        "numeric_scaler": sc_val,
        "numeric_imputer": imp_val,
        "add_missing_indicator": add_miss_ind,
        "categorical_encoder": enc_val,
        "max_onehot_categories": max_cats_val,
        "recommended_vif_drops": rec_vif_drops,
        "target_col": target_col,
        "problem_type": ptype,
    }
    return (
        payload,
        f"현재 데이터에 완전히 똑같은 행이 {dup_cnt}건 있습니다.",
        vif_alert,
        vif_fig,
        vif_table,
        vif_btn_disabled,
        rec_banner,
        preview_opts,
        default_preview,
        dim_info_ui,
        strat_note,
        kpi,
        fig,
        preview,
    )


@callback(
    Output("automl-prep-drop-cols", "value", allow_duplicate=True),
    Input("automl-btn-drop-vif", "n_clicks"),
    State("automl-clean-df-store", "data"),
    State("automl-prep-drop-cols", "value"),
    prevent_initial_call=True,
)
def apply_vif_recommended_drop(n_clicks, clean_store, cur_drops):
    if not n_clicks or not clean_store:
        return no_update
    rec_drops = clean_store.get("recommended_vif_drops") or []
    if not rec_drops:
        return no_update
    merged = list(dict.fromkeys(list(cur_drops or []) + list(rec_drops)))
    return merged


@callback(
    Output("automl-prep-scaler-guide", "children"),
    Output("automl-prep-encoder-guide", "children"),
    Output("automl-step4-scaler-preview-graph", "figure"),
    Output("automl-prep-max-cats", "disabled"),
    Input("automl-prep-scaler", "value"),
    Input("automl-prep-imputer", "value"),
    Input("automl-prep-encoder", "value"),
    Input("automl-prep-preview-col", "value"),
    Input("automl-clean-df-store", "data"),
    Input("app-theme-store", "data"),
)
def update_step4_prep_guides_and_preview(scaler_val, imputer_val, encoder_val, preview_col, clean_store, theme_data):
    theme = str(theme_data or "light")
    sc_key = str(scaler_val or "auto")
    en_key = str(encoder_val or "auto")
    sc_guide = _build_edu_guide_box(SCALER_GUIDE_META.get(sc_key, SCALER_GUIDE_META["auto"]), accent_color="#3b82f6")
    en_guide = _build_edu_guide_box(ENCODER_GUIDE_META.get(en_key, ENCODER_GUIDE_META["auto"]), accent_color="#10b981")
    max_cats_disabled = en_key not in ("onehot", "auto")

    df = _load_df_from_store(clean_store)
    if df is None or df.empty or not preview_col or preview_col not in df.columns:
        empty_fig = build_scaler_preview_figure(pd.DataFrame(), "", theme=theme)
        return sc_guide, en_guide, empty_fig, max_cats_disabled

    # 반드시 Train 분할 데이터에만 fit하여 누수 없는 미리보기 제공
    try:
        tmp_cfg = ExperimentConfig(
            target=clean_store.get("target_col", df.columns[-1]),
            problem_type=clean_store.get("problem_type", "regression"),
            split_method=clean_store.get("split_method", "random"),
            test_size=float(clean_store.get("test_size", 0.2)),
            group_col=clean_store.get("group_col"),
            time_col=clean_store.get("time_col"),
        )
        train_df, _, _ = split_train_test(df, tmp_cfg)
    except Exception:
        train_df = df

    fig = build_scaler_preview_figure(
        train_df=train_df,
        col_name=preview_col,
        scaler_name=sc_key,
        imputer_name=str(imputer_val or "median"),
        theme=theme,
    )
    return sc_guide, en_guide, fig, max_cats_disabled


def _resolve_step4_adopted_fe_specs(fe_mode, fe_candidates, fe_adopted_names):
    """5단계에서 현재 채택된 파생 변수 스펙 목록을 반환합니다."""
    m = str(fe_mode or "off").lower().strip()
    adopted_set = set(fe_adopted_names or [])
    if m == "off" or not adopted_set:
        return []
    return [sp for sp in (fe_candidates or []) if isinstance(sp, dict) and sp.get("name") in adopted_set]


@callback(
    Output("automl-prep-head-summary", "children"),
    Output("automl-prep-head-before", "children"),
    Output("automl-prep-head-after", "children"),
    Input("automl-clean-df-store", "data"),
    Input("automl-prep-head-n", "value"),
    Input("automl-fe-mode", "value"),
    Input("automl-fe-candidates-store", "data"),
    Input("automl-fe-adopted-checklist", "value"),
)
def update_step4_head_comparison(clean_store, head_n, fe_mode, fe_candidates, fe_adopted_names):
    if not clean_store or not clean_store.get("session_id"):
        empty = html.Small("먼저 데이터를 불러오고 4단계에서 목표를 정하면 전처리 전/후 비교가 표시됩니다.", className="text-muted")
        return "", empty, empty

    # 전처리 전 원본(0/1 변환 전) 데이터에서 동일 규칙으로 Train 분할하여 전/후를 1:1 대조
    before_sid = clean_store.get("before_bin_session_id") or clean_store.get("session_id")
    df_raw_clean = load_session_df(before_sid)
    if df_raw_clean is None or df_raw_clean.empty:
        df_raw_clean = _load_df_from_store(clean_store)
    if df_raw_clean is None or df_raw_clean.empty:
        empty = html.Small("전처리 비교 대상 데이터를 찾을 수 없습니다.", className="text-muted")
        return "", empty, empty

    target_col = clean_store.get("target_col")
    ptype = clean_store.get("problem_type", "regression")
    if not target_col or target_col not in df_raw_clean.columns:
        return "", html.Div(), html.Div()

    group_col = clean_store.get("group_col")
    time_col = clean_store.get("time_col")
    try:
        tmp_cfg = ExperimentConfig(
            target=target_col,
            problem_type=ptype,
            split_method=clean_store.get("split_method", "random"),
            test_size=float(clean_store.get("test_size", 0.2)),
            group_col=group_col,
            time_col=time_col,
        )
        train_df, _, _ = split_train_test(df_raw_clean, tmp_cfg)
    except Exception:
        train_df = df_raw_clean

    excl = {c for c in (target_col, group_col, time_col) if c}
    feature_cols = [c for c in train_df.columns if c not in excl]
    if not feature_cols:
        return "", html.Div(), html.Div()

    if ptype == "regression":
        y_tr = pd.to_numeric(train_df[target_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        n_cls = 1
    else:
        cats_y = sorted(train_df[target_col].astype(str).unique().tolist())
        ymap = {v: i for i, v in enumerate(cats_y)}
        y_tr = np.array([ymap.get(str(v), 0) for v in train_df[target_col]], dtype=int)
        n_cls = max(2, len(cats_y))

    fe_specs = _resolve_step4_adopted_fe_specs(fe_mode, fe_candidates, fe_adopted_names)
    pcfg = {
        "numeric_scaler": clean_store.get("numeric_scaler", "auto"),
        "numeric_imputer": clean_store.get("numeric_imputer", "median"),
        "add_missing_indicator": bool(clean_store.get("add_missing_indicator", False)),
        "binary_str_to_num_cols": list(clean_store.get("binary_str_to_num_cols") or []),
        "skip_binary_scaling": bool(clean_store.get("skip_binary_scaling", False)),
        "categorical_encoder": clean_store.get("categorical_encoder", "auto"),
        "max_categories": int(clean_store.get("max_onehot_categories", 32) or 32),
        "engineered_features": fe_specs,
        "random_seed": 42,
    }
    cmp_res = build_preprocessing_head_comparison(
        train_df=train_df,
        feature_cols=feature_cols,
        y_train=y_tr,
        preprocess_cfg=pcfg,
        problem_type=ptype,
        n_classes=n_cls,
        n_rows=int(head_n or 5),
    )
    b_df = cmp_res["before_df"]
    a_df = cmp_res["after_df"]
    s_info = cmp_res["summary"]

    # 열이 매우 많을 때(예: One-Hot 50열 이상) 화면 과부하 방지를 위해 최대 35열 표시 + 안내
    max_show_cols = 35
    a_note = None
    if a_df.shape[1] > max_show_cols:
        a_note = html.Small(
            f"ℹ️ 변환 후 전체 {a_df.shape[1]}개 열 중 앞 {max_show_cols}개 열을 표시 중입니다 (가로 스크롤 가능).",
            className="text-muted d-block mb-1",
        )
        a_df_disp = a_df.iloc[:, :max_show_cols]
    else:
        a_df_disp = a_df

    sum_txt = (
        f"열: {s_info.get('before_cols', 0)} → {s_info.get('after_cols', 0)} | "
        f"결측: {s_info.get('before_missing', 0)} → {s_info.get('after_missing', 0)}건"
    )
    summary_badge = dbc.Badge(sum_txt, color="primary", className="px-2 py-1")
    before_ui = make_datatable(b_df, page_size=int(head_n or 5))
    after_ui = html.Div([a_note, make_datatable(a_df_disp, page_size=int(head_n or 5))]) if a_note else make_datatable(a_df_disp, page_size=int(head_n or 5))
    return summary_badge, before_ui, after_ui


@callback(
    Output("automl-pre-linreg-store", "data"),
    Output("automl-pre-linreg-status", "children"),
    Output("automl-btn-run-pre-linreg", "disabled"),
    Output("automl-pre-linreg-controls", "style"),
    Input("automl-btn-run-pre-linreg", "n_clicks"),
    Input("automl-clean-df-store", "data"),
    Input("automl-diag-store", "data"),
    State("automl-fe-mode", "value"),
    State("automl-fe-candidates-store", "data"),
    State("automl-fe-adopted-checklist", "value"),
)
def compute_step4_pre_linear_regression(
    _n_clicks, clean_store, diag, fe_mode, fe_candidates, fe_adopted_names
):
    hide, show = {"display": "none"}, {"display": "flex"}
    trig = ctx.triggered_id

    if not diag or not diag.get("target_col"):
        return None, html.Small("먼저 4단계에서 회귀 목표(Y)를 설정해 주세요.", className="text-muted"), True, hide

    ptype = str(diag.get("problem_type", "regression")).lower().strip()
    if ptype != "regression":
        msg = dbc.Alert(
            "ℹ️ 사전 LinearRegression(회귀 계수 coef) 탐색은 연속형 수치 예측(회귀) 문제 전용입니다. 현재 분류 문제이므로 6단계로 바로 진행하세요.",
            color="secondary",
            className="py-1 mb-0 small",
        )
        return None, msg, True, hide

    if not clean_store or not clean_store.get("session_id"):
        return None, html.Small("데이터 정리가 완료되면 버튼을 눌러 사전 LinearRegression을 실행할 수 있습니다.", className="text-muted"), True, hide

    if trig != "automl-btn-run-pre-linreg":
        msg = html.Small(
            "💡 전처리·분할 설정이 준비되었습니다. 위 '📈 사전 LinearRegression 실행' 버튼을 누르면 독립 변수별 회귀 계수(coef)와 기준선 성능을 확인할 수 있습니다.",
            className="text-muted",
        )
        return None, msg, False, hide

    before_sid = clean_store.get("before_bin_session_id") or clean_store.get("session_id")
    df_base = load_session_df(before_sid)
    if df_base is None or df_base.empty:
        df_base = _load_df_from_store(clean_store)
    if df_base is None or df_base.empty:
        return None, dbc.Alert("❌ 전처리 데이터를 불러오지 못했습니다.", color="danger", className="py-1 mb-0 small"), False, hide

    target_col = clean_store["target_col"]
    group_col = clean_store.get("group_col")
    time_col = clean_store.get("time_col")
    try:
        tmp_cfg = ExperimentConfig(
            target=target_col,
            problem_type="regression",
            split_method=clean_store.get("split_method", "random"),
            test_size=float(clean_store.get("test_size", 0.2)),
            group_col=group_col,
            time_col=time_col,
        )
        train_df, test_df, _ = split_train_test(df_base, tmp_cfg)
    except Exception:
        train_df, test_df = df_base, pd.DataFrame()

    excl = {c for c in (target_col, group_col, time_col) if c}
    feature_cols = [c for c in train_df.columns if c not in excl]
    fe_specs = _resolve_step4_adopted_fe_specs(fe_mode, fe_candidates, fe_adopted_names)
    pcfg = {
        "numeric_scaler": clean_store.get("numeric_scaler", "auto"),
        "numeric_imputer": clean_store.get("numeric_imputer", "median"),
        "add_missing_indicator": bool(clean_store.get("add_missing_indicator", False)),
        "binary_str_to_num_cols": list(clean_store.get("binary_str_to_num_cols") or []),
        "skip_binary_scaling": bool(clean_store.get("skip_binary_scaling", False)),
        "categorical_encoder": clean_store.get("categorical_encoder", "auto"),
        "max_categories": int(clean_store.get("max_onehot_categories", 32) or 32),
        "engineered_features": fe_specs,
        "random_seed": 42,
    }
    try:
        reg_res = run_pre_training_linear_regression(
            train_df=train_df,
            test_df=test_df,
            target_col=target_col,
            feature_cols=feature_cols,
            preprocess_cfg=pcfg,
        )
    except Exception as exc:
        return None, dbc.Alert(f"❌ 사전 LinearRegression 실행 오류: {exc}", color="danger", className="py-1 mb-0 small"), False, hide

    non_sig_cnt = len(reg_res.get("non_significant_features") or [])
    sm_badge = "statsmodels OLS 검정 포함" if reg_res.get("sm_available") else "OLS 근사 검정"
    notes = [
        html.Div(
            f"✅ 사전 LinearRegression & 유의성 검정 완료! ({sm_badge} · Train {reg_res['n_train']:,}행 · Test {reg_res['n_test']:,}행 · "
            f"유효 회귀 변수 {reg_res['n_features']}개 · 절편 = {reg_res['intercept']:+.4f} · p>0.05 비유의 변수 {non_sig_cnt}개)",
            className="fw-bold small",
        )
    ]
    if reg_res.get("dropped_ref_cols"):
        notes.append(
            html.Div(
                f"• One-Hot 더미 변수 함정(완전 다중공선성) 방지를 위해 참조 범주 {len(reg_res['dropped_ref_cols'])}개({', '.join(reg_res['dropped_ref_cols'][:4])})를 기준선으로 제외했습니다.",
                className="small mt-1",
            )
        )
    if reg_res.get("collinearity_warning"):
        notes.append(
            html.Div(
                "⚠️ 다중공선성 또는 특이행렬이 감지되어 일부 회귀 계수(coef)와 p-value가 불안정할 수 있습니다. 위 ① VIF 중복 변수를 제외하거나 6단계에서 규제 모델(Ridge)·트리 모델과 비교해 보세요.",
                className="small text-danger fw-semibold mt-1",
            )
        )
    alert_color = "warning" if reg_res.get("collinearity_warning") else "success"
    return reg_res, dbc.Alert(notes, color=alert_color, className="py-2 mb-0"), False, show


@callback(
    Output("automl-pre-linreg-kpi", "children"),
    Output("automl-pre-linreg-result-wrap", "style"),
    Output("automl-pre-linreg-nonsig-wrap", "style"),
    Output("automl-pre-linreg-nonsig-alert", "children"),
    Output("automl-btn-drop-nonsig", "disabled"),
    Output("automl-pre-linreg-graph", "figure"),
    Output("automl-pre-linreg-seq-graph", "figure"),
    Output("automl-pre-linreg-sm-report", "children"),
    Output("automl-pre-linreg-table", "children"),
    Output("automl-pre-linreg-seq-table", "children"),
    Output("automl-pre-linreg-sm-summary", "children"),
    Input("automl-pre-linreg-store", "data"),
    Input("automl-pre-linreg-coef-mode", "value"),
    Input("automl-pre-linreg-sort", "value"),
    Input("automl-pre-linreg-topn", "value"),
    Input("automl-pre-linreg-seq-split", "value"),
    Input("automl-pre-linreg-seq-style", "value"),
    Input("automl-pre-linreg-seq-sort", "value"),
    Input("app-theme-store", "data"),
)
def render_step4_pre_linear_regression_view(reg_res, coef_mode, sort_order, top_n, seq_split, seq_style, seq_sort, theme_data):
    hide, show = {"display": "none"}, {"display": "block"}
    theme = str(theme_data or "light")
    if not reg_res or not reg_res.get("coef_rows"):
        empty_coef = build_pre_linear_coef_figure({}, theme=theme)
        empty_seq = build_sequence_actual_vs_pred_figure([], [], theme=theme)
        return html.Div(), hide, hide, html.Div(), True, empty_coef, empty_seq, html.Div(), html.Div(), html.Div(), ""

    # 1) 핵심 KPI 카드 (Train/Test 기준선 및 절편·비유의 요약)
    te_r2_txt = f"{reg_res['test_r2']:.4f}" if reg_res.get("test_r2") is not None else "-"
    te_rmse_txt = f"{reg_res['test_rmse']:.4f}" if reg_res.get("test_rmse") is not None else "-"
    tr_mape_txt = f"{reg_res.get('train_mape', 0.0):.2f}%" if reg_res.get("train_mape") is not None else "-"
    non_sig_feats = list(reg_res.get("non_significant_features") or [])
    non_sig_drops = list(reg_res.get("non_significant_drop_cols") or [])
    partial_cats = list(reg_res.get("partial_non_sig_cat_cols") or [])

    kpi_ui = dbc.Row(
        className="g-2",
        children=[
            dbc.Col(md=3, children=kpi_box("Train R² (수정 R²)", f"{reg_res['train_r2']:.4f}", f"Adj R² = {reg_res['train_adj_r2']:.4f}")),
            dbc.Col(md=3, children=kpi_box("Train RMSE / MAE", f"{reg_res['train_rmse']:.4f}", f"MAE = {reg_res['train_mae']:.4f} · MAPE {tr_mape_txt}")),
            dbc.Col(md=3, children=kpi_box("Test R² (기준선)", te_r2_txt, f"Test RMSE = {te_rmse_txt}")),
            dbc.Col(md=3, children=kpi_box("절편 / 비유의 변수", f"{reg_res['intercept']:+.4f}", f"전체 {reg_res['n_features']}개 중 p>0.05: {len(non_sig_feats)}개")),
        ],
    )

    # 2) p-value > 0.05 비유의 독립 변수 강조 경고 및 제거 추천 영역
    if non_sig_feats:
        preview_feats = ", ".join(non_sig_feats[:10]) + (f" 외 {len(non_sig_feats) - 10}개" if len(non_sig_feats) > 10 else "")
        alert_items = [
            html.Div(
                f"🚨 통계적으로 유의하지 않은 독립 변수 (p-value > 0.05) {len(non_sig_feats)}개 발견 — 제거를 추천합니다!",
                className="fw-bold small",
            ),
            html.Div(
                f"• p > 0.05 변수: {preview_feats}",
                className="small mt-1",
            ),
        ]
        if non_sig_drops:
            drop_preview = ", ".join(non_sig_drops[:10]) + (f" 외 {len(non_sig_drops) - 10}개" if len(non_sig_drops) > 10 else "")
            alert_items.append(
                html.Div(
                    f"• 🧹 원본 열 기준 제거 추천 ({len(non_sig_drops)}개): {drop_preview} — 오른쪽 버튼을 누르면 5단계 제외 목록에 바로 추가됩니다.",
                    className="small fw-semibold mt-1",
                )
            )
        if partial_cats:
            alert_items.append(
                html.Div(
                    f"• ℹ️ 일부 범주(더미)만 p > 0.05인 범주형 원본 열({', '.join(partial_cats[:5])})은 유의한 범주 정보를 보존하기 위해 자동 제외에서 보류했습니다.",
                    className="small text-muted mt-1",
                )
            )
        nonsig_alert = dbc.Alert(alert_items, color="danger", className="py-2 mb-0")
        drop_btn_disabled = len(non_sig_drops) == 0
    else:
        nonsig_alert = dbc.Alert(
            "✅ 모든 독립 변수가 유의수준 α = 0.05에서 통계적으로 유의합니다 (p ≤ 0.05). 제거가 필요한 비유의 변수가 없습니다.",
            color="success",
            className="py-2 mb-0 small fw-semibold",
        )
        drop_btn_disabled = True

    # 3) 회귀 계수(coef) 그래프 (내림차순 / 오름차순 / 원본 순서 / 절댓값 크기순)
    order = str(sort_order or "desc").lower().strip()
    top_n_val = int(top_n) if top_n is not None else 25
    fig_coef = build_pre_linear_coef_figure(
        reg_res,
        mode=str(coef_mode or "preprocessed"),
        sort_order=order,
        top_n=top_n_val,
        theme=theme,
    )

    # 4) Train(또는 Test) 순서별 실제값 vs 선형회귀 예측값 비교 그래프 및 앞 30건 비교표
    use_test_seq = (str(seq_split or "train").lower().strip() == "test") and bool(reg_res.get("test_actual"))
    y_act = reg_res.get("test_actual") if use_test_seq else reg_res.get("train_actual")
    y_prd = reg_res.get("test_pred") if use_test_seq else reg_res.get("train_pred")
    ds_lbl = "Test Data" if use_test_seq else "Train Data"
    target_name = str(reg_res.get("target_col") or "결과값")

    seq_sort_key = str(seq_sort or "asc").lower().strip()
    fig_seq = build_sequence_actual_vs_pred_figure(
        y_true=y_act or [],
        y_pred=y_prd or [],
        target_name=target_name,
        dataset_label=ds_lbl,
        model_label="LinearRegression (OLS)",
        theme=theme,
        chart_style=str(seq_style or "scatter"),
        sort_by=seq_sort_key,
    )

    seq_rows = []
    if y_act and y_prd:
        n_all = min(len(y_act), len(y_prd))
        pairs = [(i + 1, float(y_act[i]), float(y_prd[i])) for i in range(n_all)]
        if seq_sort_key == "asc":
            pairs.sort(key=lambda t: t[1])
        elif seq_sort_key == "desc":
            pairs.sort(key=lambda t: -t[1])
        for rank_i, (orig_i, av, pv) in enumerate(pairs[:30], start=1):
            err = av - pv
            abs_err = abs(err)
            err_pct = (abs_err / max(abs(av), 1e-8)) * 100.0
            seq_rows.append({
                "정렬 순번": rank_i,
                "원본 순서": orig_i,
                f"실제값 ({target_name})": round(av, 4),
                "선형회귀 예측값": round(pv, 4),
                "오차 (실제-예측)": round(err, 4),
                "절대오차": round(abs_err, 4),
                "상대오차 (%)": f"{err_pct:.2f}%",
            })
    seq_tbl_ui = make_datatable(pd.DataFrame(seq_rows), page_size=10) if seq_rows else html.Small("비교 데이터가 없습니다.", className="text-muted")

    # 5) statsmodels OLS 사전 유의성 검정 & Train 실제값 vs 예측값 비교 리포트
    f_stat = reg_res.get("sm_f_stat")
    f_pval = reg_res.get("sm_f_pvalue")
    aic_v = reg_res.get("sm_aic")
    bic_v = reg_res.get("sm_bic")
    dw_v = reg_res.get("sm_durbin_watson")
    jb_v = reg_res.get("sm_jb_stat")
    jb_p = reg_res.get("sm_jb_pvalue")
    cond_v = reg_res.get("sm_cond_no")

    if f_pval is not None:
        f_interp = "✅ 회귀식 전체 유의 (p < 0.05)" if f_pval < 0.05 else "⚠️ 회귀식 전체 비유의 (p ≥ 0.05)"
        f_sub = f"Prob(F) = {f_pval:.3e} · {f_interp}"
    else:
        f_sub = "자유도 부족 또는 미산출"

    if dw_v is None:
        dw_sub = "미산출"
    elif 1.5 <= dw_v <= 2.5:
        dw_sub = "✅ 잔차 자기상관 양호 (1.5~2.5)"
    elif dw_v < 1.5:
        dw_sub = "⚠️ 양(+)의 자기상관 의심 (시계열 분할 검토)"
    else:
        dw_sub = "⚠️ 음(-)의 자기상관 의심"

    if jb_p is None:
        jb_sub = "미산출"
    elif jb_p >= 0.05:
        jb_sub = f"p={jb_p:.4f} (✅ 잔차 정규성 양호)"
    else:
        jb_sub = f"p={jb_p:.3e} (⚠️ 잔차 비정규·이상치 가능)"

    if cond_v is None:
        cond_txt = "-"
    elif cond_v >= 1e6:
        cond_txt = f"{cond_v:.2e} (🚨 강한 다중공선성)"
    elif cond_v > 1000:
        cond_txt = f"{cond_v:,.1f} (🚨 강한 다중공선성)"
    elif cond_v > 30:
        cond_txt = f"{cond_v:,.1f} (⚠️ 다중공선성 주의)"
    else:
        cond_txt = f"{cond_v:,.1f} (✅ 안정적)"

    tr_act_arr = np.asarray(reg_res.get("train_actual") or [], dtype=float)
    tr_prd_arr = np.asarray(reg_res.get("train_pred") or [], dtype=float)
    tr_mean_cmp = ""
    if tr_act_arr.size > 0 and tr_prd_arr.size == tr_act_arr.size:
        tr_max_err = float(np.max(np.abs(tr_act_arr - tr_prd_arr)))
        tr_mean_cmp = (
            f"Train 실제값 평균 {float(np.mean(tr_act_arr)):.4f} vs 선형회귀 예측 평균 {float(np.mean(tr_prd_arr)):.4f} | "
            f"설명력 R² = {reg_res['train_r2']:.4f} (수정 R² = {reg_res['train_adj_r2']:.4f}) | "
            f"평균 오차 RMSE = {reg_res['train_rmse']:.4f}, MAE = {reg_res['train_mae']:.4f}, 최대 절대오차 = {tr_max_err:.4f}"
        )

    sm_report_ui = html.Div(
        className="p-2 rounded border",
        style={"backgroundColor": "var(--app-surface-sub, rgba(148,163,184,0.08))"},
        children=[
            html.H6(
                f"🔬 statsmodels OLS 사전 유의성 검정 & Train 실제값 vs 선형회귀 비교 리포트 ({'statsmodels.api OLS' if reg_res.get('sm_available') else 'scipy OLS 폴백'})",
                className="fw-bold small mb-2",
            ),
            dbc.Row(
                className="g-2 mb-2",
                children=[
                    dbc.Col(md=3, children=kpi_box("전체 모형 F-통계량", f"{f_stat:.3f}" if f_stat is not None else "-", f_sub)),
                    dbc.Col(md=3, children=kpi_box("AIC / BIC (적합도)", f"{aic_v:.1f}" if aic_v is not None else "-", f"BIC = {bic_v:.1f}" if bic_v is not None else "모형 복잡도 패널티")),
                    dbc.Col(md=3, children=kpi_box("Durbin-Watson", f"{dw_v:.3f}" if dw_v is not None else "-", dw_sub)),
                    dbc.Col(md=3, children=kpi_box("Jarque-Bera / 조건수", f"{jb_v:.2f}" if jb_v is not None else "-", f"{jb_sub} | Cond: {cond_txt}")),
                ],
            ),
            html.Div(
                f"📊 Train 실제값 vs 선형회귀 요약: {tr_mean_cmp}",
                className="small text-muted",
            ) if tr_mean_cmp else html.Div(),
        ],
    )

    # 6) 독립 변수별 회귀 계수 & p-value 유의성 검정 상세표 (그래프 정렬 방식과 동기화 + p > 0.05 행 강조!)
    val_key = "std_coef" if coef_mode == "standardized" else "coef"
    abs_key = "abs_std_coef" if coef_mode == "standardized" else "abs_coef"
    if order == "org":
        ranked = sorted(reg_res["coef_rows"], key=lambda r: int(r.get("orig_idx", 0)))
        sort_lbl = "원본 순서(org)"
    elif order == "asc":
        ranked = sorted(reg_res["coef_rows"], key=lambda r: float(r.get(val_key, 0.0)))
        sort_lbl = "오름차순"
    elif order == "abs":
        ranked = sorted(reg_res["coef_rows"], key=lambda r: abs(float(r.get(abs_key, 0.0))), reverse=True)
        sort_lbl = "영향력 크기순(|값|)"
    else:
        ranked = sorted(reg_res["coef_rows"], key=lambda r: float(r.get(val_key, 0.0)), reverse=True)
        sort_lbl = "내림차순"

    tbl_rows = []
    for idx, r in enumerate(ranked, start=1):
        ci_lo = r.get("ci_low")
        ci_hi = r.get("ci_high")
        ci_txt = f"[{float(ci_lo):+.4f}, {float(ci_hi):+.4f}]" if (ci_lo is not None and ci_hi is not None) else "-"
        tbl_rows.append({
            "idx": idx,
            "feature": r["feature"],
            "coef": f"{float(r['coef']):+.5f}",
            "std_coef": f"{float(r['std_coef']):+.5f}",
            "std_err": "-" if r.get("std_err") is None else f"{float(r['std_err']):.5f}",
            "t_stat": "-" if r.get("t_stat") is None else f"{float(r['t_stat']):+.3f}",
            "p_value": "-" if r.get("p_value") is None else f"{float(r['p_value']):.5f}",
            "ci_95": ci_txt,
            "significance": r.get("significance", "-"),
            "recommendation": r.get("recommendation", "-"),
        })

    tbl_cols = [
        {"name": "순번", "id": "idx"},
        {"name": "독립 변수", "id": "feature"},
        {"name": "회귀 계수 (coef)", "id": "coef"},
        {"name": "표준화 계수 (Beta)", "id": "std_coef"},
        {"name": "표준오차 (SE)", "id": "std_err"},
        {"name": "t-통계량", "id": "t_stat"},
        {"name": "p-value", "id": "p_value"},
        {"name": "95% 신뢰구간", "id": "ci_95"},
        {"name": "통계적 유의성", "id": "significance"},
        {"name": "권장 조치", "id": "recommendation"},
    ]

    # p > 0.05 비유의 행을 붉은 강조 배경·글씨로 눈에 띄게 하이라이트 (ASCII 컬럼 ID 사용으로 filter_query 파싱 100% 보장)
    is_dark = (theme == "dark")
    cond_styles = [
        {
            "if": {"filter_query": '{recommendation} contains "제거 추천"'},
            "backgroundColor": "rgba(239, 68, 68, 0.24)" if is_dark else "rgba(239, 68, 68, 0.13)",
            "color": "#fca5a5" if is_dark else "#991b1b",
            "fontWeight": "700",
        },
        {
            "if": {"filter_query": '{recommendation} contains "제거 추천"', "column_id": ["p_value", "recommendation"]},
            "backgroundColor": "rgba(220, 38, 38, 0.36)" if is_dark else "rgba(239, 68, 68, 0.22)",
            "color": "#fecaca" if is_dark else "#7f1d1d",
            "fontWeight": "800",
        },
    ]
    tbl_ui = html.Div([
        html.H6(
            f"📋 독립 변수별 회귀 계수(coef) & OLS p-value 유의성 상세표 (전체 {len(tbl_rows)}개 · {sort_lbl} · 절편 = {reg_res['intercept']:+.5f} · 빨간 강조 = p > 0.05 제거 추천)",
            className="fw-bold small mb-2",
        ),
        make_datatable(
            pd.DataFrame(tbl_rows),
            page_size=12,
            style_data_conditional=cond_styles,
            columns_spec=tbl_cols,
        ),
    ])

    sm_summary_txt = str(reg_res.get("sm_summary_text") or "statsmodels OLS summary()를 생성할 수 없습니다.")
    return (
        kpi_ui,
        show,
        show,
        nonsig_alert,
        drop_btn_disabled,
        fig_coef,
        fig_seq,
        sm_report_ui,
        tbl_ui,
        seq_tbl_ui,
        sm_summary_txt,
    )


clientside_callback(
    """
    function(wrapStyle, fig1, fig2) {
        if (!wrapStyle || wrapStyle.display === 'none') {
            return 'automl-pre-linreg-hidden';
        }
        function resizePreGraphs() {
            if (!window.Plotly || !window.Plotly.Plots) return;
            ['automl-pre-linreg-graph', 'automl-pre-linreg-seq-graph'].forEach(function(gid) {
                var root = document.getElementById(gid);
                if (!root) return;
                var gd = root.querySelector('.js-plotly-plot');
                if (gd && gd.offsetWidth > 0) {
                    try { window.Plotly.Plots.resize(gd); } catch (e) {}
                }
            });
        }
        setTimeout(resizePreGraphs, 90);
        setTimeout(resizePreGraphs, 260);
        return 'automl-pre-linreg-visible';
    }
    """,
    Output("automl-pre-linreg-result-wrap", "className"),
    Input("automl-pre-linreg-result-wrap", "style"),
    Input("automl-pre-linreg-graph", "figure"),
    Input("automl-pre-linreg-seq-graph", "figure"),
)


@callback(
    Output("automl-prep-drop-cols", "value", allow_duplicate=True),
    Input("automl-btn-drop-nonsig", "n_clicks"),
    State("automl-pre-linreg-store", "data"),
    State("automl-prep-drop-cols", "value"),
    prevent_initial_call=True,
)
def apply_nonsig_recommended_drop(n_clicks, reg_res, cur_drops):
    """p-value > 0.05 비유의 독립 변수(안전한 원본 열 기준)를 5단계 제외 목록에 원클릭 추가합니다."""
    if not n_clicks or not reg_res:
        return no_update
    rec_drops = list(reg_res.get("non_significant_drop_cols") or [])
    if not rec_drops:
        return no_update
    merged = list(dict.fromkeys(list(cur_drops or []) + rec_drops))
    return merged


@callback(
    Output("automl-meta-col-table", "data"),
    Output("automl-meta-draft-msg", "children"),
    Input("automl-raw-df-store", "data"),
    Input("automl-btn-draft-meta", "n_clicks"),
    State("automl-meta-dataset-desc", "value"),
    State("automl-meta-draft-mode", "value"),
    State("automl-meta-draft-key", "value"),
)
def sync_step1_meta_table(raw_store, _n_draft, ds_desc, draft_mode, draft_key):
    df = _load_df_from_store(raw_store)
    if df is None or df.empty:
        return [], ""

    trig = ctx.triggered_id
    if trig == "automl-btn-draft-meta":
        res = draft_column_descriptions_with_ai(
            df=df,
            dataset_description=str(ds_desc or ""),
            llm_mode=str(draft_mode or "off"),
            api_key_override=str(draft_key or ""),
        )
        dmap = res.get("descriptions") or {}
        rows = [
            {
                "column": str(c),
                "dtype": str(df[c].dtype),
                "desc": str((dmap.get(str(c)) or {}).get("desc", "")),
                "unit": str((dmap.get(str(c)) or {}).get("unit", "")),
            }
            for c in df.columns
        ]
        msg_cls = "text-success fw-semibold" if res.get("used_ai") else "text-info fw-semibold"
        return rows, html.Span(res.get("message", ""), className=msg_cls)

    rows = [{"column": str(c), "dtype": str(df[c].dtype), "desc": "", "unit": ""} for c in df.columns]
    return rows, ""


@callback(
    Output("automl-domain-meta-store", "data"),
    Input("automl-meta-dataset-desc", "value"),
    Input("automl-meta-col-table", "data"),
)
def store_step1_domain_meta(ds_desc, table_rows):
    col_map: Dict[str, Dict[str, str]] = {}
    for row in (table_rows or []):
        if not isinstance(row, dict):
            continue
        col = str(row.get("column") or "").strip()
        desc = str(row.get("desc") or "").strip()
        unit = str(row.get("unit") or "").strip()
        if col and (desc or unit):
            col_map[col] = {"desc": desc, "unit": unit}
    return {
        "dataset_description": str(ds_desc or "").strip(),
        "column_descriptions": col_map,
    }


@callback(
    Output("automl-btn-run-fe", "disabled"),
    Output("automl-fe-ai-box", "style"),
    Output("automl-fe-rule-box", "style"),
    Output("automl-fe-llm-url-wrap", "style"),
    Output("automl-fe-llm-apikey", "placeholder"),
    Output("automl-fe-llm-model", "placeholder"),
    Input("automl-fe-mode", "value"),
    Input("automl-fe-llm-engine", "value"),
)
def toggle_step4_fe_controls(fe_mode, llm_engine):
    m = str(fe_mode or "off").lower().strip()
    eng = str(llm_engine or "gemini").lower().strip()
    show, hide = {"display": "block"}, {"display": "none"}
    key_ph = {
        "gemini": "비워두면 GEMINI_API_KEY 자동 사용",
        "internal": "비워두면 llm_config.json의 사내 키 사용",
        "antigravity": "Antigravity는 GEMINI_API_KEY 환경변수 사용 (입력 불필요)",
    }.get(eng, "")
    model_ph = {
        "gemini": "기본값: gemini-2.5-flash",
        "internal": "기본값: llm_config.json 사내 모델",
        "antigravity": "비우면 SDK 자동 선택",
    }.get(eng, "")
    return (
        m == "off",
        show if m == "ai" else hide,
        hide if m == "off" else show,
        show if (m == "ai" and eng == "internal") else hide,
        key_ph,
        model_ph,
    )


def _prepare_fe_train_frame(raw_store, clean_store, diag):
    """
    피처 엔지니어링 후보 생성·AI 프롬프트·CV 검증에 공통으로 쓰는 Train 분할 데이터를 준비합니다.
    (Test 누수 0% · 그룹/시간 열 제외) 반환: (train_for_fe, target_col, ptype, 오류메시지)
    """
    if not diag or not diag.get("target_col"):
        return None, None, None, "⚠️ 먼저 4단계에서 예측 목표(Y)를 설정해 주세요."
    df = _load_df_from_store(clean_store)
    if df is None or df.empty:
        df = _load_df_from_store(raw_store)
    if df is None or df.empty:
        return None, None, None, "⚠️ 먼저 1단계에서 데이터를 불러와 주세요."
    target_col = diag["target_col"]
    ptype = diag.get("problem_type", "regression")
    cs = clean_store or {}
    try:
        tmp_cfg = ExperimentConfig(
            target=target_col,
            problem_type=ptype,
            split_method=cs.get("split_method", "stratified" if ptype != "regression" else "random"),
            test_size=float(cs.get("test_size", 0.2)),
            group_col=cs.get("group_col"),
            time_col=cs.get("time_col"),
        )
        train_df, _, _ = split_train_test(df, tmp_cfg)
    except Exception:
        train_df = df
    excl = {c for c in (cs.get("group_col"), cs.get("time_col")) if c and c in train_df.columns and c != target_col}
    train_for_fe = train_df.drop(columns=list(excl)) if excl else train_df
    return train_for_fe, target_col, ptype, None


@callback(
    Output("automl-fe-prompt-preview", "children"),
    Input("automl-btn-fe-preview", "n_clicks"),
    State("automl-raw-df-store", "data"),
    State("automl-clean-df-store", "data"),
    State("automl-diag-store", "data"),
    State("automl-domain-meta-store", "data"),
    prevent_initial_call=True,
)
def preview_step4_ai_fe_prompt(_n, raw_store, clean_store, diag, domain_meta):
    train_for_fe, target_col, ptype, err = _prepare_fe_train_frame(raw_store, clean_store, diag)
    if err:
        return dbc.Alert(err, color="warning", className="py-1 mb-0 small")
    dmeta = domain_meta or {}
    prompt_txt = build_ai_fe_prompt(
        train_for_fe,
        target_col,
        ptype,
        dataset_description=str(dmeta.get("dataset_description") or ""),
        column_descriptions=dmeta.get("column_descriptions") or {},
    )
    return html.Details(
        open=True,
        children=[
            html.Summary(
                f"📨 AI 전송 내용 ({len(prompt_txt):,}자 · 원본 데이터 행 0건 · 컬럼 요약/집계 통계만 포함)",
                className="small fw-bold",
                style={"cursor": "pointer"},
            ),
            html.Pre(
                prompt_txt,
                className="small p-2 rounded border mt-1 mb-0",
                style={"maxHeight": "280px", "overflowY": "auto", "whiteSpace": "pre-wrap"},
            ),
        ],
    )


@callback(
    Output("automl-fe-candidates-store", "data"),
    Output("automl-fe-status-msg", "children"),
    Output("automl-fe-adopt-wrap", "style"),
    Output("automl-fe-adopted-checklist", "options"),
    Output("automl-fe-adopted-checklist", "value"),
    Output("automl-fe-eval-table", "children"),
    Input("automl-btn-run-fe", "n_clicks"),
    Input("automl-btn-clear-fe", "n_clicks"),
    Input("automl-fe-mode", "value"),
    Input("automl-raw-df-store", "data"),
    State("automl-clean-df-store", "data"),
    State("automl-diag-store", "data"),
    State("automl-domain-meta-store", "data"),
    State("automl-fe-llm-engine", "value"),
    State("automl-fe-llm-apikey", "value"),
    State("automl-fe-llm-model", "value"),
    State("automl-fe-llm-url", "value"),
    State("automl-fe-ai-merge", "value"),
    State("automl-fe-rule-kinds", "value"),
    State("automl-fe-max-cands", "value"),
    prevent_initial_call=True,
)
def run_step4_feature_engineering(
    _n_run, _n_clear, fe_mode, raw_store, clean_store, diag, domain_meta,
    llm_engine, llm_key, llm_model, llm_url, ai_merge, rule_kinds, max_cands,
):
    trig = ctx.triggered_id
    hide = {"display": "none"}
    m = str(fe_mode or "off").lower().strip()

    if trig in ("automl-btn-clear-fe", "automl-raw-df-store") or m == "off":
        msg = (
            dbc.Alert("ℹ️ 파생 변수 선택이 해제되었습니다. 원본 변수만으로 학습합니다.", color="secondary", className="py-1 mb-0 small")
            if trig == "automl-btn-clear-fe"
            else html.Div()
        )
        return [], msg, hide, [], [], html.Div()

    if trig != "automl-btn-run-fe":
        return no_update, no_update, no_update, no_update, no_update, no_update

    train_for_fe, target_col, ptype, err = _prepare_fe_train_frame(raw_store, clean_store, diag)
    if err:
        return [], dbc.Alert(err, color="warning", className="py-1 mb-0 small"), hide, [], [], html.Div()

    kinds = list(rule_kinds or [])
    max_n = int(max_cands or 10)
    dmeta = domain_meta or {}
    ds_desc = str(dmeta.get("dataset_description") or "")
    col_descs = dmeta.get("column_descriptions") or {}
    mode_badge = None

    if m == "ai":
        eng = str(llm_engine or "gemini")
        ai_res = generate_ai_fe_candidates(
            df=train_for_fe,
            target_col=target_col,
            problem_type=ptype,
            dataset_description=ds_desc,
            column_descriptions=col_descs,
            llm_mode=eng,
            api_key_override=str(llm_key or ""),
            gemini_model_override=str(llm_model or "") if eng in ("gemini", "antigravity") else "",
            internal_url_override=str(llm_url or "") if eng == "internal" else "",
            internal_model_override=str(llm_model or "") if eng == "internal" else "",
            max_candidates=min(10, max_n),
            merge_rule_candidates=("merge" in (ai_merge or [])),
            rule_kinds=kinds,
            rule_max_candidates=max_n,
        )
        cands = ai_res["candidates"]
        head_note = ai_res["message"]
        head_color = "warning" if ai_res["fallback_used"] else "info"
        if ai_res["fallback_used"]:
            mode_badge = dbc.Badge("📐 일반 규칙 폴백 적용", color="warning", text_color="dark", className="me-1")
        else:
            mode_badge = dbc.Badge(f"🤖 AI {ai_res.get('ai_count', 0)}개 + 📐 규칙 {ai_res.get('rule_count', 0)}개", color="primary", className="me-1")
    else:
        if not kinds:
            return [], dbc.Alert("⚠️ 생성할 파생 변수 종류를 1개 이상 선택해 주세요.", color="warning", className="py-1 mb-0 small"), hide, [], [], html.Div()
        cands = generate_rule_based_candidates(
            df=train_for_fe,
            target_col=target_col,
            problem_type=ptype,
            column_descriptions=col_descs,
            max_candidates=max_n,
            kinds=kinds,
        )
        head_note = f"📐 오프라인 통계·규칙 기반으로 안전 파생 변수 후보 {len(cands)}개를 생성했습니다. (API 연결 불필요)"
        head_color = "info"
        mode_badge = dbc.Badge("📐 일반 규칙 기반 (오프라인)", color="info", text_color="dark", className="me-1")

    if not cands:
        return [], dbc.Alert("ℹ️ 현재 데이터에서 추가로 생성할 유효 파생 변수 후보가 없습니다. 원본 변수만으로 진행하세요.", color="secondary", className="py-1 mb-0 small"), hide, [], [], html.Div()

    ev = evaluate_fe_candidates_cv(train_for_fe, target_col=target_col, problem_type=ptype, candidates=cands)
    evaluated = ev["evaluated"]
    rec_names = ev["recommended_names"]
    base_sc = ev.get("baseline_score")
    comb_sc = ev.get("combined_score")
    comb_d = ev.get("combined_delta", 0.0) or 0.0
    m_lbl = ev.get("metric_label", "CV 점수")

    chk_opts = []
    tbl_rows = []
    for r in evaluated:
        delta = float(r.get("cv_delta", 0.0))
        if r.get("recommended"):
            tag = "✅ 추천 채택(조합 개선)"
        elif r.get("improved"):
            tag = "🔹 개별 개선(중복 보류)"
        else:
            tag = "➖ 보류(미개선)"
        src_txt = "AI 제안" if r.get("source") == "ai" else "규칙 기반"
        chk_opts.append({
            "label": f" {r['name']}  [{r['formula']}]  ({m_lbl} Δ={delta:+.4f} · {tag})",
            "value": r["name"],
        })
        tbl_rows.append({
            "파생 변수명": r["name"],
            "수식 (안전 선언형)": r["formula"],
            "변환 종류": op_kind_label(r.get("op", "")),
            "출처": src_txt,
            "CV 변화(Δ)": f"{delta:+.4f}",
            "검증 결과": tag,
            "생성 근거": r.get("rationale", "-"),
        })

    if base_sc is not None:
        cv_summary = (
            f"3-Fold CV 검증({m_lbl}): 원본 기준 {base_sc:.4f} → 추천 {len(rec_names)}개 통합 적용 시 {comb_sc:.4f} (Δ={comb_d:+.4f})"
        )
    else:
        cv_summary = "표본 수가 작아 CV 검증을 생략했습니다. 원하는 후보를 직접 선택해 주세요."
    if base_sc is not None and not rec_names:
        cv_summary += " · 개선 후보가 없어 원본 변수만 유지하는 것을 권장합니다."

    status_ui = dbc.Alert(
        [
            html.Div([mode_badge, html.Span(head_note, className="fw-bold small")] if mode_badge is not None else head_note, className="mb-1"),
            html.Div(f"📊 {cv_summary}", className="small"),
        ],
        color="success" if (rec_names and comb_d > 0) else head_color,
        className="py-2 mb-0",
    )
    return evaluated, status_ui, {"display": "block"}, chk_opts, rec_names, make_datatable(pd.DataFrame(tbl_rows), page_size=10)


# =====================================================================
# 콜백 6: 6단계 — 학습 강도 프리셋, 정책 Linter, 비동기 백그라운드 학습
# =====================================================================
@callback(
    Output("automl-cfg-models", "value"),
    Output("automl-cfg-bag-folds", "value"),
    Output("automl-cfg-stack-levels", "value"),
    Output("automl-cfg-presets", "value"),
    Output("automl-cfg-adv-flags", "value", allow_duplicate=True),
    Input("automl-train-mode", "value"),
    State("automl-cfg-adv-flags", "value"),
    prevent_initial_call=True,
)
def apply_train_mode_preset(mode, cur_flags):
    flags = set(cur_flags or ["calibrate_th"])
    if mode == "fast":
        flags.discard("hpo")
        return ["GBM", "RF", "LR", "XGB"], 3, 0, "good_quality", list(flags)
    if mode == "accurate":
        flags.add("hpo")
        return ["GBM", "CAT", "XGB", "RF", "XT", "LR", "NN_TORCH"], 5, 1, "best_quality", list(flags)
    flags.discard("hpo")
    return ["GBM", "CAT", "XGB", "RF", "XT", "LR"], 5, 1, "high_quality", list(flags)


@callback(
    Output("automl-linter-box", "children"),
    Input("automl-diag-store", "data"),
    Input("automl-cfg-presets", "value"),
    Input("automl-cfg-metric", "value"),
    Input("automl-cfg-device", "value"),
    Input("automl-cfg-bag-folds", "value"),
    Input("automl-cfg-stack-levels", "value"),
    Input("automl-cfg-time-limit", "value"),
    Input("automl-cfg-models", "value"),
    Input("automl-cfg-adv-flags", "value"),
    Input("automl-prep-scaler", "value"),
    Input("automl-prep-encoder", "value"),
)
def update_step5_linter(diag, presets, metric, device_pref, bag_folds, stack_levels, time_limit, models, adv_flags, prep_scaler, prep_encoder):
    if not diag:
        return html.Div()
    sel_models = models or ["GBM", "RF", "LR"]
    cfg = ExperimentConfig(
        target=diag.get("target_col", ""),
        problem_type=diag.get("problem_type", "regression"),
        eval_metric=metric or "root_mean_squared_error",
        presets=presets or "high_quality",
        device_preference=device_pref or "auto",
        num_bag_folds=int(bag_folds or 5),
        num_stack_levels=int(stack_levels if stack_levels is not None else 1),
        time_limit_sec=int(time_limit or 120),
        included_model_types=sel_models,
        numeric_scaler=str(prep_scaler or "auto"),
        categorical_encoder=str(prep_encoder or "auto"),
        hpo_enabled=("hpo" in (adv_flags or [])),
    )
    lint = lint_and_estimate_config(cfg, n_rows=int(diag.get("n_rows", 1000)), n_features=int(diag.get("n_cols", 10)))
    items = [
        html.Div(
            f"⏱️ 예상 학습 시간: 약 {lint.get('estimated_time_sec', 5)}초 | 참여 모델: {len(cfg.included_model_types)}종 | "
            f"전처리: Scaler({cfg.numeric_scaler}) · Encoder({cfg.categorical_encoder})",
            className="small fw-bold",
        )
    ]
    scale_sensitive = [m for m in sel_models if str(m).upper() in ("LR", "NN_TORCH", "FASTAI", "KNN")]
    if cfg.numeric_scaler == "none" and scale_sensitive:
        items.append(
            html.Div(
                f"🎓 전처리 가이드: 스케일링 '적용 안 함(None)' 상태에 거리/선형 기반 모델({', '.join(scale_sensitive)})이 포함되어 있습니다. "
                "5단계에서 StandardScaler 또는 RobustScaler 적용을 권장합니다.",
                className="small text-warning mt-1",
            )
        )
    if cfg.categorical_encoder == "ordinal" and scale_sensitive:
        items.append(
            html.Div(
                f"🎓 전처리 가이드: 범주형 'Ordinal(정수)' 인코딩은 선형/신경망 모델({', '.join(scale_sensitive)})이 숫자 크기를 서열로 오해할 수 있습니다. "
                "적응형 자동(Auto) 또는 One-Hot/Target 인코딩을 권장합니다.",
                className="small text-warning mt-1",
            )
        )
    for w in lint.get("errors", []) + lint.get("warnings", []):
        items.append(html.Div(f"💡 참고: {w}", className="small text-warning mt-1"))
    return html.Div(items, className="automl-subcard py-2 px-3 mb-0")


@callback(
    Output("automl-train-job-store", "data"),
    Output("automl-train-poll-interval", "disabled"),
    Output("automl-train-progress-wrap", "style"),
    Output("automl-train-progress-bar", "value"),
    Output("automl-train-progress-msg", "children"),
    Output("automl-btn-train", "disabled"),
    Output("automl-exec-banner", "children", allow_duplicate=True),
    Input("automl-btn-train", "n_clicks"),
    State("automl-clean-df-store", "data"),
    State("automl-raw-df-store", "data"),
    State("automl-diag-store", "data"),
    State("automl-cfg-exp-name", "value"),
    State("automl-cfg-owner", "value"),
    State("automl-cfg-presets", "value"),
    State("automl-cfg-metric", "value"),
    State("automl-cfg-device", "value"),
    State("automl-cfg-bag-folds", "value"),
    State("automl-cfg-stack-levels", "value"),
    State("automl-cfg-time-limit", "value"),
    State("automl-cfg-models", "value"),
    State("automl-cfg-adv-flags", "value"),
    State("automl-input-lsl", "value"),
    State("automl-input-usl", "value"),
    State("automl-nn-arch", "value"),
    State("automl-nn-hidden", "value"),
    State("automl-nn-act", "value"),
    State("automl-nn-norm", "value"),
    State("automl-nn-dropout", "value"),
    State("automl-nn-loss", "value"),
    State("automl-nn-ensemble", "value"),
    State("automl-nn-cat-emb", "value"),
    State("automl-domain-meta-store", "data"),
    State("automl-fe-mode", "value"),
    State("automl-fe-candidates-store", "data"),
    State("automl-fe-adopted-checklist", "value"),
    prevent_initial_call=True,
)
def start_step5_training_job(
    n_clicks, clean_store, raw_store, diag, exp_name, owner, presets, eval_metric,
    device_pref, bag_folds, stack_levels, time_limit, models, adv_flags, lsl_val, usl_val,
    nn_arch, nn_hidden, nn_act, nn_norm, nn_dropout, nn_loss, nn_ensemble, nn_cat_emb,
    domain_meta, fe_mode, fe_candidates, fe_adopted_names,
):
    if not n_clicks:
        return (no_update,) * 7

    if not diag or not diag.get("target_col"):
        err = dbc.Alert("❌ 먼저 4단계에서 예측 목표를 설정해 주세요.", color="danger")
        return None, True, {"display": "none"}, 0, "", False, err

    df = _load_df_from_store(clean_store)
    if df is not None and not df.empty:
        split_m = clean_store.get("split_method", "random")
        test_sz = float(clean_store.get("test_size", 0.2))
        group_col = clean_store.get("group_col")
        time_col = clean_store.get("time_col")
        prep_scaler = str(clean_store.get("numeric_scaler", "auto"))
        prep_imputer = str(clean_store.get("numeric_imputer", "median"))
        prep_miss_ind = bool(clean_store.get("add_missing_indicator", False))
        prep_bin_num_cols = list(clean_store.get("binary_str_to_num_cols") or [])
        prep_skip_bin_scale = bool(clean_store.get("skip_binary_scaling", False))
        prep_encoder = str(clean_store.get("categorical_encoder", "auto"))
        prep_max_cats = int(clean_store.get("max_onehot_categories", 32) or 32)
    else:
        raw_df = _load_df_from_store(raw_store)
        if raw_df is None or raw_df.empty:
            err = dbc.Alert("❌ 먼저 1단계에서 데이터를 불러와 주세요.", color="danger")
            return None, True, {"display": "none"}, 0, "", False, err
        # 4→6단계 직접 점프 시에도 ID/상수/정답유출 열을 자동 제거해 누수 차단!
        df, split_m, test_sz, group_col, time_col = _build_safe_fallback_clean(raw_df, diag)
        prep_scaler, prep_imputer, prep_miss_ind, prep_encoder, prep_max_cats = "auto", "median", False, "auto", 32
        prep_bin_num_cols = detect_binary_numeric_string_cols(df, target_col=diag.get("target_col"))
        prep_skip_bin_scale = False

    target_col = diag["target_col"]
    ptype = diag.get("problem_type", "regression")
    tier_code = diag.get("tier_code", "small")
    flags = set(adv_flags or [])

    extra_ignore = []
    if group_col:
        extra_ignore.append(group_col)
    if time_col:
        extra_ignore.append(time_col)

    try:
        hp_spaces = get_default_search_spaces(tier_code, ptype)
        nn_hp = dict(hp_spaces.get("NN_TORCH", {}))
        if nn_arch:
            nn_hp["arch"] = str(nn_arch)
        if nn_hidden:
            parsed_h = tuple(int(x.strip()) for x in str(nn_hidden).split(",") if x.strip().isdigit())
            if parsed_h:
                nn_hp["hidden_layer_sizes"] = parsed_h
        if nn_act:
            nn_hp["activation"] = str(nn_act)
        if nn_norm:
            nn_hp["norm_type"] = str(nn_norm)
        if nn_dropout is not None:
            nn_hp["dropout"] = float(nn_dropout)
        if nn_loss:
            nn_hp["loss_type"] = str(nn_loss)
        if nn_ensemble is not None:
            nn_hp["n_ensemble"] = int(nn_ensemble)
        if nn_cat_emb is not None:
            nn_hp["use_cat_embeddings"] = (str(nn_cat_emb) != "no")
        hp_spaces["NN_TORCH"] = nn_hp

        # (선택) 도메인/컬럼 사전 및 채택된 선언형 파생 변수 스펙 연결 (미사용 시 빈 값)
        dmeta = domain_meta if isinstance(domain_meta, dict) else {}
        eff_fe_mode = str(fe_mode or "off").lower().strip()
        adopted_set = set(fe_adopted_names or [])
        adopted_specs = (
            [sp for sp in (fe_candidates or []) if isinstance(sp, dict) and sp.get("name") in adopted_set]
            if (eff_fe_mode != "off" and adopted_set)
            else []
        )
        # 5단계에서 열 제외(VIF·ID 등)를 바꾼 뒤 남은 파생 변수 스펙 중 참조 열이 사라진 항목은 안전하게 제외
        avail_cols = set(df.columns) - {target_col} - set(extra_ignore)
        stale_specs = [sp for sp in adopted_specs if any(str(c) not in avail_cols for c in (sp.get("cols") or []))]
        if stale_specs:
            stale_names = {sp.get("name") for sp in stale_specs}
            adopted_specs = [sp for sp in adopted_specs if sp.get("name") not in stale_names]
        fe_note = (
            dbc.Alert(
                f"ℹ️ 참조 열이 제외되어 파생 변수 {len(stale_specs)}개({', '.join(str(n) for n in list(stale_names)[:4])})를 학습에서 뺐습니다. "
                "필요하면 5단계 피처 엔지니어링을 다시 실행해 주세요.",
                color="info",
                className="py-1 mb-0 small",
            )
            if stale_specs
            else html.Div()
        )

        cfg = ExperimentConfig(
            exp_name=exp_name or f"{target_col}_예측모델",
            owner=owner or "엔지니어",
            target=target_col,
            problem_type=ptype,
            eval_metric=eval_metric or ("root_mean_squared_error" if ptype == "regression" else "roc_auc"),
            presets=presets or "high_quality",
            time_limit_sec=int(time_limit or 120),
            split_method=split_m,
            test_size=test_sz,
            group_col=group_col,
            time_col=time_col,
            ignore_columns=extra_ignore,
            num_bag_folds=int(bag_folds or 5),
            num_stack_levels=int(stack_levels if stack_levels is not None else 1),
            included_model_types=models or ["GBM", "RF", "LR"],
            sample_weight_strategy="balance_weight" if "balance_weight" in flags else "none",
            calibrate_decision_threshold=("calibrate_th" in flags),
            target_transform="log1p" if "log1p" in flags else "none",
            numeric_scaler=prep_scaler,
            numeric_imputer=prep_imputer,
            add_missing_indicator=prep_miss_ind,
            binary_str_to_num_cols=prep_bin_num_cols,
            skip_binary_scaling=prep_skip_bin_scale,
            categorical_encoder=prep_encoder,
            max_onehot_categories=prep_max_cats,
            dataset_description=str(dmeta.get("dataset_description") or ""),
            column_descriptions=dict(dmeta.get("column_descriptions") or {}),
            feature_engineering_mode=eff_fe_mode if adopted_specs else "off",
            engineered_features=adopted_specs,
            hpo_enabled=("hpo" in flags),
            hpo_num_trials=9,
            custom_hyperparameters=hp_spaces,
            device_preference=device_pref or "auto",
            lsl=float(lsl_val) if lsl_val is not None else None,
            usl=float(usl_val) if usl_val is not None else None,
        )
        job_id = start_training_job(df, cfg, diag)
        return (
            {"job_id": job_id},
            False,
            {"display": "block"},
            5,
            "🚀 백그라운드 학습 시작 — 데이터 분할 및 모델 파이프라인 초기화 중...",
            True,
            fe_note,
        )
    except Exception as e:
        err = dbc.Alert(f"❌ 학습 설정/시작 오류: {e}", color="danger")
        return None, True, {"display": "none"}, 0, "", False, err


@callback(
    Output("automl-train-poll-interval", "disabled", allow_duplicate=True),
    Output("automl-train-progress-wrap", "style", allow_duplicate=True),
    Output("automl-train-progress-bar", "value", allow_duplicate=True),
    Output("automl-train-progress-msg", "children", allow_duplicate=True),
    Output("automl-btn-train", "disabled", allow_duplicate=True),
    Output("automl-active-exp-id", "data"),
    Output("automl-selected-model-store", "data", allow_duplicate=True),
    Output("automl-tuning-cache-store", "data", allow_duplicate=True),
    Output("automl-exec-banner", "children"),
    Output("automl-step5-quick-lb-graph", "figure"),
    Input("automl-train-poll-interval", "n_intervals"),
    State("automl-train-job-store", "data"),
    State("app-theme-store", "data"),
    prevent_initial_call=True,
)
def poll_step5_training_job(_n_int, job_store, theme_data):
    theme = str(theme_data or "light")
    if not job_store or not job_store.get("job_id"):
        return True, {"display": "none"}, 0, "", False, no_update, no_update, no_update, no_update, no_update

    job = get_training_job(job_store["job_id"])
    if job is None:
        return True, {"display": "none"}, 0, "", False, no_update, no_update, no_update, no_update, no_update

    status = job.get("status")
    pct = int(job.get("progress", 10))
    msg = job.get("message", "학습 진행 중...")

    if status == "running":
        return False, {"display": "block"}, pct, f"⏳ [{pct}%] {msg}", True, no_update, no_update, no_update, no_update, no_update

    if status == "error":
        err_banner = dbc.Alert(f"❌ AI 모델 학습 중 오류가 발생했습니다: {job.get('error') or msg}", color="danger", className="fw-bold mb-2")
        return True, {"display": "none"}, 0, "", False, no_update, no_update, no_update, err_banner, no_update

    # 완료 (status == "done")
    exp_id = job["exp_id"]
    summary = job["summary"] or {}
    best_m = summary.get("best_model", "-")
    invalidate_eval_cache(exp_id)

    metric_cards = []
    for k, v in summary.get("test_metrics", {}).items():
        if isinstance(v, dict) and "value" in v:
            metric_cards.append(dbc.Col(md=3, children=kpi_box(metric_kr_name(k), f"{v['value']:.4f}", f"95% 범위: {v.get('ci_low', 0):.4f} ~ {v.get('ci_high', 0):.4f}")))

    backend_info = summary.get("engine_backend", "")
    banner = html.Div([
        dbc.Alert(
            f"🎉 AI 모델 학습 완료! (소요 시간: {summary.get('elapsed_sec')}초 · {backend_info}) | 현재 1등 모델: {best_m} — 아래 [다음 단계 →]를 눌러 모델을 고르고 자세히 비교해 보세요.",
            color="success",
            className="fw-bold mb-3",
        ),
        dbc.Row(className="g-2", children=metric_cards),
    ])
    fig_lb = build_model_compare_bar_figure(summary.get("leaderboard", []), selected_model=best_m, eval_metric=summary.get("eval_metric", ""), theme=theme)
    return True, {"display": "none"}, 100, "", False, exp_id, {"model": best_m, "rev": 1}, {}, banner, fig_lb


# =====================================================================
# 콜백 7: 7단계 — 모델 성적표, 모델 선택, 세부 조정(튜닝) 전후 비교
# =====================================================================
@callback(
    Output("automl-leaderboard-graph", "figure"),
    Output("automl-speed-graph", "figure"),
    Output("automl-tost-banner", "children"),
    Output("automl-leaderboard-table-div", "children"),
    Output("automl-select-model", "options"),
    Output("automl-select-model", "value"),
    Input("automl-active-exp-id", "data"),
    Input("automl-selected-model-store", "data"),
    Input("app-theme-store", "data"),
)
def render_step6_selection(exp_id, sel_store, theme_data):
    theme = str(theme_data or "light")
    if not exp_id:
        e1 = build_model_compare_bar_figure([], theme=theme)
        e2 = build_speed_accuracy_figure([], theme=theme)
        return e1, e2, html.Div(), html.Div(), [], None

    bundle = get_experiment_bundle(exp_id)
    if not bundle:
        e1 = build_model_compare_bar_figure([], theme=theme)
        e2 = build_speed_accuracy_figure([], theme=theme)
        return e1, e2, html.Div(), html.Div(), [], None

    summary = bundle["summary"]
    lb = summary.get("leaderboard", [])
    metric_name = summary.get("eval_metric", "score")
    cur_model = (sel_store or {}).get("model") or summary.get("best_model")

    fig_bar = build_model_compare_bar_figure(lb, selected_model=cur_model, eval_metric=metric_name, theme=theme)
    fig_spd = build_speed_accuracy_figure(lb, selected_model=cur_model, eval_metric=metric_name, theme=theme)

    tost = summary.get("model_equivalence_tost", {})
    tost_banner = html.Div()
    if tost:
        if tost.get("is_equivalent"):
            txt = f"💡 [속도 vs 정확도 추천] 1등 앙상블({tost.get('best_model')})과 빠른 단일 모델({tost.get('fast_model')})의 오차 차이가 통계적으로 거의 같습니다(p={tost.get('p_tost'):.4f}). 속도가 {tost.get('speedup_ratio')}배 빠른 '{tost.get('fast_model')}' 사용도 좋습니다!"
        else:
            txt = f"📌 [속도 vs 정확도 비교] '{tost.get('best_model')}' 이(가) 단일 고속 모델('{tost.get('fast_model')}')보다 통계적으로 더 정확한 예측을 보여줍니다."
        tost_banner = dbc.Alert(txt, color="info", className="py-2 mb-0")

    easy_rows = []
    for idx, r in enumerate(lb, start=1):
        easy_rows.append({
            "순위": idx,
            "모델 이름": r.get("model"),
            "교차검증(CV) 점수": r.get("score_val"),
            "Test Data 점수": r.get("score_test"),
            "학습 시간(초)": r.get("fit_time_sec"),
            "1,000건 예측시간(ms)": r.get("pred_time_ms_per_1k"),
        })
    lb_table = make_datatable(pd.DataFrame(easy_rows), page_size=12)
    m_opts = [{"label": f"{r['순위']}위 · {r['모델 이름']} (CV {r['교차검증(CV) 점수']} / Test {r['Test Data 점수']})", "value": r["모델 이름"]} for r in easy_rows]
    return fig_bar, fig_spd, tost_banner, lb_table, m_opts, cur_model


@callback(
    Output("automl-selected-model-store", "data", allow_duplicate=True),
    Output("automl-select-model-msg", "children"),
    Input("automl-btn-confirm-model", "n_clicks"),
    State("automl-active-exp-id", "data"),
    State("automl-select-model", "value"),
    State("automl-selected-model-store", "data"),
    prevent_initial_call=True,
)
def confirm_selected_model(n_clicks, exp_id, chosen_model, sel_store):
    if not n_clicks or not exp_id or not chosen_model:
        return no_update, no_update
    bundle = get_experiment_bundle(exp_id)
    artifact = load_experiment_artifact(exp_id)
    df_saved = load_experiment_dataframe(exp_id)
    if not bundle or artifact is None or df_saved is None:
        return no_update, dbc.Alert("❌ 실험 데이터를 찾지 못했습니다.", color="danger", className="py-1 mb-0")

    try:
        summary = dict(bundle["summary"])
        eval_res = evaluate_model_metrics(artifact, df_saved, model_name=chosen_model)
        _, test_df, _ = _extract_holdout_split(df_saved, artifact)
        artifact.best_model_name = chosen_model
        summary["best_model"] = chosen_model
        summary["champion_model"] = chosen_model
        summary["test_metrics"] = eval_res["detailed_metrics"]
        summary["feature_importance"] = compute_permutation_importance(
            artifact, test_df, model_name=chosen_model, n_repeats=10
        )
        summary["test_predictions_sample"] = {
            "y_true": eval_res["y_true"][:500],
            "y_pred": eval_res["y_pred"][:500],
            "y_prob": (eval_res["y_prob"][:500] if eval_res["y_prob"] is not None else None),
        }
        update_experiment_selection(exp_id, artifact, summary)
        invalidate_eval_cache(exp_id)
        rev = int((sel_store or {}).get("rev", 1)) + 1
        return {"model": chosen_model, "rev": rev}, dbc.Alert(
            f"✅ '{chosen_model}' 이(가) 최종 모델로 확정되었습니다! (순열 중요도 및 성능 지표 갱신 완료)",
            color="success",
            className="py-1 mb-0",
        )
    except Exception as e:
        return no_update, dbc.Alert(f"❌ 모델 확정 중 오류: {e}", color="danger", className="py-1 mb-0")


@callback(
    Output("automl-selected-model-store", "data", allow_duplicate=True),
    Output("automl-tuning-cache-store", "data"),
    Output("automl-tune-status-msg", "children"),
    Input("automl-btn-run-tune", "n_clicks"),
    State("automl-active-exp-id", "data"),
    State("automl-select-model", "value"),
    State("automl-selected-model-store", "data"),
    prevent_initial_call=True,
)
def run_step6_tuning(n_clicks, exp_id, chosen_model, sel_store):
    if not n_clicks or not exp_id:
        return no_update, no_update, no_update
    bundle = get_experiment_bundle(exp_id)
    artifact = load_experiment_artifact(exp_id)
    df_saved = load_experiment_dataframe(exp_id)
    if not bundle or artifact is None or df_saved is None:
        return no_update, no_update, dbc.Alert("❌ 실험 데이터를 찾을 수 없습니다.", color="danger", className="py-1 mb-0")

    try:
        target_model = chosen_model or bundle["summary"].get("best_model")
        res = tune_model_and_compare(df_saved, artifact, bundle["summary"], model_name=target_model)

        improved = bool(res.get("improved", False))
        if improved:
            update_experiment_selection(exp_id, res["updated_artifact"], res["updated_summary"])
            invalidate_eval_cache(exp_id)
            rev = int((sel_store or {}).get("rev", 1)) + 1
            msg = dbc.Alert(
                f"✅ 세부 설정 조정으로 교차검증(CV) 점수가 개선되어 모델을 업데이트했습니다! (대상: {res['tuned_target_key']}, CV {res['before_score_val']:.4f} → {res['after_score_val']:.4f})",
                color="success",
                className="py-1 mb-0",
            )
            next_sel = {"model": target_model, "rev": rev}
        else:
            msg = dbc.Alert(
                f"ℹ️ 탐색한 후보의 CV 점수({res['after_score_val']:.4f})가 기존 모델({res['before_score_val']:.4f})보다 개선되지 않아 기존 모델을 안전하게 보존했습니다. (아래 그래프에서 후보와 비교 가능)",
                color="info",
                className="py-1 mb-0",
            )
            next_sel = no_update

        cache = {
            "model_name": res["model_name"],
            "tuned_target_key": res["tuned_target_key"],
            "problem_type": res["updated_summary"].get("problem_type", "regression"),
            "before_score_val": res["before_score_val"],
            "after_score_val": res["after_score_val"],
            "before_score_test": res["before_score_test"],
            "after_score_test": res["after_score_test"],
            "improved": improved,
            "params_comparison": res["params_comparison"],
            "before_eval": {
                "y_pred": res["before_eval"]["y_pred"],
                "residuals": res["before_eval"]["residuals"],
                "class_report": res["before_eval"]["class_report"],
            },
            "after_eval": {
                "y_pred": res["after_eval"]["y_pred"],
                "residuals": res["after_eval"]["residuals"],
                "class_report": res["after_eval"]["class_report"],
            },
        }
        return next_sel, cache, msg
    except Exception as e:
        return no_update, no_update, dbc.Alert(f"❌ 튜닝 실행 중 오류: {e}", color="danger", className="py-1 mb-0")


@callback(
    Output("automl-tune-result-wrap", "style"),
    Output("automl-tune-kpi-row", "children"),
    Output("automl-tune-compare-graph", "figure"),
    Output("automl-tune-params-table", "children"),
    Input("automl-tuning-cache-store", "data"),
    Input("app-theme-store", "data"),
)
def render_step6_tuning_comparison(cache, theme_data):
    theme = str(theme_data or "light")
    if not cache or not cache.get("model_name"):
        return {"display": "none"}, html.Div(), build_tuning_comparison_figure({}, {}, "regression", theme=theme), html.Div()

    kpi = dbc.Row(
        className="g-2",
        children=[
            dbc.Col(md=3, children=kpi_box("조정 전 교차검증(CV) 점수", f"{cache['before_score_val']:.4f}")),
            dbc.Col(md=3, children=kpi_box("후보 교차검증(CV) 점수", f"{cache['after_score_val']:.4f}", "✅ 적용됨" if cache.get("improved") else "기존 모델 보존")),
            dbc.Col(md=3, children=kpi_box("조정 전 Test 점수", f"{cache['before_score_test']:.4f}")),
            dbc.Col(md=3, children=kpi_box("후보 Test 점수", f"{cache['after_score_test']:.4f}", "성능 개선 반영" if cache.get("improved") else "참고용 후보 점수")),
        ],
    )
    fig = build_tuning_comparison_figure(cache["before_eval"], cache["after_eval"], cache["problem_type"], theme=theme)
    ptable = make_datatable(pd.DataFrame(cache.get("params_comparison", [])), page_size=10)
    return {"display": "block"}, kpi, fig, ptable


@callback(
    Output("automl-dl-lb-file", "data"),
    Input("automl-btn-dl-lb", "n_clicks"),
    State("automl-active-exp-id", "data"),
    prevent_initial_call=True,
)
def dl_leaderboard_csv(n, exp_id):
    if not n or not exp_id:
        return no_update
    bundle = get_experiment_bundle(exp_id)
    if not bundle:
        return no_update
    df_lb = pd.DataFrame(bundle["summary"].get("leaderboard", []))
    return dict(content="\ufeff" + df_lb.to_csv(index=False), filename=f"{exp_id}_model_comparison.csv", type="text/csv;charset=utf-8")


@callback(
    Output("automl-dl-params-file", "data"),
    Input("automl-btn-dl-params", "n_clicks"),
    State("automl-tuning-cache-store", "data"),
    State("automl-active-exp-id", "data"),
    prevent_initial_call=True,
)
def dl_params_csv(n, cache, exp_id):
    if not n or not cache or not cache.get("params_comparison"):
        return no_update
    df_p = pd.DataFrame(cache["params_comparison"])
    return dict(content="\ufeff" + df_p.to_csv(index=False), filename=f"{exp_id or 'model'}_params_comparison.csv", type="text/csv;charset=utf-8")


# =====================================================================
# 콜백 8: 8단계 — 모델 성능 자세히 보기 (Lazy 로딩 + 서버 LRU 캐시)
# =====================================================================
def _clone_figure_for_single_view(raw_fig: Any, height: int = 520) -> Dict[str, Any]:
    """8단계 단일 확대 뷰 전용으로 Figure를 안전하게 깊은 복사하고 확대 높이(520px)를 적용합니다."""
    if raw_fig is None:
        return {"data": [], "layout": {"height": height, "autosize": True}}
    if hasattr(raw_fig, "to_dict"):
        fig_dict = copy.deepcopy(raw_fig.to_dict())
    elif isinstance(raw_fig, dict):
        fig_dict = copy.deepcopy(raw_fig)
    else:
        return {"data": [], "layout": {"height": height, "autosize": True}}
    layout = dict(fig_dict.get("layout") or {})
    layout["height"] = int(height)
    layout["autosize"] = True
    layout.pop("width", None)
    fig_dict["layout"] = layout
    return fig_dict


@callback(
    Output("automl-eval-single-wrap", "style"),
    Output("automl-eval-grid-wrap", "style"),
    Output("automl-eval-single-view-wrap", "style"),
    Output("automl-eval-single-fig", "figure"),
    Output("automl-eval-single-guide", "children"),
    Input("automl-eval-view-mode", "value"),
    Input("automl-eval-single-pick", "value"),
    Input("automl-eval-fig-1", "figure"),
    Input("automl-eval-fig-2", "figure"),
    Input("automl-eval-fig-3", "figure"),
    Input("automl-eval-fig-4", "figure"),
    Input("automl-eval-fig-5", "figure"),
    State("automl-eval-guide-1", "children"),
    State("automl-eval-guide-2", "children"),
    State("automl-eval-guide-3", "children"),
    State("automl-eval-guide-4", "children"),
    State("automl-eval-guide-5", "children"),
)
def toggle_step7_graph_view(mode, pick, fig1, fig2, fig3, fig4, fig5, g1, g2, g3, g4, g5):
    """전체 보기 그리드와 전용 단일 확대 뷰를 완전 분리해 단일 그래프 사라짐(0px 축소) 버그를 차단합니다."""
    hide, show = {"display": "none"}, {"display": "block"}
    if mode != "single":
        if ctx.triggered_id not in (None, "automl-eval-view-mode"):
            return no_update, no_update, no_update, no_update, no_update
        return hide, show, hide, no_update, no_update

    p = max(1, min(5, int(pick or 1)))
    figs = [fig1, fig2, fig3, fig4, fig5]
    guides = [g1, g2, g3, g4, g5]
    single_fig = _clone_figure_for_single_view(figs[p - 1], height=520)
    single_guide = guides[p - 1]
    return show, hide, show, single_fig, single_guide


clientside_callback(
    """
    function(mode, pick, singleFig) {
        // 보기 방식·선택 그래프 전환 직후 대상 Plotly 차트의 가로폭을 컨테이너 100%로 즉시 재계산
        function resizeEvalGraphs() {
            if (!window.Plotly || !window.Plotly.Plots) return;
            var ids = mode === 'single'
                ? ['automl-eval-single-fig']
                : ['automl-eval-fig-1', 'automl-eval-fig-2', 'automl-eval-fig-3', 'automl-eval-fig-4', 'automl-eval-fig-5'];
            ids.forEach(function(gid) {
                var root = document.getElementById(gid);
                if (!root) return;
                var gd = root.querySelector('.js-plotly-plot');
                if (gd && gd.offsetWidth > 0) {
                    try { window.Plotly.Plots.resize(gd); } catch (e) {}
                }
            });
        }
        setTimeout(resizeEvalGraphs, 90);
        setTimeout(resizeEvalGraphs, 260);
        return mode === 'single' ? 'automl-single-active' : 'automl-grid-active';
    }
    """,
    Output("automl-eval-single-fig", "className"),
    Input("automl-eval-view-mode", "value"),
    Input("automl-eval-single-pick", "value"),
    Input("automl-eval-single-fig", "figure"),
)


@callback(
    Output("automl-eval-nn-card", "style"),
    Output("automl-eval-nn-badges", "children"),
    Output("automl-eval-nn-loss-graph", "figure"),
    Input("automl-step-store", "data"),
    Input("automl-active-exp-id", "data"),
    Input("app-theme-store", "data"),
)
def render_step7_nn_diagnostics(cur_step, exp_id, theme_data):
    if int(cur_step or 1) != 8:
        return no_update, no_update, no_update
    theme = str(theme_data or "light")
    hide = {"display": "none"}
    if not exp_id:
        return hide, html.Div(), build_nn_loss_curve_figure(None, theme=theme)
    bundle = get_experiment_bundle(exp_id)
    if not bundle:
        return hide, html.Div(), build_nn_loss_curve_figure(None, theme=theme)
    nn_diag = (bundle.get("summary") or {}).get("nn_diagnostics") or {}
    if not nn_diag.get("available"):
        return hide, html.Div(), build_nn_loss_curve_figure(None, theme=theme)

    arch = nn_diag.get("architecture") or {}
    backend_map = {
        "pytorch_cuda": "⚡ PyTorch CUDA GPU",
        "pytorch_cpu": "🔥 PyTorch CPU",
        "numpy_resnet": "⚙️ NumPy BLAS ResNet",
    }
    bk_txt = backend_map.get(str(arch.get("backend", "")), str(arch.get("backend", "-")))
    arch_txt = "Tabular ResNet" if arch.get("arch") == "resnet" else "Dense MLP"
    hid_txt = "×".join(str(x) for x in (arch.get("hidden_sizes") or []))
    conv_f = int(nn_diag.get("converged_folds", 0))
    tot_f = int(nn_diag.get("total_folds", 0))

    badges = [
        dbc.Badge(bk_txt, color="primary", className="me-1 mb-1 px-2 py-1"),
        dbc.Badge(f"구조: {arch_txt} ({hid_txt}) · {str(arch.get('activation', '')).upper()} · {arch.get('norm_type', '')}", color="secondary", className="me-1 mb-1 px-2 py-1"),
        dbc.Badge(f"Dropout {arch.get('dropout', 0)} · 시드 {arch.get('n_ensemble', 1)}개 앙상블", color="info", text_color="dark", className="me-1 mb-1 px-2 py-1"),
        dbc.Badge(
            f"평균 Best Epoch: {nn_diag.get('best_epoch', '-')} · 조기종료 수렴 {conv_f}/{tot_f} Fold",
            color="success" if conv_f > 0 else "warning",
            text_color="white" if conv_f > 0 else "dark",
            className="me-1 mb-1 px-2 py-1",
        ),
    ]
    if arch.get("target_standardized"):
        badges.append(dbc.Badge(f"타깃(Y) 자동 표준화 · {str(arch.get('loss_type', 'huber')).upper()} 손실", color="secondary", className="me-1 mb-1 px-2 py-1"))
    cat_embs = nn_diag.get("cat_embeddings") or []
    if cat_embs:
        emb_txt = ", ".join(f"{e['col']}({e['card']}→{e['dim']}d)" for e in cat_embs[:3])
        badges.append(dbc.Badge(f"범주 임베딩: {emb_txt}", color="warning", text_color="dark", className="me-1 mb-1 px-2 py-1"))

    fig = build_nn_loss_curve_figure(nn_diag, theme=theme)
    return {"display": "block"}, html.Div(badges, className="d-flex flex-wrap align-items-center"), fig


@callback(
    Output("automl-step7-banner", "children"),
    Output("automl-step7-kpi", "children"),
    Output("automl-eval-fig-1", "figure"),
    Output("automl-eval-fig-2", "figure"),
    Output("automl-eval-fig-3", "figure"),
    Output("automl-eval-fig-4", "figure"),
    Output("automl-eval-fig-5", "figure"),
    Output("automl-eval-guide-1", "children"),
    Output("automl-eval-guide-2", "children"),
    Output("automl-eval-guide-3", "children"),
    Output("automl-eval-guide-4", "children"),
    Output("automl-eval-guide-5", "children"),
    Output("automl-eval-col-5", "style"),
    Output("automl-eval-seq-style-wrap", "style"),
    Output("automl-eval-single-pick", "options"),
    Output("automl-eval-single-pick", "value"),
    Output("automl-step7-pred-table", "children"),
    Input("automl-step-store", "data"),
    Input("automl-active-exp-id", "data"),
    Input("automl-selected-model-store", "data"),
    Input("automl-eval-seq-style", "value"),
    Input("automl-eval-seq-sort", "value"),
    Input("app-theme-store", "data"),
    State("automl-eval-single-pick", "value"),
)
def render_step7_evaluation(cur_step, exp_id, sel_store, eval_seq_style, eval_seq_sort, theme_data, cur_pick):
    # 8단계에 실제로 진입했을 때만 Lazy 평가 (1~7단계 체류 중 학습곡선 반복 재계산 방지!)
    if int(cur_step or 1) != 8:
        return (no_update,) * 17

    theme = str(theme_data or "light")
    seq_style_key = str(eval_seq_style or "scatter")
    seq_sort_key = str(eval_seq_sort or "asc")
    default_opts = [
        {"label": "1번 그래프 (실제 vs 예측 / 맞힘·틀림 표)", "value": 1},
        {"label": "2번 그래프 (오차 패턴 / 종류별 성적표)", "value": 2},
        {"label": "3번 그래프 (오차 분포 / 구별력 ROC 곡선)", "value": 3},
        {"label": "4번 그래프 (데이터 양에 따른 실력 변화 · 학습 곡선)", "value": 4},
        {"label": "5번 그래프 (순서별 실제값 vs AI 예측값 비교 · 회귀)", "value": 5},
    ]
    hide = {"display": "none"}
    if not exp_id:
        e = build_eval_actual_vs_pred_figure({}, theme=theme)
        e5 = build_sequence_actual_vs_pred_figure([], [], theme=theme, chart_style=seq_style_key)
        return html.Div(), html.Div(), e, e, e, e, e5, "", "", "", "", "", hide, hide, default_opts, no_update, html.Div()

    bundle = get_experiment_bundle(exp_id)
    if not bundle:
        e = build_eval_actual_vs_pred_figure({}, theme=theme)
        e5 = build_sequence_actual_vs_pred_figure([], [], theme=theme, chart_style=seq_style_key)
        return html.Div(), html.Div(), e, e, e, e, e5, "", "", "", "", "", hide, hide, default_opts, no_update, html.Div()

    summary = bundle["summary"]
    model_name = (sel_store or {}).get("model") or summary.get("best_model")
    rev = int((sel_store or {}).get("rev", 1))

    # 서버 LRU 캐시 조회 (테마·그래프 형태만 변경 시 즉시 캐시 히트!)
    cached = get_cached_eval(exp_id, model_name, rev)
    if cached is None:
        artifact = load_experiment_artifact(exp_id)
        df_saved = load_experiment_dataframe(exp_id)
        if artifact is None or df_saved is None:
            e = build_eval_actual_vs_pred_figure({}, theme=theme)
            e5 = build_sequence_actual_vs_pred_figure([], [], theme=theme, chart_style=seq_style_key)
            return html.Div(), html.Div(), e, e, e, e, e5, "", "", "", "", "", hide, hide, default_opts, no_update, html.Div()
        eval_res = evaluate_model_metrics(artifact, df_saved, model_name=model_name)
        lc_data = compute_learning_curve(
            df_saved,
            artifact.cfg,
            model_name=model_name,
            ensemble_weights=artifact.ensemble_weights,
            decision_threshold=artifact.decision_threshold,
        )
        cached = {"eval_res": eval_res, "lc_data": lc_data}
        set_cached_eval(exp_id, model_name, rev, cached)
    else:
        eval_res = cached["eval_res"]
        lc_data = cached["lc_data"]

    banner = dbc.Alert(
        f"📌 현재 평가 중인 모델: '{model_name}' | Test Data: {eval_res['n_test']:,}건 ({eval_res['split_description']})",
        color="primary",
        className="py-2 mb-0 fw-semibold",
    )

    kpis = []
    for k, v in eval_res.get("detailed_metrics", {}).items():
        if isinstance(v, dict) and "value" in v:
            kpis.append(dbc.Col(md=3, children=kpi_box(metric_kr_name(k), f"{v['value']:.4f}", f"95% 범위: {v.get('ci_low', 0):.4f} ~ {v.get('ci_high', 0):.4f}")))
    kpi_row = dbc.Row(className="g-2", children=kpis)

    ptype = eval_res["problem_type"]
    target_name = str(summary.get("target", "결과"))
    if ptype == "regression":
        f1 = build_eval_actual_vs_pred_figure(eval_res, target_name=target_name, theme=theme)
        f2 = build_eval_residuals_figure(eval_res, theme=theme)
        f3 = build_eval_error_hist_figure(eval_res, theme=theme)
        f4 = build_eval_learning_curve_figure(lc_data, theme=theme)
        f5 = build_sequence_actual_vs_pred_figure(
            y_true=eval_res.get("y_true") or [],
            y_pred=eval_res.get("y_pred") or [],
            target_name=target_name,
            dataset_label="Test Data",
            model_label=str(model_name or "AI 모델"),
            theme=theme,
            height=410,
            chart_style=seq_style_key,
            sort_by=seq_sort_key,
        )
        g1 = chart_guide("점들이 빨간 대각선(실제=예측)에 가까이 모여 있을수록 정확한 모델입니다.")
        g2 = chart_guide("오차(실제값-예측값)가 0 기준선 위아래로 고르게 퍼져 있어야 좋습니다. 한쪽으로 치우치거나 나팔 모양으로 벌어지면 개선 여지가 있습니다.")
        g3 = chart_guide("오차가 0을 중심으로 뾰족한 종 모양일수록 예측이 일관적입니다. 양 끝 꼬리가 너무 길면 튀는 샘플을 확인하세요.")
        g4 = chart_guide("학습 데이터가 늘어나면서 두 선이 점점 좋아지고 서로 가까워진다면, 데이터가 더 쌓였을 때 모델도 더 똑똑해질 수 있습니다.")
        g5 = chart_guide("실제값 오름차순/내림차순으로 정렬하면 실제값 변화 추세에 따라 AI 예측값이 저·중·고 구간을 얼마나 정확히 따라가는지 직관적으로 파악할 수 있으며, 상단 컨트롤에서 산점도/선 연결 및 원본 순서(org)로 즉시 전환할 수 있습니다.")
        col5_style = {"display": "block"}
        seq_style_wrap = {"display": "block"}
        pick_opts = [
            {"label": "1번 그래프 (실제값 vs AI 예측값 산점도)", "value": 1},
            {"label": "2번 그래프 (잔차·오차 패턴 진단)", "value": 2},
            {"label": "3번 그래프 (오차 분포 히스토그램)", "value": 3},
            {"label": "4번 그래프 (데이터 양에 따른 실력 변화 · 학습 곡선)", "value": 4},
            {"label": "5번 그래프 (순서별 실제값 vs AI 예측값 비교)", "value": 5},
        ]
        pick_val = no_update
    else:
        f1 = build_eval_confusion_matrix_figure(eval_res, theme=theme)
        f2 = build_eval_class_report_figure(eval_res, theme=theme)
        f3 = build_eval_roc_pr_figure(eval_res, theme=theme)
        f4 = build_eval_learning_curve_figure(lc_data, theme=theme)
        f5 = build_sequence_actual_vs_pred_figure([], [], theme=theme, chart_style=seq_style_key)
        g1 = chart_guide("대각선 칸(실제=예측)에 숫자와 비율(%)이 높고, 나머지 칸의 숫자가 작을수록 잘 맞힌 것입니다.")
        g2 = chart_guide("정밀도는 '불량이라고 찍은 것 중 진짜 불량 비율', 재현율은 '실제 불량 중 찾아낸 비율'입니다. 모든 칸이 진하고 100%에 가까울수록 좋습니다.")
        g3 = chart_guide("ROC 곡선은 왼쪽 위로 볼록할수록 좋고, 오른쪽 곡선은 판정 기준(Threshold)에 따라 점수가 어떻게 바뀌는지 보여줍니다.")
        g4 = chart_guide("Train Data 점수(파란선)와 교차검증 점수(초록선) 간격이 좁고 점수가 꾸준히 오르면 안정적으로 잘 배운 것입니다.")
        g5 = html.Div()
        col5_style = {"display": "none"}
        seq_style_wrap = {"display": "none"}
        pick_opts = [
            {"label": "1번 그래프 (맞힘·틀림 표 · 혼동 행렬)", "value": 1},
            {"label": "2번 그래프 (종류별 정밀도·재현율 성적표)", "value": 2},
            {"label": "3번 그래프 (구별력 ROC · 임계값 곡선)", "value": 3},
            {"label": "4번 그래프 (데이터 양에 따른 실력 변화 · 학습 곡선)", "value": 4},
        ]
        pick_val = 1 if int(cur_pick or 1) == 5 else no_update

    pred_table = make_datatable(eval_res["pred_df"].head(100), page_size=10)
    return banner, kpi_row, f1, f2, f3, f4, f5, g1, g2, g3, g4, g5, col5_style, seq_style_wrap, pick_opts, pick_val, pred_table


@callback(
    Output("automl-dl-eval-file", "data"),
    Input("automl-btn-dl-eval-csv", "n_clicks"),
    State("automl-active-exp-id", "data"),
    State("automl-selected-model-store", "data"),
    prevent_initial_call=True,
)
def dl_eval_predictions_csv(n, exp_id, sel_store):
    if not n or not exp_id:
        return no_update
    artifact = load_experiment_artifact(exp_id)
    df_saved = load_experiment_dataframe(exp_id)
    if artifact is None or df_saved is None:
        return no_update
    model_name = (sel_store or {}).get("model") or artifact.best_model_name
    eval_res = evaluate_model_metrics(artifact, df_saved, model_name=model_name)
    return dict(content="\ufeff" + eval_res["pred_df"].to_csv(index=False), filename=f"{exp_id}_test_predictions.csv", type="text/csv;charset=utf-8")


# =====================================================================
# 콜백 9: 9단계 — 핵심 요인, 요인 변화 곡선, 새 데이터 예측, 보고서/모델 다운로드, DOE 연계
# =====================================================================
@callback(
    Output("automl-explain-fi-graph", "figure"),
    Output("automl-pdp-feat1", "options"),
    Output("automl-pdp-feat1", "value"),
    Output("automl-pdp-feat2", "options"),
    Output("automl-pdp-feat2", "value"),
    Output("automl-narrative-md", "children"),
    Input("automl-active-exp-id", "data"),
    Input("automl-selected-model-store", "data"),
    Input("app-theme-store", "data"),
)
def render_step8_explain_and_narrative(exp_id, _sel_store, theme_data):
    theme = str(theme_data or "light")
    if not exp_id:
        return build_feature_importance_bar_figure([], theme=theme), [], None, [], "(없음)", ""
    bundle = get_experiment_bundle(exp_id)
    if not bundle:
        return build_feature_importance_bar_figure([], theme=theme), [], None, [], "(없음)", ""

    diag = bundle["diagnosis"]
    summary = bundle["summary"]
    fi_list = summary.get("feature_importance", [])
    fig_fi = build_feature_importance_bar_figure(fi_list, theme=theme)

    f_cols = [r["feature"] for r in fi_list] or summary.get("feature_columns", [])
    opts1 = [{"label": f"{idx + 1}위 · {c}", "value": c} for idx, c in enumerate(f_cols)]
    opts2 = [{"label": "(1개 요인 곡선만 보기)", "value": "(없음)"}] + opts1
    v1 = f_cols[0] if len(f_cols) >= 1 else None
    v2 = f_cols[1] if len(f_cols) >= 2 else "(없음)"
    narr = generate_korean_narrative(diag, summary).get("full_markdown", "")
    return fig_fi, opts1, v1, opts2, v2, narr


@callback(
    Output("automl-explain-pdp-graph", "figure"),
    Input("automl-pdp-feat1", "value"),
    Input("automl-pdp-feat2", "value"),
    Input("app-theme-store", "data"),
    State("automl-active-exp-id", "data"),
)
def update_step8_pdp(feat1, feat2, theme_data, exp_id):
    theme = str(theme_data or "light")
    if not exp_id or not feat1:
        return build_pdp_single_figure(pd.DataFrame(), None, {}, None, theme=theme)
    bundle = get_experiment_bundle(exp_id)
    artifact = load_experiment_artifact(exp_id)
    df_saved = load_experiment_dataframe(exp_id)
    if not bundle or artifact is None or df_saved is None:
        return build_pdp_single_figure(pd.DataFrame(), None, {}, None, theme=theme)
    f2 = None if (not feat2 or feat2 == "(없음)") else feat2
    return build_pdp_single_figure(df_saved, artifact, bundle["summary"], feat1, feat2=f2, theme=theme)


@callback(
    Output("automl-test-pred-store", "data"),
    Output("automl-test-upload-msg", "children"),
    Output("automl-test-metrics-div", "children"),
    Output("automl-test-result-table", "children"),
    Output("automl-btn-dl-test-csv", "style"),
    Input("automl-test-upload", "contents"),
    Input("automl-btn-test-sample", "n_clicks"),
    State("automl-test-upload", "filename"),
    State("automl-test-mode", "value"),
    State("automl-active-exp-id", "data"),
    State("automl-selected-model-store", "data"),
    prevent_initial_call=True,
)
def run_step8_test_new_data(upload_contents, _n_sample, filename, test_mode, exp_id, sel_store):
    hide = {"display": "none"}
    if not exp_id:
        return None, dbc.Alert("⚠️ 먼저 6단계에서 모델을 학습시켜 주세요.", color="warning", className="py-1"), html.Div(), html.Div(), hide
    artifact = load_experiment_artifact(exp_id)
    df_saved = load_experiment_dataframe(exp_id)
    if artifact is None or df_saved is None:
        return None, dbc.Alert("❌ 저장된 모델을 불러오지 못했습니다.", color="danger", className="py-1"), html.Div(), html.Div(), hide

    trig = ctx.triggered_id
    try:
        if trig == "automl-test-upload" and upload_contents:
            _, b64 = upload_contents.split(",", 1)
            new_df = _read_tabular_bytes(base64.b64decode(b64), filename or "new_data.csv")
            src_txt = f"올린 파일 '{filename}'"
        else:
            _, new_df, _ = _extract_holdout_split(df_saved, artifact)
            src_txt = "분리해 둔 Test Data"

        model_name = (sel_store or {}).get("model") or artifact.best_model_name
        preds = artifact.predict(new_df, model_name=model_name)
        out_df = new_df.copy()
        out_df["AI_예측값"] = preds

        if artifact.cfg.problem_type != "regression":
            probs = artifact.predict_proba(new_df, model_name=model_name)
            if artifact.cfg.problem_type == "binary":
                out_df["양성_예측확률"] = np.round(np.asarray(probs, dtype=float).ravel(), 4)
            elif np.asarray(probs).ndim == 2:
                out_df["최대_예측확률"] = np.round(np.max(np.asarray(probs, dtype=float), axis=1), 4)

        metrics_ui = html.Div()
        t_col = artifact.cfg.target
        if test_mode == "compare" and t_col in new_df.columns and new_df[t_col].notna().any():
            valid_mask = new_df[t_col].notna().to_numpy()
            if artifact.cfg.problem_type == "regression":
                yt_ser = pd.to_numeric(new_df.loc[valid_mask, t_col], errors="coerce")
                fin_m = yt_ser.notna().to_numpy()
                yt = yt_ser.to_numpy(dtype=float)[fin_m]
                yp = np.asarray(preds[valid_mask], dtype=float).ravel()[fin_m]
                det = compute_detailed_metrics(yt, yp, None, "regression") if len(yt) > 0 else {}
            else:
                labels = artifact.class_labels
                valid_set = set(labels)
                lmap = {lbl: i for i, lbl in enumerate(labels)}
                # float 타깃(예: 1.0 → "1") 정규화 매핑으로 오채점 버그 해결!
                yt = np.array([lmap.get(_normalize_target_str(v, valid_set), 0) for v in new_df.loc[valid_mask, t_col]], dtype=int)
                yp = np.array([lmap.get(_normalize_target_str(v, valid_set), 0) for v in preds[valid_mask]], dtype=int)
                y_prob_v = artifact.predict_proba(new_df.loc[valid_mask], model_name=model_name)
                det = compute_detailed_metrics(yt, yp, y_prob_v, artifact.cfg.problem_type, class_labels=labels)
            cards = [
                dbc.Col(md=3, children=kpi_box(metric_kr_name(k), f"{v['value']:.4f}"))
                for k, v in det.items() if isinstance(v, dict) and "value" in v
            ]
            metrics_ui = dbc.Row(className="g-2", children=cards)

        pred_sid = save_session_df(out_df, prefix="pred")
        msg = dbc.Alert(f"✅ {src_txt} ({len(out_df):,}행) 예측 완료! (사용 모델: {model_name})", color="success", className="py-1 mb-0")
        table = make_datatable(out_df.head(50), page_size=8)
        return {"session_id": pred_sid}, msg, metrics_ui, table, {"display": "inline-block"}
    except Exception as e:
        return None, dbc.Alert(f"❌ 예측 중 오류가 발생했습니다: {e}", color="danger", className="py-1"), html.Div(), html.Div(), hide


@callback(
    Output("automl-dl-test-file", "data"),
    Input("automl-btn-dl-test-csv", "n_clicks"),
    State("automl-test-pred-store", "data"),
    State("automl-active-exp-id", "data"),
    prevent_initial_call=True,
)
def dl_test_predictions_csv(n, test_store, exp_id):
    if not n or not test_store:
        return no_update
    df_out = _load_df_from_store(test_store)
    if df_out is None:
        return no_update
    return dict(content="\ufeff" + df_out.to_csv(index=False), filename=f"{exp_id or 'automl'}_new_predictions.csv", type="text/csv;charset=utf-8")


@callback(
    Output("automl-download-file", "data"),
    Input("automl-btn-dl-pkl", "n_clicks"),
    Input("automl-btn-dl-html", "n_clicks"),
    Input("automl-btn-dl-excel", "n_clicks"),
    Input("automl-btn-dl-md", "n_clicks"),
    Input("automl-btn-dl-json", "n_clicks"),
    State("automl-active-exp-id", "data"),
    State("automl-selected-model-store", "data"),
    State("automl-save-model-alias", "value"),
    State("automl-save-model-memo", "value"),
    State("automl-domain-meta-store", "data"),
    State("automl-llm-output-md", "children"),
    prevent_initial_call=True,
)
def download_step8_artifacts(
    _n_pkl, _n_html, _n_xlsx, _n_md, _n_json, exp_id, sel_store, save_alias, save_memo, domain_meta, llm_text
):
    if not exp_id:
        return no_update
    bundle = get_experiment_bundle(exp_id)
    if not bundle:
        return no_update

    trig = ctx.triggered_id
    if trig == "automl-btn-dl-pkl":
        artifact = load_experiment_artifact(exp_id)
        if artifact is not None:
            sel_m = (sel_store or {}).get("model") or artifact.best_model_name
            raw_bytes = serialize_model_artifact_bytes(
                artifact,
                alias=str(save_alias or "").strip(),
                memo=str(save_memo or "").strip(),
                summary=bundle.get("summary") or {},
                selected_model=sel_m,
                exp_id=exp_id,
                domain_context_override=domain_meta if isinstance(domain_meta, dict) else None,
            )
            import re as _re
            safe_slug = _re.sub(r"[^0-9A-Za-z가-힣_-]+", "_", str(save_alias or "").strip()).strip("_")
            fname = f"{safe_slug}_{exp_id}.pkl" if safe_slug else f"{exp_id}_best_model.pkl"
            return dcc.send_bytes(raw_bytes, fname)
        art_path = bundle["meta"].get("artifact_path")
        if art_path and os.path.exists(art_path):
            return dcc.send_file(art_path, filename=f"{exp_id}_best_model.pkl")
        return no_update

    diag = bundle["diagnosis"]
    summary = bundle["summary"]
    narr = generate_korean_narrative(diag, summary)
    if isinstance(llm_text, str) and llm_text.startswith("위에서 엔진"):
        llm_text = None

    if trig == "automl-btn-dl-json":
        return dict(content=json.dumps(summary.get("config", {}), ensure_ascii=False, indent=2), filename=f"{exp_id}_config.json")
    if trig == "automl-btn-dl-md":
        md_str = build_markdown_summary(diag, summary, narr, llm_commentary=llm_text)
        return dict(content=md_str, filename=f"{exp_id}_report.md")
    if trig == "automl-btn-dl-excel":
        return dcc.send_bytes(build_excel_report_bytes(diag, summary), f"{exp_id}_report.xlsx")
    if trig == "automl-btn-dl-html":
        df_saved = load_experiment_dataframe(exp_id)
        artifact = load_experiment_artifact(exp_id)
        figs = {
            "1. 데이터 사전 진단": build_diagnosis_figure(df_saved, diag, theme="light") if df_saved is not None else None,
            "2. 모델 성적 비교": build_leaderboard_figure(summary, theme="light"),
            "3. 모델 성능 검증": build_evaluation_figure(summary, theme="light"),
            "4. 핵심 요인 중요도": build_explanation_figure(df_saved, artifact, summary, theme="light") if (df_saved is not None and artifact is not None) else None,
        }
        return dict(content=build_standalone_html_report(diag, summary, figs, narr, llm_commentary=llm_text), filename=f"{exp_id}_report.html")
    return no_update


@callback(
    Output("automl-llm-agy-box", "style"),
    Output("automl-llm-gemini-box", "style"),
    Output("automl-llm-internal-box", "style"),
    Input("automl-llm-mode", "value"),
)
def toggle_step8_llm_inputs(mode):
    show, hide = {"display": "block"}, {"display": "none"}
    return (
        show if mode == "antigravity" else hide,
        show if mode == "gemini" else hide,
        show if mode == "internal" else hide,
    )


@callback(
    Output("automl-agy-model", "options"),
    Output("automl-agy-model", "value"),
    Output("automl-agy-status-msg", "children"),
    Input("automl-llm-mode", "value"),
    Input("automl-btn-fetch-agy-models", "n_clicks"),
    State("automl-agy-model", "value"),
    prevent_initial_call=True,
)
def fetch_antigravity_models(mode, _n_clicks, cur_val):
    if ctx.triggered_id == "automl-llm-mode" and mode != "antigravity":
        return no_update, no_update, no_update
    sdk_st = check_antigravity_sdk_status()
    res = list_available_antigravity_models()
    opts = res["models"] + [{"label": "✏️ 모델명 직접 입력...", "value": "__custom__"}]
    valid_vals = {o["value"] for o in res["models"]}
    next_val = cur_val if cur_val in valid_vals else res["models"][0]["value"]
    sdk_prefix = f"SDK v{sdk_st['version']} · " if sdk_st["installed"] else "⚠️ SDK 미설치 · "
    if res["ok"]:
        return opts, next_val, html.Span(f"✅ {sdk_prefix}{res['message']}", className="text-success fw-semibold")
    return opts, next_val, html.Span(f"⚠️ {sdk_prefix}{res['message']}", className="text-warning fw-semibold")


@callback(
    Output("automl-prompt-preview-text", "children"),
    Input("automl-active-exp-id", "data"),
    Input("automl-selected-model-store", "data"),
    Input("automl-llm-question", "value"),
    Input("automl-domain-meta-store", "data"),
)
def update_step8_prompt_preview(exp_id, _sel_store, question, domain_meta):
    if not exp_id:
        return "먼저 6단계에서 AI 모델 학습을 완료하면 요약 프롬프트가 자동으로 생성됩니다."
    bundle = get_experiment_bundle(exp_id)
    if not bundle:
        return "실험 정보를 찾을 수 없습니다."
    saved_dom = (bundle.get("summary") or {}).get("domain_context") or {}
    cur_dom = domain_meta if isinstance(domain_meta, dict) else {}
    # 저장된 도메인 설명이 우선하되, 학습 후 1단계에서 추가 입력한 내용이 있으면 보강 반영
    merged_dom = {
        "dataset_description": saved_dom.get("dataset_description") or cur_dom.get("dataset_description") or "",
        "column_descriptions": {**(cur_dom.get("column_descriptions") or {}), **(saved_dom.get("column_descriptions") or {})},
    }
    return build_sanitized_prompt(
        bundle["diagnosis"],
        bundle["summary"],
        user_question=question or "",
        domain_context_override=merged_dom,
    )


@callback(
    Output("automl-agy-custom-wrap", "style"),
    Input("automl-agy-model", "value"),
)
def toggle_agy_custom_model(model_val):
    return {"display": "block"} if model_val == "__custom__" else {"display": "none"}


@callback(
    Output("automl-gemini-custom-wrap", "style"),
    Input("automl-gemini-model", "value"),
)
def toggle_gemini_custom_model(model_val):
    return {"display": "block"} if model_val == "__custom__" else {"display": "none"}


@callback(
    Output("automl-gemini-model", "options"),
    Output("automl-gemini-model", "value"),
    Output("automl-gemini-fetch-msg", "children"),
    Input("automl-llm-mode", "value"),
    Input("automl-btn-fetch-gemini-models", "n_clicks"),
    State("automl-llm-apikey", "value"),
    State("automl-gemini-model", "value"),
    prevent_initial_call=True,
)
def fetch_gemini_models(mode, _n_clicks, api_key, cur_val):
    if ctx.triggered_id == "automl-llm-mode" and mode != "gemini":
        return no_update, no_update, no_update
    res = list_available_gemini_models(api_key)
    if not res["ok"]:
        fallback_opts = [{"label": "✏️ 모델명 직접 입력...", "value": "__custom__"}]
        return fallback_opts, "__custom__", html.Span(f"⚠️ {res['message']}", className="text-danger")
    opts = res["models"] + [{"label": "✏️ 모델명 직접 입력...", "value": "__custom__"}]
    valid_vals = {o["value"] for o in res["models"]}
    next_val = cur_val if cur_val in valid_vals else res["models"][0]["value"]
    return opts, next_val, html.Span(f"✅ {res['message']}", className="text-success")


@callback(
    Output("automl-llm-status", "children"),
    Output("automl-llm-output-md", "children"),
    Input("automl-btn-ask-llm", "n_clicks"),
    State("automl-active-exp-id", "data"),
    State("automl-llm-mode", "value"),
    State("automl-agy-model", "value"),
    State("automl-agy-model-custom", "value"),
    State("automl-llm-apikey", "value"),
    State("automl-gemini-model", "value"),
    State("automl-gemini-model-custom", "value"),
    State("automl-internal-url", "value"),
    State("automl-internal-model", "value"),
    State("automl-internal-apikey", "value"),
    State("automl-llm-question", "value"),
    State("automl-domain-meta-store", "data"),
    prevent_initial_call=True,
)
def ask_step8_ai_assistant(
    _n, exp_id, mode, agy_model, agy_custom, gem_key, gem_model, gem_custom, int_url, int_model, int_key, question, domain_meta
):
    if not exp_id:
        msg = "⚠️ 먼저 6단계에서 모델을 학습시켜 주세요."
        return dbc.Alert(msg, color="warning", className="py-1 mb-0"), msg
    bundle = get_experiment_bundle(exp_id)
    if not bundle:
        msg = "⚠️ 실험 정보를 찾을 수 없습니다."
        return dbc.Alert(msg, color="warning", className="py-1 mb-0"), msg

    if mode == "antigravity":
        sel_gem = (agy_custom or "").strip() if agy_model == "__custom__" else (agy_model or "auto")
    else:
        sel_gem = (gem_custom or "").strip() if gem_model == "__custom__" else gem_model
    api_key = gem_key if mode == "gemini" else (int_key if mode == "internal" else "")
    saved_dom = (bundle.get("summary") or {}).get("domain_context") or {}
    cur_dom = domain_meta if isinstance(domain_meta, dict) else {}
    merged_dom = {
        "dataset_description": saved_dom.get("dataset_description") or cur_dom.get("dataset_description") or "",
        "column_descriptions": {**(cur_dom.get("column_descriptions") or {}), **(saved_dom.get("column_descriptions") or {})},
    }
    res = generate_ai_engineering_commentary(
        diagnosis=bundle["diagnosis"],
        summary=bundle["summary"],
        mode_override=mode,
        api_key_override=api_key,
        gemini_model_override=sel_gem,
        internal_url_override=int_url,
        internal_model_override=int_model,
        user_question=question or "",
        domain_context_override=merged_dom,
    )
    if res.get("success") and not res.get("fallback_used"):
        if res.get("truncated"):
            status = dbc.Alert(
                f"⚠️ [{res.get('mode_used')}] 해설 생성 완료 (출력 길이 제한 도달로 일부 생략 가능)",
                color="warning",
                className="py-1 mb-0 small fw-bold",
            )
        elif int(res.get("continuations", 0) or 0) > 0:
            status = dbc.Alert(
                f"✅ [{res.get('mode_used')}] 해설 생성 완료 (긴 리포트 자동 이어쓰기 완료)",
                color="success",
                className="py-1 mb-0 small fw-bold",
            )
        else:
            status = dbc.Alert(f"✅ [{res.get('mode_used')}] 해설 생성 완료", color="success", className="py-1 mb-0 small fw-bold")
    elif res.get("fallback_used"):
        status = dbc.Alert(f"⚠️ {res.get('mode_used')} — {res.get('error_detail') or '자동 폴백'}", color="warning", className="py-1 mb-0 small fw-bold")
    else:
        status = dbc.Alert(f"ℹ️ {res.get('mode_used')}", color="info", className="py-1 mb-0 small")
    return status, res.get("commentary", "")


@callback(
    Output("app-handoff-store", "data", allow_duplicate=True),
    Output("automl-handoff-msg", "children"),
    Input("automl-btn-handoff-doe", "n_clicks"),
    State("automl-active-exp-id", "data"),
    prevent_initial_call=True,
)
def handoff_step8_to_doe(n_clicks, exp_id):
    if not n_clicks or not exp_id:
        return no_update, no_update
    bundle = get_experiment_bundle(exp_id)
    if not bundle:
        return no_update, dbc.Alert("먼저 AutoML 학습을 완료해 주세요.", color="warning")

    summary = bundle["summary"]
    fi_list = summary.get("feature_importance", [])
    f_ranges = summary.get("feature_ranges", {})

    doe_factors = []
    for r in fi_list:
        f_name = r["feature"]
        f_info = f_ranges.get(f_name, {})
        if f_info.get("type") == "numeric":
            lo = round(float(f_info.get("min", 0.0)), 3)
            hi = round(float(f_info.get("max", 1.0)), 3)
            if hi <= lo:
                hi = round(lo + 1.0, 3)
            doe_factors.append({
                "name": f_name,
                "unit": "",
                "low": lo,
                "center": round(float(f_info.get("median", 0.5 * (lo + hi))), 3),
                "high": hi,
            })
        if len(doe_factors) >= 5:
            break

    if len(doe_factors) < 2:
        return no_update, dbc.Alert(
            f"⚠️ 실험계획법(DOE)은 최소 2개 이상의 연속형(숫자) 공정 인자가 필요합니다. (현재 감지된 수치형 핵심 인자: {len(doe_factors)}개)",
            color="warning",
            className="py-2 mb-0",
        )

    payload = {
        "source": "automl",
        "exp_id": exp_id,
        "target_name": summary.get("target", "반응치"),
        "target_unit": "",
        "recommended_design": "rsm_ccd" if len(doe_factors) <= 4 else "full",
        "factors": doe_factors,
    }
    alert = dbc.Alert(
        [
            html.B(f"✅ 핵심 인자 {len(doe_factors)}개({', '.join(f['name'] for f in doe_factors)})를 실험계획법(DOE)으로 보냈습니다! "),
            dcc.Link("👉 실험 설계(DOE) 화면으로 이동하기", href="/doe-design", className="fw-bold ms-2"),
        ],
        color="success",
        className="py-2 mb-0",
    )
    return payload, alert
