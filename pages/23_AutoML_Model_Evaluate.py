# -*- coding: utf-8 -*-
"""
저장 모델 불러오기 · 구조/파라미터·sklearn 재현 코드 확인 · 별도 외부 Test Data 평가 페이지
(pages/23_AutoML_Model_Evaluate.py)
경로: /automl/evaluate

핵심 기능:
1. 저장된 모델 불러오기: 로컬 .pkl 파일 안전 업로드(_SafeModelUnpickler) 또는 서버 실험 레지스트리 선택
2. 모델 투명성(화이트박스): 아티팩트 내 모든 모델 종류, 실제 클래스, K-Fold 수, 앙상블 가중치,
   전체 하이퍼파라미터(핵심 표 + 전체 get_params() JSON), 전처리·파생변수 설계도 및
   복사·다운로드 가능한 순수 Python / scikit-learn 재현 코드 자동 생성
3. 별도 외부 Test Data 독립 평가: 입력 스키마·학습 범위 이탈(외삽)·미지 범주 드리프트 진단,
   정답 열 자동/수동 매핑(또는 정답 없는 순수 예측), 회귀/분류 3종 평가 그래프,
   이진 분류 임계값 실시간 조정, 내부 전체 모델 일괄 비교, 오차 상위/오분류 분석 및 CSV/Excel/HTML/MD 내보내기
"""

import base64
from collections import OrderedDict
import copy
import io
import json
import re
import threading
from typing import Any, Dict, List, Optional, Tuple

import dash
from dash import Input, Output, State, callback, clientside_callback, ctx, dcc, html, no_update
import dash_bootstrap_components as dbc
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from omt_automl.engine_runner import TrainedExperimentArtifact, _extract_holdout_split
from omt_automl.llm_assist import (
    build_external_eval_sanitized_prompt,
    check_antigravity_sdk_status,
    generate_external_eval_ai_commentary,
    list_available_antigravity_models,
    list_available_gemini_models,
)
from omt_automl.model_eval import (
    build_external_eval_html,
    build_external_eval_markdown,
    build_external_eval_narrative,
    compare_all_models_on_dataframe,
    compute_external_permutation_importance,
    evaluate_artifact_on_dataframe,
    generate_model_reproduction_code,
    inspect_artifact_models,
    load_model_artifact_bytes,
)
from omt_automl.plots import (
    apply_chart_theme,
    build_eval_actual_vs_pred_figure,
    build_eval_class_report_figure,
    build_eval_confusion_matrix_figure,
    build_eval_error_hist_figure,
    build_eval_residuals_figure,
    build_eval_roc_pr_figure,
    build_external_model_compare_figure,
    build_feature_importance_bar_figure,
    build_nn_loss_curve_figure,
    build_pdp_single_figure,
    build_sequence_actual_vs_pred_figure,
    get_theme_palette,
)
from omt_automl.registry import (
    get_experiment_bundle,
    list_experiments,
    load_experiment_artifact,
    load_experiment_dataframe,
    register_imported_artifact,
)
from omt_automl.reporting import _sanitize_excel_df
from omt_automl.session_cache import (
    load_session_artifact,
    load_session_df,
    save_session_artifact,
    save_session_df,
)
from omt_automl.ui_panels import chart_guide, kpi_box, make_datatable, metric_kr_name


dash.register_page(
    __name__,
    path="/automl/evaluate",
    name="모델 불러오기 · Test 평가",
    title="저장 모델 불러오기 · 파라미터 확인 · 외부 Test 평가 - Open Minitab",
)


def _read_tabular_bytes(raw: bytes, filename: str) -> pd.DataFrame:
    """업로드된 CSV 또는 Excel 바이트를 DataFrame으로 안전하게 읽습니다."""
    name = (filename or "").lower()
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(raw))
    for enc in ("utf-8-sig", "utf-8", "cp949"):
        try:
            return pd.read_csv(io.StringIO(raw.decode(enc)), sep=None, engine="python")
        except Exception:
            continue
    raise ValueError("파일을 읽을 수 없습니다. CSV(UTF-8/CP949) 또는 Excel(.xlsx) 파일인지 확인해 주세요.")


def _resolve_active_artifact(model_store: Optional[Dict[str, Any]]) -> Tuple[Optional[TrainedExperimentArtifact], Dict[str, Any]]:
    """현재 로드된 모델 스토어에서 (TrainedExperimentArtifact, 참고 summary 메타)를 복원합니다."""
    if not isinstance(model_store, dict):
        return None, {}
    src = model_store.get("source")
    if src == "upload":
        art = load_session_artifact(model_store.get("session_id"))
        if isinstance(art, TrainedExperimentArtifact):
            return art, {}
        return None, {}
    if src == "registry":
        exp_id = model_store.get("exp_id")
        if not exp_id:
            return None, {}
        art = load_experiment_artifact(exp_id)
        bundle = get_experiment_bundle(exp_id)
        summary = (bundle or {}).get("summary") or {}
        if art is not None and summary and not getattr(art, "saved_meta", None):
            # 레지스트리 실험을 불러온 경우 학습 당시 기준 지표를 참고 메타로 보충
            art.saved_meta = {  # type: ignore[attr-defined]
                "alias": summary.get("exp_name", art.cfg.exp_name),
                "memo": summary.get("memo", ""),
                "saved_at": summary.get("created_at", ""),
                "source_exp_id": exp_id,
                "reference_test_metrics": summary.get("test_metrics") or {},
            }
        return art, summary
    return None, {}


# 외부 Test 평가 · 후보 모델 비교 · 순열 중요도 서버 LRU 캐시 (정렬/스타일/단일 확대/AI 자문 시 즉시 응답)
_EXT_EVAL_CACHE_LOCK = threading.Lock()
_EXT_EVAL_CACHE: "OrderedDict[Tuple[Any, ...], Dict[str, Any]]" = OrderedDict()
_EXT_EVAL_CACHE_MAX = 12


def _get_or_compute_external_eval_bundle(
    model_store: Dict[str, Any],
    test_store: Dict[str, Any],
    art: TrainedExperimentArtifact,
    df_test: pd.DataFrame,
    sel_model: str,
    eff_target: Optional[str],
    eff_th: Optional[float],
) -> Dict[str, Any]:
    """외부 Test 평가·후보 모델 일괄 비교·순열 중요도 결과를 LRU 캐시에서 조회하거나 계산합니다."""
    m_key = (
        str(model_store.get("source") or ""),
        str(model_store.get("session_id") or ""),
        str(model_store.get("exp_id") or ""),
    )
    cache_key = (
        m_key,
        str(test_store.get("session_id") or ""),
        str(sel_model or ""),
        str(eff_target or "__NONE__"),
        round(float(eff_th), 4) if eff_th is not None else None,
    )
    with _EXT_EVAL_CACHE_LOCK:
        hit = _EXT_EVAL_CACHE.get(cache_key)
        if hit is not None:
            _EXT_EVAL_CACHE.move_to_end(cache_key)
            return hit

    eval_res = evaluate_artifact_on_dataframe(
        art, df_test, model_name=sel_model, target_col=eff_target, threshold_override=eff_th
    )
    info = inspect_artifact_models(art)
    cmp_df = (
        compare_all_models_on_dataframe(art, df_test, target_col=eff_target, threshold_override=eff_th)
        if (eval_res.get("has_target") and len(info["models"]) >= 2)
        else pd.DataFrame()
    )
    fi_res = compute_external_permutation_importance(
        art,
        df_test,
        target_col=eff_target if eval_res.get("has_target") else None,
        model_name=sel_model,
        n_repeats=6,
        max_rows=400,
    )
    src_name = str(test_store.get("filename") or "외부 Test Data")
    narrative_md = build_external_eval_narrative(
        artifact=art,
        eval_res=eval_res,
        model_compare_df=cmp_df,
        fi_rows=fi_res.get("rows") or [],
        test_source_name=src_name,
    )
    bundle = {
        "info": info,
        "eval_res": eval_res,
        "cmp_df": cmp_df,
        "fi_res": fi_res,
        "narrative_md": narrative_md,
        "src_name": src_name,
    }
    with _EXT_EVAL_CACHE_LOCK:
        _EXT_EVAL_CACHE[cache_key] = bundle
        _EXT_EVAL_CACHE.move_to_end(cache_key)
        while len(_EXT_EVAL_CACHE) > _EXT_EVAL_CACHE_MAX:
            _EXT_EVAL_CACHE.popitem(last=False)
    return bundle


def _clone_eval_figure_for_single(raw_fig: Any, height: int = 520) -> Dict[str, Any]:
    """단일 확대 뷰 전용으로 Figure를 안전하게 깊은 복사하고 확대 높이(520px)를 적용합니다."""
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


def _build_pred_only_figures(
    eval_res: Dict[str, Any],
    target_name: str,
    theme: str = "light",
    seq_style: str = "scatter",
    seq_sort: str = "asc",
) -> Tuple[go.Figure, go.Figure, go.Figure]:
    """정답 열이 없는 순수 예측 모드용 그래프 3종(예측값 분포, 불확실성 분포, 예측값 순서 추세)을 생성합니다."""
    pal = get_theme_palette(theme)
    pred_df = eval_res.get("pred_df")
    ptype = eval_res.get("problem_type", "regression")

    fig1 = go.Figure()
    if pred_df is not None and "AI_예측값" in pred_df.columns:
        if ptype == "regression":
            vals = pd.to_numeric(pred_df["AI_예측값"], errors="coerce").dropna()
            fig1.add_trace(go.Histogram(x=vals, nbinsx=min(35, max(10, int(np.sqrt(max(1, len(vals)))))), marker_color=pal["primary"], opacity=0.85, name="예측값"))
            fig1.update_layout(title=f"📊 예측값({target_name}) 분포", xaxis_title=f"AI 예측 {target_name}", yaxis_title="건수")
        else:
            vc = pred_df["AI_예측값"].astype(str).value_counts()
            fig1.add_trace(go.Bar(x=vc.index.tolist(), y=vc.values.tolist(), marker_color=pal["primary"], text=vc.values.tolist(), textposition="auto", name="예측 건수"))
            fig1.update_layout(title=f"📊 예측 클래스({target_name}) 분포", xaxis_title="예측 클래스", yaxis_title="건수")
    apply_chart_theme(fig1, theme=theme, height=360)

    fig2 = go.Figure()
    if pred_df is not None and "예측불확실성_Std" in pred_df.columns:
        stds = pd.to_numeric(pred_df["예측불확실성_Std"], errors="coerce").dropna()
        fig2.add_trace(go.Histogram(x=stds, nbinsx=min(30, max(8, int(np.sqrt(max(1, len(stds)))))), marker_color=pal["purple"], opacity=0.85, name="예측 불확실성(Std)"))
        fig2.update_layout(title="📏 예측 불확실성(Fold/앙상블 표준편차) 분포", xaxis_title="예측 불확실성 (Std · 작을수록 모델 합의 높음)", yaxis_title="건수")
    apply_chart_theme(fig2, theme=theme, height=360)

    fig3 = go.Figure()
    if pred_df is not None and "AI_예측값" in pred_df.columns and ptype == "regression":
        arr = pd.to_numeric(pred_df["AI_예측값"], errors="coerce").to_numpy(dtype=float)
        orig_idx = np.arange(1, len(arr) + 1, dtype=int)
        ok = np.isfinite(arr)
        arr, orig_idx = arr[ok], orig_idx[ok]
        s_key = str(seq_sort or "asc").lower().strip()
        if s_key == "desc":
            oidx = np.argsort(-arr, kind="mergesort")
            s_lbl = "예측값 내림차순"
        elif s_key == "org":
            oidx = np.arange(len(arr), dtype=int)
            s_lbl = "원본 순서(org)"
        else:
            oidx = np.argsort(arr, kind="mergesort")
            s_lbl = "예측값 오름차순"
        arr, orig_idx = arr[oidx], orig_idx[oidx]
        seq = np.arange(1, len(arr) + 1)
        use_line = (str(seq_style or "scatter").lower().strip() == "line")
        mode_s = ("lines+markers" if len(arr) <= 300 else "lines") if use_line else "markers"
        fig3.add_trace(
            go.Scatter(
                x=seq,
                y=arr,
                mode=mode_s,
                name="AI 예측값",
                line=dict(color=pal["primary"], width=2.0),
                marker=dict(size=6 if len(arr) <= 200 else 4.2, color=pal["primary"], opacity=0.85),
                customdata=orig_idx,
                hovertemplate="순번 #%{x} (원본 #%{customdata:.0f})<br>예측값: <b>%{y:.4f}</b><extra></extra>",
            )
        )
        fig3.update_xaxes(title_text=f"{s_lbl} (총 {len(arr):,}건)", rangeslider=dict(visible=(len(arr) > 80), thickness=0.07))
        fig3.update_yaxes(title_text=f"AI 예측 {target_name}")
        apply_chart_theme(fig3, theme=theme, height=380, title_text=f"📈 순수 예측값 순서 추세 ({'선 연결' if use_line else '산점도'} · {s_lbl})")
    else:
        apply_chart_theme(fig3, theme=theme, height=340, title_text="📈 순수 예측 추세 (회귀 전용)")
    return fig1, fig2, fig3


def _build_eval_figures_for_res(
    eval_res: Dict[str, Any],
    target_name: str,
    theme: str = "light",
    seq_style: str = "scatter",
    seq_sort: str = "asc",
    cmp_df: Optional[pd.DataFrame] = None,
    fi_rows: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, go.Figure]:
    """보고서 내보내기(HTML)용 전체 평가·비교·중요도 Plotly 그래프 딕셔너리를 생성합니다."""
    out: Dict[str, go.Figure] = {}
    if not eval_res.get("has_target"):
        f1, f2, f3 = _build_pred_only_figures(eval_res, target_name, theme=theme, seq_style=seq_style, seq_sort=seq_sort)
        out["1. 예측 결과 분포"] = f1
        out["2. 예측 불확실성 분포"] = f2
        if eval_res.get("problem_type") == "regression":
            out["3. 순수 예측값 순서 추세"] = f3
    elif eval_res.get("problem_type") == "regression":
        out["1. 실제값 vs AI 예측값 산점도"] = build_eval_actual_vs_pred_figure(eval_res, target_name=target_name, theme=theme)
        out["2. 예측 오차(잔차) 패턴"] = build_eval_residuals_figure(eval_res, theme=theme)
        out["3. 오차 크기 분포"] = build_eval_error_hist_figure(eval_res, theme=theme)
        out["4. 순서별 실제값 vs AI 예측값 비교"] = build_sequence_actual_vs_pred_figure(
            y_true=eval_res.get("y_true") or [],
            y_pred=eval_res.get("y_pred") or [],
            target_name=target_name,
            dataset_label="외부 Test Data",
            model_label=str(eval_res.get("model_name") or "AI 모델"),
            theme=theme,
            height=410,
            chart_style=seq_style,
            sort_by=seq_sort,
        )
    else:
        out["1. 맞힘·틀림 표 (혼동 행렬)"] = build_eval_confusion_matrix_figure(eval_res, theme=theme)
        out["2. 클래스별 정밀도·재현율·F1"] = build_eval_class_report_figure(eval_res, theme=theme)
        out["3. 구별력 곡선 (ROC / PR)"] = build_eval_roc_pr_figure(eval_res, theme=theme)

    if cmp_df is not None and not cmp_df.empty and len(cmp_df) >= 2:
        out["후보 모델별 외부 Test 성능 비교"] = build_external_model_compare_figure(
            cmp_df,
            problem_type=str(eval_res.get("problem_type", "regression")),
            highlight_model=str(eval_res.get("model_name") or ""),
            theme=theme,
        )
    if fi_rows:
        out["핵심 영향 요인 순위 (순열 중요도)"] = build_feature_importance_bar_figure(fi_rows, theme=theme)
    return out


def _lower_is_better_metric(metric_key: str) -> bool:
    return str(metric_key).upper() in ("RMSE", "MAE", "MAPE(%)", "LOG_LOSS")


def layout() -> html.Div:
    return dbc.Container(
        fluid=True,
        className="py-3",
        children=[
            dcc.Store(id="eval-model-store", storage_type="memory"),
            dcc.Store(id="eval-test-store", storage_type="memory"),
            dcc.Download(id="eval-dl-code-file"),
            dcc.Download(id="eval-dl-result-file"),

            # 상단 히어로 배너
            html.Div(
                className="automl-hero-banner",
                children=[
                    dbc.Row(
                        align="center",
                        children=[
                            dbc.Col(
                                md=8,
                                children=[
                                    html.H3("🧪 저장 모델 불러오기 · 파라미터 분석 · 외부 Test 평가", className="fw-bold mb-1"),
                                    html.P(
                                        "학습 후 저장해 둔 모델(.pkl) 또는 과거 실험을 다시 불러와 내부 알고리즘·전체 하이퍼파라미터와 순수 scikit-learn 재현 코드를 확인하고, "
                                        "별도로 준비한 외부 Test Data의 성능을 정밀 평가합니다.",
                                        className="mb-0 opacity-90",
                                    ),
                                ],
                            ),
                            dbc.Col(
                                md=4,
                                className="text-md-end mt-3 mt-md-0",
                                children=dbc.ButtonGroup([
                                    dbc.Button("🤖 AutoML 학습", href="/automl", color="light", size="sm", outline=True),
                                    dbc.Button("🗂️ 실험 이력 비교", href="/automl/experiments", color="light", size="sm", outline=True),
                                    dbc.Button("🎯 예측·역설계", href="/automl/predict", color="warning", size="sm"),
                                ]),
                            ),
                        ],
                    ),
                ],
            ),

            # =========================================================
            # 섹션 1: 저장된 모델 불러오기
            # =========================================================
            html.Div(
                className="automl-card",
                children=[
                    html.H5("1️⃣ 저장된 모델 불러오기", className="fw-bold mb-2"),
                    dbc.Row(
                        className="g-3 align-items-end mb-2",
                        children=[
                            dbc.Col(md=5, children=[
                                dbc.Label("불러오기 방식 선택", className="small fw-bold mb-1"),
                                dcc.RadioItems(
                                    id="eval-model-source",
                                    value="upload",
                                    labelClassName="automl-choice-inline",
                                    options=[
                                        {"label": "📦 로컬 모델 파일 (.pkl) 올리기", "value": "upload"},
                                        {"label": "🗂️ 저장된 실험 목록에서 선택", "value": "registry"},
                                    ],
                                ),
                            ]),
                            dbc.Col(md=7, children=[
                                html.Div(
                                    id="eval-upload-wrap",
                                    children=[
                                        dbc.Label("저장해 둔 Open Minitab 모델 파일 (.pkl)", className="small fw-bold mb-1"),
                                        dcc.Upload(
                                            id="eval-model-upload",
                                            children=html.Div([
                                                "모델 파일(.pkl)을 끌어다 놓거나 ",
                                                html.B("클릭하여 선택", className="text-primary"),
                                                html.Small(" (보안 화이트리스트 검증 자동 적용)", className="text-muted ms-1"),
                                            ]),
                                            style={
                                                "width": "100%", "padding": "9px 12px", "borderWidth": "1px",
                                                "borderStyle": "dashed", "borderRadius": "8px", "textAlign": "center", "cursor": "pointer",
                                            },
                                            multiple=False,
                                        ),
                                    ],
                                ),
                                html.Div(
                                    id="eval-reg-wrap",
                                    style={"display": "none"},
                                    children=dbc.Row(
                                        className="g-2 align-items-end",
                                        children=[
                                            dbc.Col(md=9, children=[
                                                dbc.Label("저장된 실험 모델 선택", className="small fw-bold mb-1"),
                                                dcc.Dropdown(id="eval-reg-exp-select", placeholder="불러올 과거 실험을 선택하세요"),
                                            ]),
                                            dbc.Col(md=3, children=[
                                                dbc.Button("🔄 목록 새로고침", id="eval-btn-refresh-reg", color="secondary", outline=True, size="sm", className="w-100"),
                                            ]),
                                        ],
                                    ),
                                ),
                            ]),
                        ],
                    ),
                    html.Div(id="eval-model-load-msg", className="mb-2"),
                    # 로컬 업로드 모델을 서버 실험 목록에 영구 보관하는 선택 패널
                    html.Details(
                        id="eval-import-register-wrap",
                        style={"display": "none"},
                        className="automl-subcard py-2 px-3 mb-2",
                        children=[
                            html.Summary("📌 이 로컬 모델(.pkl)을 서버 실험 목록에도 영구 보관하기 (선택)", className="small fw-bold", style={"cursor": "pointer"}),
                            dbc.Row(
                                className="g-2 align-items-end mt-1",
                                children=[
                                    dbc.Col(md=4, children=[
                                        dbc.Label("보관할 모델 별칭", className="small fw-bold mb-1"),
                                        dbc.Input(id="eval-import-alias", placeholder="비우면 파일 내 이름 사용", size="sm"),
                                    ]),
                                    dbc.Col(md=5, children=[
                                        dbc.Label("보관 메모", className="small fw-bold mb-1"),
                                        dbc.Input(id="eval-import-memo", placeholder="예: 품질팀 공유 v2 모델", size="sm"),
                                    ]),
                                    dbc.Col(md=3, children=[
                                        dbc.Button("📌 실험 목록에 보관", id="eval-btn-register-imported", color="primary", outline=True, size="sm", className="w-100 fw-bold"),
                                    ]),
                                ],
                            ),
                            html.Div(id="eval-register-msg", className="small mt-2"),
                        ],
                    ),
                    # 모델 요약 KPI 및 서브모델 선택
                    html.Div(id="eval-model-summary-div", className="mb-2"),
                    dbc.Row(
                        className="g-2 align-items-end",
                        children=[
                            dbc.Col(md=6, children=[
                                dbc.Label("🔍 파라미터 조회 및 평가에 사용할 내부 모델 선택", className="small fw-bold mb-1"),
                                dcc.Dropdown(
                                    id="eval-submodel-select",
                                    placeholder="먼저 위에서 모델을 불러오세요",
                                    clearable=False,
                                ),
                            ]),
                            dbc.Col(md=6, children=[
                                html.Small(
                                    "💡 하나의 저장 파일(.pkl)에는 앙상블(WeightedEnsemble_L2)과 모든 개별 후보 모델이 함께 들어 있습니다. "
                                    "아래에서 각 모델의 정확한 파라미터와 순수 scikit-learn 재현 코드를 보고 직접 구현해 볼 수 있습니다.",
                                    className="text-muted d-block",
                                ),
                            ]),
                        ],
                    ),
                ],
            ),

            # =========================================================
            # 섹션 2: 모델 종류 · 전체 하이퍼파라미터 & 순수 sklearn 재현 코드
            # =========================================================
            html.Div(
                className="automl-card",
                children=[
                    html.H5("2️⃣ 모델 종류 · 상세 하이퍼파라미터 & 순수 sklearn 재현 코드", className="fw-bold mb-2"),
                    dbc.Tabs(
                        active_tab="tab-overview",
                        children=[
                            dbc.Tab(
                                label="📋 전체 모델 종류 · 클래스 · 가중치",
                                tab_id="tab-overview",
                                className="pt-3",
                                children=html.Div(
                                    id="eval-models-overview-div",
                                    children=dbc.Alert("먼저 1단계에서 저장된 모델을 불러오면 포함된 모든 알고리즘과 클래스 정보가 표시됩니다.", color="secondary", className="py-2 mb-0 small"),
                                ),
                            ),
                            dbc.Tab(
                                label="⚙️ 선택 모델 파라미터 · 전처리 설계도",
                                tab_id="tab-params",
                                className="pt-3",
                                children=html.Div(
                                    id="eval-model-params-div",
                                    children=dbc.Alert("모델을 불러오면 선택 모델의 하이퍼파라미터, Scaler/Encoder, 입력 피처 구조가 표시됩니다.", color="secondary", className="py-2 mb-0 small"),
                                ),
                            ),
                            dbc.Tab(
                                label="📖 데이터 설명 · 컬럼 사전 · 피처 엔지니어링",
                                tab_id="tab-domain-fe",
                                className="pt-3",
                                children=html.Div(
                                    id="eval-domain-fe-div",
                                    children=dbc.Alert("모델을 불러오면 함께 저장된 데이터 설명, 컬럼 사전(의미·단위), 피처 엔지니어링(파생 변수·수식·출처·CV 변화)이 표시됩니다.", color="secondary", className="py-2 mb-0 small"),
                                ),
                            ),
                            dbc.Tab(
                                label="💻 순수 Python / sklearn 재현 코드",
                                tab_id="tab-code",
                                className="pt-3",
                                children=[
                                    dbc.Row(
                                        className="g-2 align-items-center mb-2",
                                        children=[
                                            dbc.Col(md=7, children=[
                                                dcc.RadioItems(
                                                    id="eval-code-mode",
                                                    value="exact",
                                                    labelClassName="automl-choice-inline",
                                                    options=[
                                                        {"label": "🔧 동일 라이브러리 재현 코드 (LightGBM/XGB/CatBoost/sklearn + 실제 파라미터)", "value": "exact"},
                                                        {"label": "📐 순수 scikit-learn 단독 재현 코드 (외부 ML 패키지 없이 sklearn만 사용)", "value": "pure_sklearn"},
                                                    ],
                                                ),
                                            ]),
                                            dbc.Col(md=5, className="text-md-end", children=[
                                                html.Span(
                                                    className="d-inline-flex align-items-center gap-2",
                                                    children=[
                                                        dcc.Clipboard(
                                                            id="eval-repro-code-clip",
                                                            content="",
                                                            title="코드 복사",
                                                            className="btn btn-outline-primary btn-sm",
                                                        ),
                                                        dbc.Button("📥 .py 코드 파일 다운로드", id="eval-btn-dl-code", color="primary", size="sm"),
                                                    ],
                                                ),
                                            ]),
                                        ],
                                    ),
                                    html.Pre(
                                        id="eval-repro-code-pre",
                                        children="# 먼저 1단계에서 모델을 불러오면 재현 가능한 Python 코드가 자동으로 생성됩니다.",
                                        className="p-3 rounded border small mb-0",
                                        style={
                                            "maxHeight": "460px",
                                            "overflowY": "auto",
                                            "whiteSpace": "pre",
                                            "backgroundColor": "#0f172a",
                                            "color": "#e2e8f0",
                                            "fontFamily": "Consolas, 'Courier New', monospace",
                                        },
                                    ),
                                ],
                            ),
                        ],
                    ),
                ],
            ),

            # =========================================================
            # 섹션 3: 별도 외부 Test Data 업로드 & 독립 평가
            # =========================================================
            html.Div(
                className="automl-card",
                children=[
                    html.H5("3️⃣ 별도 Test Data 불러오기 및 독립 평가", className="fw-bold mb-2"),
                    dbc.Row(
                        className="g-3 align-items-end mb-2",
                        children=[
                            dbc.Col(md=5, children=[
                                dbc.Label("별도 Test Data 업로드 (CSV / Excel)", className="small fw-bold mb-1"),
                                dcc.Upload(
                                    id="eval-test-upload",
                                    children=html.Div([
                                        "평가할 Test Data(CSV/XLSX)를 끌어다 놓거나 ",
                                        html.B("클릭하여 선택", className="text-primary"),
                                    ]),
                                    style={
                                        "width": "100%", "padding": "9px 12px", "borderWidth": "1px",
                                        "borderStyle": "dashed", "borderRadius": "8px", "textAlign": "center", "cursor": "pointer",
                                    },
                                    multiple=False,
                                ),
                            ]),
                            dbc.Col(md=4, children=[
                                dbc.Label("정답(Target) 열 지정 (컬럼명이 달라도 직접 선택 가능)", className="small fw-bold mb-1"),
                                dcc.Dropdown(
                                    id="eval-target-col-select",
                                    options=[{"label": "정답 열 없음 (순수 예측만 실행)", "value": "__NONE__"}],
                                    value="__NONE__",
                                    clearable=False,
                                ),
                            ]),
                            dbc.Col(md=3, children=[
                                dbc.Button(
                                    "🧪 기존 Hold-out Test로 바로 체험",
                                    id="eval-btn-use-holdout",
                                    color="secondary",
                                    outline=True,
                                    size="sm",
                                    className="w-100",
                                    style={"display": "none"},
                                ),
                            ]),
                        ],
                    ),
                    # 이진 분류 전용 결정 임계값 실시간 슬라이더
                    html.Div(
                        id="eval-th-wrap",
                        style={"display": "none"},
                        className="automl-subcard py-2 px-3 mb-2",
                        children=[
                            dbc.Row(
                                className="align-items-center g-2",
                                children=[
                                    dbc.Col(md=4, children=html.Div(id="eval-th-label", className="small fw-bold")),
                                    dbc.Col(md=8, children=dcc.Slider(
                                        id="eval-th-slider",
                                        min=0.05, max=0.95, step=0.01, value=0.5,
                                        marks={0.1: "0.1", 0.3: "0.3", 0.5: "0.5", 0.7: "0.7", 0.9: "0.9"},
                                        tooltip={"placement": "bottom", "always_visible": False},
                                    )),
                                ],
                            ),
                        ],
                    ),
                    html.Div(id="eval-test-upload-msg", className="mb-2"),
                    html.Div(id="eval-schema-drift-div", className="mb-2"),
                    html.Div(
                        id="eval-export-bar",
                        style={"display": "none"},
                        className="d-flex flex-wrap gap-2 mb-3",
                        children=[
                            dbc.Button("📥 예측·오차 결과 CSV", id="eval-btn-dl-csv", color="primary", size="sm"),
                            dbc.Button("📊 예측·오차 결과 Excel (.xlsx)", id="eval-btn-dl-xlsx", color="success", size="sm"),
                            dbc.Button("🌐 독립 평가 보고서 (.html · 그래프·AI 해설 포함)", id="eval-btn-dl-html", color="dark", size="sm"),
                            dbc.Button("📄 평가 요약 (.md · AI 해설 포함)", id="eval-btn-dl-md", color="secondary", size="sm"),
                        ],
                    ),
                    # KPI 카드 / 안내 배너
                    html.Div(
                        id="eval-kpi-div",
                        className="mb-3",
                        children=dbc.Alert(
                            "1단계에서 모델을 불러온 뒤 Test Data(CSV/Excel)를 올리면 성능 지표, 다양한 시각화 그래프, 모델별 비교, XAI 해석, AI 엔지니어링 자문이 즉시 표시됩니다.",
                            color="secondary",
                            className="py-2 mb-0 small",
                        ),
                    ),
                    # 그래프 보기 방식 & 순서 비교 컨트롤 바 (평가 실행 후 표시)
                    html.Div(
                        id="eval-chart-controls",
                        style={"display": "none"},
                        className="automl-subcard mb-3",
                        children=[
                            dbc.Row(
                                align="center",
                                className="g-2",
                                children=[
                                    dbc.Col(md=6, children=[
                                        dbc.Label("그래프 보는 방식 고르기", className="fw-bold small mb-1"),
                                        dcc.RadioItems(
                                            id="eval-view-mode",
                                            value="all",
                                            labelClassName="automl-choice-inline",
                                            options=[
                                                {"label": "📊 모든 그래프 한눈에 보기", "value": "all"},
                                                {"label": "🔍 그래프 하나만 크게 보기", "value": "single"},
                                            ],
                                        ),
                                    ]),
                                    dbc.Col(md=6, id="eval-single-wrap", style={"display": "none"}, children=[
                                        dbc.Label("크게 볼 그래프 고르기", className="fw-bold small mb-1"),
                                        dcc.Dropdown(
                                            id="eval-single-pick",
                                            value=1,
                                            clearable=False,
                                            options=[
                                                {"label": "1번 그래프", "value": 1},
                                                {"label": "2번 그래프", "value": 2},
                                                {"label": "3번 그래프", "value": 3},
                                                {"label": "4번 그래프", "value": 4},
                                                {"label": "5번 그래프", "value": 5},
                                            ],
                                        ),
                                    ]),
                                    dbc.Col(md=12, id="eval-seq-ctrl-wrap", style={"display": "none"}, children=[
                                        dbc.Row(
                                            className="g-2 align-items-end pt-1 border-top",
                                            children=[
                                                dbc.Col(md=6, children=[
                                                    dbc.Label("순서별 실제값 vs AI 예측값 그래프 형태 (회귀 전용)", className="fw-bold small mb-1 d-block"),
                                                    dcc.RadioItems(
                                                        id="eval-seq-style",
                                                        value="scatter",
                                                        labelClassName="automl-choice-inline",
                                                        options=[
                                                            {"label": "🔵 산점도", "value": "scatter"},
                                                            {"label": "📈 선 연결", "value": "line"},
                                                        ],
                                                    ),
                                                ]),
                                                dbc.Col(md=6, children=[
                                                    dbc.Label("순서 비교 그래프 실제값 정렬 기준 (추세 확인)", className="fw-bold small mb-1 d-block"),
                                                    dcc.Dropdown(
                                                        id="eval-seq-sort",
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
                    # 평가 결과 그래프 본문 (그리드 뷰와 전용 단일 확대 뷰 DOM 분리로 높이 0px 붕괴·사라짐 차단)
                    html.Div(
                        id="eval-results-body-wrap",
                        style={"display": "none"},
                        children=[
                            html.Div(
                                id="eval-grid-wrap",
                                style={"display": "block"},
                                children=dcc.Loading(
                                    type="circle",
                                    children=dbc.Row(
                                        className="g-3 mb-3",
                                        children=[
                                            dbc.Col(id="eval-col-1", lg=6, children=html.Div(className="automl-subcard h-100", children=[
                                                dcc.Graph(id="eval-fig-1", responsive=False, config={"displaylogo": False}, style={"width": "100%"}),
                                                html.Div(id="eval-guide-1"),
                                            ])),
                                            dbc.Col(id="eval-col-2", lg=6, children=html.Div(className="automl-subcard h-100", children=[
                                                dcc.Graph(id="eval-fig-2", responsive=False, config={"displaylogo": False}, style={"width": "100%"}),
                                                html.Div(id="eval-guide-2"),
                                            ])),
                                            dbc.Col(id="eval-col-3", lg=6, children=html.Div(className="automl-subcard h-100", children=[
                                                dcc.Graph(id="eval-fig-3", responsive=False, config={"displaylogo": False}, style={"width": "100%"}),
                                                html.Div(id="eval-guide-3"),
                                            ])),
                                            dbc.Col(id="eval-col-4", lg=6, style={"display": "none"}, children=html.Div(className="automl-subcard h-100", children=[
                                                dcc.Graph(id="eval-fig-4", responsive=False, config={"displaylogo": False}, style={"width": "100%"}),
                                                html.Div(id="eval-guide-4"),
                                            ])),
                                            dbc.Col(id="eval-col-5", lg=12, style={"display": "none"}, children=html.Div(className="automl-subcard", children=[
                                                dcc.Graph(id="eval-fig-5", responsive=False, config={"displaylogo": False}, style={"width": "100%"}),
                                                html.Div(id="eval-guide-5"),
                                            ])),
                                        ],
                                    ),
                                ),
                            ),
                            html.Div(
                                id="eval-single-view-wrap",
                                style={"display": "none"},
                                className="automl-subcard mb-3",
                                children=[
                                    dcc.Graph(
                                        id="eval-single-fig",
                                        responsive=False,
                                        config={"displaylogo": False},
                                        style={"width": "100%"},
                                    ),
                                    html.Div(id="eval-single-guide"),
                                ],
                            ),
                            # 신경망 학습 수렴 진단 곡선 (레지스트리 신경망 이력이 있을 때만 표시)
                            html.Div(
                                id="eval-nn-card",
                                style={"display": "none"},
                                className="automl-subcard mb-3",
                                children=[
                                    html.H6("🧠 신경망(Tabular ResNet / MLP) 학습 수렴 진단 & Epoch별 손실 곡선", className="fw-bold mb-2"),
                                    html.Div(id="eval-nn-badges", className="mb-2"),
                                    dcc.Graph(id="eval-nn-loss-graph", responsive=False, config={"displaylogo": False}, style={"width": "100%"}),
                                    chart_guide("파란선(학습 손실)과 초록선(검증 손실)이 함께 내려가다가 검증 손실이 더 이상 줄지 않으면 조기 종료(Early Stopping)가 작동하며, 빨간 점선(Best Epoch) 시점의 최적 가중치를 복원합니다."),
                                ],
                            ),
                            # 후보 모델 비교 표 · 오차 상위/오분류 표 · 예측 결과 미리보기 표
                            html.Div(id="eval-tables-div"),
                        ],
                    ),
                ],
            ),

            # =========================================================
            # 섹션 4: 모델 해석 (XAI · 핵심 영향 요인 순열 중요도 & 1D/2D PDP & DOE 연계)
            # =========================================================
            html.Div(
                id="eval-xai-card",
                style={"display": "none"},
                className="automl-card",
                children=[
                    dbc.Row(
                        align="center",
                        className="mb-2",
                        children=[
                            dbc.Col(md=8, children=[
                                html.H5("4️⃣ 모델 해석 (핵심 영향 요인 & 요인 변화 곡선 · DOE 연계)", className="fw-bold mb-1"),
                                html.Small(
                                    "외부 Test Data 기준으로 어떤 요인이 예측을 가장 크게 좌우하는지(순열 중요도)와 "
                                    "요인 값을 바꿨을 때 예측 결과가 어떻게 변하는지(1D/2D PDP)를 분석합니다.",
                                    className="text-muted",
                                ),
                            ]),
                            dbc.Col(md=4, className="text-md-end mt-2 mt-md-0", children=[
                                dbc.Button("🧪 핵심 요인으로 실험 설계(DOE) 보내기", id="eval-btn-handoff-doe", color="warning", size="sm", className="fw-bold"),
                            ]),
                        ],
                    ),
                    html.Div(id="eval-handoff-msg", className="mb-2"),
                    dbc.Row(
                        className="g-3",
                        children=[
                            dbc.Col(
                                lg=6,
                                children=html.Div(
                                    className="automl-subcard h-100",
                                    children=[
                                        html.H6("🔍 1) 결과에 가장 큰 영향을 준 핵심 요인 순위 (순열 중요도 + FDR 보정)", className="fw-bold mb-1"),
                                        html.Div(id="eval-xai-fi-badge", className="mb-2"),
                                        dcc.Graph(id="eval-xai-fi-graph", responsive=False, config={"displaylogo": False}, style={"width": "100%"}),
                                        chart_guide("막대가 길수록 예측 결과에 큰 영향을 주는 핵심 요인입니다. 파란색은 우연이 아니라 통계적으로 확실한(FDR 보정 유의) 요인입니다."),
                                    ],
                                ),
                            ),
                            dbc.Col(
                                lg=6,
                                children=html.Div(
                                    className="automl-subcard h-100",
                                    children=[
                                        html.H6("📈 2) 요인 값을 바꾸면 예측 결과가 어떻게 달라질까? (1D/2D PDP)", className="fw-bold mb-2"),
                                        dbc.Row(
                                            className="g-2 mb-2",
                                            children=[
                                                dbc.Col(md=6, children=[
                                                    dbc.Label("살펴볼 1번 요인", className="small fw-bold mb-1"),
                                                    dcc.Dropdown(id="eval-pdp-feat1", clearable=False),
                                                ]),
                                                dbc.Col(md=6, children=[
                                                    dbc.Label("함께 볼 2번 요인 (등고선용, 선택)", className="small fw-bold mb-1"),
                                                    dcc.Dropdown(id="eval-pdp-feat2", value="(없음)", clearable=False),
                                                ]),
                                            ],
                                        ),
                                        html.Div(
                                            id="eval-pdp-class-wrap",
                                            style={"display": "none"},
                                            className="mb-2",
                                            children=[
                                                dbc.Label("확인할 대상 클래스 (다중 분류 전용)", className="small fw-bold mb-1"),
                                                dcc.Dropdown(id="eval-pdp-class", clearable=False),
                                            ],
                                        ),
                                        dcc.Loading(
                                            type="circle",
                                            children=dcc.Graph(id="eval-xai-pdp-graph", responsive=False, config={"displaylogo": False}, style={"width": "100%"}),
                                        ),
                                        chart_guide("1번 요인이 커질수록 예측값이 올라가는지·꺾이는지 확인합니다. 2번 수치 요인을 고르면 두 조건이 만나는 2D 등고선 지도도 함께 그려집니다 (정답 열 없이도 동작)."),
                                    ],
                                ),
                            ),
                        ],
                    ),
                ],
            ),

            # =========================================================
            # 섹션 5: 종합 자동 분석 보고서 & AI 엔지니어링 자문 (4모드)
            # =========================================================
            html.Div(
                id="eval-ai-card",
                style={"display": "none"},
                className="automl-card",
                children=[
                    html.H5("5️⃣ 종합 자동 분석 보고서 & AI 엔지니어링 자문", className="fw-bold mb-2"),
                    html.Details(
                        className="automl-subcard mb-2",
                        open=True,
                        children=[
                            html.Summary("📑 자동 작성된 외부 Test 종합 분석 보고서 읽어보기 (클릭해서 접기/펼치기)", className="fw-bold", style={"cursor": "pointer"}),
                            html.Div(className="automl-narrative-box mt-2", children=dcc.Markdown(id="eval-narrative-md")),
                        ],
                    ),
                    html.Details(
                        className="automl-subcard mb-0",
                        open=True,
                        children=[
                            html.Summary("🤖 AI 엔지니어링 자문에게 외부 Test 결과 물어보기 (클릭해서 접기/펼치기)", className="fw-bold", style={"cursor": "pointer"}),
                            dbc.Row(
                                className="g-2 mt-2 mb-2 align-items-end",
                                children=[
                                    dbc.Col(md=4, children=[
                                        dbc.Label("자문 엔진 선택", className="small fw-bold mb-1"),
                                        dcc.Dropdown(
                                            id="eval-llm-mode",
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
                                        dbc.Input(id="eval-llm-question", placeholder="예: 외부 Test에서 성능이 떨어진 원인과 재학습 시 보강할 데이터 조건은?", size="sm"),
                                    ]),
                                ],
                            ),
                            html.Div(
                                id="eval-llm-agy-box",
                                style={"display": "none"},
                                className="mb-2",
                                children=[
                                    dbc.Row(
                                        className="g-2 align-items-end",
                                        children=[
                                            dbc.Col(md=7, children=[
                                                dbc.Label("Antigravity 모델 선택 (실제 호출 가능한 목록 자동 조회)", className="small fw-bold mb-1"),
                                                dcc.Dropdown(
                                                    id="eval-agy-model",
                                                    options=[{"label": "⭐ 자동 선택 (SDK 기본값)", "value": "auto"}],
                                                    value="auto",
                                                    clearable=False,
                                                    placeholder="호출 가능한 모델을 불러오는 중...",
                                                ),
                                            ]),
                                            dbc.Col(md=5, children=[
                                                dbc.Button("🔄 호출 가능한 모델 불러오기", id="eval-btn-fetch-agy-models", color="secondary", outline=True, size="sm", className="w-100"),
                                            ]),
                                        ],
                                    ),
                                    html.Div(
                                        id="eval-agy-custom-wrap",
                                        style={"display": "none"},
                                        className="mt-2",
                                        children=dbc.Input(id="eval-agy-model-custom", placeholder="호출할 모델 ID 직접 입력", size="sm"),
                                    ),
                                    html.Div(id="eval-agy-status-msg", className="small mt-1"),
                                ],
                            ),
                            html.Div(
                                id="eval-llm-gemini-box",
                                style={"display": "none"},
                                className="mb-2",
                                children=[
                                    dbc.Row(
                                        className="g-2 align-items-end",
                                        children=[
                                            dbc.Col(md=4, children=[
                                                dbc.Label("Google Gemini API Key", className="small fw-bold mb-1"),
                                                dbc.Input(id="eval-llm-apikey", type="password", placeholder="AIza... (환경변수 GEMINI_API_KEY 사용 시 비워도 됨)", size="sm"),
                                            ]),
                                            dbc.Col(md=5, children=[
                                                dbc.Label("Gemini 모델 선택 (실제 호출 가능한 목록)", className="small fw-bold mb-1"),
                                                dcc.Dropdown(
                                                    id="eval-gemini-model",
                                                    options=[],
                                                    value=None,
                                                    clearable=False,
                                                    placeholder="'호출 가능한 모델 불러오기' 클릭 또는 모드 선택 시 자동 조회",
                                                ),
                                            ]),
                                            dbc.Col(md=3, children=[
                                                dbc.Button("🔄 호출 가능한 모델 불러오기", id="eval-btn-fetch-gemini-models", color="secondary", outline=True, size="sm", className="w-100"),
                                            ]),
                                        ],
                                    ),
                                    html.Div(
                                        id="eval-gemini-custom-wrap",
                                        style={"display": "none"},
                                        className="mt-2",
                                        children=dbc.Input(id="eval-gemini-model-custom", placeholder="호출할 모델 ID 직접 입력", size="sm"),
                                    ),
                                    html.Div(id="eval-gemini-fetch-msg", className="small mt-1"),
                                ],
                            ),
                            html.Div(
                                id="eval-llm-internal-box",
                                style={"display": "none"},
                                className="mb-2",
                                children=dbc.Row(
                                    className="g-2",
                                    children=[
                                        dbc.Col(md=5, children=[
                                            dbc.Label("사내 LLM URL (/v1/chat/completions)", className="small fw-bold mb-1"),
                                            dbc.Input(id="eval-internal-url", value="http://localhost:8000/v1/chat/completions", size="sm"),
                                        ]),
                                        dbc.Col(md=4, children=[
                                            dbc.Label("모델 이름", className="small fw-bold mb-1"),
                                            dbc.Input(id="eval-internal-model", value="qwen2.5-72b-instruct", size="sm"),
                                        ]),
                                        dbc.Col(md=3, children=[
                                            dbc.Label("API Key (선택)", className="small fw-bold mb-1"),
                                            dbc.Input(id="eval-internal-apikey", type="password", placeholder="없으면 비움", size="sm"),
                                        ]),
                                    ],
                                ),
                            ),
                            html.Div(
                                className="d-flex flex-wrap align-items-center gap-2 mb-2",
                                children=[
                                    dbc.Button("🤖 AI 해설 생성하기", id="eval-btn-ask-llm", color="primary", size="sm"),
                                    html.Label(
                                        htmlFor="eval-copy-prompt-btn",
                                        className="btn btn-outline-secondary btn-sm d-inline-flex align-items-center gap-1 mb-0",
                                        style={"cursor": "pointer"},
                                        children=[
                                            dcc.Clipboard(
                                                id="eval-copy-prompt-btn",
                                                target_id="eval-prompt-preview-text",
                                                title="외부 Test 분석 요약 프롬프트를 클립보드에 복사",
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
                                        id="eval-prompt-preview-text",
                                        children="모델과 외부 Test Data를 올리면 집계 통계 요약 프롬프트가 자동으로 생성됩니다.",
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
                                    html.Div(id="eval-llm-status", className="mb-2"),
                                    html.Div(
                                        className="automl-narrative-box",
                                        children=dcc.Markdown(
                                            id="eval-llm-output-md",
                                            children="위에서 엔진(오프라인 / Antigravity / Gemini / 사내 LLM)을 고르고 **[🤖 AI 해설 생성하기]** 버튼을 눌러 보세요.",
                                        ),
                                    ),
                                ],
                            ),
                        ],
                    ),
                ],
            ),
        ],
    )


# =====================================================================
# 콜백 1: 불러오기 방식 전환 및 서버 실험 목록 새로고침
# =====================================================================
@callback(
    Output("eval-reg-exp-select", "options"),
    Output("eval-reg-exp-select", "value"),
    Output("eval-upload-wrap", "style"),
    Output("eval-reg-wrap", "style"),
    Input("eval-model-source", "value"),
    Input("eval-btn-refresh-reg", "n_clicks"),
    State("eval-reg-exp-select", "value"),
)
def toggle_model_source_and_refresh_registry(src_mode, _n_ref, cur_exp_val):
    show, hide = {"display": "block"}, {"display": "none"}
    exps = list_experiments(limit=100)
    opts = [
        {
            "label": f"[{r['created_at']}] {r['exp_name']} | 타깃: {r['target_col']} ({r['problem_type']}) | 챔피언: {r['champion_model']}",
            "value": r["exp_id"],
        }
        for r in exps
    ]
    valid_ids = {o["value"] for o in opts}
    next_val = cur_exp_val if cur_exp_val in valid_ids else (opts[0]["value"] if opts else None)
    is_upload = (src_mode != "registry")
    return opts, next_val, (show if is_upload else hide), (hide if is_upload else show)


# =====================================================================
# 콜백 2: 로컬 .pkl 또는 서버 레지스트리에서 모델 로드 및 요약 표시
# =====================================================================
@callback(
    Output("eval-model-store", "data"),
    Output("eval-model-load-msg", "children"),
    Output("eval-model-summary-div", "children"),
    Output("eval-submodel-select", "options"),
    Output("eval-submodel-select", "value"),
    Output("eval-import-register-wrap", "style"),
    Output("eval-btn-use-holdout", "style"),
    Output("eval-th-wrap", "style"),
    Output("eval-th-slider", "value"),
    Input("eval-model-upload", "contents"),
    Input("eval-reg-exp-select", "value"),
    Input("eval-model-source", "value"),
    State("eval-model-upload", "filename"),
    State("eval-model-store", "data"),
)
def load_saved_model(upload_contents, reg_exp_id, src_mode, upload_filename, prev_store):
    hide, show = {"display": "none"}, {"display": "block"}
    trig = ctx.triggered_id

    art: Optional[TrainedExperimentArtifact] = None
    new_store: Optional[Dict[str, Any]] = None
    load_msg: Any = html.Div()

    try:
        if src_mode == "upload":
            if trig == "eval-model-upload" and upload_contents:
                _, b64 = upload_contents.split(",", 1)
                art = load_model_artifact_bytes(base64.b64decode(b64))
                sid = save_session_artifact(art, prefix="mdl")
                new_store = {"source": "upload", "session_id": sid, "exp_id": None, "filename": upload_filename or "model.pkl"}
                load_msg = dbc.Alert(
                    f"✅ 로컬 모델 파일 '{upload_filename}' 보안 검증 및 불러오기 완료!",
                    color="success",
                    className="py-1 mb-0 small fw-semibold",
                )
            elif prev_store and prev_store.get("source") == "upload":
                art, _ = _resolve_active_artifact(prev_store)
                new_store = prev_store
            else:
                return None, html.Div(), html.Div(), [], None, hide, hide, hide, 0.5
        else:
            if not reg_exp_id:
                return None, dbc.Alert("ℹ️ 저장된 실험 목록이 비어 있습니다. 먼저 AutoML에서 모델을 학습하거나 로컬 .pkl 파일을 올려주세요.", color="info", className="py-1 mb-0 small"), html.Div(), [], None, hide, hide, hide, 0.5
            new_store = {"source": "registry", "session_id": None, "exp_id": reg_exp_id, "filename": reg_exp_id}
            art, _ = _resolve_active_artifact(new_store)
            if art is None:
                return None, dbc.Alert("❌ 선택한 실험의 모델 아티팩트(.pkl)를 찾을 수 없습니다.", color="danger", className="py-1 mb-0 small"), html.Div(), [], None, hide, hide, hide, 0.5
            load_msg = dbc.Alert(f"✅ 저장된 실험 모델 '{reg_exp_id}' 불러오기 완료!", color="success", className="py-1 mb-0 small fw-semibold")
    except Exception as exc:
        return None, dbc.Alert(f"❌ 모델 불러오기 실패: {exc}", color="danger", className="py-2 mb-0 small"), html.Div(), [], None, hide, hide, hide, 0.5

    if art is None:
        return None, load_msg, html.Div(), [], None, hide, hide, hide, 0.5

    info = inspect_artifact_models(art)
    prep = info["preprocessing"]
    ptype_kr = {"regression": "회귀 (수치 예측)", "binary": "이진 분류", "multiclass": "다중 분류"}.get(info["problem_type"], info["problem_type"])
    fe_cnt = len(info["engineered_features"])
    ref_m = info.get("reference_test_metrics") or {}
    ref_str = " · ".join(
        f"{k}={v['value']:.4f}" for k, v in list(ref_m.items())[:3] if isinstance(v, dict) and "value" in v
    ) or "미기록 (구버전 파일)"

    summary_ui = html.Div([
        dbc.Row(
            className="g-2 mb-2",
            children=[
                dbc.Col(md=3, children=kpi_box("모델 별칭 / 타깃", f"{info['target']}", f"{info['exp_name']} · {ptype_kr}")),
                dbc.Col(md=3, children=kpi_box("챔피언 모델", info["best_model"], f"내부 모델 {len(info['models'])}종 포함")),
                dbc.Col(md=3, children=kpi_box("입력 피처 / 전처리", f"{len(info['feature_cols'])}열 (파생 +{fe_cnt})", f"{prep.get('scaler_label')} / {prep.get('encoder_label')}")),
                dbc.Col(md=3, children=kpi_box("학습 시 기준 Test 성능", ref_str.split(" · ")[0], ref_str)),
            ],
        ),
        dbc.Alert(f"📝 저장 메모: {info['memo']}", color="light", className="py-1 px-2 mb-0 small border") if info.get("memo") else html.Div(),
    ])

    sub_opts = [
        {
            "label": f"{'⭐ ' if m['is_champion'] else ''}{m['model_name']}  [{m['library']} · {m['n_folds']} Fold"
                     + (f" · 앙상블 가중치 {m['ensemble_weight']:.2f}]" if m["ensemble_weight"] > 0 and m["family"] != "ENSEMBLE" else "]"),
            "value": m["model_name"],
        }
        for m in info["models"]
    ]
    default_sub = info["best_model"] if any(o["value"] == info["best_model"] for o in sub_opts) else (sub_opts[0]["value"] if sub_opts else None)

    can_holdout = (new_store is not None and new_store.get("source") == "registry" and load_experiment_dataframe(new_store["exp_id"]) is not None)
    is_bin = (info["problem_type"] == "binary")
    init_th = round(float(info["decision_threshold"]), 2)

    return (
        new_store,
        load_msg,
        summary_ui,
        sub_opts,
        default_sub,
        show if (new_store and new_store.get("source") == "upload") else hide,
        {"display": "block"} if can_holdout else hide,
        show if is_bin else hide,
        init_th,
    )


# =====================================================================
# 콜백 3: 업로드한 로컬 모델(.pkl)을 서버 실험 레지스트리에 보관
# =====================================================================
@callback(
    Output("eval-register-msg", "children"),
    Input("eval-btn-register-imported", "n_clicks"),
    State("eval-model-store", "data"),
    State("eval-import-alias", "value"),
    State("eval-import-memo", "value"),
    prevent_initial_call=True,
)
def register_uploaded_model(n_clicks, model_store, alias, memo):
    if not n_clicks or not model_store or model_store.get("source") != "upload":
        return no_update
    art, _ = _resolve_active_artifact(model_store)
    if art is None:
        return dbc.Alert("❌ 보관할 모델이 세션에 없습니다. 다시 업로드해 주세요.", color="danger", className="py-1 mb-0")
    try:
        new_exp_id = register_imported_artifact(art, alias=str(alias or "").strip(), memo=str(memo or "").strip())
        return dbc.Alert(
            f"✅ 서버 실험 목록에 보관했습니다! (실험 ID: {new_exp_id}) — '저장된 실험 목록에서 선택' 또는 '예측·공정 역설계'에서 바로 재사용할 수 있습니다.",
            color="success",
            className="py-1 mb-0",
        )
    except Exception as exc:
        return dbc.Alert(f"❌ 보관 중 오류: {exc}", color="danger", className="py-1 mb-0")


# =====================================================================
# 콜백 4: 모델 종류 표 · 선택 모델 하이퍼파라미터 · 순수 sklearn 재현 코드 렌더링
# =====================================================================
@callback(
    Output("eval-models-overview-div", "children"),
    Output("eval-model-params-div", "children"),
    Output("eval-domain-fe-div", "children"),
    Output("eval-repro-code-pre", "children"),
    Output("eval-repro-code-clip", "content"),
    Input("eval-model-store", "data"),
    Input("eval-submodel-select", "value"),
    Input("eval-code-mode", "value"),
)
def render_model_inspector_and_code(model_store, submodel, code_mode):
    art, _ = _resolve_active_artifact(model_store)
    if art is None:
        empty = dbc.Alert("먼저 1단계에서 저장된 모델을 불러와 주세요.", color="secondary", className="py-2 mb-0 small")
        placeholder_code = "# 먼저 1단계에서 모델을 불러오면 재현 가능한 Python 코드가 자동으로 생성됩니다."
        return empty, empty, empty, placeholder_code, ""

    info = inspect_artifact_models(art)
    sel_name = submodel or info["best_model"]
    sel_m = next((m for m in info["models"] if m["model_name"] == sel_name), info["models"][0] if info["models"] else None)
    dom_ctx = info.get("domain_context") or {}
    ds_desc = str(dom_ctx.get("dataset_description") or "").strip()
    col_descs = dom_ctx.get("column_descriptions") or {}

    def _fmt_feat_with_desc(c: str) -> str:
        cm = col_descs.get(c)
        if not isinstance(cm, dict):
            return c
        d_t = str(cm.get("desc") or "").strip()
        u_t = str(cm.get("unit") or "").strip()
        if d_t and u_t:
            return f"{c} ({d_t}, {u_t})"
        if d_t:
            return f"{c} ({d_t})"
        if u_t:
            return f"{c} [{u_t}]"
        return c

    # 탭 1: 전체 모델 종류 표
    ov_rows = [
        {
            "모델명": ("⭐ " + m["model_name"]) if m["is_champion"] else m["model_name"],
            "패밀리": m["family"],
            "실제 라이브러리": m["library"],
            "추정기 클래스": m["estimator_class"],
            "배깅 Fold": f"{m['n_folds']} Fold",
            "앙상블 가중치": f"{m['ensemble_weight']:.4f}" if m["ensemble_weight"] > 0 else "-",
            "순수 sklearn 대응 구현 안내": m["sklearn_note"],
        }
        for m in info["models"]
    ]
    overview_ui = html.Div([
        make_datatable(pd.DataFrame(ov_rows), page_size=12),
        html.Small(
            "💡 위 표의 '추정기 클래스'와 '순수 sklearn 대응 구현 안내'를 참고한 뒤, 옆 탭에서 실제 파라미터와 바로 실행 가능한 Python 코드를 확인하세요.",
            className="text-muted d-block mt-2",
        ),
    ])

    # 탭 2: 선택 모델 파라미터 + 전처리/입력 피처 설계도
    prep = info["preprocessing"]
    eff_rows = [
        {"파라미터명": k, "적용 값": json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else str(v)}
        for k, v in (sel_m["effective_params"].items() if sel_m else [])
    ]
    fe_list = info["engineered_features"]
    fe_block = (
        html.Div([
            html.H6(f"🧪 내장 파생 변수 (피처 엔지니어링 · {len(fe_list)}개)", className="fw-bold small mt-3 mb-2"),
            make_datatable(
                pd.DataFrame([
                    {
                        "파생 변수명": r["name"],
                        "수식": r["formula"],
                        "변환 종류": r.get("kind_label", r["op"]),
                        "출처": "AI 제안" if r.get("source") == "ai" else "일반 규칙",
                        "CV Δ": f"{float(r['cv_delta']):+.4f}" if r.get("cv_delta") is not None else "-",
                        "근거": r["rationale"] or "-",
                    }
                    for r in fe_list
                ]),
                page_size=8,
            ),
        ])
        if fe_list
        else html.Small("• 파생 변수(피처 엔지니어링): 미사용 (원본 입력 열만 사용)", className="text-muted d-block mt-2")
    )

    all_json_str = json.dumps(sel_m["all_params"], ensure_ascii=False, indent=2) if sel_m else "{}"
    params_ui = html.Div([
        dbc.Alert(
            [
                html.Div(
                    f"선택 모델: {sel_m['model_name']} | 실제 클래스: {sel_m['estimator_class']} | "
                    f"배깅: {sel_m['n_folds']} Fold"
                    + (f" | 앙상블 가중치: {sel_m['ensemble_weight']:.4f}" if sel_m["ensemble_weight"] > 0 else ""),
                    className="fw-bold small mb-1",
                ),
                html.Div(
                    f"전처리 파이프라인: 수치 {prep.get('scaler_label')} (결측 대치: {prep.get('numeric_imputer')}, 결측 플래그: {prep.get('add_missing_indicator')}) · "
                    f"범주 {prep.get('encoder_label')} (최대 범주: {prep.get('max_onehot_categories')}) · "
                    f"타깃 변환: {info['target_transform']}"
                    + (f" · 이진 분류 임계값: {info['decision_threshold']:.3f}" if info["problem_type"] == "binary" else ""),
                    className="small",
                ),
            ],
            color="info",
            className="py-2 mb-3",
        ) if sel_m else html.Div(),
        dbc.Row(
            className="g-3",
            children=[
                dbc.Col(lg=6, children=[
                    html.H6("⚙️ 핵심 하이퍼파라미터 (직접 구현 시 필수 설정)", className="fw-bold small mb-2"),
                    make_datatable(pd.DataFrame(eff_rows), page_size=15) if eff_rows else html.Small("표시할 파라미터가 없습니다.", className="text-muted"),
                ]),
                dbc.Col(lg=6, children=[
                    html.H6(f"📥 모델 입력 피처 구조 (총 {len(info['feature_cols'])}개: 수치 {len(info['num_features'])} / 범주 {len(info['cat_features'])})", className="fw-bold small mb-2"),
                    html.Div(
                        className="automl-subcard p-2 mb-2 small",
                        children=[
                            html.Div([html.B("수치형 피처: "), ", ".join(_fmt_feat_with_desc(c) for c in info["num_features"]) or "없음"], className="mb-1"),
                            html.Div([html.B("범주형 피처: "), ", ".join(_fmt_feat_with_desc(c) for c in info["cat_features"]) or "없음"]),
                        ],
                    ),
                    fe_block,
                ]),
            ],
        ),
        html.Details(
            className="mt-3",
            children=[
                html.Summary("🔎 추정기 전체 get_params() 원본 JSON 펼쳐보기", className="small fw-bold text-primary", style={"cursor": "pointer"}),
                html.Pre(
                    all_json_str,
                    className="small p-2 rounded border mt-1 mb-0",
                    style={"maxHeight": "280px", "overflowY": "auto"},
                ),
            ],
        ),
    ])

    # 탭 3: 저장된 데이터 설명 · 컬럼 사전 · 피처 엔지니어링 상세
    fe_mode_label = {
        "off": "사용 안 함 (원본 변수만 사용)",
        "rule": "📐 일반 통계·규칙 기반 (오프라인)",
        "ai": "🤖 AI 도메인 기반 (또는 하이브리드)",
    }.get(str(info.get("feature_engineering_mode", "off")), str(info.get("feature_engineering_mode", "off")))

    # 타깃 + 전체 입력 피처 + 사전에 등록된 추가 컬럼을 통합 표로 구성
    ordered_dict_cols: List[str] = []
    for c in [info["target"]] + list(info["feature_cols"]) + list(col_descs.keys()):
        if c and c not in ordered_dict_cols:
            ordered_dict_cols.append(c)

    num_set, cat_set = set(info["num_features"]), set(info["cat_features"])
    dict_rows = []
    for c in ordered_dict_cols:
        role = "🎯 타깃(Y)" if c == info["target"] else ("수치형 입력(X)" if c in num_set else ("범주형 입력(X)" if c in cat_set else "기타 참고"))
        cm = col_descs.get(c) or {}
        dict_rows.append({
            "컬럼명": c,
            "역할": role,
            "의미 / 설명": cm.get("desc") or "(미입력)",
            "단위": cm.get("unit") or "-",
        })

    fe_detail_rows = [
        {
            "파생 변수명": r["name"],
            "안전 선언형 수식": r["formula"],
            "변환 종류": r.get("kind_label", r["op"]),
            "사용 원본 열": ", ".join(r.get("cols") or []),
            "출처": "🤖 AI 제안" if r.get("source") == "ai" else "📐 일반 규칙",
            "학습 시 3-Fold CV Δ": f"{float(r['cv_delta']):+.4f}" if r.get("cv_delta") is not None else "-",
            "생성 근거": r.get("rationale") or "-",
        }
        for r in fe_list
    ]

    domain_fe_ui = html.Div([
        html.Div(
            className="automl-subcard p-3 mb-3",
            children=[
                html.H6("📝 1) 저장된 데이터 / 공정 전체 설명", className="fw-bold small mb-2"),
                html.Div(
                    ds_desc if ds_desc else "(학습·저장 시 별도의 데이터 설명이 입력되지 않았습니다.)",
                    className="small" if ds_desc else "small text-muted",
                    style={"whiteSpace": "pre-wrap"},
                ),
            ],
        ),
        html.Div(
            className="automl-subcard p-3 mb-3",
            children=[
                html.H6(
                    f"📚 2) 저장된 컬럼 사전 (설명 입력됨: {len(col_descs)}개 / 전체 {len(ordered_dict_cols)}개 컬럼)",
                    className="fw-bold small mb-2",
                ),
                make_datatable(pd.DataFrame(dict_rows), page_size=12) if dict_rows else html.Small("표시할 컬럼이 없습니다.", className="text-muted"),
            ],
        ),
        html.Div(
            className="automl-subcard p-3 mb-0",
            children=[
                html.Div(
                    className="d-flex flex-wrap align-items-center justify-content-between gap-2 mb-2",
                    children=[
                        html.H6(f"🧪 3) 적용된 피처 엔지니어링 (채택 파생 변수 {len(fe_list)}개)", className="fw-bold small mb-0"),
                        dbc.Badge(f"방식: {fe_mode_label}", color="primary" if fe_list else "secondary", className="px-2 py-1"),
                    ],
                ),
                (
                    make_datatable(pd.DataFrame(fe_detail_rows), page_size=10)
                    if fe_detail_rows
                    else dbc.Alert("이 모델은 파생 변수(피처 엔지니어링) 없이 원본 입력 열만으로 학습되었습니다.", color="light", className="py-2 mb-0 small border")
                ),
                html.Small(
                    "💡 파생 변수 변환기(FeatureEngineeringTransformer)가 모델 파일(.pkl) 안에 함께 저장되어 있으므로, "
                    "아래 3단계에 원본 컬럼만 있는 Test Data를 올려도 파생 변수가 자동으로 계산되어 평가됩니다.",
                    className="text-muted d-block mt-2",
                ) if fe_detail_rows else html.Div(),
            ],
        ),
    ])

    # 탭 4: 순수 Python / sklearn 재현 코드
    pure_only = (code_mode == "pure_sklearn")
    code_str = generate_model_reproduction_code(art, model_name=sel_name, pure_sklearn_only=pure_only)
    return overview_ui, params_ui, domain_fe_ui, code_str, code_str


# =====================================================================
# 콜백 5: 재현 Python 코드 .py 파일 다운로드
# =====================================================================
@callback(
    Output("eval-dl-code-file", "data"),
    Input("eval-btn-dl-code", "n_clicks"),
    State("eval-model-store", "data"),
    State("eval-submodel-select", "value"),
    State("eval-code-mode", "value"),
    prevent_initial_call=True,
)
def download_repro_code(n_clicks, model_store, submodel, code_mode):
    if not n_clicks:
        return no_update
    art, _ = _resolve_active_artifact(model_store)
    if art is None:
        return no_update
    sel_name = submodel or art.best_model_name
    pure_only = (code_mode == "pure_sklearn")
    code_str = generate_model_reproduction_code(art, model_name=sel_name, pure_sklearn_only=pure_only)
    slug = re.sub(r"[^0-9A-Za-z_-]+", "_", sel_name).strip("_") or "model"
    suffix = "pure_sklearn" if pure_only else "reproduce"
    return dict(content=code_str, filename=f"{slug}_{suffix}.py")


# =====================================================================
# 콜백 6: 외부 Test Data 업로드 / 기존 Hold-out 체험 + 타깃 열 자동 매칭
# =====================================================================
@callback(
    Output("eval-test-store", "data"),
    Output("eval-test-upload-msg", "children"),
    Output("eval-target-col-select", "options"),
    Output("eval-target-col-select", "value"),
    Input("eval-test-upload", "contents"),
    Input("eval-btn-use-holdout", "n_clicks"),
    Input("eval-model-store", "data"),
    State("eval-test-upload", "filename"),
    State("eval-test-store", "data"),
    prevent_initial_call=True,
)
def load_external_test_data(upload_contents, _n_holdout, model_store, filename, prev_test_store):
    trig = ctx.triggered_id
    art, _ = _resolve_active_artifact(model_store)
    expected_target = art.cfg.target if art is not None else None

    df_test: Optional[pd.DataFrame] = None
    src_label = ""
    store_out = prev_test_store

    try:
        if trig == "eval-test-upload" and upload_contents:
            _, b64 = upload_contents.split(",", 1)
            df_test = _read_tabular_bytes(base64.b64decode(b64), filename or "test_data.csv")
            sid = save_session_df(df_test, prefix="exttest")
            src_label = filename or "test_data.csv"
            store_out = {"session_id": sid, "filename": src_label, "columns": [str(c) for c in df_test.columns], "n_rows": int(len(df_test))}
            msg = dbc.Alert(f"✅ 외부 Test Data '{src_label}' 로드 완료 ({len(df_test):,}행 × {len(df_test.columns)}열)", color="success", className="py-1 mb-0 small fw-semibold")
        elif trig == "eval-btn-use-holdout":
            if not model_store or model_store.get("source") != "registry" or art is None:
                return no_update, dbc.Alert("⚠️ 저장된 실험 목록에서 모델을 먼저 불러와 주세요.", color="warning", className="py-1 mb-0 small"), no_update, no_update
            df_saved = load_experiment_dataframe(model_store["exp_id"])
            if df_saved is None:
                return no_update, dbc.Alert("⚠️ 이 실험에는 저장된 원본 데이터셋이 없습니다. 외부 Test Data를 직접 올려주세요.", color="warning", className="py-1 mb-0 small"), no_update, no_update
            _, df_test, split_desc = _extract_holdout_split(df_saved, art)
            sid = save_session_df(df_test, prefix="exttest")
            src_label = f"기존 Hold-out Test ({model_store['exp_id']})"
            store_out = {"session_id": sid, "filename": src_label, "columns": [str(c) for c in df_test.columns], "n_rows": int(len(df_test))}
            msg = dbc.Alert(f"✅ {split_desc} ({len(df_test):,}행 × {len(df_test.columns)}열) 로드 완료", color="info", className="py-1 mb-0 small fw-semibold")
        elif trig == "eval-model-store":
            # 모델이 바뀌면 이미 올라온 Test Data의 타깃 열만 자동 재매칭
            if not prev_test_store or not prev_test_store.get("columns"):
                return no_update, no_update, no_update, no_update
            cols = list(prev_test_store["columns"])
            opts = [{"label": "정답 열 없음 (순수 예측만 실행)", "value": "__NONE__"}] + [{"label": f"🎯 {c}", "value": c} for c in cols]
            val = expected_target if (expected_target and expected_target in cols) else "__NONE__"
            return no_update, no_update, opts, val
        else:
            return no_update, no_update, no_update, no_update
    except Exception as exc:
        return None, dbc.Alert(f"❌ Test Data 읽기 실패: {exc}", color="danger", className="py-1 mb-0 small"), [{"label": "정답 열 없음 (순수 예측만 실행)", "value": "__NONE__"}], "__NONE__"

    cols = [str(c) for c in df_test.columns] if df_test is not None else []
    opts = [{"label": "정답 열 없음 (순수 예측만 실행)", "value": "__NONE__"}] + [{"label": f"🎯 {c}", "value": c} for c in cols]
    val = expected_target if (expected_target and expected_target in cols) else "__NONE__"
    return store_out, msg, opts, val


# =====================================================================
# 콜백 7: 이진 분류 임계값 슬라이더 라벨 실시간 표시
# =====================================================================
@callback(
    Output("eval-th-label", "children"),
    Input("eval-th-slider", "value"),
)
def update_threshold_label(th_val):
    return f"🎚️ 이진 분류 판정 임계값 (Threshold): {float(th_val or 0.5):.2f} (확률이 이 값 이상이면 양성 판정)"


# =====================================================================
# 콜백 8A: 외부 Test Data 정밀 평가 · 5종 그래프 · 내부 모델 비교 · 오차 분석
# =====================================================================
@callback(
    Output("eval-schema-drift-div", "children"),
    Output("eval-kpi-div", "children"),
    Output("eval-export-bar", "style"),
    Output("eval-chart-controls", "style"),
    Output("eval-results-body-wrap", "style"),
    Output("eval-seq-ctrl-wrap", "style"),
    Output("eval-fig-1", "figure"),
    Output("eval-fig-2", "figure"),
    Output("eval-fig-3", "figure"),
    Output("eval-fig-4", "figure"),
    Output("eval-fig-5", "figure"),
    Output("eval-guide-1", "children"),
    Output("eval-guide-2", "children"),
    Output("eval-guide-3", "children"),
    Output("eval-guide-4", "children"),
    Output("eval-guide-5", "children"),
    Output("eval-col-3", "style"),
    Output("eval-col-4", "style"),
    Output("eval-col-5", "style"),
    Output("eval-col-3", "lg"),
    Output("eval-single-pick", "options"),
    Output("eval-single-pick", "value"),
    Output("eval-tables-div", "children"),
    Input("eval-model-store", "data"),
    Input("eval-test-store", "data"),
    Input("eval-submodel-select", "value"),
    Input("eval-target-col-select", "value"),
    Input("eval-th-slider", "value"),
    Input("eval-seq-style", "value"),
    Input("eval-seq-sort", "value"),
    Input("app-theme-store", "data"),
    State("eval-single-pick", "value"),
)
def run_external_test_evaluation(
    model_store, test_store, submodel, target_sel, th_val, seq_style, seq_sort, theme_data, cur_pick
):
    hide, show = {"display": "none"}, {"display": "block"}
    theme = str(theme_data or "light")
    empty_fig = build_eval_actual_vs_pred_figure({}, theme=theme)
    default_opts = [{"label": f"{i}번 그래프", "value": i} for i in range(1, 6)]

    def _empty_out(msg_alert: Any):
        return (
            html.Div(), msg_alert, hide, hide, hide, hide,
            empty_fig, empty_fig, empty_fig, empty_fig, empty_fig,
            "", "", "", "", "",
            hide, hide, hide, 6, default_opts, no_update, html.Div(),
        )

    art, _ = _resolve_active_artifact(model_store)
    if art is None:
        return _empty_out(dbc.Alert("먼저 1단계에서 저장된 모델을 불러와 주세요.", color="secondary", className="py-2 mb-0 small"))
    if not test_store or not test_store.get("session_id"):
        return _empty_out(dbc.Alert("위에서 평가할 별도 Test Data(CSV/Excel)를 올려주세요.", color="secondary", className="py-2 mb-0 small"))

    df_test = load_session_df(test_store["session_id"])
    if df_test is None or df_test.empty:
        return _empty_out(dbc.Alert("⚠️ 업로드된 Test Data 세션이 만료되었습니다. 파일을 다시 올려주세요.", color="warning", className="py-2 mb-0 small"))

    sel_model = submodel or art.best_model_name
    eff_target = None if (not target_sel or target_sel == "__NONE__") else str(target_sel)
    eff_th = float(th_val) if (art.cfg.problem_type == "binary" and th_val is not None) else None
    seq_style_key = str(seq_style or "scatter")
    seq_sort_key = str(seq_sort or "asc")

    try:
        ev_bundle = _get_or_compute_external_eval_bundle(
            model_store, test_store, art, df_test, sel_model, eff_target, eff_th
        )
    except Exception as exc:
        return _empty_out(dbc.Alert(f"❌ 외부 Test 평가 중 오류: {exc}", color="danger", className="py-2 mb-0 small"))

    info = ev_bundle["info"]
    eval_res = ev_bundle["eval_res"]
    cmp_df = ev_bundle["cmp_df"]
    target_name = str(info["target"])
    ptype = str(eval_res["problem_type"])

    # 1) 스키마 & 분포 이탈(Data Drift) 진단 배너 + 접이식 상세 표
    sdiag = eval_res["schema_diag"]
    miss_f = sdiag["missing_features"]
    drift_w = sdiag["drift_warn_count"]
    banner_color = "warning" if (miss_f or drift_w > 0) else "success"
    banner_lines = [
        html.Div(
            f"🔎 입력 스키마 점검: 필요 피처 {sdiag['required_count']}개 중 {sdiag['matched_count']}개 일치"
            + (f" · ⚠️ 누락 {len(miss_f)}개({', '.join(miss_f[:5])}) → 결측 대치로 예측 시도" if miss_f else " (100% 일치)")
            + (f" · 분포 외삽/미지 범주 감지 {drift_w}개 변수" if drift_w > 0 else " · 모든 변수 학습 범위 내 정상"),
            className="fw-bold small",
        ),
    ]
    if eval_res.get("unseen_target_labels"):
        banner_lines.append(
            html.Div(
                f"⚠️ Test 정답 열에 학습 시 없던 새 클래스 라벨이 포함되어 있습니다: {', '.join(eval_res['unseen_target_labels'][:5])}",
                className="small text-danger mt-1",
            )
        )
    drift_ui = html.Div([
        dbc.Alert(banner_lines, color=banner_color, className="py-2 mb-2"),
        html.Details(
            className="mb-2",
            children=[
                html.Summary(f"📋 변수별 학습 범위 대비 외삽·미지 범주 진단 표 보기 ({len(sdiag['drift_rows'])}개 피처)", className="small fw-bold", style={"cursor": "pointer"}),
                html.Div(make_datatable(pd.DataFrame(sdiag["drift_rows"]), page_size=10), className="mt-2") if sdiag["drift_rows"] else html.Div(),
            ],
        ),
    ])

    # 2) KPI 카드 + 학습 시 Hold-out 기준 대비 변화(Δ)
    ref_metrics = info.get("reference_test_metrics") or {}
    det = eval_res.get("detailed_metrics") or {}
    if eval_res["has_target"] and det:
        kpi_cols = []
        for k, v in det.items():
            if not isinstance(v, dict) or "value" not in v:
                continue
            sub_txt = f"95% CI [{v['ci_low']:.4f} ~ {v['ci_high']:.4f}]"
            r_obj = ref_metrics.get(k) if isinstance(ref_metrics, dict) else None
            if isinstance(r_obj, dict) and r_obj.get("value") is not None:
                rv = float(r_obj["value"])
                dv = float(v["value"]) - rv
                better = (dv <= 0) if _lower_is_better_metric(k) else (dv >= 0)
                arrow = "🟢" if better else "🟠"
                sub_txt += f" | 학습Test {rv:.4f} ({arrow} Δ={dv:+.4f})"
            kpi_cols.append(dbc.Col(md=3, children=kpi_box(metric_kr_name(k), f"{v['value']:.4f}", sub_txt)))
        kpi_ui: Any = dbc.Row(className="g-2", children=kpi_cols)
    else:
        kpi_ui = dbc.Alert(
            f"ℹ️ 정답 열이 지정되지 않아 순수 예측 모드로 실행했습니다 ({eval_res['n_rows']:,}행 예측 완료 · 사용 모델: {sel_model}). "
            "정답이 있는 Test 파일이라면 위 드롭다운에서 정답 열을 선택하세요.",
            color="info",
            className="py-2 mb-0 small fw-semibold",
        )

    # 3) 평가 그래프 5슬롯 구성 (회귀 5종 / 분류 4종 / 순수예측 2~3종)
    has_cmp_chart = bool(eval_res["has_target"] and cmp_df is not None and not cmp_df.empty and len(cmp_df) >= 2)
    f4_cmp = (
        build_external_model_compare_figure(cmp_df, problem_type=ptype, highlight_model=sel_model, theme=theme)
        if has_cmp_chart
        else empty_fig
    )
    g4_cmp = chart_guide("아티팩트 내부의 모든 후보 모델을 동일한 외부 Test Data로 채점해 비교했습니다. 주황색 막대가 현재 선택 모델입니다.") if has_cmp_chart else html.Div()

    if not eval_res["has_target"]:
        f1, f2, f3 = _build_pred_only_figures(eval_res, target_name=target_name, theme=theme, seq_style=seq_style_key, seq_sort=seq_sort_key)
        f4, f5 = empty_fig, empty_fig
        g1 = chart_guide("외부 Test 데이터에 대한 AI 예측값 분포입니다. 학습 시 분포와 지나치게 다르다면 입력 분포 이탈(Data Drift)을 점검하세요.")
        g2 = chart_guide("Fold/앙상블 모델 간 예측 편차(Std)가 큰 샘플은 모델의 확신이 낮은 구간이므로 현장 확인을 권장합니다.")
        is_reg_pred = (ptype == "regression")
        g3 = chart_guide("정답 열이 없어도 예측값의 오름차순/내림차순/원본 순서 추세를 산점도 또는 선 연결 형태로 점검할 수 있습니다.") if is_reg_pred else html.Div()
        g4, g5 = html.Div(), html.Div()
        col3_style, col4_style, col5_style, col3_lg = (show if is_reg_pred else hide), hide, hide, 12
        seq_ctrl_style = show if is_reg_pred else hide
        pick_opts = [
            {"label": "1번 그래프 (예측값 분포)", "value": 1},
            {"label": "2번 그래프 (예측 불확실성 Std 분포)", "value": 2},
        ]
        if is_reg_pred:
            pick_opts.append({"label": "3번 그래프 (순수 예측값 순서 추세)", "value": 3})
    elif ptype == "regression":
        f1 = build_eval_actual_vs_pred_figure(eval_res, target_name=target_name, theme=theme)
        f2 = build_eval_residuals_figure(eval_res, theme=theme)
        f3 = build_eval_error_hist_figure(eval_res, theme=theme)
        f4 = f4_cmp
        f5 = build_sequence_actual_vs_pred_figure(
            y_true=eval_res.get("y_true") or [],
            y_pred=eval_res.get("y_pred") or [],
            target_name=target_name,
            dataset_label="외부 Test Data",
            model_label=sel_model,
            theme=theme,
            height=410,
            chart_style=seq_style_key,
            sort_by=seq_sort_key,
        )
        g1 = chart_guide("점들이 빨간 대각선(실제=예측)에 가까이 모일수록 정확한 예측입니다. 한쪽으로 치우치면 편향(Bias)을 점검하세요.")
        g2 = chart_guide("잔차(실제값-예측값)가 0 기준선 위아래로 고르게 퍼져 있어야 이상적입니다.")
        g3 = chart_guide("오차가 0을 중심으로 뾰족한 종 모양일수록 예측이 일관적입니다. 양 끝 꼬리가 길면 오차 상위 표본을 점검하세요.")
        g4 = g4_cmp
        g5 = chart_guide("실제값 오름차순/내림차순으로 정렬하면 실제값 추세에 따라 AI 예측값이 저·중·고 구간을 얼마나 잘 따라가는지 한눈에 보이며, 산점도와 선 연결 중 원하는 형태로 즉시 전환할 수 있습니다.")
        col3_style, col4_style, col5_style, col3_lg = show, (show if has_cmp_chart else hide), show, 6
        seq_ctrl_style = show
        pick_opts = [
            {"label": "1번 그래프 (실제값 vs AI 예측값 산점도)", "value": 1},
            {"label": "2번 그래프 (잔차·오차 패턴 진단)", "value": 2},
            {"label": "3번 그래프 (오차 분포 히스토그램)", "value": 3},
        ]
        if has_cmp_chart:
            pick_opts.append({"label": "4번 그래프 (후보 모델별 외부 Test 성능 비교)", "value": 4})
        pick_opts.append({"label": "5번 그래프 (순서별 실제값 vs AI 예측값 비교)", "value": 5})
    else:
        f1 = build_eval_confusion_matrix_figure(eval_res, theme=theme)
        f2 = build_eval_class_report_figure(eval_res, theme=theme)
        f3 = build_eval_roc_pr_figure(eval_res, theme=theme)
        f4 = f4_cmp
        f5 = empty_fig
        g1 = chart_guide("대각선 칸(실제=예측)의 건수와 비율(%)이 높고, 나머지 칸이 작을수록 우수한 분류 모델입니다.")
        g2 = chart_guide("클래스별 정밀도(Precision)·재현율(Recall)·F1이 고르게 높을수록 특정 클래스 누락 없이 안정적입니다.")
        g3 = chart_guide("ROC 곡선은 왼쪽 위로 볼록할수록 좋으며, 이진 분류는 상단 임계값 슬라이더로 정밀도·재현율 균형을 즉시 조정할 수 있습니다.")
        g4 = g4_cmp
        g5 = html.Div()
        col3_style, col4_style, col5_style, col3_lg = show, (show if has_cmp_chart else hide), hide, 6
        seq_ctrl_style = hide
        pick_opts = [
            {"label": "1번 그래프 (맞힘·틀림 표 · 혼동 행렬)", "value": 1},
            {"label": "2번 그래프 (클래스별 정밀도·재현율·F1)", "value": 2},
            {"label": "3번 그래프 (구별력 ROC / PR 곡선)", "value": 3},
        ]
        if has_cmp_chart:
            pick_opts.append({"label": "4번 그래프 (후보 모델별 외부 Test 성능 비교)", "value": 4})

    valid_picks = {o["value"] for o in pick_opts}
    pick_val = no_update if (cur_pick in valid_picks) else (pick_opts[0]["value"] if pick_opts else 1)

    # 4) 표 영역 (후보 모델 일괄 비교 표 · 오차 상위/오분류 표 · 전체 예측 결과 상위 50행)
    table_blocks: List[Any] = []
    if has_cmp_chart:
        table_blocks.append(
            html.Div(
                className="automl-subcard mb-3",
                children=[
                    html.H6("🏆 아티팩트 내 모든 후보 모델의 외부 Test 성능 일괄 비교표", className="fw-bold mb-2"),
                    make_datatable(cmp_df, page_size=10),
                ],
            )
        )

    worst_df = eval_res.get("worst_df")
    if eval_res["has_target"] and isinstance(worst_df, pd.DataFrame) and not worst_df.empty:
        w_title = (
            f"🔎 오차가 가장 큰 표본 Top {len(worst_df)} (현장 원인 분석용)"
            if ptype == "regression"
            else f"🔎 오분류(틀린 예측) 표본 목록 ({len(worst_df)}건 표시)"
        )
        table_blocks.append(
            html.Div(
                className="automl-subcard mb-3",
                children=[
                    html.H6(w_title, className="fw-bold mb-2"),
                    make_datatable(worst_df, page_size=8),
                ],
            )
        )

    pred_df = eval_res["pred_df"]
    table_blocks.append(
        html.Div(
            className="automl-subcard mb-0",
            children=[
                html.H6(f"📋 예측·평가 결과 미리보기 (전체 {len(pred_df):,}행 중 상위 50행)", className="fw-bold mb-2"),
                make_datatable(pred_df.head(50), page_size=10),
            ],
        )
    )

    return (
        drift_ui,
        kpi_ui,
        {"display": "flex"},
        show,
        show,
        seq_ctrl_style,
        f1,
        f2,
        f3,
        f4,
        f5,
        g1,
        g2,
        g3,
        g4,
        g5,
        col3_style,
        col4_style,
        col5_style,
        col3_lg,
        pick_opts,
        pick_val,
        html.Div(table_blocks),
    )


# =====================================================================
# 콜백 8B: 전체 보기 그리드 ↔ 전용 단일 확대 뷰 전환 (높이 0px 붕괴 완전 차단)
# =====================================================================
@callback(
    Output("eval-single-wrap", "style"),
    Output("eval-grid-wrap", "style"),
    Output("eval-single-view-wrap", "style"),
    Output("eval-single-fig", "figure"),
    Output("eval-single-guide", "children"),
    Input("eval-view-mode", "value"),
    Input("eval-single-pick", "value"),
    Input("eval-fig-1", "figure"),
    Input("eval-fig-2", "figure"),
    Input("eval-fig-3", "figure"),
    Input("eval-fig-4", "figure"),
    Input("eval-fig-5", "figure"),
    State("eval-guide-1", "children"),
    State("eval-guide-2", "children"),
    State("eval-guide-3", "children"),
    State("eval-guide-4", "children"),
    State("eval-guide-5", "children"),
)
def toggle_external_eval_graph_view(mode, pick, f1, f2, f3, f4, f5, g1, g2, g3, g4, g5):
    hide, show = {"display": "none"}, {"display": "block"}
    if mode != "single":
        if ctx.triggered_id not in (None, "eval-view-mode"):
            return no_update, no_update, no_update, no_update, no_update
        return hide, show, hide, no_update, no_update

    p = max(1, min(5, int(pick or 1)))
    figs = [f1, f2, f3, f4, f5]
    guides = [g1, g2, g3, g4, g5]
    return show, hide, show, _clone_eval_figure_for_single(figs[p - 1], height=520), guides[p - 1]


clientside_callback(
    """
    function(mode, pick, singleFig) {
        function resizeEvalPageGraphs() {
            if (!window.Plotly || !window.Plotly.Plots) return;
            var ids = mode === 'single'
                ? ['eval-single-fig']
                : ['eval-fig-1', 'eval-fig-2', 'eval-fig-3', 'eval-fig-4', 'eval-fig-5'];
            ids.forEach(function(gid) {
                var root = document.getElementById(gid);
                if (!root) return;
                var gd = root.querySelector('.js-plotly-plot');
                if (gd && gd.offsetWidth > 0) {
                    try { window.Plotly.Plots.resize(gd); } catch (e) {}
                }
            });
        }
        setTimeout(resizeEvalPageGraphs, 90);
        setTimeout(resizeEvalPageGraphs, 260);
        return mode === 'single' ? 'eval-single-active' : 'eval-grid-active';
    }
    """,
    Output("eval-single-fig", "className"),
    Input("eval-view-mode", "value"),
    Input("eval-single-pick", "value"),
    Input("eval-single-fig", "figure"),
)


# =====================================================================
# 콜백 8C: 신경망 진단 · 섹션 4 XAI(순열 중요도 · PDP 옵션) · 섹션 5 자동 종합 보고서
# =====================================================================
@callback(
    Output("eval-nn-card", "style"),
    Output("eval-nn-badges", "children"),
    Output("eval-nn-loss-graph", "figure"),
    Output("eval-xai-card", "style"),
    Output("eval-xai-fi-badge", "children"),
    Output("eval-xai-fi-graph", "figure"),
    Output("eval-pdp-feat1", "options"),
    Output("eval-pdp-feat1", "value"),
    Output("eval-pdp-feat2", "options"),
    Output("eval-pdp-feat2", "value"),
    Output("eval-pdp-class-wrap", "style"),
    Output("eval-pdp-class", "options"),
    Output("eval-pdp-class", "value"),
    Output("eval-ai-card", "style"),
    Output("eval-narrative-md", "children"),
    Input("eval-model-store", "data"),
    Input("eval-test-store", "data"),
    Input("eval-submodel-select", "value"),
    Input("eval-target-col-select", "value"),
    Input("eval-th-slider", "value"),
    Input("app-theme-store", "data"),
    State("eval-pdp-feat1", "value"),
    State("eval-pdp-feat2", "value"),
    State("eval-pdp-class", "value"),
)
def render_external_eval_xai_and_narrative(
    model_store, test_store, submodel, target_sel, th_val, theme_data, cur_f1, cur_f2, cur_cls
):
    hide, show = {"display": "none"}, {"display": "block"}
    theme = str(theme_data or "light")
    empty_nn = build_nn_loss_curve_figure(None, theme=theme)
    empty_fi = build_feature_importance_bar_figure([], theme=theme)

    art, reg_summary = _resolve_active_artifact(model_store)
    if art is None or not test_store or not test_store.get("session_id"):
        return hide, html.Div(), empty_nn, hide, html.Div(), empty_fi, [], None, [{"label": "(선택 안 함)", "value": "(없음)"}], "(없음)", hide, [], None, hide, ""

    df_test = load_session_df(test_store["session_id"])
    if df_test is None or df_test.empty:
        return hide, html.Div(), empty_nn, hide, html.Div(), empty_fi, [], None, [{"label": "(선택 안 함)", "value": "(없음)"}], "(없음)", hide, [], None, hide, ""

    sel_model = submodel or art.best_model_name
    eff_target = None if (not target_sel or target_sel == "__NONE__") else str(target_sel)
    eff_th = float(th_val) if (art.cfg.problem_type == "binary" and th_val is not None) else None

    try:
        ev_bundle = _get_or_compute_external_eval_bundle(
            model_store, test_store, art, df_test, sel_model, eff_target, eff_th
        )
    except Exception:
        return hide, html.Div(), empty_nn, hide, html.Div(), empty_fi, [], None, [{"label": "(선택 안 함)", "value": "(없음)"}], "(없음)", hide, [], None, hide, ""

    # 1) 신경망 수렴 진단 (레지스트리 summary에 nn_diagnostics가 있는 경우)
    nn_diag = (reg_summary or {}).get("nn_diagnostics") or {}
    if nn_diag.get("available"):
        arch = nn_diag.get("architecture") or {}
        bk_map = {"pytorch_cuda": "⚡ PyTorch CUDA GPU", "pytorch_cpu": "🔥 PyTorch CPU", "numpy_resnet": "⚙️ NumPy BLAS ResNet"}
        bk_txt = bk_map.get(str(arch.get("backend", "")), str(arch.get("backend", "-")))
        arch_txt = "Tabular ResNet" if arch.get("arch") == "resnet" else "Dense MLP"
        hid_txt = "×".join(str(x) for x in (arch.get("hidden_sizes") or []))
        nn_badges = html.Div(
            [
                dbc.Badge(bk_txt, color="primary", className="me-1 mb-1 px-2 py-1"),
                dbc.Badge(f"구조: {arch_txt} ({hid_txt}) · {str(arch.get('activation', '')).upper()}", color="secondary", className="me-1 mb-1 px-2 py-1"),
                dbc.Badge(f"평균 Best Epoch: {nn_diag.get('best_epoch', '-')}", color="success", className="me-1 mb-1 px-2 py-1"),
            ],
            className="d-flex flex-wrap align-items-center",
        )
        nn_fig = build_nn_loss_curve_figure(nn_diag, theme=theme)
        nn_style = show
    else:
        nn_style, nn_badges, nn_fig = hide, html.Div(), empty_nn

    # 2) XAI: 순열 중요도 그래프 & 출처 배지
    fi_res = ev_bundle["fi_res"]
    fi_rows = fi_res.get("rows") or []
    fi_src = fi_res.get("source", "none")
    badge_color = "primary" if fi_src == "external_test" else ("info" if fi_src == "saved_reference" else "secondary")
    fi_badge = dbc.Badge(
        fi_res.get("source_label", ""),
        color=badge_color,
        text_color="dark" if badge_color == "info" else "white",
        className="px-2 py-1",
    )
    fi_fig = build_feature_importance_bar_figure(fi_rows, theme=theme)

    # 3) XAI: PDP 요인 드롭다운 구성 (실제 Test Data에 존재하는 피처 기준, 중요도 상위 우선 정렬)
    avail_feats = [c for c in (art.feature_cols or []) if c in df_test.columns]
    fi_order = [r["feature"] for r in fi_rows if r.get("feature") in avail_feats]
    ordered_feats = fi_order + [c for c in avail_feats if c not in fi_order]
    f1_opts = [{"label": c, "value": c} for c in ordered_feats]
    f1_val = cur_f1 if (cur_f1 in ordered_feats) else (ordered_feats[0] if ordered_feats else None)

    num_feats = [c for c in ordered_feats if pd.api.types.is_numeric_dtype(df_test[c])]
    f2_opts = [{"label": "(선택 안 함 — 1D 곡선만 보기)", "value": "(없음)"}] + [{"label": c, "value": c} for c in num_feats]
    f2_val = cur_f2 if (cur_f2 in num_feats or cur_f2 == "(없음)") else "(없음)"

    ptype = str(art.cfg.problem_type)
    cls_labels = [str(c) for c in (getattr(art, "class_labels", []) or [])]
    if ptype == "multiclass" and cls_labels:
        cls_wrap_style = show
        cls_opts = [{"label": c, "value": c} for c in cls_labels]
        cls_val = cur_cls if (cur_cls in cls_labels) else cls_labels[0]
    else:
        cls_wrap_style, cls_opts, cls_val = hide, [], None

    return (
        nn_style,
        nn_badges,
        nn_fig,
        show,
        fi_badge,
        fi_fig,
        f1_opts,
        f1_val,
        f2_opts,
        f2_val,
        cls_wrap_style,
        cls_opts,
        cls_val,
        show,
        ev_bundle["narrative_md"],
    )


# =====================================================================
# 콜백 9: 1D/2D PDP 요인 변화 곡선 & 등고선 지도 실시간 렌더링
# =====================================================================
@callback(
    Output("eval-xai-pdp-graph", "figure"),
    Input("eval-model-store", "data"),
    Input("eval-test-store", "data"),
    Input("eval-submodel-select", "value"),
    Input("eval-pdp-feat1", "value"),
    Input("eval-pdp-feat2", "value"),
    Input("eval-pdp-class", "value"),
    Input("app-theme-store", "data"),
)
def render_external_eval_pdp(model_store, test_store, submodel, feat1, feat2, target_cls, theme_data):
    theme = str(theme_data or "light")
    art, reg_summary = _resolve_active_artifact(model_store)
    if art is None or not test_store or not test_store.get("session_id") or not feat1:
        return build_pdp_single_figure(pd.DataFrame(), None, {}, None, theme=theme)
    df_test = load_session_df(test_store["session_id"])
    if df_test is None or df_test.empty:
        return build_pdp_single_figure(pd.DataFrame(), None, {}, None, theme=theme)
    work_df = df_test.copy()
    for c in (art.feature_cols or []):
        if c not in work_df.columns:
            work_df[c] = np.nan
    sel_model = submodel or art.best_model_name
    f2_use = None if (not feat2 or feat2 == "(없음)") else str(feat2)
    return build_pdp_single_figure(
        df=work_df,
        artifact=art,
        summary=reg_summary or {"problem_type": art.cfg.problem_type, "class_labels": list(getattr(art, "class_labels", []) or [])},
        feat1=str(feat1),
        feat2=f2_use,
        theme=theme,
        target_class=str(target_cls) if target_cls else None,
        model_name=sel_model,
    )


# =====================================================================
# 콜백 10: 핵심 수치 요인 2~5개 → 실험 설계(DOE) 원클릭 핸드오프
# =====================================================================
@callback(
    Output("app-handoff-store", "data", allow_duplicate=True),
    Output("eval-handoff-msg", "children"),
    Input("eval-btn-handoff-doe", "n_clicks"),
    State("eval-model-store", "data"),
    State("eval-test-store", "data"),
    State("eval-submodel-select", "value"),
    State("eval-target-col-select", "value"),
    State("eval-th-slider", "value"),
    prevent_initial_call=True,
)
def handoff_external_eval_to_doe(n_clicks, model_store, test_store, submodel, target_sel, th_val):
    if not n_clicks:
        return no_update, no_update
    art, _ = _resolve_active_artifact(model_store)
    if art is None or not test_store or not test_store.get("session_id"):
        return no_update, dbc.Alert("먼저 모델과 외부 Test Data를 불러와 주세요.", color="warning", className="py-1 mb-0 small")
    df_test = load_session_df(test_store["session_id"])
    if df_test is None or df_test.empty:
        return no_update, dbc.Alert("Test Data 세션이 만료되었습니다. 파일을 다시 올려주세요.", color="warning", className="py-1 mb-0 small")

    sel_model = submodel or art.best_model_name
    eff_target = None if (not target_sel or target_sel == "__NONE__") else str(target_sel)
    eff_th = float(th_val) if (art.cfg.problem_type == "binary" and th_val is not None) else None
    ev_bundle = _get_or_compute_external_eval_bundle(model_store, test_store, art, df_test, sel_model, eff_target, eff_th)
    fi_rows = ev_bundle["fi_res"].get("rows") or []
    f_ranges = getattr(art, "feature_ranges", {}) or {}
    col_descs = (ev_bundle["info"].get("domain_context") or {}).get("column_descriptions") or {}

    candidate_names = [r["feature"] for r in fi_rows if r.get("feature")] + list(art.feature_cols or [])
    seen = set()
    doe_factors = []
    for fname in candidate_names:
        if fname in seen:
            continue
        seen.add(fname)
        finfo = f_ranges.get(fname, {})
        is_num = finfo.get("type") == "numeric" or (fname in df_test.columns and pd.api.types.is_numeric_dtype(df_test[fname]))
        if not is_num:
            continue
        if finfo.get("type") == "numeric":
            lo = round(float(finfo.get("min", 0.0)), 3)
            hi = round(float(finfo.get("max", 1.0)), 3)
            mid = round(float(finfo.get("median", 0.5 * (lo + hi))), 3)
        else:
            ser = pd.to_numeric(df_test[fname], errors="coerce").dropna()
            if ser.empty:
                continue
            lo = round(float(ser.min()), 3)
            hi = round(float(ser.max()), 3)
            mid = round(float(ser.median()), 3)
        if hi <= lo:
            hi = round(lo + 1.0, 3)
        unit_txt = str((col_descs.get(fname) or {}).get("unit") or "")
        doe_factors.append({"name": fname, "unit": unit_txt, "low": lo, "center": mid, "high": hi})
        if len(doe_factors) >= 5:
            break

    if len(doe_factors) < 2:
        return no_update, dbc.Alert(
            f"⚠️ 실험계획법(DOE)은 최소 2개 이상의 연속형(숫자) 공정 인자가 필요합니다 (현재 감지: {len(doe_factors)}개).",
            color="warning",
            className="py-2 mb-0 small",
        )

    payload = {
        "source": "automl_evaluate",
        "exp_id": model_store.get("exp_id") or "",
        "target_name": art.cfg.target,
        "target_unit": str((col_descs.get(art.cfg.target) or {}).get("unit") or ""),
        "recommended_design": "rsm_ccd" if len(doe_factors) <= 4 else "full",
        "factors": doe_factors,
    }
    alert = dbc.Alert(
        [
            html.B(f"✅ 핵심 수치 인자 {len(doe_factors)}개({', '.join(f['name'] for f in doe_factors)})를 실험계획법(DOE)으로 보냈습니다! "),
            dcc.Link("👉 실험 설계(DOE) 화면으로 이동하기", href="/doe-design", className="fw-bold ms-2"),
        ],
        color="success",
        className="py-2 mb-0 small",
    )
    return payload, alert


# =====================================================================
# 콜백 11~15: 섹션 5 AI 엔지니어링 자문 4모드 (오프라인 / Antigravity / Gemini / 사내 LLM)
# =====================================================================
@callback(
    Output("eval-llm-agy-box", "style"),
    Output("eval-llm-gemini-box", "style"),
    Output("eval-llm-internal-box", "style"),
    Input("eval-llm-mode", "value"),
)
def toggle_eval_llm_inputs(mode):
    show, hide = {"display": "block"}, {"display": "none"}
    return (
        show if mode == "antigravity" else hide,
        show if mode == "gemini" else hide,
        show if mode == "internal" else hide,
    )


@callback(
    Output("eval-agy-custom-wrap", "style"),
    Input("eval-agy-model", "value"),
)
def toggle_eval_agy_custom(model_val):
    return {"display": "block"} if model_val == "__custom__" else {"display": "none"}


@callback(
    Output("eval-gemini-custom-wrap", "style"),
    Input("eval-gemini-model", "value"),
)
def toggle_eval_gemini_custom(model_val):
    return {"display": "block"} if model_val == "__custom__" else {"display": "none"}


@callback(
    Output("eval-agy-model", "options"),
    Output("eval-agy-model", "value"),
    Output("eval-agy-status-msg", "children"),
    Input("eval-llm-mode", "value"),
    Input("eval-btn-fetch-agy-models", "n_clicks"),
    State("eval-agy-model", "value"),
    prevent_initial_call=True,
)
def fetch_eval_antigravity_models(mode, _n_clicks, cur_val):
    if ctx.triggered_id == "eval-llm-mode" and mode != "antigravity":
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
    Output("eval-gemini-model", "options"),
    Output("eval-gemini-model", "value"),
    Output("eval-gemini-fetch-msg", "children"),
    Input("eval-llm-mode", "value"),
    Input("eval-btn-fetch-gemini-models", "n_clicks"),
    State("eval-llm-apikey", "value"),
    State("eval-gemini-model", "value"),
    prevent_initial_call=True,
)
def fetch_eval_gemini_models(mode, _n_clicks, api_key, cur_val):
    if ctx.triggered_id == "eval-llm-mode" and mode != "gemini":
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
    Output("eval-prompt-preview-text", "children"),
    Input("eval-model-store", "data"),
    Input("eval-test-store", "data"),
    Input("eval-submodel-select", "value"),
    Input("eval-target-col-select", "value"),
    Input("eval-th-slider", "value"),
    Input("eval-llm-question", "value"),
)
def update_eval_prompt_preview(model_store, test_store, submodel, target_sel, th_val, question):
    art, _ = _resolve_active_artifact(model_store)
    if art is None or not test_store or not test_store.get("session_id"):
        return "모델과 외부 Test Data를 올리면 집계 통계 요약 프롬프트가 자동으로 생성됩니다."
    df_test = load_session_df(test_store["session_id"])
    if df_test is None or df_test.empty:
        return "외부 Test Data 세션이 만료되었습니다."
    sel_model = submodel or art.best_model_name
    eff_target = None if (not target_sel or target_sel == "__NONE__") else str(target_sel)
    eff_th = float(th_val) if (art.cfg.problem_type == "binary" and th_val is not None) else None
    try:
        ev_bundle = _get_or_compute_external_eval_bundle(model_store, test_store, art, df_test, sel_model, eff_target, eff_th)
    except Exception as exc:
        return f"프롬프트 생성 불가: {exc}"
    cmp_df = ev_bundle["cmp_df"]
    cmp_rows = cmp_df.to_dict("records") if (cmp_df is not None and not cmp_df.empty) else []
    return build_external_eval_sanitized_prompt(
        model_info=ev_bundle["info"],
        eval_res=ev_bundle["eval_res"],
        model_compare_rows=cmp_rows,
        fi_rows=ev_bundle["fi_res"].get("rows") or [],
        test_source_name=ev_bundle["src_name"],
        user_question=question or "",
    )


@callback(
    Output("eval-llm-status", "children"),
    Output("eval-llm-output-md", "children"),
    Input("eval-btn-ask-llm", "n_clicks"),
    State("eval-model-store", "data"),
    State("eval-test-store", "data"),
    State("eval-submodel-select", "value"),
    State("eval-target-col-select", "value"),
    State("eval-th-slider", "value"),
    State("eval-llm-mode", "value"),
    State("eval-agy-model", "value"),
    State("eval-agy-model-custom", "value"),
    State("eval-llm-apikey", "value"),
    State("eval-gemini-model", "value"),
    State("eval-gemini-model-custom", "value"),
    State("eval-internal-url", "value"),
    State("eval-internal-model", "value"),
    State("eval-internal-apikey", "value"),
    State("eval-llm-question", "value"),
    prevent_initial_call=True,
)
def ask_eval_ai_assistant(
    _n, model_store, test_store, submodel, target_sel, th_val,
    mode, agy_model, agy_custom, gem_key, gem_model, gem_custom, int_url, int_model, int_key, question,
):
    art, _ = _resolve_active_artifact(model_store)
    if art is None or not test_store or not test_store.get("session_id"):
        msg = "⚠️ 먼저 모델과 외부 Test Data를 불러와 주세요."
        return dbc.Alert(msg, color="warning", className="py-1 mb-0 small"), msg
    df_test = load_session_df(test_store["session_id"])
    if df_test is None or df_test.empty:
        msg = "⚠️ 외부 Test Data 세션이 만료되었습니다. 파일을 다시 올려주세요."
        return dbc.Alert(msg, color="warning", className="py-1 mb-0 small"), msg

    sel_model = submodel or art.best_model_name
    eff_target = None if (not target_sel or target_sel == "__NONE__") else str(target_sel)
    eff_th = float(th_val) if (art.cfg.problem_type == "binary" and th_val is not None) else None
    ev_bundle = _get_or_compute_external_eval_bundle(model_store, test_store, art, df_test, sel_model, eff_target, eff_th)
    cmp_df = ev_bundle["cmp_df"]
    cmp_rows = cmp_df.to_dict("records") if (cmp_df is not None and not cmp_df.empty) else []

    if mode == "antigravity":
        sel_gem = (agy_custom or "").strip() if agy_model == "__custom__" else (agy_model or "auto")
    else:
        sel_gem = (gem_custom or "").strip() if gem_model == "__custom__" else gem_model
    api_key = gem_key if mode == "gemini" else (int_key if mode == "internal" else "")

    res = generate_external_eval_ai_commentary(
        model_info=ev_bundle["info"],
        eval_res=ev_bundle["eval_res"],
        narrative_md=ev_bundle["narrative_md"],
        model_compare_rows=cmp_rows,
        fi_rows=ev_bundle["fi_res"].get("rows") or [],
        test_source_name=ev_bundle["src_name"],
        mode_override=mode,
        api_key_override=api_key,
        gemini_model_override=sel_gem,
        internal_url_override=int_url,
        internal_model_override=int_model,
        user_question=question or "",
    )
    if res.get("success") and not res.get("fallback_used"):
        if res.get("truncated"):
            status = dbc.Alert(f"⚠️ [{res.get('mode_used')}] 해설 생성 완료 (출력 길이 제한 도달)", color="warning", className="py-1 mb-0 small fw-bold")
        elif int(res.get("continuations", 0) or 0) > 0:
            status = dbc.Alert(f"✅ [{res.get('mode_used')}] 해설 생성 완료 (긴 리포트 자동 이어쓰기 완료)", color="success", className="py-1 mb-0 small fw-bold")
        else:
            status = dbc.Alert(f"✅ [{res.get('mode_used')}] 해설 생성 완료", color="success", className="py-1 mb-0 small fw-bold")
    elif res.get("fallback_used"):
        status = dbc.Alert(f"⚠️ {res.get('mode_used')} — {res.get('error_detail') or '자동 폴백'}", color="warning", className="py-1 mb-0 small fw-bold")
    else:
        status = dbc.Alert(f"ℹ️ {res.get('mode_used')}", color="info", className="py-1 mb-0 small")
    return status, res.get("commentary", "")


# =====================================================================
# 콜백 16: 평가 결과 CSV / Excel / HTML 보고서 / Markdown 다운로드 (신규 그래프 · AI 해설 포함)
# =====================================================================
@callback(
    Output("eval-dl-result-file", "data"),
    Input("eval-btn-dl-csv", "n_clicks"),
    Input("eval-btn-dl-xlsx", "n_clicks"),
    Input("eval-btn-dl-html", "n_clicks"),
    Input("eval-btn-dl-md", "n_clicks"),
    State("eval-model-store", "data"),
    State("eval-test-store", "data"),
    State("eval-submodel-select", "value"),
    State("eval-target-col-select", "value"),
    State("eval-th-slider", "value"),
    State("eval-seq-style", "value"),
    State("eval-seq-sort", "value"),
    State("eval-llm-output-md", "children"),
    prevent_initial_call=True,
)
def export_external_eval_files(
    _n_csv, _n_xlsx, _n_html, _n_md,
    model_store, test_store, submodel, target_sel, th_val, seq_style, seq_sort, llm_text,
):
    art, _ = _resolve_active_artifact(model_store)
    if art is None or not test_store or not test_store.get("session_id"):
        return no_update
    df_test = load_session_df(test_store["session_id"])
    if df_test is None or df_test.empty:
        return no_update

    sel_model = submodel or art.best_model_name
    eff_target = None if (not target_sel or target_sel == "__NONE__") else str(target_sel)
    eff_th = float(th_val) if (art.cfg.problem_type == "binary" and th_val is not None) else None
    src_name = str(test_store.get("filename") or "external_test")
    slug = re.sub(r"[^0-9A-Za-z가-힣_-]+", "_", sel_model).strip("_") or "model"

    ev_bundle = _get_or_compute_external_eval_bundle(model_store, test_store, art, df_test, sel_model, eff_target, eff_th)
    eval_res = ev_bundle["eval_res"]
    cmp_df = ev_bundle["cmp_df"]
    fi_rows = ev_bundle["fi_res"].get("rows") or []
    narr_md = ev_bundle["narrative_md"]
    pred_df = eval_res["pred_df"]

    if isinstance(llm_text, str) and llm_text.startswith("위에서 엔진"):
        llm_text = None

    trig = ctx.triggered_id

    if trig == "eval-btn-dl-csv":
        return dict(content="\ufeff" + pred_df.to_csv(index=False), filename=f"{slug}_external_eval.csv", type="text/csv;charset=utf-8")

    if trig == "eval-btn-dl-xlsx":
        bio = io.BytesIO()
        with pd.ExcelWriter(bio, engine="openpyxl") as writer:
            _sanitize_excel_df(pred_df).to_excel(writer, sheet_name="1_예측및오차결과", index=False)
            det = eval_res.get("detailed_metrics") or {}
            if det:
                m_rows = [
                    {"지표": k, "값": v["value"], "95%_하한": v["ci_low"], "95%_상한": v["ci_high"]}
                    for k, v in det.items() if isinstance(v, dict) and "value" in v
                ]
                _sanitize_excel_df(pd.DataFrame(m_rows)).to_excel(writer, sheet_name="2_외부Test지표", index=False)
            sdiag_rows = (eval_res.get("schema_diag") or {}).get("drift_rows") or []
            if sdiag_rows:
                _sanitize_excel_df(pd.DataFrame(sdiag_rows)).to_excel(writer, sheet_name="3_분포이탈진단", index=False)
            if fi_rows:
                _sanitize_excel_df(pd.DataFrame(fi_rows)).to_excel(writer, sheet_name="4_핵심요인중요도", index=False)
        return dcc.send_bytes(bio.getvalue(), f"{slug}_external_eval.xlsx")

    if trig == "eval-btn-dl-md":
        md = build_external_eval_markdown(
            art,
            eval_res,
            model_compare_df=cmp_df if (cmp_df is not None and not cmp_df.empty) else None,
            test_source_name=src_name,
            narrative_md=narr_md,
            llm_commentary=llm_text,
        )
        return dict(content=md, filename=f"{slug}_external_eval_report.md")

    if trig == "eval-btn-dl-html":
        figs = _build_eval_figures_for_res(
            eval_res,
            target_name=art.cfg.target,
            theme="light",
            seq_style=str(seq_style or "scatter"),
            seq_sort=str(seq_sort or "asc"),
            cmp_df=cmp_df,
            fi_rows=fi_rows,
        )
        html_str = build_external_eval_html(
            art,
            eval_res,
            figs,
            model_compare_df=cmp_df if (cmp_df is not None and not cmp_df.empty) else None,
            test_source_name=src_name,
            narrative_md=narr_md,
            llm_commentary=llm_text,
        )
        return dict(content=html_str, filename=f"{slug}_external_eval_report.html")

    return no_update
