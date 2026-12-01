# -*- coding: utf-8 -*-
"""
사내 멀티유저 AutoML 실험 레지스트리 및 통계적 실험 비교 페이지 (pages/21_AutoML_Experiments.py)
경로: /automl/experiments

개선 사항:
- 영구 삭제 전 확인 모달(dbc.Modal) 추가로 오클릭 데이터 손실 차단
- score_val / score_test / pred_ms_per_1k None 값 안전 포맷팅
- compare_two_experiments의 paired_skip_reason 및 분류 McNemar 검정 결과 UI 표시
"""

import json
from typing import Any, Dict, List, Optional
import dash
from dash import Input, Output, State, callback, ctx, dash_table, dcc, html, no_update
import dash_bootstrap_components as dbc
import plotly.graph_objects as go

from omt_automl.registry import (
    compare_two_experiments,
    delete_experiment,
    get_experiment_bundle,
    list_experiments,
)
from omt_automl.plots import apply_chart_theme, get_theme_palette


dash.register_page(
    __name__,
    path="/automl/experiments",
    name="AutoML 실험 이력 비교",
    title="AutoML 실험 이력 및 통계 비교 - Open Minitab",
)


def _fmt_num(val: Any, digits: int = 4, default: str = "-") -> str:
    try:
        if val is None:
            return default
        f = float(val)
        return f"{f:.{digits}f}"
    except (TypeError, ValueError):
        return default


def layout() -> html.Div:
    return dbc.Container(
        fluid=True,
        className="py-3",
        children=[
            # 삭제 확인 모달
            dbc.Modal(
                id="exp-delete-modal",
                is_open=False,
                centered=True,
                children=[
                    dbc.ModalHeader(dbc.ModalTitle("⚠️ 실험 기록 영구 삭제 확인")),
                    dbc.ModalBody(id="exp-delete-modal-body"),
                    dbc.ModalFooter([
                        dbc.Button("취소", id="exp-btn-delete-cancel", color="secondary", outline=True, size="sm"),
                        dbc.Button("영구 삭제 실행", id="exp-btn-delete-confirm", color="danger", size="sm"),
                    ]),
                ],
            ),

            html.Div(
                className="automl-hero-banner",
                children=[
                    dbc.Row(
                        align="center",
                        children=[
                            dbc.Col(
                                md=8,
                                children=[
                                    html.H3("🗂️ 사내 멀티유저 AutoML 실험 레지스트리 & 통계적 비교", className="fw-bold mb-1"),
                                    html.P(
                                        "SQLite WAL 기반 다중 사용자 실험 이력을 조회하고, 두 실험(A vs B) 간 예측 오차의 통계적 유의성(Paired t/Wilcoxon/McNemar) 및 동등성(TOST)을 비교합니다.",
                                        className="mb-0 opacity-90",
                                    ),
                                ],
                            ),
                            dbc.Col(
                                md=4,
                                className="text-md-end mt-3 mt-md-0",
                                children=[
                                    dbc.ButtonGroup([
                                        dbc.Button("🤖 AutoML 통합 워크플로우", href="/automl", color="light", size="sm", outline=True),
                                        dbc.Button("🧪 모델 불러오기·평가", href="/automl/evaluate", color="light", size="sm", outline=True),
                                        dbc.Button("🎯 예측·공정 역설계", href="/automl/predict", color="warning", size="sm"),
                                    ]),
                                ],
                            ),
                        ],
                    ),
                ],
            ),

            # 1. 실험 목록 및 필터
            html.Div(
                className="automl-card",
                children=[
                    dbc.Row(
                        className="g-2 align-items-end mb-3",
                        children=[
                            dbc.Col(
                                md=3,
                                children=[
                                    dbc.Label("문제 유형 필터", className="small fw-bold mb-1"),
                                    dcc.Dropdown(
                                        id="exp-filter-ptype",
                                        options=[
                                            {"label": "전체 문제 유형 (ALL)", "value": "ALL"},
                                            {"label": "회귀 (regression)", "value": "regression"},
                                            {"label": "이진 분류 (binary)", "value": "binary"},
                                            {"label": "다중 분류 (multiclass)", "value": "multiclass"},
                                        ],
                                        value="ALL",
                                        clearable=False,
                                    ),
                                ],
                            ),
                            dbc.Col(
                                md=3,
                                children=[
                                    dbc.Label("담당자(Owner) 검색", className="small fw-bold mb-1"),
                                    dbc.Input(id="exp-filter-owner", placeholder="비워두면 전체 조회", size="sm"),
                                ],
                            ),
                            dbc.Col(
                                md=6,
                                className="text-md-end",
                                children=[
                                    dbc.Button("🔄 목록 새로고침", id="exp-btn-refresh", color="primary", size="sm", className="me-2"),
                                    dbc.Button("🗑️ 선택한 기준 실험(A) 삭제", id="exp-btn-delete", color="danger", outline=True, size="sm"),
                                ],
                            ),
                        ],
                    ),
                    html.Div(id="exp-registry-table-div"),
                ],
            ),

            # 2. 두 실험(A vs B) 통계 비교 및 상세 설정 확인
            html.Div(
                className="automl-card",
                children=[
                    html.H5("⚖️ 두 실험(기준 실험 A vs 비교 실험 B) 통계적 유의성 & TOST 동등성 비교", className="fw-bold mb-3"),
                    dbc.Row(
                        className="g-3 align-items-end mb-3",
                        children=[
                            dbc.Col(
                                md=5,
                                children=[
                                    dbc.Label("기준 실험 (Experiment A)", className="fw-bold"),
                                    dcc.Dropdown(id="exp-select-a", placeholder="기준 실험 선택"),
                                ],
                            ),
                            dbc.Col(
                                md=5,
                                children=[
                                    dbc.Label("비교 실험 (Experiment B)", className="fw-bold"),
                                    dcc.Dropdown(id="exp-select-b", placeholder="비교 실험 선택"),
                                ],
                            ),
                            dbc.Col(
                                md=2,
                                children=[
                                    dbc.Button("🔍 A vs B 비교 실행", id="exp-btn-compare", color="success", className="w-100 fw-bold"),
                                ],
                            ),
                        ],
                    ),
                    html.Div(id="exp-compare-result-div"),
                ],
            ),
        ],
    )


@callback(
    Output("exp-delete-modal", "is_open"),
    Output("exp-delete-modal-body", "children"),
    Input("exp-btn-delete", "n_clicks"),
    Input("exp-btn-delete-cancel", "n_clicks"),
    Input("exp-btn-delete-confirm", "n_clicks"),
    State("exp-select-a", "value"),
    prevent_initial_call=True,
)
def toggle_delete_modal(_n_del, _n_cancel, _n_confirm, sel_a):
    trig = ctx.triggered_id
    if trig == "exp-btn-delete" and sel_a:
        body = html.Div([
            html.P(f"기준 실험(A) [{sel_a}] 의 모델 파일(.pkl), 요약 리포트 및 레지스트리 기록을 영구 삭제하시겠습니까?", className="mb-2 fw-bold"),
            html.Small("삭제 후에는 복구할 수 없습니다.", className="text-danger"),
        ])
        return True, body
    return False, no_update


@callback(
    Output("exp-registry-table-div", "children"),
    Output("exp-select-a", "options"),
    Output("exp-select-a", "value"),
    Output("exp-select-b", "options"),
    Output("exp-select-b", "value"),
    Input("exp-btn-refresh", "n_clicks"),
    Input("exp-btn-delete-confirm", "n_clicks"),
    Input("exp-filter-ptype", "value"),
    Input("exp-filter-owner", "value"),
    State("exp-select-a", "value"),
)
def refresh_or_delete_experiments(
    _n_ref: Optional[int],
    _n_del_confirm: Optional[int],
    ptype_filter: str,
    owner_filter: Optional[str],
    sel_a: Optional[str],
):
    if ctx.triggered_id == "exp-btn-delete-confirm" and sel_a:
        delete_experiment(sel_a)

    owner_arg = owner_filter.strip() if (owner_filter and owner_filter.strip()) else None
    exps = list_experiments(owner_filter=owner_arg, problem_filter=ptype_filter, limit=100)

    if not exps:
        empty_alert = dbc.Alert(
            "아직 등록된 AutoML 실험 이력이 없습니다. [AutoML 통합 분석] 페이지에서 첫 실험을 실행해 보세요.",
            color="info",
            className="mb-0",
        )
        return empty_alert, [], None, [], None

    table_rows = []
    opts = []
    for r in exps:
        sv = r.get("score_val")
        st = r.get("score_test")
        el = r.get("elapsed_sec")
        table_rows.append({
            "실험 ID": r["exp_id"],
            "실험명": r["exp_name"],
            "담당자": r["owner"],
            "유형": r["problem_type"],
            "타깃": r["target_col"],
            "평가지표": r["eval_metric"],
            "챔피언 모델": r["champion_model"],
            "검증(CV) 점수": round(float(sv), 4) if sv is not None else "-",
            "Test 점수": round(float(st), 4) if st is not None else "-",
            "장치": f"{str(r.get('device_used') or 'cpu').upper()}" + (" (폴백)" if r.get("device_fallback") else ""),
            "행×특성": f"{r['n_rows']}×{r['n_features']}",
            "소요(초)": round(float(el), 2) if el is not None else "-",
            "생성 일시": r["created_at"],
        })
        opts.append({
            "label": f"[{r['created_at']}] {r['exp_name']} ({r['champion_model']}, Test={_fmt_num(st, 4)})",
            "value": r["exp_id"],
        })

    dt = dash_table.DataTable(
        data=table_rows,
        columns=[{"name": k, "id": k} for k in table_rows[0].keys()],
        page_size=10,
        style_table={"overflowX": "auto"},
        style_cell={"textAlign": "center", "padding": "6px", "fontSize": "12px"},
    )
    val_a = opts[0]["value"]
    val_b = opts[1]["value"] if len(opts) >= 2 else opts[0]["value"]
    return dt, opts, val_a, opts, val_b


@callback(
    Output("exp-compare-result-div", "children"),
    Input("exp-btn-compare", "n_clicks"),
    Input("exp-select-a", "value"),
    Input("exp-select-b", "value"),
    Input("app-theme-store", "data"),
)
def render_experiment_comparison(
    _n_clicks: Optional[int],
    exp_a: Optional[str],
    exp_b: Optional[str],
    theme_data: Optional[str],
):
    theme = str(theme_data or "light")
    pal = get_theme_palette(theme)
    if not exp_a or not exp_b:
        return html.Div()

    comp = compare_two_experiments(exp_a, exp_b)
    if "error" in comp:
        return dbc.Alert(comp["error"], color="warning")

    a_info = comp["exp_a"]
    b_info = comp["exp_b"]
    diff = float(comp.get("score_test_diff_b_minus_a") or 0.0)
    paired = comp.get("paired_test") or {}
    tost = comp.get("tost_equivalence") or {}
    mcnemar = comp.get("mcnemar_test") or {}
    skip_reason = comp.get("paired_skip_reason")

    bundle_a = get_experiment_bundle(exp_a)
    cfg_a_str = json.dumps(bundle_a["summary"].get("config", {}), ensure_ascii=False, indent=2) if bundle_a else "{}"

    a_val = float(a_info.get("score_val") or 0.0)
    a_test = float(a_info.get("score_test") or 0.0)
    b_val = float(b_info.get("score_val") or 0.0)
    b_test = float(b_info.get("score_test") or 0.0)

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name=f"A: {a_info['exp_name']} ({a_info['champion_model']})",
            x=["교차검증(CV) 점수", "홀드아웃 Test 점수"],
            y=[a_val, a_test],
            marker_color=pal["primary"],
            text=[f"{a_val:.4f}", f"{a_test:.4f}"],
            textposition="auto",
        )
    )
    fig.add_trace(
        go.Bar(
            name=f"B: {b_info['exp_name']} ({b_info['champion_model']})",
            x=["교차검증(CV) 점수", "홀드아웃 Test 점수"],
            y=[b_val, b_test],
            marker_color=pal["secondary"],
            text=[f"{b_val:.4f}", f"{b_test:.4f}"],
            textposition="auto",
        )
    )
    fig.update_layout(barmode="group")
    fig = apply_chart_theme(fig, theme=theme, height=340, title_text="📊 실험 A vs 실험 B 점수 직접 비교")

    if skip_reason:
        stat_title = "대응 검정 생략"
        stat_msg = f"ℹ️ {skip_reason}"
    elif mcnemar:
        stat_title = "McNemar · TOST 완료"
        mc_p = float(mcnemar.get("p_value", 1.0))
        mc_stat = float(mcnemar.get("stat", mcnemar.get("statistic", 0.0)))
        stat_msg = (
            f"McNemar χ²={mc_stat:.3f} (p={mc_p:.4f}) | "
            f"TOST 동등성: {'✅ 동등함' if tost.get('is_equivalent') else '차이 존재'} (p={tost.get('p_tost', 1.0):.4f})"
        )
    elif paired:
        stat_title = "쌍체 검정 완료"
        stat_msg = (
            f"Paired t p={paired.get('t_p', 1.0):.4f} / Wilcoxon p={paired.get('wilcoxon_p', 1.0):.4f} | "
            f"TOST 동등성: {'✅ 통계적으로 동등함' if tost.get('is_equivalent') else '차이 존재'} (p={tost.get('p_tost', 1.0):.4f})"
        )
    else:
        stat_title = "비교 완료"
        stat_msg = "동일 테스트 샘플 오차 비교 데이터 없음"

    return html.Div([
        dbc.Row(
            className="g-3 mb-3",
            children=[
                dbc.Col(
                    md=4,
                    children=html.Div(
                        className="automl-kpi-box",
                        children=[
                            html.Div("실험 B - 실험 A 점수 변화량", className="automl-kpi-title"),
                            html.Div(f"{diff:+.4f}", className="automl-kpi-value"),
                            html.Small(f"A: {a_info['champion_model']} vs B: {b_info['champion_model']}", className="text-muted"),
                        ],
                    ),
                ),
                dbc.Col(
                    md=4,
                    children=html.Div(
                        className="automl-kpi-box",
                        children=[
                            html.Div("추론 지연시간 비교 (1,000행 기준)", className="automl-kpi-title"),
                            html.Div(
                                f"A: {_fmt_num(a_info.get('pred_ms_per_1k'), 2)}ms / B: {_fmt_num(b_info.get('pred_ms_per_1k'), 2)}ms",
                                className="automl-kpi-value",
                            ),
                            html.Small(f"학습 시간: A {_fmt_num(a_info.get('elapsed_sec'), 2)}초 vs B {_fmt_num(b_info.get('elapsed_sec'), 2)}초", className="text-muted"),
                        ],
                    ),
                ),
                dbc.Col(
                    md=4,
                    children=html.Div(
                        className="automl-kpi-box",
                        children=[
                            html.Div("Minitab 쌍체 검정 & TOST 동등성", className="automl-kpi-title"),
                            html.Div(stat_title, className="automl-kpi-value"),
                            html.Small(stat_msg, className="text-muted"),
                        ],
                    ),
                ),
            ],
        ),
        dcc.Graph(figure=fig, config={"displaylogo": False, "responsive": True}),
        html.Details(
            className="mt-2",
            children=[
                html.Summary("⚙️ 기준 실험(A) 전체 하이퍼파라미터 및 재현용 설정 JSON 보기", className="fw-bold"),
                html.Pre(cfg_a_str, className="automl-subcard mt-2", style={"maxHeight": "300px", "overflowY": "auto", "fontSize": "12px"}),
            ],
        ),
    ])
