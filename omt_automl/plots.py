# -*- coding: utf-8 -*-
"""
AutoML 워크플로우 전용 100% Plotly 기반 시각화 모듈 (omt_automl.plots)
- 다크 모드(dark) 및 라이트 모드(light) 완벽 대응
- 1) 데이터 사전 진단 2x2 차트 (타겟 분포/규격선, 정규 확률도/클래스 비중, I-MR 드리프트, 변수 상관성 스크리닝)
- 2) 모델 리더보드 & 정확도-지연시간 파레토 차트 (1x2)
- 3) 모델 성능 및 잔차/분류 진단 차트 (2x2)
- 4) 변수 중요도(p-value 색상) 및 1D PDP / 2D 상호작용 등고선 차트 (2x2)
"""

from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats


def get_theme_palette(theme: str = "light") -> Dict[str, Any]:
    """현재 테마(light/dark)에 맞는 Plotly 색상 팔레트를 반환합니다."""
    is_dark = str(theme).lower() == "dark"
    if is_dark:
        return {
            "is_dark": True,
            "template": "plotly_dark",
            "paper_bg": "#111827",
            "plot_bg": "#1f2937",
            "font_color": "#f3f4f6",
            "muted_color": "#9ca3af",
            "grid_color": "#374151",
            "zero_line": "#4b5563",
            "primary": "#60a5fa",
            "secondary": "#34d399",
            "accent": "#fbbf24",
            "danger": "#f87171",
            "purple": "#a78bfa",
        }
    return {
        "is_dark": False,
        "template": "plotly_white",
        "paper_bg": "#ffffff",
        "plot_bg": "#f8fafc",
        "font_color": "#0f172a",
        "muted_color": "#475569",
        "grid_color": "#e2e8f0",
        "zero_line": "#cbd5e1",
        "primary": "#2563eb",
        "secondary": "#059669",
        "accent": "#d97706",
        "danger": "#dc2626",
        "purple": "#7c3aed",
    }


def apply_chart_theme(fig: go.Figure, theme: str = "light", height: int = 580, title_text: str = "") -> go.Figure:
    """모든 Plotly Figure에 일관된 다크/라이트 테마와 폰트 가독성을 적용합니다."""
    pal = get_theme_palette(theme)
    fig.update_layout(
        template=pal["template"],
        paper_bgcolor=pal["paper_bg"],
        plot_bgcolor=pal["plot_bg"],
        font=dict(family="Pretendard, Malgun Gothic, sans-serif", color=pal["font_color"], size=12),
        height=height,
        margin=dict(l=55, r=35, t=68 if title_text else 48, b=50),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(color=pal["font_color"], size=11),
        ),
    )
    if title_text:
        fig.update_layout(
            title=dict(
                text=title_text,
                font=dict(size=15, color=pal["font_color"]),
                x=0.01,
                xanchor="left",
            )
        )
    fig.update_xaxes(
        gridcolor=pal["grid_color"],
        zerolinecolor=pal["zero_line"],
        tickfont=dict(color=pal["font_color"]),
        title_font=dict(color=pal["font_color"]),
    )
    fig.update_yaxes(
        gridcolor=pal["grid_color"],
        zerolinecolor=pal["zero_line"],
        tickfont=dict(color=pal["font_color"]),
        title_font=dict(color=pal["font_color"]),
    )
    if fig.layout.annotations:
        for ann in fig.layout.annotations:
            if not (ann.font and ann.font.color):
                ann.font = dict(color=pal["font_color"]) if not ann.font else ann.font
                ann.font.color = pal["font_color"]
    return fig


def build_diagnosis_figure(
    df: pd.DataFrame,
    diagnosis: Dict[str, Any],
    theme: str = "light",
    lsl: Optional[float] = None,
    usl: Optional[float] = None,
) -> go.Figure:
    """
    데이터 사전 통계 진단 2x2 대시보드 차트를 생성합니다.
    """
    pal = get_theme_palette(theme)
    target_col = diagnosis.get("target_col", "")
    problem_type = diagnosis.get("problem_type", "regression")
    y_raw = df[target_col].dropna() if target_col in df.columns else pd.Series([], dtype=float)
    t_diag = diagnosis.get("target_diagnosis") or diagnosis.get("target_analysis") or {}

    if problem_type == "regression":
        sub_titles = (
            f"① 타겟({target_col}) 분포 및 규격 한계",
            "② 타겟 정규 확률도 (Normal Q-Q Plot)",
            "③ 시간/수집 순서 추이 및 I-MR 관리선",
            "④ 입력 변수-타겟 상관성 스크리닝 (|r| Top 10)",
        )
    else:
        sub_titles = (
            f"① 타겟({target_col}) 클래스별 샘플 수",
            "② 클래스 불균형 비중 (%)",
            "③ 수집 순서에 따른 양성/클래스 이동평균 추이",
            "④ 입력 변수-타겟 연관성 스크리닝 (|r| Top 10)",
        )

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=sub_titles,
        vertical_spacing=0.16,
        horizontal_spacing=0.12,
    )

    if problem_type == "regression" and len(y_raw) > 0:
        y_num = pd.to_numeric(y_raw, errors="coerce").dropna().values.astype(float)
        fig.add_trace(
            go.Histogram(
                x=y_num,
                nbinsx=min(35, max(10, int(np.sqrt(len(y_num))))),
                marker_color=pal["primary"],
                opacity=0.82,
                name="타겟 분포",
            ),
            row=1,
            col=1,
        )
        mean_val = float(np.mean(y_num))
        fig.add_vline(
            x=mean_val,
            line_dash="dash",
            line_color=pal["secondary"],
            annotation_text=f"평균={mean_val:.2f}",
            row=1,
            col=1,
        )
        if lsl is not None:
            fig.add_vline(
                x=float(lsl),
                line_dash="dot",
                line_color=pal["danger"],
                annotation_text=f"LSL={lsl}",
                row=1,
                col=1,
            )
        if usl is not None:
            fig.add_vline(
                x=float(usl),
                line_dash="dot",
                line_color=pal["danger"],
                annotation_text=f"USL={usl}",
                row=1,
                col=1,
            )

        if len(y_num) >= 5:
            sample_q = np.sort(y_num)
            if len(sample_q) > 500:
                idx = np.linspace(0, len(sample_q) - 1, 500).astype(int)
                sample_q = sample_q[idx]
            osm, osr = stats.probplot(sample_q, dist="norm", fit=False)
            slope, intercept, _, _, _ = stats.linregress(osm, osr)
            fig.add_trace(
                go.Scatter(
                    x=osm,
                    y=osr,
                    mode="markers",
                    marker=dict(color=pal["primary"], size=5, opacity=0.75),
                    name="관측 분위수",
                ),
                row=1,
                col=2,
            )
            x_line = np.array([np.min(osm), np.max(osm)])
            fig.add_trace(
                go.Scatter(
                    x=x_line,
                    y=slope * x_line + intercept,
                    mode="lines",
                    line=dict(color=pal["danger"], dash="dash", width=2),
                    name="정규 기준선",
                ),
                row=1,
                col=2,
            )

        y_seq = y_num[:600] if len(y_num) > 600 else y_num
        x_seq = np.arange(1, len(y_seq) + 1)
        spc_info = t_diag.get("spc_drift", {})
        ucl = spc_info.get("ucl", float(np.mean(y_seq) + 3 * np.std(y_seq)))
        lcl = spc_info.get("lcl", float(np.mean(y_seq) - 3 * np.std(y_seq)))

        fig.add_trace(
            go.Scatter(
                x=x_seq,
                y=y_seq,
                mode="lines+markers",
                marker=dict(size=4, color=pal["primary"]),
                line=dict(width=1.3, color=pal["primary"]),
                name="개별값(I)",
            ),
            row=2,
            col=1,
        )
        fig.add_hline(y=ucl, line_dash="dot", line_color=pal["danger"], annotation_text="UCL", row=2, col=1)
        fig.add_hline(y=lcl, line_dash="dot", line_color=pal["danger"], annotation_text="LCL", row=2, col=1)
    else:
        cls_dist = t_diag.get("class_distribution", [])
        labels = [str(c["class"]) for c in cls_dist]
        counts = [int(c["count"]) for c in cls_dist]
        ratios = [round(float(c["ratio"]) * 100.0, 2) for c in cls_dist]
        fig.add_trace(
            go.Bar(
                x=labels,
                y=counts,
                text=counts,
                textposition="auto",
                marker_color=pal["primary"],
                name="샘플 수",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Bar(
                x=labels,
                y=ratios,
                text=[f"{r:.1f}%" for r in ratios],
                textposition="auto",
                marker_color=pal["secondary"],
                name="비중(%)",
            ),
            row=1,
            col=2,
        )
        if len(y_raw) > 10:
            codes, _ = pd.factorize(y_raw)
            win = max(10, min(50, len(codes) // 15))
            rolling_mean = pd.Series(codes).rolling(win, min_periods=1).mean().values
            fig.add_trace(
                go.Scatter(
                    x=np.arange(1, len(rolling_mean) + 1),
                    y=rolling_mean,
                    mode="lines",
                    line=dict(color=pal["accent"], width=2),
                    name=f"이동평균(w={win})",
                ),
                row=2,
                col=1,
            )

    screening = diagnosis.get("feature_screening", [])[:10]
    if screening:
        rev = list(reversed(screening))
        f_names = [str(item.get("column") or item.get("feature", "")) for item in rev]
        f_corrs = [float(item.get("abs_corr", 0.0)) for item in rev]
        f_colors = [
            pal["danger"]
            if (item.get("is_leakage_suspect") or item.get("leakage_suspect"))
            else (pal["primary"] if (item.get("is_significant") or item.get("significant_fdr")) else pal["muted_color"])
            for item in rev
        ]
        fig.add_trace(
            go.Bar(
                x=f_corrs,
                y=f_names,
                orientation="h",
                text=[f"{v:.3f}" for v in f_corrs],
                textposition="auto",
                marker_color=f_colors,
                name="|상관계수|",
            ),
            row=2,
            col=2,
        )

    fig.update_layout(showlegend=False)
    return apply_chart_theme(
        fig,
        theme=theme,
        height=620,
        title_text=f"📊 데이터 사전 통계 진단 리포트 (데이터 건강도 점수: {diagnosis.get('health_score', 100)}점 / 100점)",
    )


def build_leaderboard_figure(summary: Dict[str, Any], theme: str = "light") -> go.Figure:
    """
    모델 리더보드 점수 비교 및 정확도-추론속도 파레토 프론티어 차트 (1x2)
    """
    pal = get_theme_palette(theme)
    leaderboard = summary.get("leaderboard", [])
    metric_name = summary.get("eval_metric", "score")
    champ_name = summary.get("best_model") or summary.get("champion_model") or "-"

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            f"① 모델별 검증(CV) vs 테스트 점수 ({metric_name}, 높을수록 우수)",
            "② 정확도 vs 추론 지연시간 파레토 차트 (좌측 상단 우수)",
        ),
        horizontal_spacing=0.14,
    )

    if not leaderboard:
        return apply_chart_theme(fig, theme=theme, height=430, title_text="🏆 AutoML 모델 리더보드")

    rev = list(reversed(leaderboard[:10]))
    names = [str(r.get("model") or r.get("model_name", "")) for r in rev]
    val_scores = [float(r.get("score_val", 0.0)) for r in rev]
    test_scores = [float(r.get("score_test", 0.0)) for r in rev]

    fig.add_trace(
        go.Bar(
            y=names,
            x=val_scores,
            orientation="h",
            name="교차검증(CV) 점수",
            marker_color=pal["primary"],
            text=[f"{v:.4f}" for v in val_scores],
            textposition="auto",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            y=names,
            x=test_scores,
            orientation="h",
            name="홀드아웃 Test 점수",
            marker_color=pal["secondary"],
            text=[f"{v:.4f}" for v in test_scores],
            textposition="auto",
        ),
        row=1,
        col=1,
    )

    latencies = [float(r.get("pred_time_ms_per_1k", 1.0)) for r in leaderboard]
    t_scores = [float(r.get("score_test", 0.0)) for r in leaderboard]
    m_names = [str(r.get("model") or r.get("model_name", "")) for r in leaderboard]
    colors = [pal["accent"] if r.get("stack_level", 1) == 2 else pal["primary"] for r in leaderboard]

    fig.add_trace(
        go.Scatter(
            x=latencies,
            y=t_scores,
            mode="markers+text",
            text=m_names,
            textposition="top center",
            marker=dict(size=13, color=colors, line=dict(width=1.5, color=pal["font_color"])),
            name="모델 파레토",
        ),
        row=1,
        col=2,
    )
    fig.update_xaxes(title_text=f"점수 ({metric_name})", row=1, col=1)
    fig.update_xaxes(title_text="1,000건당 추론 소요시간 (ms, 낮을수록 빠름)", row=1, col=2)
    fig.update_yaxes(title_text=f"Test 점수 ({metric_name})", row=1, col=2)
    fig.update_layout(barmode="group")

    return apply_chart_theme(
        fig,
        theme=theme,
        height=440,
        title_text=f"🏆 AutoML 리더보드 (챔피언 모델: {champ_name})",
    )


def build_evaluation_figure(summary: Dict[str, Any], theme: str = "light") -> go.Figure:
    """
    챔피언 모델 심층 평가 2x2 진단 차트
    - 회귀: (1,1) 실제값 vs 예측값, (1,2) 잔차 vs 적합값, (2,1) 잔차 정규 Q-Q Plot, (2,2) 잔차 순서 추이
    - 분류: (1,1) 혼동행렬 히트맵, (1,2) ROC Curve, (2,1) Precision-Recall Curve, (2,2) 임계값별 F1/정밀도/재현율 곡선
    """
    pal = get_theme_palette(theme)
    problem_type = summary.get("problem_type", "regression")
    pred_sample = summary.get("test_predictions_sample") or summary.get("diagnostic_series") or {}

    y_true = np.array(pred_sample.get("y_true", []), dtype=float) if pred_sample.get("y_true") is not None else np.array([])
    y_pred = np.array(pred_sample.get("y_pred", []), dtype=float) if pred_sample.get("y_pred") is not None else np.array([])

    if problem_type == "regression":
        fig = make_subplots(
            rows=2,
            cols=2,
            subplot_titles=(
                "① 실제값(Actual) vs 예측값(Predicted)",
                "② 잔차(Residuals) vs 예측값(Fitted)",
                "③ 잔차 정규 확률도 (Residual Normal Q-Q)",
                "④ 관측 순서별 잔차 추이 (Residuals vs Order)",
            ),
            vertical_spacing=0.16,
            horizontal_spacing=0.12,
        )
        if len(y_true) > 0 and len(y_pred) == len(y_true):
            residuals = y_true - y_pred
            min_v = float(min(np.min(y_true), np.min(y_pred)))
            max_v = float(max(np.max(y_true), np.max(y_pred)))
            fig.add_trace(
                go.Scatter(
                    x=y_true,
                    y=y_pred,
                    mode="markers",
                    marker=dict(color=pal["primary"], size=6, opacity=0.75),
                    name="예측 산점도",
                ),
                row=1,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=[min_v, max_v],
                    y=[min_v, max_v],
                    mode="lines",
                    line=dict(color=pal["danger"], dash="dash", width=2),
                    name="Y = X 이상선",
                ),
                row=1,
                col=1,
            )

            fig.add_trace(
                go.Scatter(
                    x=y_pred,
                    y=residuals,
                    mode="markers",
                    marker=dict(color=pal["secondary"], size=6, opacity=0.75),
                    name="잔차",
                ),
                row=1,
                col=2,
            )
            fig.add_hline(y=0.0, line_dash="dash", line_color=pal["danger"], row=1, col=2)

            if len(residuals) >= 5:
                osm, osr = stats.probplot(residuals, dist="norm", fit=False)
                slope, intercept, _, _, _ = stats.linregress(osm, osr)
                fig.add_trace(
                    go.Scatter(
                        x=osm,
                        y=osr,
                        mode="markers",
                        marker=dict(color=pal["purple"], size=5, opacity=0.8),
                        name="잔차 분위수",
                    ),
                    row=2,
                    col=1,
                )
                x_l = np.array([np.min(osm), np.max(osm)])
                fig.add_trace(
                    go.Scatter(
                        x=x_l,
                        y=slope * x_l + intercept,
                        mode="lines",
                        line=dict(color=pal["danger"], dash="dash"),
                        name="정규 기준선",
                    ),
                    row=2,
                    col=1,
                )

            fig.add_trace(
                go.Scatter(
                    x=np.arange(1, len(residuals) + 1),
                    y=residuals,
                    mode="lines+markers",
                    marker=dict(size=4, color=pal["accent"]),
                    line=dict(width=1.2, color=pal["accent"]),
                    name="잔차 추이",
                ),
                row=2,
                col=2,
            )
            fig.add_hline(y=0.0, line_dash="dash", line_color=pal["danger"], row=2, col=2)

        fig.update_xaxes(title_text="실제값 (Actual)", row=1, col=1)
        fig.update_yaxes(title_text="예측값 (Predicted)", row=1, col=1)
        fig.update_xaxes(title_text="예측값 (Fitted)", row=1, col=2)
        fig.update_yaxes(title_text="잔차 (Residual)", row=1, col=2)
        fig.update_xaxes(title_text="이론적 정규 분위수", row=2, col=1)
        fig.update_yaxes(title_text="잔차 분위수", row=2, col=1)
        fig.update_xaxes(title_text="테스트 샘플 순서", row=2, col=2)
        fig.update_yaxes(title_text="잔차 (Residual)", row=2, col=2)
        fig.update_layout(showlegend=False)
        return apply_chart_theme(
            fig,
            theme=theme,
            height=600,
            title_text="🔬 챔피언 회귀 모델 4-in-1 잔차 및 적합성 진단 (Minitab 스타일)",
        )

    # 분류 모델 진단 (이진/다중 분류)
    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "① 혼동 행렬 (Confusion Matrix)",
            "② ROC 곡선 / 클래스별 정분류율",
            "③ 정밀도-재현율 곡선 (PR Curve)",
            "④ 판정 임계값(Threshold) 최적화 곡선",
        ),
        vertical_spacing=0.16,
        horizontal_spacing=0.12,
    )

    yt_int = y_true.astype(int) if len(y_true) > 0 else np.array([0, 1])
    yp_int = y_pred.astype(int) if len(y_pred) > 0 else np.array([0, 1])
    class_labels = [str(c) for c in (summary.get("class_labels") or sorted(list(set(yt_int.tolist()))))]
    n_cls = max(2, len(class_labels))
    cm = np.zeros((n_cls, n_cls), dtype=int)
    for t_i, p_i in zip(yt_int, yp_int):
        if 0 <= t_i < n_cls and 0 <= p_i < n_cls:
            cm[t_i, p_i] += 1

    fig.add_trace(
        go.Heatmap(
            z=cm,
            x=[f"예측:{c}" for c in class_labels],
            y=[f"실제:{c}" for c in class_labels],
            text=cm,
            texttemplate="%{text}",
            colorscale="Blues",
            showscale=False,
        ),
        row=1,
        col=1,
    )

    y_prob_raw = pred_sample.get("y_prob")
    if problem_type == "binary" and y_prob_raw is not None and len(yt_int) > 0:
        prob = np.asarray(y_prob_raw, dtype=float).ravel()
        ths = np.linspace(0.05, 0.95, 35)
        tpr_list, fpr_list, prec_list, rec_list, f1_list = [], [], [], [], []
        for th in ths:
            pr_b = (prob >= th).astype(int)
            tp = float(np.sum((pr_b == 1) & (yt_int == 1)))
            fp = float(np.sum((pr_b == 1) & (yt_int == 0)))
            fn = float(np.sum((pr_b == 0) & (yt_int == 1)))
            tn = float(np.sum((pr_b == 0) & (yt_int == 0)))
            tpr = tp / max(1.0, tp + fn)
            fpr = fp / max(1.0, fp + tn)
            prec = tp / max(1.0, tp + fp)
            f1_v = (2 * tp) / max(1.0, 2 * tp + fp + fn)
            tpr_list.append(tpr)
            fpr_list.append(fpr)
            prec_list.append(prec)
            rec_list.append(tpr)
            f1_list.append(f1_v)

        fig.add_trace(
            go.Scatter(x=[1.0] + fpr_list + [0.0], y=[1.0] + tpr_list + [0.0], mode="lines", line=dict(color=pal["primary"], width=2.5), name="ROC"),
            row=1,
            col=2,
        )
        fig.add_trace(
            go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=pal["muted_color"], dash="dash"), name="Random"),
            row=1,
            col=2,
        )
        fig.add_trace(
            go.Scatter(x=rec_list, y=prec_list, mode="lines", line=dict(color=pal["secondary"], width=2.5), name="PR Curve"),
            row=2,
            col=1,
        )
        fig.add_trace(
            go.Scatter(x=ths, y=f1_list, mode="lines", line=dict(color=pal["primary"], width=2.5), name="F1 점수"),
            row=2,
            col=2,
        )
        fig.add_trace(
            go.Scatter(x=ths, y=prec_list, mode="lines", line=dict(color=pal["secondary"], dash="dot"), name="Precision"),
            row=2,
            col=2,
        )
        fig.add_trace(
            go.Scatter(x=ths, y=rec_list, mode="lines", line=dict(color=pal["accent"], dash="dot"), name="Recall"),
            row=2,
            col=2,
        )
        opt_th = float(summary.get("decision_threshold") or summary.get("optimal_threshold") or 0.5)
        fig.add_vline(
            x=opt_th,
            line_dash="dash",
            line_color=pal["danger"],
            annotation_text=f"최적 임계값={opt_th:.2f}",
            row=2,
            col=2,
        )
    else:
        class_counts = np.sum(cm, axis=1)
        class_acc = np.diag(cm) / np.maximum(1, class_counts)
        fig.add_trace(
            go.Bar(
                x=class_labels,
                y=class_acc * 100.0,
                text=[f"{v*100:.1f}%" for v in class_acc],
                textposition="auto",
                marker_color=pal["secondary"],
                name="클래스별 재현율(%)",
            ),
            row=1,
            col=2,
        )
        fig.add_trace(
            go.Bar(
                x=class_labels,
                y=class_counts,
                text=class_counts,
                textposition="auto",
                marker_color=pal["primary"],
                name="테스트 샘플 수",
            ),
            row=2,
            col=1,
        )

    return apply_chart_theme(
        fig,
        theme=theme,
        height=600,
        title_text="🔬 챔피언 분류 모델 성능 및 임계값 진단 리포트",
    )


def build_explanation_figure(
    df: pd.DataFrame,
    artifact: Any,
    summary: Dict[str, Any],
    theme: str = "light",
) -> go.Figure:
    """
    모델 해석(XAI) 2x2 차트:
    - (1,1) 순열 중요도 (Permutation Importance, p-value 유의성 색상 표시)
    - (1,2) 핵심 인자 #1 1D 부분 의존성 곡선 (PDP)
    - (2,1) 핵심 인자 #2 1D 부분 의존성 곡선 (PDP)
    - (2,2) 핵심 인자 #1 × #2 2D 상호작용 반응 표면 등고선 (Contour Plot)
    """
    pal = get_theme_palette(theme)
    fi_list = summary.get("feature_importance", [])
    top1 = fi_list[0]["feature"] if len(fi_list) >= 1 else None
    top2 = fi_list[1]["feature"] if len(fi_list) >= 2 else None

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "① 순열 변수 중요도 (Permutation Importance, p<0.05 강조)",
            f"② 1순위 핵심 인자({top1 or '-'}) 주효과 곡선 (1D PDP)",
            f"③ 2순위 핵심 인자({top2 or '-'}) 주효과 곡선 (1D PDP)",
            f"④ 교호작용 등고선 ({top1 or '-'} × {top2 or '-'})",
        ),
        vertical_spacing=0.16,
        horizontal_spacing=0.12,
    )

    if fi_list:
        rev = list(reversed(fi_list[:10]))
        f_names = [str(r["feature"]) for r in rev]
        f_vals = [float(r.get("importance") if "importance" in r else r.get("importance_mean", 0.0)) for r in rev]
        f_errs = [float(r.get("stddev") if "stddev" in r else r.get("importance_std", 0.0)) for r in rev]
        f_colors = [pal["primary"] if float(r.get("p_value", 1.0)) < 0.05 else pal["muted_color"] for r in rev]

        fig.add_trace(
            go.Bar(
                y=f_names,
                x=f_vals,
                error_x=dict(type="data", array=f_errs, visible=True),
                orientation="h",
                marker_color=f_colors,
                text=[f"{v:.4f}" for v in f_vals],
                textposition="auto",
                name="중요도",
            ),
            row=1,
            col=1,
        )

    feature_cols = [c for c in getattr(artifact, "feature_cols", []) if c in df.columns]
    ptype = getattr(getattr(artifact, "cfg", None), "problem_type", summary.get("problem_type", "regression"))
    if artifact is not None and feature_cols and len(df) > 0:
        base_df = (df[feature_cols].sample(n=120, random_state=42) if len(df) > 120 else df[feature_cols]).copy()

        def _predict_value(eval_df: pd.DataFrame) -> np.ndarray:
            if ptype == "regression":
                return np.asarray(artifact.predict(eval_df), dtype=float).ravel()
            proba = np.asarray(artifact.predict_proba(eval_df), dtype=float)
            if proba.ndim == 2 and proba.shape[1] >= 2:
                return proba[:, 1]
            return proba.ravel()

        if top1 and top1 in base_df.columns and pd.api.types.is_numeric_dtype(base_df[top1]):
            col_vals = base_df[top1].dropna()
            if len(col_vals) >= 3:
                grid1 = np.linspace(float(col_vals.quantile(0.02)), float(col_vals.quantile(0.98)), 25)
                pdp1 = []
                for g in grid1:
                    tmp = base_df.copy()
                    tmp[top1] = g
                    pdp1.append(float(np.mean(_predict_value(tmp))))
                fig.add_trace(
                    go.Scatter(
                        x=grid1,
                        y=pdp1,
                        mode="lines+markers",
                        marker=dict(size=5, color=pal["primary"]),
                        line=dict(width=2.5, color=pal["primary"]),
                        name=f"{top1} PDP",
                    ),
                    row=1,
                    col=2,
                )
                fig.update_xaxes(title_text=top1, row=1, col=2)
                fig.update_yaxes(title_text="평균 예측 반응", row=1, col=2)

        if top2 and top2 in base_df.columns and pd.api.types.is_numeric_dtype(base_df[top2]):
            col_vals2 = base_df[top2].dropna()
            if len(col_vals2) >= 3:
                grid2 = np.linspace(float(col_vals2.quantile(0.02)), float(col_vals2.quantile(0.98)), 25)
                pdp2 = []
                for g in grid2:
                    tmp = base_df.copy()
                    tmp[top2] = g
                    pdp2.append(float(np.mean(_predict_value(tmp))))
                fig.add_trace(
                    go.Scatter(
                        x=grid2,
                        y=pdp2,
                        mode="lines+markers",
                        marker=dict(size=5, color=pal["secondary"]),
                        line=dict(width=2.5, color=pal["secondary"]),
                        name=f"{top2} PDP",
                    ),
                    row=2,
                    col=1,
                )
                fig.update_xaxes(title_text=top2, row=2, col=1)
                fig.update_yaxes(title_text="평균 예측 반응", row=2, col=1)

        if (
            top1
            and top2
            and top1 in base_df.columns
            and top2 in base_df.columns
            and pd.api.types.is_numeric_dtype(base_df[top1])
            and pd.api.types.is_numeric_dtype(base_df[top2])
        ):
            v1 = base_df[top1].dropna()
            v2 = base_df[top2].dropna()
            if len(v1) >= 3 and len(v2) >= 3:
                g1 = np.linspace(float(v1.quantile(0.05)), float(v1.quantile(0.95)), 15)
                g2 = np.linspace(float(v2.quantile(0.05)), float(v2.quantile(0.95)), 15)
                rep_row = base_df.iloc[[0]].copy()
                for c in feature_cols:
                    if pd.api.types.is_numeric_dtype(base_df[c]):
                        rep_row[c] = float(base_df[c].median())
                    else:
                        mode_s = base_df[c].mode()
                        rep_row[c] = mode_s.iloc[0] if len(mode_s) > 0 else base_df[c].iloc[0]

                grid_rows = []
                for val2 in g2:
                    for val1 in g1:
                        r = rep_row.copy()
                        r[top1] = val1
                        r[top2] = val2
                        grid_rows.append(r)
                grid_df = pd.concat(grid_rows, ignore_index=True)
                preds_z = _predict_value(grid_df).reshape(len(g2), len(g1))

                fig.add_trace(
                    go.Contour(
                        x=g1,
                        y=g2,
                        z=preds_z,
                        colorscale="Viridis",
                        contours=dict(coloring="heatmap", showlabels=True),
                        showscale=True,
                        colorbar=dict(len=0.42, y=0.22),
                        name="반응 등고선",
                    ),
                    row=2,
                    col=2,
                )
                fig.update_xaxes(title_text=top1, row=2, col=2)
                fig.update_yaxes(title_text=top2, row=2, col=2)

    fig.update_layout(showlegend=False)
    return apply_chart_theme(
        fig,
        theme=theme,
        height=620,
        title_text="🔍 핵심 인자 중요도 및 비선형 반응 표면 (PDP & 2D Contour)",
    )


# =====================================================================
# 5. 9단계 위저드 전용 차트 모음 (쉬운 용어 · 개별 대형 차트)
# =====================================================================
def _empty_figure(title_text: str, message: str, theme: str = "light", height: int = 360) -> go.Figure:
    pal = get_theme_palette(theme)
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=14, color=pal["muted_color"]),
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return apply_chart_theme(fig, theme=theme, height=height, title_text=title_text)


def build_missing_overview_figure(df: pd.DataFrame, theme: str = "light") -> go.Figure:
    """1단계: 항목(열)별 빈칸 비율과 데이터 유형(숫자/문자)을 한눈에 보여줍니다."""
    if df is None or df.empty:
        return _empty_figure("📊 항목별 빈칸(결측치) 현황", "데이터를 불러오면 항목별 요약이 표시됩니다.", theme=theme)
    pal = get_theme_palette(theme)
    n_rows = max(1, len(df))
    rows = []
    for c in df.columns:
        miss = int(df[c].isna().sum())
        pct = round(miss / n_rows * 100.0, 2)
        is_num = pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
        rows.append({"col": str(c), "miss": miss, "pct": pct, "kind": "숫자" if is_num else "문자/범주"})
    # 결측 비율 높은 순, 상위 20개
    rows.sort(key=lambda r: (r["pct"], r["col"]), reverse=True)
    rows = rows[:20]
    rev = list(reversed(rows))

    colors = [pal["danger"] if r["pct"] >= 30 else (pal["accent"] if r["pct"] > 0 else pal["secondary"]) for r in rev]
    labels = [f"{r['col']} ({r['kind']})" for r in rev]
    texts = [f"빈칸 {r['miss']}건 ({r['pct']:.1f}%)" if r["miss"] > 0 else "빈칸 없음 (0%)" for r in rev]

    fig = go.Figure(
        go.Bar(
            y=labels,
            x=[r["pct"] for r in rev],
            orientation="h",
            marker_color=colors,
            text=texts,
            textposition="auto",
            name="빈칸 비율(%)",
        )
    )
    fig.update_xaxes(title_text="빈칸(결측치) 비율 (%)", range=[0, max(10.0, max(r["pct"] for r in rev) * 1.25)])
    return apply_chart_theme(
        fig,
        theme=theme,
        height=max(320, min(560, 110 + 26 * len(rev))),
        title_text="📋 항목(열)별 빈칸 현황 및 데이터 유형",
    )


def build_overview_missing_pattern_figure(df: pd.DataFrame, theme: str = "light") -> go.Figure:
    """2단계 전체 데이터 요약: df.isnull().sum() 컬럼별 결측 막대 + 행 위치별 결측 패턴 매트릭스 (1×2)."""
    if df is None or df.empty:
        return _empty_figure("🧩 전체 결측치 현황 및 발생 패턴", "데이터를 불러오면 결측치 현황과 패턴이 표시됩니다.", theme=theme)

    pal = get_theme_palette(theme)
    n_rows = max(1, len(df))
    miss_ser = df.isna().sum()
    total_miss = int(miss_ser.sum())

    # 결측치 많은 순으로 정렬 (결측 있는 열 우선, 최대 25개)
    col_stats = [
        {"col": str(c), "miss": int(miss_ser[c]), "pct": round(int(miss_ser[c]) / n_rows * 100.0, 2)}
        for c in df.columns
    ]
    col_stats_sorted = sorted(col_stats, key=lambda r: (r["miss"], r["col"]), reverse=True)
    bar_rows = col_stats_sorted[:20]
    bar_rev = list(reversed(bar_rows))

    # 매트릭스 대상 열 (최대 30개: 결측 있는 열 우선 + 나머지 원래 순서)
    miss_cols_first = [str(c) for c in df.columns if int(miss_ser[c]) > 0]
    clean_cols_rest = [str(c) for c in df.columns if int(miss_ser[c]) == 0]
    mat_cols = (miss_cols_first + clean_cols_rest)[:30]

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "① 컬럼별 결측치 수·비율 (df.isnull().sum())",
            "② 행 위치별 결측치 발생 패턴 매트릭스 (빨강=결측)",
        ),
        column_widths=[0.44, 0.56],
        horizontal_spacing=0.14,
    )

    # 좌측: 컬럼별 결측 막대그래프
    bar_colors = [
        pal["danger"] if r["pct"] >= 30 else (pal["accent"] if r["miss"] > 0 else pal["secondary"])
        for r in bar_rev
    ]
    bar_texts = [
        f"{r['miss']:,}건 ({r['pct']:.1f}%)" if r["miss"] > 0 else "0건 (0%)"
        for r in bar_rev
    ]
    fig.add_trace(
        go.Bar(
            y=[r["col"] for r in bar_rev],
            x=[r["pct"] for r in bar_rev],
            orientation="h",
            marker_color=bar_colors,
            text=bar_texts,
            textposition="auto",
            hovertemplate="%{y}<br>결측: %{text}<extra></extra>",
            name="결측률(%)",
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    max_pct = max((r["pct"] for r in bar_rev), default=0.0)
    fig.update_xaxes(title_text="결측 비율 (%)", range=[0, max(10.0, max_pct * 1.28)], row=1, col=1)

    # 우측: 행 위치별 결측 패턴 매트릭스 (대용량 행은 200개 구간으로 밀도 집계)
    raw_mat = df[mat_cols].isna().to_numpy(dtype=float)  # shape: (n_rows, n_mat_cols)
    max_bins = 200
    if n_rows > max_bins:
        edges = np.linspace(0, n_rows, max_bins + 1, dtype=int)
        binned = np.zeros((max_bins, len(mat_cols)), dtype=float)
        y_labels = []
        for i in range(max_bins):
            s_i, e_i = int(edges[i]), max(int(edges[i]) + 1, int(edges[i + 1]))
            binned[i] = raw_mat[s_i:e_i].mean(axis=0) * 100.0
            y_labels.append(f"{s_i + 1}~{e_i}행")
        z_mat = binned
        zmax_val = 100.0
        cb_title = "구간 결측률(%)"
        hover_tpl = "열: %{x}<br>위치: %{y}<br>결측 밀도: %{z:.1f}%<extra></extra>"
        y_axis_title = f"데이터 행 구간 (총 {n_rows:,}행 → {max_bins}구간 요약)"
    else:
        z_mat = raw_mat * 100.0
        zmax_val = 100.0
        y_labels = [f"{i + 1}행" for i in range(n_rows)]
        cb_title = "결측 여부(%)"
        hover_tpl = "열: %{x}<br>위치: %{y}<br>결측률: %{z:.0f}%<extra></extra>"
        y_axis_title = f"데이터 행 위치 (1 ~ {n_rows:,}행)"

    base_ok = "#334155" if pal["is_dark"] else "#e2e8f0"
    mid_warn = "#f59e0b"
    hi_miss = "#ef4444"
    colorscale = [
        [0.0, base_ok],
        [0.001, "#fde68a" if not pal["is_dark"] else "#78350f"],
        [0.4, mid_warn],
        [1.0, hi_miss],
    ]

    fig.add_trace(
        go.Heatmap(
            z=z_mat,
            x=mat_cols,
            y=y_labels,
            zmin=0.0,
            zmax=zmax_val,
            colorscale=colorscale,
            colorbar=dict(title=cb_title, len=0.82),
            hovertemplate=hover_tpl,
            showscale=(total_miss > 0),
        ),
        row=1,
        col=2,
    )
    fig.update_yaxes(autorange="reversed", title_text=y_axis_title, nticks=10, row=1, col=2)
    fig.update_xaxes(tickangle=-30, row=1, col=2)

    if total_miss == 0:
        fig.add_annotation(
            text="✅ 전체 데이터 결측치 0건 (100% 완전)",
            xref="x2 domain",
            yref="y2 domain",
            x=0.5,
            y=0.5,
            showarrow=False,
            bgcolor=pal["paper_bg"],
            bordercolor=pal["secondary"],
            borderwidth=1.5,
            borderpad=8,
            font=dict(size=13, color=pal["secondary"]),
        )

    height = max(380, min(580, 140 + 22 * len(bar_rev)))
    return apply_chart_theme(
        fig,
        theme=theme,
        height=height,
        title_text=f"🧩 전체 결측치 현황 및 발생 패턴 (총 결측 {total_miss:,}칸 / {total_miss / max(1, n_rows * len(df.columns)) * 100:.2f}%)",
    )


def build_overview_dtype_and_zeros_figure(df: pd.DataFrame, theme: str = "light") -> go.Figure:
    """2단계 전체 데이터 요약: df.info() Dtype 분포 + 수치형 컬럼별 0값·결측치 비율 비교 (1×2)."""
    if df is None or df.empty:
        return _empty_figure("🧬 Dtype 구성 및 0값·결측 비율", "데이터를 불러오면 Dtype과 0값 현황이 표시됩니다.", theme=theme)

    pal = get_theme_palette(theme)
    n_rows, n_cols = df.shape

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "① 컬럼 Dtype 분포 (df.info 기준)",
            "② 수치형 컬럼별 0값(Zero) · 결측(NaN) 비율 (%)",
        ),
        column_widths=[0.40, 0.60],
        horizontal_spacing=0.14,
    )

    # 좌측: Dtype별 컬럼 수
    dt_vc = df.dtypes.astype(str).value_counts()
    dt_labels = [str(k) for k in dt_vc.index]
    dt_vals = [int(v) for v in dt_vc.values]
    palette_cycle = [pal["primary"], pal["secondary"], pal["accent"], pal["purple"], pal["danger"], pal["muted_color"]]
    dt_colors = [palette_cycle[i % len(palette_cycle)] for i in range(len(dt_labels))]

    fig.add_trace(
        go.Bar(
            x=dt_labels,
            y=dt_vals,
            marker_color=dt_colors,
            text=[f"{v}개 ({v / max(1, n_cols) * 100:.0f}%)" for v in dt_vals],
            textposition="auto",
            hovertemplate="Dtype: %{x}<br>컬럼 수: %{text}<extra></extra>",
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig.update_xaxes(title_text="Pandas Dtype", row=1, col=1)
    fig.update_yaxes(title_text="컬럼 수 (개)", range=[0, max(1, max(dt_vals, default=1)) * 1.25], row=1, col=1)

    # 우측: 수치형 컬럼별 0값 + 결측 비율 누적 막대
    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]
    if not num_cols:
        fig.add_annotation(
            text="수치형 컬럼이 없습니다.",
            xref="x2 domain",
            yref="y2 domain",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=13, color=pal["muted_color"]),
        )
        fig.update_xaxes(visible=False, row=1, col=2)
        fig.update_yaxes(visible=False, row=1, col=2)
    else:
        z_rows = []
        for c in num_cols:
            s = pd.to_numeric(df[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
            miss_p = round(int(s.isna().sum()) / max(1, n_rows) * 100.0, 2)
            zero_p = round(int((s.dropna() == 0).sum()) / max(1, n_rows) * 100.0, 2)
            z_rows.append({"col": str(c), "zero_pct": zero_p, "miss_pct": miss_p, "total": zero_p + miss_p})
        z_rows.sort(key=lambda r: (r["total"], r["zero_pct"], r["col"]), reverse=True)
        z_rows = z_rows[:18]
        z_rev = list(reversed(z_rows))

        fig.add_trace(
            go.Bar(
                y=[r["col"] for r in z_rev],
                x=[r["zero_pct"] for r in z_rev],
                orientation="h",
                name="0값 비율(%)",
                marker_color=pal["accent"],
                text=[f"0값 {r['zero_pct']:.1f}%" if r["zero_pct"] > 0 else "" for r in z_rev],
                textposition="inside",
                hovertemplate="%{y}<br>0값 비율: %{x:.2f}%<extra></extra>",
            ),
            row=1,
            col=2,
        )
        fig.add_trace(
            go.Bar(
                y=[r["col"] for r in z_rev],
                x=[r["miss_pct"] for r in z_rev],
                orientation="h",
                name="결측 비율(%)",
                marker_color=pal["danger"],
                text=[f"결측 {r['miss_pct']:.1f}%" if r["miss_pct"] > 0 else "" for r in z_rev],
                textposition="inside",
                hovertemplate="%{y}<br>결측 비율: %{x:.2f}%<extra></extra>",
            ),
            row=1,
            col=2,
        )
        fig.update_layout(barmode="stack")
        max_tot = max((r["total"] for r in z_rev), default=0.0)
        fig.update_xaxes(title_text="전체 행 대비 비율 (%)", range=[0, max(10.0, min(105.0, max_tot * 1.25))], row=1, col=2)
        if max_tot == 0.0:
            fig.add_annotation(
                text="✅ 모든 수치형 열에 0값 및 결측치가 없습니다 (0%)",
                xref="x2 domain",
                yref="y2 domain",
                x=0.5,
                y=0.5,
                showarrow=False,
                bgcolor=pal["paper_bg"],
                bordercolor=pal["secondary"],
                borderwidth=1.2,
                borderpad=8,
                font=dict(size=12.5, color=pal["secondary"]),
            )

    height = max(360, min(540, 140 + 22 * max(len(num_cols[:18]), 6)))
    return apply_chart_theme(
        fig,
        theme=theme,
        height=height,
        title_text=f"🧬 전체 컬럼 Dtype 구성 ({len(dt_labels)}종) 및 수치형 0값·결측 비율",
    )


def _compute_auto_bins(arr: np.ndarray) -> int:
    """Freedman-Diaconis 규칙과 제곱근 규칙을 결합해 적절한 기본 Bin 개수를 계산합니다."""
    n = len(arr)
    if n < 5:
        return max(3, n)
    vmin = float(np.min(arr))
    vmax = float(np.max(arr))
    span = vmax - vmin
    if span <= 0:
        return 10
    q1, q3 = np.percentile(arr, [25, 75])
    iqr = float(q3 - q1)
    if iqr > 0:
        h = 2.0 * iqr / (n ** (1.0 / 3.0))
        if h > 0:
            fd_bins = int(round(span / h))
            return max(12, min(45, fd_bins))
    return max(12, min(35, int(np.sqrt(n))))


def build_eda_distribution_figure(
    df: pd.DataFrame,
    col_name: str,
    theme: str = "light",
    bin_mode: str = "auto",
    n_bins: Optional[int] = None,
    scale_mode: str = "linear",
    overlays: Optional[List[str]] = None,
) -> go.Figure:
    """
    3단계 EDA: 선택한 열의 값 분포 (숫자: 박스+히스토그램+오버레이 / 문자: 항목별 빈도 막대).
    - 평균/중앙값 라벨 자동 2단 높이 분리 및 배경 태그로 겹침 방지
    - Bin 수 직접 지정(xbins 정확 반영), 핵심 구간 확대(IQR/1~99%), 로그 변환 보기 지원
    - KDE 밀도 곡선, 정규분포 기준선, IQR 이상치 경계선 오버레이 지원
    """
    if df is None or df.empty or col_name not in df.columns:
        return _empty_figure("📊 데이터 분포", "살펴볼 열을 선택하세요.", theme=theme)
    pal = get_theme_palette(theme)
    s = df[col_name].dropna()
    if s.empty:
        return _empty_figure(f"📊 '{col_name}' 값 분포", "이 열에는 비어 있지 않은 값이 없습니다.", theme=theme)

    is_num = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
    is_hist_target = is_num and (s.nunique() > 10 or (pd.api.types.is_float_dtype(s) and s.nunique() > 2))

    if is_hist_target:
        raw_arr = pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
        if len(raw_arr) == 0:
            return _empty_figure(f"📊 '{col_name}' 값 분포", "유한한 숫자 값이 없습니다.", theme=theme)
        if len(raw_arr) > 20000:
            rng = np.random.default_rng(42)
            raw_arr = rng.choice(raw_arr, size=20000, replace=False)

        scale_clean = str(scale_mode or "linear").lower()
        x_label = str(col_name)
        mode_note = ""
        excluded_cnt = 0
        arr = raw_arr

        if scale_clean == "trim_iqr":
            q1_r, q3_r = np.percentile(raw_arr, [25, 75])
            iqr_r = float(q3_r - q1_r)
            if iqr_r > 0:
                lo_f, hi_f = q1_r - 1.5 * iqr_r, q3_r + 1.5 * iqr_r
                trimmed = raw_arr[(raw_arr >= lo_f) & (raw_arr <= hi_f)]
                if len(trimmed) >= max(10, int(len(raw_arr) * 0.2)):
                    excluded_cnt = len(raw_arr) - len(trimmed)
                    arr = trimmed
                    mode_note = f"IQR 핵심구간 확대 (극단치 {excluded_cnt:,}건 제외)"
            if not mode_note:
                p1, p99 = np.percentile(raw_arr, [1, 99])
                trimmed = raw_arr[(raw_arr >= p1) & (raw_arr <= p99)]
                if len(trimmed) >= 5:
                    excluded_cnt = len(raw_arr) - len(trimmed)
                    arr = trimmed
                    mode_note = f"1%~99% 핵심구간 확대 (극단치 {excluded_cnt:,}건 제외)"
        elif scale_clean == "trim_p99":
            p1, p99 = np.percentile(raw_arr, [1, 99])
            trimmed = raw_arr[(raw_arr >= p1) & (raw_arr <= p99)]
            if len(trimmed) >= 5:
                excluded_cnt = len(raw_arr) - len(trimmed)
                arr = trimmed
                mode_note = f"1%~99% 핵심구간 확대 (양끝 {excluded_cnt:,}건 제외)"
        elif scale_clean == "log":
            min_raw = float(np.min(raw_arr))
            if min_raw > 0:
                arr = np.log10(raw_arr)
                x_label = f"log10({col_name})"
                mode_note = "로그 변환 (log10)"
            elif min_raw >= 0:
                arr = np.log1p(raw_arr)
                x_label = f"log1p({col_name}) = ln(1+x)"
                mode_note = "로그 변환 (log1p, 0 포함)"
            else:
                arr = np.sign(raw_arr) * np.log1p(np.abs(raw_arr))
                x_label = f"부호 로그({col_name})"
                mode_note = "부호 로그 변환 (음수 포함)"

        vmin = float(np.min(arr))
        vmax = float(np.max(arr))
        span = max(vmax - vmin, 1e-12)

        # Bin 수 결정 (사용자 지정 시 xbins.size를 정확히 계산해 반영)
        use_custom_bins = str(bin_mode or "auto").lower() == "custom" and n_bins is not None
        eff_bins = max(5, min(100, int(n_bins))) if use_custom_bins else _compute_auto_bins(arr)
        bin_size = span / float(eff_bins)

        ov_set = set(overlays or [])
        fig = make_subplots(
            rows=2,
            cols=1,
            row_heights=[0.22, 0.78],
            shared_xaxes=True,
            vertical_spacing=0.08,
        )

        # 상단 박스플롯
        fig.add_trace(
            go.Box(
                x=arr,
                name="요약 상자",
                marker=dict(color=pal["primary"], size=5, opacity=0.75),
                line=dict(color=pal["primary"], width=1.6),
                boxmean=True,
                showlegend=False,
                hovertemplate=f"{x_label}: %{{x:.4g}}<extra>요약 상자</extra>",
            ),
            row=1,
            col=1,
        )

        # 하단 히스토그램 (막대 경계선 + 정확한 xbins)
        fig.add_trace(
            go.Histogram(
                x=arr,
                xbins=dict(start=vmin, end=vmax + bin_size * 1e-4, size=bin_size),
                autobinx=False,
                marker=dict(
                    color=pal["primary"],
                    line=dict(color=pal["paper_bg"], width=0.8),
                ),
                opacity=0.82,
                name=f"분포 (Bin {eff_bins}개)",
                hovertemplate=(
                    f"<b>{x_label} 구간</b>: %{{x}}<br>"
                    "<b>건수</b>: %{y:,}건<extra></extra>"
                ),
            ),
            row=2,
            col=1,
        )

        mean_v = float(np.mean(arr))
        med_v = float(np.median(arr))
        std_v = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
        q1_v, q3_v = [float(x) for x in np.percentile(arr, [25, 75])]
        iqr_v = q3_v - q1_v
        scale_factor = float(len(arr)) * bin_size

        # 오버레이: KDE 밀도 곡선
        if "kde" in ov_set and len(arr) >= 5 and std_v > 0:
            try:
                kde = stats.gaussian_kde(arr)
                xg = np.linspace(vmin, vmax, 220)
                yg = kde(xg) * scale_factor
                fig.add_trace(
                    go.Scatter(
                        x=xg,
                        y=yg,
                        mode="lines",
                        name="KDE 밀도 곡선",
                        line=dict(color=pal["accent"], width=2.4),
                        hovertemplate=f"{x_label}: %{{x:.4g}}<br>추정 빈도: %{{y:.1f}}<extra>KDE</extra>",
                    ),
                    row=2,
                    col=1,
                )
            except Exception:
                pass

        # 오버레이: 정규분포 기준 곡선
        if "normal" in ov_set and std_v > 0:
            xg = np.linspace(vmin, vmax, 220)
            yn = stats.norm.pdf(xg, loc=mean_v, scale=std_v) * scale_factor
            fig.add_trace(
                go.Scatter(
                    x=xg,
                    y=yn,
                    mode="lines",
                    name="정규분포 기준",
                    line=dict(color=pal["purple"], width=2.0, dash="dashdot"),
                    hovertemplate=f"{x_label}: %{{x:.4g}}<br>정규 기대빈도: %{{y:.1f}}<extra>정규분포</extra>",
                ),
                row=2,
                col=1,
            )

        # 오버레이: IQR 사분위 음영 + 이상치 경계선(Q1-1.5IQR, Q3+1.5IQR)
        if "iqr_fence" in ov_set and iqr_v > 0:
            fig.add_vrect(
                x0=q1_v,
                x1=q3_v,
                fillcolor=pal["primary"],
                opacity=0.09,
                line_width=0,
                row=2,
                col=1,
            )
            lo_fence = q1_v - 1.5 * iqr_v
            hi_fence = q3_v + 1.5 * iqr_v
            if lo_fence >= vmin:
                fig.add_vline(x=lo_fence, line_dash="longdash", line_color=pal["accent"], line_width=1.4, opacity=0.85, row=2, col=1)
            if hi_fence <= vmax:
                fig.add_vline(x=hi_fence, line_dash="longdash", line_color=pal["accent"], line_width=1.4, opacity=0.85, row=2, col=1)
                fig.add_annotation(
                    x=hi_fence,
                    y=0.68,
                    xref="x2",
                    yref="y2 domain",
                    text=f"이상치 상한 {hi_fence:.2f}",
                    showarrow=False,
                    xanchor="right" if (hi_fence - vmin) / span > 0.72 else "left",
                    xshift=-6 if (hi_fence - vmin) / span > 0.72 else 6,
                    font=dict(size=10, color=pal["accent"]),
                    bgcolor="rgba(17,24,39,0.85)" if pal["is_dark"] else "rgba(255,255,255,0.9)",
                    bordercolor=pal["accent"],
                    borderwidth=1,
                    borderpad=3,
                )

        # 평균 및 중앙값 수직선 (범례에도 표시)
        fig.add_vline(x=mean_v, line_dash="dash", line_color=pal["danger"], line_width=2.0, row=2, col=1)
        fig.add_vline(x=med_v, line_dash="dot", line_color=pal["secondary"], line_width=2.2, row=2, col=1)
        fig.add_trace(
            go.Scatter(
                x=[None], y=[None], mode="lines",
                line=dict(color=pal["danger"], width=2.0, dash="dash"),
                name=f"평균 ({mean_v:.3g})",
            ),
            row=2, col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=[None], y=[None], mode="lines",
                line=dict(color=pal["secondary"], width=2.2, dash="dot"),
                name=f"중앙값 ({med_v:.3g})",
            ),
            row=2, col=1,
        )

        # 평균·중앙값 라벨 동적 높이 분리 + 좌우 여백 자동 정렬 (겹침 원천 방지)
        dist_ratio = abs(mean_v - med_v) / span
        med_pos = (med_v - vmin) / span
        mean_pos = (mean_v - vmin) / span
        tag_bg = "rgba(17, 24, 39, 0.90)" if pal["is_dark"] else "rgba(255, 255, 255, 0.94)"

        if dist_ratio < 0.22:
            # 두 선이 가까우면 중앙값은 상단(0.98), 평균은 한 단 아래(0.82)로 높이 분리
            med_y, mean_y = 0.98, 0.82
            med_anchor = "right" if med_pos > 0.75 else "left"
            mean_anchor = "right" if mean_pos > 0.75 else "left"
        else:
            # 충분히 떨어져 있으면 같은 높이(0.98)에서 서로 반대 바깥쪽 또는 안쪽으로 펼침
            med_y, mean_y = 0.98, 0.98
            if med_v <= mean_v:
                med_anchor = "left" if med_pos < 0.22 else "right"
                mean_anchor = "right" if mean_pos > 0.78 else "left"
            else:
                mean_anchor = "left" if mean_pos < 0.22 else "right"
                med_anchor = "right" if med_pos > 0.78 else "left"

        fig.add_annotation(
            x=med_v,
            y=med_y,
            xref="x2",
            yref="y2 domain",
            text=f"<b>중앙값 {med_v:.3g}</b>",
            showarrow=False,
            xanchor=med_anchor,
            xshift=6 if med_anchor == "left" else -6,
            yanchor="top",
            font=dict(size=11, color=pal["secondary"]),
            bgcolor=tag_bg,
            bordercolor=pal["secondary"],
            borderwidth=1.3,
            borderpad=4,
        )
        fig.add_annotation(
            x=mean_v,
            y=mean_y,
            xref="x2",
            yref="y2 domain",
            text=f"<b>평균 {mean_v:.3g}</b>",
            showarrow=False,
            xanchor=mean_anchor,
            xshift=6 if mean_anchor == "left" else -6,
            yanchor="top",
            font=dict(size=11, color=pal["danger"]),
            bgcolor=tag_bg,
            bordercolor=pal["danger"],
            borderwidth=1.3,
            borderpad=4,
        )

        fig.update_xaxes(title_text=x_label, row=2, col=1)
        fig.update_yaxes(title_text="건수", rangemode="tozero", row=2, col=1)
        fig.update_yaxes(showticklabels=True, row=1, col=1)

        sub_tag = f" · {mode_note}" if mode_note else ""
        title_txt = f"📊 '{col_name}' 값 분포 (숫자형 · Bin {eff_bins}개{sub_tag})"
        fig = apply_chart_theme(fig, theme=theme, height=500, title_text=title_txt)
        fig.update_layout(
            showlegend=True,
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.01,
                xanchor="right",
                x=1.0,
                bgcolor="rgba(0,0,0,0)",
                font=dict(size=11, color=pal["font_color"]),
            ),
            margin=dict(l=60, r=30, t=88, b=52),
            bargap=0.04,
        )
        return fig

    vc = s.astype(str).value_counts().head(20)
    fig = go.Figure(
        go.Bar(
            x=vc.index.tolist(),
            y=vc.values.tolist(),
            text=[f"{v:,}건 ({v / len(s) * 100:.1f}%)" for v in vc.values],
            textposition="auto",
            marker=dict(color=pal["secondary"], line=dict(color=pal["paper_bg"], width=0.8)),
            name="빈도",
        )
    )
    fig.update_xaxes(title_text=col_name, tickangle=-30 if len(vc) > 8 else 0, automargin=True)
    fig.update_yaxes(title_text="데이터 수 (건)")
    return apply_chart_theme(fig, theme=theme, height=420, title_text=f"📊 '{col_name}' 항목별 개수 (상위 {len(vc)}개)")


def summarize_grouped_boxplot(
    df: pd.DataFrame,
    num_col: str,
    group_col: str,
    sort_by: str = "original",
    limit_mode: str = "all",
    search_keyword: str = "",
    search_mode: str = "highlight",
) -> Dict[str, Any]:
    """
    그룹별 세부 박스플롯 시각화 및 통계 표를 위한 그룹 순서, 요약표, Kruskal-Wallis 검정,
    키워드 강조(예: 'Boston') 대조 검정 결과를 계산합니다.
    """
    empty_res: Dict[str, Any] = {
        "work_df": pd.DataFrame(),
        "ordered_groups": [],
        "highlighted_groups": set(),
        "summary_df": pd.DataFrame(),
        "total_groups": 0,
        "overall_median": None,
        "overall_mean": None,
        "kw_p_value": None,
        "highlight_compare": None,
        "capped": False,
    }
    if df is None or df.empty or num_col not in df.columns or group_col not in df.columns:
        return empty_res

    sub = df[[group_col, num_col]].copy()
    sub[num_col] = pd.to_numeric(sub[num_col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    sub = sub.dropna(subset=[group_col, num_col])
    if sub.empty:
        return empty_res

    sub["_grp"] = sub[group_col].astype(str)
    orig_order = list(dict.fromkeys(sub["_grp"].tolist()))
    total_groups = len(orig_order)

    # 키워드 파싱 (쉼표로 복수 키워드 지원, 대소문자 무시)
    raw_kw = (search_keyword or "").strip()
    keywords = [k.strip().lower() for k in raw_kw.split(",") if k.strip()] if raw_kw else []
    s_mode = "filter" if str(search_mode or "highlight").lower() == "filter" else "highlight"

    matched_set = (
        {g for g in orig_order if any(kw in g.lower() for kw in keywords)}
        if keywords
        else set()
    )

    if keywords and s_mode == "filter":
        if not matched_set:
            empty_res["total_groups"] = total_groups
            return empty_res
        sub_view = sub[sub["_grp"].isin(matched_set)].copy()
        cand_groups = [g for g in orig_order if g in matched_set]
    else:
        sub_view = sub
        cand_groups = orig_order

    # 그룹별 세부 통계 계산
    rows = []
    grp_arrays: List[np.ndarray] = []
    for g in cand_groups:
        arr = sub_view.loc[sub_view["_grp"] == g, num_col].to_numpy(dtype=float)
        if len(arr) == 0:
            continue
        grp_arrays.append(arr)
        q1, med, q3 = [float(x) for x in np.percentile(arr, [25, 50, 75])]
        iqr = q3 - q1
        n_out = int(np.sum((arr < q1 - 1.5 * iqr) | (arr > q3 + 1.5 * iqr))) if iqr > 0 else 0
        rows.append({
            "그룹명": g,
            "건수": int(len(arr)),
            "평균": round(float(np.mean(arr)), 3),
            "중앙값": round(med, 3),
            "표준편차": round(float(np.std(arr, ddof=1)), 3) if len(arr) > 1 else 0.0,
            "Q1(25%)": round(q1, 3),
            "Q3(75%)": round(q3, 3),
            "IQR": round(iqr, 3),
            "최소": round(float(np.min(arr)), 3),
            "최대": round(float(np.max(arr)), 3),
            "이상치(건)": n_out,
            "_orig_idx": orig_order.index(g),
        })

    if not rows:
        return empty_res

    sum_df = pd.DataFrame(rows)

    # 정렬 기준 적용
    sort_clean = str(sort_by or "original").lower()
    if sort_clean == "median_desc":
        sum_df = sum_df.sort_values(by=["중앙값", "평균", "건수"], ascending=[False, False, False])
    elif sort_clean == "median_asc":
        sum_df = sum_df.sort_values(by=["중앙값", "평균", "건수"], ascending=[True, True, False])
    elif sort_clean == "mean_desc":
        sum_df = sum_df.sort_values(by=["평균", "중앙값"], ascending=[False, False])
    elif sort_clean == "count_desc":
        sum_df = sum_df.sort_values(by=["건수", "중앙값"], ascending=[False, False])
    elif sort_clean == "name_asc":
        sum_df = sum_df.sort_values(by=["그룹명"], ascending=[True])
    else:
        sum_df = sum_df.sort_values(by=["_orig_idx"], ascending=[True])

    # 표시 그룹 수 제한 적용 (전체 선택 시에도 200개 초과는 브라우저 성능 보호)
    lim_clean = str(limit_mode or "all").lower()
    capped = False
    if lim_clean == "top15":
        sum_df = sum_df.head(15)
    elif lim_clean == "top30":
        sum_df = sum_df.head(30)
    elif lim_clean == "top50":
        sum_df = sum_df.head(50)
    elif lim_clean == "extremes30":
        by_med = sum_df.sort_values(by=["중앙값", "평균"], ascending=[False, False])
        if len(by_med) > 30:
            sum_df = pd.concat([by_med.head(15), by_med.tail(15)], ignore_index=True)
        else:
            sum_df = by_med
    else:
        if len(sum_df) > 200:
            sum_df = sum_df.head(200)
            capped = True

    ordered_groups = sum_df["그룹명"].tolist()
    work_df = sub_view[sub_view["_grp"].isin(ordered_groups)].copy()

    # 전체 Kruskal-Wallis 그룹 간 차이 검정
    kw_p = None
    valid_kw = [a for a in grp_arrays if len(a) >= 1]
    if len(valid_kw) >= 2 and len(sub_view) >= 4:
        try:
            _, p_val = stats.kruskal(*valid_kw)
            if np.isfinite(p_val):
                kw_p = float(p_val)
        except Exception:
            kw_p = None

    # 키워드 강조 시 (강조 그룹 vs 나머지 그룹) 자동 비교 검정
    highlight_compare = None
    if keywords and s_mode == "highlight" and matched_set:
        a_in = sub.loc[sub["_grp"].isin(matched_set), num_col].to_numpy(dtype=float)
        a_out = sub.loc[~sub["_grp"].isin(matched_set), num_col].to_numpy(dtype=float)
        if len(a_in) >= 1 and len(a_out) >= 1:
            mw_p = None
            try:
                _, p_mw = stats.mannwhitneyu(a_in, a_out, alternative="two-sided")
                if np.isfinite(p_mw):
                    mw_p = float(p_mw)
            except Exception:
                mw_p = None
            highlight_compare = {
                "keyword": raw_kw,
                "n_groups_in": len(matched_set),
                "n_rows_in": int(len(a_in)),
                "median_in": float(np.median(a_in)),
                "mean_in": float(np.mean(a_in)),
                "n_groups_out": total_groups - len(matched_set),
                "n_rows_out": int(len(a_out)),
                "median_out": float(np.median(a_out)),
                "mean_out": float(np.mean(a_out)),
                "p_value": mw_p,
            }

    return {
        "work_df": work_df,
        "ordered_groups": ordered_groups,
        "highlighted_groups": matched_set if (keywords and s_mode == "highlight") else set(),
        "summary_df": sum_df.drop(columns=["_orig_idx"]).reset_index(drop=True),
        "total_groups": total_groups,
        "overall_median": float(np.median(sub_view[num_col].to_numpy(dtype=float))),
        "overall_mean": float(np.mean(sub_view[num_col].to_numpy(dtype=float))),
        "kw_p_value": kw_p,
        "highlight_compare": highlight_compare,
        "capped": capped,
    }


def build_eda_grouped_boxplot_figure(
    df: pd.DataFrame,
    num_col: Optional[str],
    group_col: Optional[str],
    theme: str = "light",
    orientation: str = "h",
    sort_by: str = "original",
    limit_mode: str = "all",
    search_keyword: str = "",
    search_mode: str = "highlight",
    options: Optional[List[str]] = None,
    prepared: Optional[Dict[str, Any]] = None,
) -> go.Figure:
    """
    3단계 EDA: 범주/그룹별 수치 분포를 세밀하게 비교하는 세부 박스플롯.
    - 다범주(예: TOWN 92개)도 가로형 동적 높이로 겹침 없이 전체 시각화
    - 정렬(원본/중앙값/평균/빈도/이름), 상·하위 극단 그룹 비교, 키워드 강조·필터링 지원
    """
    if df is None or df.empty or not num_col or not group_col or num_col not in df.columns or group_col not in df.columns:
        return _empty_figure("📦 그룹별 세부 박스플롯 분석", "수치 항목과 그룹(범주) 항목을 선택하세요.", theme=theme)

    prep = prepared if prepared is not None else summarize_grouped_boxplot(
        df=df,
        num_col=num_col,
        group_col=group_col,
        sort_by=sort_by,
        limit_mode=limit_mode,
        search_keyword=search_keyword,
        search_mode=search_mode,
    )
    ordered = prep["ordered_groups"]
    work_df = prep["work_df"]
    if not ordered or work_df.empty:
        return _empty_figure("📦 그룹별 세부 박스플롯 분석", "조건에 해당하는 그룹 데이터가 없습니다. 검색어나 필터를 확인해 주세요.", theme=theme)

    pal = get_theme_palette(theme)
    opts = set(options if options is not None else ["ref_lines", "outliers", "boxmean"])
    is_horiz = str(orientation or "h").lower() != "v"
    n_grps = len(ordered)
    hi_set = prep["highlighted_groups"]

    # 박스 점 표시 모드
    if "all_points" in opts:
        boxpoints: Any = "all"
    elif "outliers" in opts:
        boxpoints = "outliers"
    else:
        boxpoints = False
    show_mean = "boxmean" in opts

    # 부드러운 컬러 그라데이션 팔레트 (키워드 강조 시 비강조 그룹은 차분한 회색 톤으로 대비 극대화)
    palette_cycle = [
        "#60a5fa", "#34d399", "#a78bfa", "#38bdf8", "#818cf8", "#2dd4bf", "#4ade80", "#93c5fd"
    ] if pal["is_dark"] else [
        "#2563eb", "#059669", "#7c3aed", "#0284c7", "#4f46e5", "#0d9488", "#16a34a", "#3b82f6"
    ]
    hi_color = "#f97316" if pal["is_dark"] else "#ea580c"
    muted_color = "#64748b" if pal["is_dark"] else "#94a3b8"

    fig = go.Figure()
    grouped_vals = {g: grp[num_col].to_numpy(dtype=float) for g, grp in work_df.groupby("_grp", sort=False)}

    # 성능 최적화: 강조 키워드가 없고 그룹이 1개 트레이스로 그려도 될 때보다,
    # 각 그룹별 색상 구분과 호버 정확도를 위해 그룹별 trace를 생성하되 showLegend=False로 깔끔히 유지
    for idx, g in enumerate(ordered):
        vals = grouped_vals.get(g)
        if vals is None or len(vals) == 0:
            continue
        if hi_set:
            color = hi_color if g in hi_set else muted_color
            fill_op = 0.85 if g in hi_set else 0.38
            line_w = 1.9 if g in hi_set else 1.1
        else:
            # 원본 순서/정렬 위치에 따라 은은한 색상 밴드 변화로 인접 그룹 구분감 향상
            color = palette_cycle[int(idx * len(palette_cycle) / max(1, n_grps)) % len(palette_cycle)]
            fill_op = 0.72
            line_w = 1.35

        box_kwargs: Dict[str, Any] = dict(
            name=g,
            boxpoints=boxpoints,
            boxmean=show_mean,
            jitter=0.25 if boxpoints == "all" else 0.0,
            marker=dict(color=color, size=4.5, opacity=0.85),
            line=dict(color=color, width=line_w),
            fillcolor=color,
            opacity=fill_op,
            showlegend=False,
        )
        if is_horiz:
            box_kwargs["x"] = vals
            box_kwargs["y"] = [g] * len(vals)
            box_kwargs["orientation"] = "h"
        else:
            box_kwargs["y"] = vals
            box_kwargs["x"] = [g] * len(vals)
            box_kwargs["orientation"] = "v"

        fig.add_trace(go.Box(**box_kwargs))

    # 전체 중앙값·평균 기준선
    ov_med = prep["overall_median"]
    ov_mean = prep["overall_mean"]
    tag_bg = "rgba(17, 24, 39, 0.90)" if pal["is_dark"] else "rgba(255, 255, 255, 0.94)"

    if "ref_lines" in opts and ov_med is not None and ov_mean is not None:
        if is_horiz:
            fig.add_vline(x=ov_med, line_dash="dot", line_color=pal["secondary"], line_width=1.8)
            fig.add_vline(x=ov_mean, line_dash="dash", line_color=pal["danger"], line_width=1.6)
            med_left = ov_med <= ov_mean
            fig.add_annotation(
                x=ov_med, y=1.01, xref="x", yref="paper",
                text=f"<b>전체 중앙값 {ov_med:.2f}</b>",
                showarrow=False,
                xanchor="right" if med_left else "left",
                xshift=-4 if med_left else 4,
                yanchor="bottom",
                font=dict(size=10, color=pal["secondary"]), bgcolor=tag_bg,
                bordercolor=pal["secondary"], borderwidth=1, borderpad=3,
            )
            fig.add_annotation(
                x=ov_mean, y=1.01, xref="x", yref="paper",
                text=f"<b>전체 평균 {ov_mean:.2f}</b>",
                showarrow=False,
                xanchor="left" if med_left else "right",
                xshift=4 if med_left else -4,
                yanchor="bottom",
                font=dict(size=10, color=pal["danger"]), bgcolor=tag_bg,
                bordercolor=pal["danger"], borderwidth=1, borderpad=3,
            )
        else:
            fig.add_hline(y=ov_med, line_dash="dot", line_color=pal["secondary"], line_width=1.8)
            fig.add_hline(y=ov_mean, line_dash="dash", line_color=pal["danger"], line_width=1.6)
            fig.add_annotation(
                x=0.99, y=ov_med, xref="paper", yref="y",
                text=f"<b>전체 중앙값 {ov_med:.2f}</b>",
                showarrow=False, xanchor="right", yanchor="bottom", yshift=3,
                font=dict(size=10, color=pal["secondary"]), bgcolor=tag_bg,
                bordercolor=pal["secondary"], borderwidth=1, borderpad=3,
            )
            fig.add_annotation(
                x=0.01, y=ov_mean, xref="paper", yref="y",
                text=f"<b>전체 평균 {ov_mean:.2f}</b>",
                showarrow=False, xanchor="left", yanchor="top", yshift=-3,
                font=dict(size=10, color=pal["danger"]), bgcolor=tag_bg,
                bordercolor=pal["danger"], borderwidth=1, borderpad=3,
            )

    # 동적 높이 계산 (가로형은 그룹 수에 비례해 모든 라벨이 겹치지 않도록 확보)
    if is_horiz:
        row_px = 24 if n_grps <= 30 else (21 if n_grps <= 70 else 19)
        fig_height = max(440, min(3200, 140 + row_px * n_grps))
    else:
        fig_height = 500

    title_extra = f" · '{search_keyword.strip()}' 강조" if (hi_set and search_keyword.strip()) else ""
    fig = apply_chart_theme(
        fig,
        theme=theme,
        height=fig_height,
        title_text=f"📦 '{group_col}'별 '{num_col}' 세부 분포 박스플롯 ({n_grps}개 그룹{title_extra})",
    )

    # 강조 그룹 축 라벨 볼드 처리
    display_labels = [f"<b>★ {g}</b>" if g in hi_set else g for g in ordered]

    if is_horiz:
        fig.update_yaxes(
            title_text=group_col,
            type="category",
            categoryorder="array",
            categoryarray=ordered,
            autorange="reversed",
            dtick=1,
            tickmode="array",
            tickvals=ordered,
            ticktext=display_labels,
            tickfont=dict(size=11 if n_grps <= 50 else 10),
            automargin=True,
        )
        fig.update_xaxes(title_text=num_col, showgrid=True, side="bottom")
        fig.update_layout(margin=dict(l=140, r=30, t=88, b=52))
    else:
        fig.update_xaxes(
            title_text=group_col,
            type="category",
            categoryorder="array",
            categoryarray=ordered,
            dtick=1,
            tickmode="array",
            tickvals=ordered,
            ticktext=display_labels,
            tickangle=-45 if n_grps > 8 else 0,
            tickfont=dict(size=11 if n_grps <= 30 else 9),
            automargin=True,
        )
        fig.update_yaxes(title_text=num_col, showgrid=True)
        fig.update_layout(margin=dict(l=65, r=30, t=76, b=110))

    return fig


def get_eda_numeric_columns(df: pd.DataFrame) -> Dict[str, List[str]]:
    """
    EDA 및 상관 히트맵에서 공통으로 사용하는 숫자형 컬럼 분류 결과를 반환합니다.
    - valid: bool 제외 숫자형 중 유한값 기준 서로 다른 값이 2개 이상인 컬럼 (상관계수 계산 가능)
    - constant_or_empty: 숫자형이지만 값이 모두 같거나 결측/무한대뿐이어서 상관계수 계산이 불가한 컬럼
    - all_numeric: valid + constant_or_empty (원본 순서 유지)
    """
    if df is None or df.empty:
        return {"valid": [], "constant_or_empty": [], "all_numeric": []}

    valid: List[str] = []
    constant_or_empty: List[str] = []
    all_numeric: List[str] = []
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            all_numeric.append(c)
            finite_s = pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan)
            if finite_s.nunique(dropna=True) > 1:
                valid.append(c)
            else:
                constant_or_empty.append(c)
    return {
        "valid": valid,
        "constant_or_empty": constant_or_empty,
        "all_numeric": all_numeric,
    }


def prepare_eda_correlation_matrix(
    df: pd.DataFrame,
    selected_cols: Optional[List[str]] = None,
    focus_col: Optional[str] = None,
    focus_position: str = "top",
    sort_by_focus: bool = True,
    method: str = "pearson",
    max_auto_cols: int = 30,
) -> Dict[str, Any]:
    """
    상관 히트맵에 표시할 상관계수 행렬과 컬럼 순서·안내 메타데이터를 계산합니다.
    - 30개 이하 숫자 컬럼은 절단 없이 전체 표시
    - 관심 컬럼(focus_col) 지정 시 맨 위(top) 또는 맨 아래(bottom)에 배치하며, 필요 시 |r| 높은 순 정렬 지원
    """
    col_info = get_eda_numeric_columns(df)
    valid_cols = col_info["valid"]
    const_cols = col_info["constant_or_empty"]

    if len(valid_cols) < 2:
        return {
            "corr": pd.DataFrame(),
            "shown_cols": [],
            "omitted_cols": [],
            "valid_cols": valid_cols,
            "constant_or_empty": const_cols,
            "focus_col": None,
            "focus_position": "top",
            "method": "pearson",
            "sampled": False,
        }

    method_clean = "spearman" if str(method or "pearson").lower() == "spearman" else "pearson"
    pos_clean = "bottom" if str(focus_position or "top").lower() == "bottom" else "top"
    focus_valid = focus_col if (focus_col and focus_col in valid_cols) else None

    # 사용자 지정 컬럼 필터 적용 (관심 컬럼이 지정되었으면 항상 포함)
    user_cols = [c for c in (selected_cols or []) if c in valid_cols]
    user_cols = list(dict.fromkeys(user_cols))
    if user_cols:
        if focus_valid and focus_valid not in user_cols:
            user_cols.append(focus_valid)
        candidate_cols = user_cols
    else:
        candidate_cols = list(valid_cols)

    # 행 수가 매우 크면 5,000행 샘플링 후 ±inf를 NaN으로 정제
    sampled = len(df) > 5000
    base_df = df[candidate_cols] if not sampled else df[candidate_cols].sample(n=5000, random_state=42)
    work = base_df.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    corr_full = work.corr(method=method_clean, numeric_only=True)

    # 자동 모드에서 max_auto_cols(기본 30) 초과 시: 관심 컬럼 기준 상위 |r| 우선 선택
    if not user_cols and len(candidate_cols) > max_auto_cols:
        if focus_valid and focus_valid in corr_full.columns:
            other_all = [c for c in candidate_cols if c != focus_valid]
            other_all.sort(
                key=lambda c: abs(float(corr_full.loc[c, focus_valid]))
                if pd.notna(corr_full.loc[c, focus_valid])
                else -1.0,
                reverse=True,
            )
            use_cols = [focus_valid] + other_all[: max(1, max_auto_cols - 1)]
        else:
            use_cols = candidate_cols[:max_auto_cols]
    else:
        use_cols = [c for c in candidate_cols if c in corr_full.columns]

    # 관심 컬럼 위치(맨 위/맨 아래) 및 정렬 순서 결정
    if focus_valid and focus_valid in use_cols:
        others = [c for c in use_cols if c != focus_valid]
        if sort_by_focus:
            others.sort(
                key=lambda c: abs(float(corr_full.loc[c, focus_valid]))
                if (c in corr_full.index and focus_valid in corr_full.columns and pd.notna(corr_full.loc[c, focus_valid]))
                else -1.0,
                reverse=True,
            )
        ordered_cols = [focus_valid] + others if pos_clean == "top" else others + [focus_valid]
    else:
        ordered_cols = use_cols

    corr = corr_full.loc[ordered_cols, ordered_cols]
    omitted_cols = [c for c in valid_cols if c not in ordered_cols] if not user_cols else []

    return {
        "corr": corr,
        "shown_cols": ordered_cols,
        "omitted_cols": omitted_cols,
        "valid_cols": valid_cols,
        "constant_or_empty": const_cols,
        "focus_col": focus_valid if (focus_valid in ordered_cols) else None,
        "focus_position": pos_clean,
        "method": method_clean,
        "sampled": sampled,
    }


def build_eda_correlation_heatmap(
    df: pd.DataFrame,
    theme: str = "light",
    selected_cols: Optional[List[str]] = None,
    focus_col: Optional[str] = None,
    focus_position: str = "top",
    sort_by_focus: bool = True,
    method: str = "pearson",
    max_auto_cols: int = 30,
    prepared: Optional[Dict[str, Any]] = None,
) -> go.Figure:
    """3단계 EDA: 숫자 열끼리 서로 얼마나 같이 움직이는지(상관계수) 히트맵."""
    if df is None or df.empty:
        return _empty_figure("🔗 변수 간 상관관계 지도", "데이터가 없습니다.", theme=theme)

    prep = prepared if prepared is not None else prepare_eda_correlation_matrix(
        df=df,
        selected_cols=selected_cols,
        focus_col=focus_col,
        focus_position=focus_position,
        sort_by_focus=sort_by_focus,
        method=method,
        max_auto_cols=max_auto_cols,
    )
    corr = prep["corr"]
    if corr.empty or len(corr.columns) < 2:
        return _empty_figure("🔗 변수 간 상관관계 지도", "비교할 수 있는 숫자 열이 2개 이상 필요합니다.", theme=theme)

    pal = get_theme_palette(theme)
    cols = [str(c) for c in corr.columns]
    n_cols = len(cols)
    z = corr.to_numpy(dtype=float)

    # NaN(계산 불가)을 0.00으로 왜곡하지 않고 별도 표시
    text_mat = [["" if np.isnan(v) else f"{v:.2f}" for v in row] for row in z]
    hover_mat = [
        [
            f"<b>{cols[i]}</b> ↔ <b>{cols[j]}</b><br>"
            + (
                "상관계수: 계산 불가 (분산 0 또는 결측)"
                if np.isnan(z[i, j])
                else f"상관계수 ({prep['method']}): <b>{z[i, j]:.3f}</b>"
            )
            for j in range(n_cols)
        ]
        for i in range(n_cols)
    ]

    # 컬럼 수에 따라 셀 글자 크기 동적 조정 (25개 초과 시 겹침 방지를 위해 호버 중심 표시)
    show_cell_text = n_cols <= 24
    cell_font_size = 11 if n_cols <= 12 else (10 if n_cols <= 18 else 9)

    hm_kwargs: Dict[str, Any] = dict(
        z=z,
        x=cols,
        y=cols,
        zmin=-1.0,
        zmax=1.0,
        colorscale="RdBu_r",
        customdata=hover_mat,
        hovertemplate="%{customdata}<extra></extra>",
        colorbar=dict(title="상관계수"),
        xgap=1,
        ygap=1,
    )
    if show_cell_text:
        hm_kwargs["text"] = text_mat
        hm_kwargs["texttemplate"] = "%{text}"
        hm_kwargs["textfont"] = dict(size=cell_font_size)

    fig = go.Figure(go.Heatmap(**hm_kwargs))

    # 관심 컬럼이 지정된 경우 축 라벨 강조 및 행/열 가이드 테두리 표시
    eff_focus = str(prep["focus_col"]) if prep["focus_col"] is not None else None
    display_labels = [f"<b>★ {c}</b>" if (eff_focus and c == eff_focus) else c for c in cols]

    if eff_focus and eff_focus in cols:
        f_idx = cols.index(eff_focus)
        # 관심 컬럼 가로 행(실선) 강조
        fig.add_shape(
            type="rect",
            x0=-0.5,
            x1=n_cols - 0.5,
            y0=f_idx - 0.5,
            y1=f_idx + 0.5,
            line=dict(color=pal["accent"], width=2.5),
            fillcolor="rgba(0,0,0,0)",
            layer="above",
        )
        # 관심 컬럼 세로 열(점선) 강조
        fig.add_shape(
            type="rect",
            x0=f_idx - 0.5,
            x1=f_idx + 0.5,
            y0=-0.5,
            y1=n_cols - 0.5,
            line=dict(color=pal["accent"], width=1.8, dash="dot"),
            fillcolor="rgba(0,0,0,0)",
            layer="above",
        )

    method_label = "Spearman 순위" if prep["method"] == "spearman" else "Pearson 선형"
    focus_suffix = ""
    if eff_focus:
        pos_txt = "맨 위" if prep["focus_position"] == "top" else "맨 아래"
        focus_suffix = f" · ★ '{eff_focus}' {pos_txt} 배치"

    fig_height = max(460, min(920, 190 + 30 * n_cols))
    fig = apply_chart_theme(
        fig,
        theme=theme,
        height=fig_height,
        title_text=f"🔗 숫자 열끼리의 상관관계 ({method_label}, {n_cols}개 항목{focus_suffix})",
    )
    fig.update_xaxes(
        type="category",
        dtick=1,
        tickmode="array",
        tickvals=cols,
        ticktext=display_labels,
        tickangle=-45,
        automargin=True,
        showgrid=False,
    )
    fig.update_yaxes(
        type="category",
        dtick=1,
        tickmode="array",
        tickvals=cols,
        ticktext=display_labels,
        autorange="reversed",
        automargin=True,
        showgrid=False,
    )
    fig.update_layout(margin=dict(l=90, r=35, t=68, b=95))
    return fig


def build_eda_scatter_figure(
    df: pd.DataFrame,
    x_col: Optional[str],
    y_col: Optional[str],
    color_col: Optional[str] = None,
    theme: str = "light",
) -> go.Figure:
    """3단계 EDA: 두 열의 관계 그래프 (숫자-숫자: 산점도 / 문자-숫자: 박스플롯 / 문자-문자: 막대)."""
    if df is None or df.empty or not x_col or not y_col or x_col not in df.columns or y_col not in df.columns:
        return _empty_figure("🔎 두 열 관계 살펴보기", "가로축과 세로축 열을 선택하세요.", theme=theme)
    pal = get_theme_palette(theme)
    work = df if len(df) <= 1800 else df.sample(n=1800, random_state=42)

    x_num = pd.api.types.is_numeric_dtype(work[x_col]) and work[x_col].nunique(dropna=True) > 8
    y_num = pd.api.types.is_numeric_dtype(work[y_col]) and work[y_col].nunique(dropna=True) > 8

    fig = go.Figure()
    if x_num and y_num:
        if color_col and color_col in work.columns and color_col != "(없음)":
            c_ser = work[color_col]
            if pd.api.types.is_numeric_dtype(c_ser) and c_ser.nunique(dropna=True) > 8:
                fig.add_trace(
                    go.Scatter(
                        x=work[x_col], y=work[y_col], mode="markers",
                        marker=dict(size=6, opacity=0.72, color=c_ser, colorscale="Viridis", showscale=True, colorbar=dict(title=color_col)),
                        name="데이터",
                    )
                )
            else:
                for grp_val, grp_df in work.groupby(c_ser.astype(str)):
                    fig.add_trace(
                        go.Scatter(
                            x=grp_df[x_col], y=grp_df[y_col], mode="markers",
                            marker=dict(size=6, opacity=0.75), name=str(grp_val),
                        )
                    )
        else:
            fig.add_trace(
                go.Scatter(
                    x=work[x_col], y=work[y_col], mode="markers",
                    marker=dict(size=6, opacity=0.72, color=pal["primary"]), name="데이터",
                )
            )
    elif y_num and not x_num:
        top_cats = work[x_col].astype(str).value_counts().head(12).index.tolist()
        sub = work[work[x_col].astype(str).isin(top_cats)]
        for c_v in top_cats:
            fig.add_trace(go.Box(y=sub[sub[x_col].astype(str) == c_v][y_col], name=c_v))
    elif x_num and not y_num:
        top_cats = work[y_col].astype(str).value_counts().head(12).index.tolist()
        sub = work[work[y_col].astype(str).isin(top_cats)]
        for c_v in top_cats:
            fig.add_trace(go.Box(x=sub[sub[y_col].astype(str) == c_v][x_col], name=c_v))
    else:
        ct = pd.crosstab(work[x_col].astype(str), work[y_col].astype(str)).iloc[:12, :10]
        for col_v in ct.columns:
            fig.add_trace(go.Bar(x=ct.index.tolist(), y=ct[col_v].tolist(), name=str(col_v)))
        fig.update_layout(barmode="group")

    fig.update_xaxes(title_text=x_col)
    fig.update_yaxes(title_text=y_col)
    return apply_chart_theme(fig, theme=theme, height=400, title_text=f"🔎 '{x_col}' 와 '{y_col}' 의 관계")


def build_target_overview_figure(
    df: pd.DataFrame,
    target_col: str,
    problem_type: str,
    lsl: Optional[float] = None,
    usl: Optional[float] = None,
    theme: str = "light",
) -> go.Figure:
    """4단계: 예측할 결과(Y) 값의 분포 및 기준(LSL/USL 또는 클래스 비율)을 크게 표시합니다."""
    if df is None or df.empty or target_col not in df.columns:
        return _empty_figure("🎯 예측할 값(Y) 분포", "예측할 열을 선택하세요.", theme=theme)
    pal = get_theme_palette(theme)
    s = df[target_col].dropna()
    if problem_type == "regression":
        arr = pd.to_numeric(s, errors="coerce").dropna().to_numpy(dtype=float)
        if len(arr) == 0:
            return _empty_figure(f"🎯 '{target_col}' 분포", "숫자 데이터가 없습니다.", theme=theme)
        fig = go.Figure(
            go.Histogram(x=arr, nbinsx=min(35, max(10, int(np.sqrt(len(arr))))), marker_color=pal["primary"], opacity=0.85, name=target_col)
        )
        mean_v = float(np.mean(arr))
        fig.add_vline(x=mean_v, line_dash="dash", line_color=pal["secondary"], annotation_text=f"평균={mean_v:.2f}")
        if lsl is not None:
            fig.add_vline(x=float(lsl), line_dash="dot", line_color=pal["danger"], annotation_text=f"하한(LSL)={lsl}")
        if usl is not None:
            fig.add_vline(x=float(usl), line_dash="dot", line_color=pal["danger"], annotation_text=f"상한(USL)={usl}")
        fig.update_xaxes(title_text=target_col)
        fig.update_yaxes(title_text="데이터 수")
        return apply_chart_theme(fig, theme=theme, height=380, title_text=f"🎯 예측하려는 값 '{target_col}' 의 분포")

    vc = s.astype(str).value_counts()
    total = max(1, int(vc.sum()))
    fig = go.Figure(
        go.Bar(
            x=vc.index.tolist(),
            y=vc.values.tolist(),
            text=[f"{cnt:,}건 ({cnt / total * 100:.1f}%)" for cnt in vc.values],
            textposition="auto",
            marker_color=pal["primary"],
        )
    )
    fig.update_xaxes(title_text=f"{target_col} 종류")
    fig.update_yaxes(title_text="건수")
    return apply_chart_theme(fig, theme=theme, height=380, title_text=f"🎯 예측하려는 값 '{target_col}' 의 종류별 비율")


def build_feature_target_relation_figure(diagnosis: Dict[str, Any], theme: str = "light") -> go.Figure:
    """4단계: 어떤 입력 열이 결과(Y)와 가장 관련이 깊은지 상위 12개를 보여줍니다 (누수 의심 강조)."""
    screening = (diagnosis or {}).get("feature_screening", [])[:12]
    if not screening:
        return _empty_figure("📊 결과(Y)와 관련 깊은 항목", "관련도를 계산할 입력 열이 부족합니다.", theme=theme)
    pal = get_theme_palette(theme)
    rev = list(reversed(screening))
    names = []
    vals = []
    colors = []
    texts = []
    for item in rev:
        col = str(item.get("column") or item.get("feature", ""))
        r = float(item.get("abs_corr", 0.0))
        is_leak = bool(item.get("is_leakage_suspect") or item.get("leakage_suspect"))
        is_sig = bool(item.get("is_significant") or item.get("significant_fdr"))
        names.append(f"🚨 {col} (정답유출 의심)" if is_leak else col)
        vals.append(r)
        colors.append(pal["danger"] if is_leak else (pal["primary"] if is_sig else pal["muted_color"]))
        texts.append(f"{r:.3f}" + (" · 너무 높음(주의)" if is_leak else (" · 관련 높음" if is_sig else "")))

    fig = go.Figure(
        go.Bar(y=names, x=vals, orientation="h", marker_color=colors, text=texts, textposition="auto")
    )
    fig.update_xaxes(title_text="결과(Y)와의 관련성 크기 (0 ~ 1)", range=[0, min(1.25, max(0.3, max(vals) * 1.25))])
    return apply_chart_theme(
        fig,
        theme=theme,
        height=max(340, min(520, 120 + 28 * len(rev))),
        title_text="🔎 어떤 항목이 결과(Y)와 가장 관련이 깊나요? (상위 12개)",
    )


def build_split_comparison_figure(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_col: str,
    problem_type: str,
    theme: str = "light",
) -> go.Figure:
    """5단계: Train Data와 Test Data의 개수 및 결과(Y) 분포를 비교합니다."""
    if train_df is None or test_df is None or train_df.empty or test_df.empty or target_col not in train_df.columns:
        return _empty_figure("✂️ Train Data vs Test Data 비교", "데이터 분할 정보를 계산할 수 없습니다.", theme=theme)
    pal = get_theme_palette(theme)
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("① 데이터 개수 비교 (Train Data vs Test Data)", f"② 두 데이터의 '{target_col}' 분포가 비슷한지 확인"),
        column_widths=[0.36, 0.64],
        horizontal_spacing=0.12,
    )
    n_tr, n_te = len(train_df), len(test_df)
    tot = max(1, n_tr + n_te)
    fig.add_trace(
        go.Bar(
            x=["Train Data (학습용)", "Test Data (검증용)"],
            y=[n_tr, n_te],
            text=[f"{n_tr:,}행 ({n_tr / tot * 100:.0f}%)", f"{n_te:,}행 ({n_te / tot * 100:.0f}%)"],
            textposition="auto",
            marker_color=[pal["primary"], pal["secondary"]],
            showlegend=False,
        ),
        row=1, col=1,
    )

    if problem_type == "regression":
        tr_y = pd.to_numeric(train_df[target_col], errors="coerce").dropna()
        te_y = pd.to_numeric(test_df[target_col], errors="coerce").dropna()
        fig.add_trace(
            go.Histogram(x=tr_y, histnorm="probability density", opacity=0.55, marker_color=pal["primary"], name="Train Data"),
            row=1, col=2,
        )
        fig.add_trace(
            go.Histogram(x=te_y, histnorm="probability density", opacity=0.55, marker_color=pal["secondary"], name="Test Data"),
            row=1, col=2,
        )
        fig.update_layout(barmode="overlay")
        fig.update_xaxes(title_text=target_col, row=1, col=2)
        fig.update_yaxes(title_text="밀도", row=1, col=2)
    else:
        tr_cnt = train_df[target_col].astype(str).value_counts()
        te_cnt = test_df[target_col].astype(str).value_counts()
        tr_vc = train_df[target_col].astype(str).value_counts(normalize=True) * 100.0
        te_vc = test_df[target_col].astype(str).value_counts(normalize=True) * 100.0
        cats = list(dict.fromkeys(list(tr_vc.index) + list(te_vc.index)))
        tr_y_pct = [round(float(tr_vc.get(c, 0.0)), 1) for c in cats]
        te_y_pct = [round(float(te_vc.get(c, 0.0)), 1) for c in cats]
        tr_txt = [f"{p:.1f}% ({int(tr_cnt.get(c, 0)):,}건)" for c, p in zip(cats, tr_y_pct)]
        te_txt = [f"{p:.1f}% ({int(te_cnt.get(c, 0)):,}건)" for c, p in zip(cats, te_y_pct)]
        fig.add_trace(
            go.Bar(
                x=cats,
                y=tr_y_pct,
                text=tr_txt,
                textposition="auto",
                marker_color=pal["primary"],
                name="Train Data (%)",
            ),
            row=1, col=2,
        )
        fig.add_trace(
            go.Bar(
                x=cats,
                y=te_y_pct,
                text=te_txt,
                textposition="auto",
                marker_color=pal["secondary"],
                name="Test Data (%)",
            ),
            row=1, col=2,
        )
        fig.update_layout(barmode="group")
        fig.update_yaxes(title_text="비율 (%)", row=1, col=2)

    return apply_chart_theme(fig, theme=theme, height=390, title_text="✂️ Train Data와 Test Data가 고르게 나뉘었는지 확인")


def build_vif_analysis_figure(
    vif_res: Dict[str, Any],
    theme: str = "light",
) -> go.Figure:
    """5단계: 독립 변수별 다중공선성(VIF) 가로 막대 진단 차트."""
    vif_df = (vif_res or {}).get("vif_df")
    thr = float((vif_res or {}).get("threshold", 10.0) or 10.0)
    if vif_df is None or not isinstance(vif_df, pd.DataFrame) or vif_df.empty:
        return _empty_figure("📐 다중공선성(VIF) 진단", "비교할 수치형 독립 변수가 2개 이상 필요합니다.", theme=theme)

    pal = get_theme_palette(theme)
    rec_drops = set((vif_res or {}).get("recommended_drop_cols") or [])
    show_df = vif_df.head(20).iloc[::-1].reset_index(drop=True)

    names = [str(x) for x in show_df["독립 변수"].tolist()]
    disp_names = [f"<b>⚠️ {n}</b>" if n in rec_drops else n for n in names]
    raw_vifs = [float(x) for x in show_df["VIF"].tolist()]
    partners = [str(x) for x in show_df["가장 겹치는 짝 변수"].tolist()]
    partner_rs = [float(x) for x in show_df["짝 상관계수(r)"].tolist()]

    # 극단값(∞/999.9) 때문에 일반 막대가 눌리지 않도록 시각적 X축 상한 클리핑(실제 값은 라벨·호버에 정확히 표기)
    cap_x = max(thr * 2.5, 25.0)
    finite_vifs = [v for v in raw_vifs if v < 500.0]
    if finite_vifs:
        cap_x = max(cap_x, min(max(finite_vifs) * 1.15, 60.0))
    plot_x = [min(v, cap_x) for v in raw_vifs]

    colors = [
        pal["danger"] if v >= thr else (pal["accent"] if v >= 5.0 else pal["secondary"])
        for v in raw_vifs
    ]
    bar_texts = [
        f"{'∞ (완전공선)' if v >= 999.0 else f'{v:.1f}'}  (짝: {pt} r={pr:+.2f})"
        for v, pt, pr in zip(raw_vifs, partners, partner_rs)
    ]
    hover_texts = [
        f"<b>{nm}</b><br>"
        f"VIF: <b>{'∞ (완전 공선성)' if v >= 999.0 else f'{v:.2f}'}</b><br>"
        f"가장 겹치는 짝 변수: <b>{pt}</b> (상관계수 r={pr:+.3f})<br>"
        f"권장: {'⚠️ 반복 제거 대상 (제외 검토)' if nm in rec_drops else ('주의 점검' if v >= 5.0 else '유지 권장')}"
        for nm, v, pt, pr in zip(names, raw_vifs, partners, partner_rs)
    ]

    fig = go.Figure(
        go.Bar(
            x=plot_x,
            y=names,
            orientation="h",
            marker=dict(color=colors, line=dict(color=pal["paper_bg"], width=0.6)),
            text=bar_texts,
            textposition="outside",
            cliponaxis=False,
            customdata=hover_texts,
            hovertemplate="%{customdata}<extra></extra>",
        )
    )

    tag_bg = "rgba(17, 24, 39, 0.88)" if pal["is_dark"] else "rgba(255, 255, 255, 0.92)"
    if thr > 5.0:
        fig.add_vline(x=5.0, line_dash="dot", line_color=pal["accent"], line_width=1.6)
        fig.add_annotation(
            x=5.0, y=1.02, xref="x", yref="paper",
            text="<b>주의 (VIF=5)</b>", showarrow=False, yanchor="bottom",
            font=dict(size=10, color=pal["accent"]), bgcolor=tag_bg, bordercolor=pal["accent"], borderwidth=1, borderpad=2,
        )
    fig.add_vline(x=thr, line_dash="dash", line_color=pal["danger"], line_width=2.0)
    fig.add_annotation(
        x=thr, y=1.02, xref="x", yref="paper",
        text=f"<b>제외 검토 기준 (VIF={thr:g})</b>", showarrow=False, yanchor="bottom",
        xanchor="left", xshift=4,
        font=dict(size=10, color=pal["danger"]), bgcolor=tag_bg, bordercolor=pal["danger"], borderwidth=1, borderpad=2,
    )

    fig_h = max(320, min(680, 130 + 28 * len(names)))
    fig = apply_chart_theme(
        fig,
        theme=theme,
        height=fig_h,
        title_text=f"📐 독립 변수 다중공선성(VIF) 진단 · 빨간색(VIF ≥ {thr:g})은 중복 정보 주의",
    )
    fig.update_yaxes(
        type="category",
        dtick=1,
        tickmode="array",
        tickvals=names,
        ticktext=disp_names,
        automargin=True,
    )
    fig.update_xaxes(title_text="VIF (분산팽창인수 · 낮을수록 독립적)", range=[0, cap_x * 1.38])
    fig.update_layout(showlegend=False, margin=dict(l=110, r=40, t=82, b=50))
    return fig


def build_scaler_preview_figure(
    train_df: pd.DataFrame,
    col_name: str,
    scaler_name: str = "auto",
    imputer_name: str = "median",
    theme: str = "light",
) -> go.Figure:
    """5단계: 선택한 수치형 변수의 스케일링 전(원본 Train) vs 후 분포를 나란히 비교합니다."""
    if train_df is None or train_df.empty or not col_name or col_name not in train_df.columns:
        return _empty_figure("⚖️ 스케일링 전/후 분포 비교", "미리볼 수치형 변수를 선택하세요.", theme=theme)

    raw_s = pd.to_numeric(train_df[col_name], errors="coerce").replace([np.inf, -np.inf], np.nan)
    raw_arr = raw_s.dropna().to_numpy(dtype=float)
    if len(raw_arr) < 3:
        return _empty_figure("⚖️ 스케일링 전/후 분포 비교", "유효한 수치 데이터가 부족합니다.", theme=theme)

    from omt_automl.engine_runner import SCALER_GUIDE_META, TabularPreprocessor

    prep = TabularPreprocessor(
        numeric_scaler=scaler_name or "auto",
        numeric_imputer=imputer_name or "median",
        categorical_encoder="ordinal",
    )
    X_after = prep.fit_transform(train_df[[col_name]], [col_name])
    after_arr = X_after[:, 0].astype(float)
    eff_scaler = prep.effective_scaler_
    sc_label = SCALER_GUIDE_META.get(eff_scaler, {}).get("name", eff_scaler)

    pal = get_theme_palette(theme)
    raw_sub = f"① 전처리 전 원본 (평균 {np.mean(raw_arr):.2f} · 범위 {np.min(raw_arr):.2f}~{np.max(raw_arr):.2f})"
    aft_sub = f"② 전처리 후 [{eff_scaler}] (평균 {np.mean(after_arr):.2f} · 범위 {np.min(after_arr):.2f}~{np.max(after_arr):.2f})"

    fig = make_subplots(rows=1, cols=2, subplot_titles=(raw_sub, aft_sub), horizontal_spacing=0.10)
    fig.add_trace(
        go.Histogram(
            x=raw_arr,
            nbinsx=min(30, max(10, int(np.sqrt(len(raw_arr))))),
            marker=dict(color=pal["primary"], line=dict(color=pal["paper_bg"], width=0.7)),
            opacity=0.82,
            name="전처리 전",
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Histogram(
            x=after_arr,
            nbinsx=min(30, max(10, int(np.sqrt(len(after_arr))))),
            marker=dict(color=pal["secondary"], line=dict(color=pal["paper_bg"], width=0.7)),
            opacity=0.82,
            name="전처리 후",
        ),
        row=1, col=2,
    )
    fig.update_xaxes(title_text=f"{col_name} (원본 단위)", row=1, col=1)
    fig.update_xaxes(title_text=f"{col_name} ({eff_scaler} 변환값)", row=1, col=2)
    fig.update_yaxes(title_text="건수", row=1, col=1)
    fig.update_yaxes(title_text="건수", row=1, col=2)

    fig = apply_chart_theme(
        fig,
        theme=theme,
        height=330,
        title_text=f"⚖️ '{col_name}' 스케일링 전/후 비교 (Train 데이터 기준 · 적용: {sc_label})",
    )
    fig.update_layout(showlegend=False, margin=dict(l=55, r=30, t=78, b=48))
    return fig


def build_model_compare_bar_figure(
    leaderboard: List[Dict[str, Any]],
    selected_model: Optional[str] = None,
    eval_metric: str = "score",
    theme: str = "light",
) -> go.Figure:
    """7단계: 여러 AI 모델의 교차검증(CV) 점수와 Test Data 점수를 가로 막대로 비교합니다."""
    if not leaderboard:
        return _empty_figure("🏆 모델 성적 비교", "먼저 6단계에서 학습을 실행해 주세요.", theme=theme)
    pal = get_theme_palette(theme)
    rev = list(reversed(leaderboard[:12]))
    names = [
        ("⭐ " + str(r.get("model")) if r.get("model") == selected_model else str(r.get("model")))
        for r in rev
    ]
    cv_vals = [float(r.get("score_val", 0.0)) for r in rev]
    te_vals = [float(r.get("score_test", 0.0)) for r in rev]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=names, x=cv_vals, orientation="h", name="교차검증(CV) 점수",
        marker_color=pal["primary"], text=[f"{v:.4f}" for v in cv_vals], textposition="auto",
    ))
    fig.add_trace(go.Bar(
        y=names, x=te_vals, orientation="h", name="Test Data 점수",
        marker_color=pal["secondary"], text=[f"{v:.4f}" for v in te_vals], textposition="auto",
    ))
    fig.update_layout(barmode="group")
    fig.update_xaxes(title_text=f"점수 ({eval_metric}, 오른쪽으로 갈수록 좋음)")
    return apply_chart_theme(fig, theme=theme, height=max(360, min(540, 130 + 34 * len(rev))), title_text="🏆 AI 모델별 성적표 비교")


def build_speed_accuracy_figure(
    leaderboard: List[Dict[str, Any]],
    selected_model: Optional[str] = None,
    eval_metric: str = "score",
    theme: str = "light",
) -> go.Figure:
    """7단계: 모델별 예측 속도와 Test Data 점수의 균형(파레토)을 비교합니다."""
    if not leaderboard:
        return _empty_figure("⚡ 속도 vs 정확도 균형", "학습 결과가 없습니다.", theme=theme)
    pal = get_theme_palette(theme)
    fig = go.Figure()
    for r in leaderboard:
        m = str(r.get("model", ""))
        is_sel = (m == selected_model)
        fig.add_trace(
            go.Scatter(
                x=[float(r.get("pred_time_ms_per_1k", 1.0))],
                y=[float(r.get("score_test", 0.0))],
                mode="markers+text",
                text=[("⭐ " + m) if is_sel else m],
                textposition="top center",
                marker=dict(
                    size=17 if is_sel else 12,
                    color=pal["accent"] if is_sel else (pal["purple"] if r.get("stack_level") == 2 else pal["primary"]),
                    line=dict(width=2, color=pal["font_color"]),
                ),
                name=m,
                showlegend=False,
            )
        )
    fig.update_xaxes(title_text="예측 속도: 1,000건당 걸리는 시간 (ms, 왼쪽이 빠름)")
    fig.update_yaxes(title_text=f"Test Data 점수 ({eval_metric}, 위쪽이 정확함)")
    return apply_chart_theme(fig, theme=theme, height=380, title_text="⚡ 정확도 vs 예측 속도 비교 (왼쪽 위가 가장 좋음)")


def build_tuning_comparison_figure(
    before_eval: Dict[str, Any],
    after_eval: Dict[str, Any],
    problem_type: str,
    theme: str = "light",
) -> go.Figure:
    """7단계: 세부 설정 조정(튜닝) 전 vs 후 성능을 나란히 비교합니다 (PyCaret Before & After)."""
    pal = get_theme_palette(theme)
    if problem_type == "regression":
        r_b = np.asarray(before_eval.get("residuals", []), dtype=float)
        r_a = np.asarray(after_eval.get("residuals", []), dtype=float)
        p_b = np.asarray(before_eval.get("y_pred", []), dtype=float)
        p_a = np.asarray(after_eval.get("y_pred", []), dtype=float)
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=("조정 전(Before) 예측 오차", "조정 후(After) 예측 오차"),
            horizontal_spacing=0.1,
        )
        fig.add_trace(go.Scatter(x=p_b, y=r_b, mode="markers", marker=dict(color=pal["muted_color"], size=6, opacity=0.7), name="조정 전"), row=1, col=1)
        fig.add_hline(y=0.0, line_dash="dash", line_color=pal["danger"], row=1, col=1)
        fig.add_trace(go.Scatter(x=p_a, y=r_a, mode="markers", marker=dict(color=pal["secondary"], size=6, opacity=0.75), name="조정 후"), row=1, col=2)
        fig.add_hline(y=0.0, line_dash="dash", line_color=pal["danger"], row=1, col=2)
        fig.update_xaxes(title_text="예측값", row=1, col=1)
        fig.update_xaxes(title_text="예측값", row=1, col=2)
        fig.update_yaxes(title_text="오차 (실제 - 예측)", row=1, col=1)
        return apply_chart_theme(fig, theme=theme, height=380, title_text="🔧 세부 설정 조정 전 vs 후 오차 비교 (0 선에 모일수록 좋음)")

    rep_b = before_eval.get("class_report", [])
    rep_a = after_eval.get("class_report", [])
    classes = [r["class"] for r in rep_b]
    f1_b = [float(r["f1"]) * 100.0 for r in rep_b]
    f1_a = [float(r["f1"]) * 100.0 for r in rep_a]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=classes, y=f1_b, name="조정 전 (F1 %)", marker_color=pal["muted_color"], text=[f"{v:.1f}%" for v in f1_b], textposition="auto"))
    fig.add_trace(go.Bar(x=classes, y=f1_a, name="조정 후 (F1 %)", marker_color=pal["secondary"], text=[f"{v:.1f}%" for v in f1_a], textposition="auto"))
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="F1 균형 점수 (%)", range=[0, 108])
    return apply_chart_theme(fig, theme=theme, height=370, title_text="🔧 세부 설정 조정 전 vs 후 종류별 성적(F1) 비교")


def build_eval_actual_vs_pred_figure(eval_res: Dict[str, Any], target_name: str = "결과값", theme: str = "light") -> go.Figure:
    """8단계 회귀 ①: 실제값 vs AI 예측값 산점도."""
    yt = np.asarray(eval_res.get("y_true", []), dtype=float)
    yp = np.asarray(eval_res.get("y_pred", []), dtype=float)
    if len(yt) == 0:
        return _empty_figure("🎯 실제값 vs 예측값", "평가 데이터가 없습니다.", theme=theme)
    pal = get_theme_palette(theme)
    lo, hi = float(min(np.min(yt), np.min(yp))), float(max(np.max(yt), np.max(yp)))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=yt, y=yp, mode="markers", marker=dict(color=pal["primary"], size=6, opacity=0.72), name="테스트 샘플"))
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(color=pal["danger"], dash="dash", width=2.5), name="완벽 예측선 (실제=예측)"))
    fig.update_xaxes(title_text=f"실제 {target_name}")
    fig.update_yaxes(title_text=f"AI 예측 {target_name}")
    return apply_chart_theme(fig, theme=theme, height=400, title_text="① 실제값 vs AI 예측값 (빨간 점선에 붙을수록 정확)")


def build_eval_residuals_figure(eval_res: Dict[str, Any], theme: str = "light") -> go.Figure:
    """8단계 회귀 ②: 예측값별 오차(잔차) 산점도."""
    yp = np.asarray(eval_res.get("y_pred", []), dtype=float)
    res = np.asarray(eval_res.get("residuals", []), dtype=float)
    if len(yp) == 0 or len(res) == 0:
        return _empty_figure("📏 예측 오차 패턴", "평가 데이터가 없습니다.", theme=theme)
    pal = get_theme_palette(theme)
    sd = float(np.std(res)) if len(res) > 1 else 0.0
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=yp, y=res, mode="markers", marker=dict(color=pal["secondary"], size=6, opacity=0.75), name="오차(실제-예측)"))
    fig.add_hline(y=0.0, line_dash="dash", line_color=pal["danger"], annotation_text="오차 0 기준선")
    if sd > 0:
        fig.add_hline(y=2 * sd, line_dash="dot", line_color=pal["accent"], annotation_text="+2σ")
        fig.add_hline(y=-2 * sd, line_dash="dot", line_color=pal["accent"], annotation_text="-2σ")
    fig.update_xaxes(title_text="AI 예측값")
    fig.update_yaxes(title_text="예측 오차 (실제값 - 예측값)")
    return apply_chart_theme(fig, theme=theme, height=400, title_text="② 예측 오차(잔차) 패턴 (0 위아래로 고르게 퍼져야 좋음)")


def build_eval_error_hist_figure(eval_res: Dict[str, Any], theme: str = "light") -> go.Figure:
    """8단계 회귀 ③: 오차 크기 분포 히스토그램."""
    res = np.asarray(eval_res.get("residuals", []), dtype=float)
    if len(res) == 0:
        return _empty_figure("📊 오차 분포", "평가 데이터가 없습니다.", theme=theme)
    pal = get_theme_palette(theme)
    fig = go.Figure(
        go.Histogram(x=res, nbinsx=min(35, max(10, int(np.sqrt(len(res))))), marker_color=pal["purple"], opacity=0.82, name="오차 분포")
    )
    fig.add_vline(x=0.0, line_dash="dash", line_color=pal["danger"], annotation_text="오차 0")
    fig.update_xaxes(title_text="예측 오차 (실제값 - 예측값)")
    fig.update_yaxes(title_text="건수")
    return apply_chart_theme(fig, theme=theme, height=380, title_text="③ 예측 오차 분포 (0을 중심으로 좁게 모일수록 좋음)")


def build_eval_learning_curve_figure(lc_data: Dict[str, Any], theme: str = "light") -> go.Figure:
    """8단계 공통 ④: Train Data 양이 늘어날수록 실력이 어떻게 변하는지(학습 곡선)."""
    sizes = (lc_data or {}).get("sizes", [])
    tr = (lc_data or {}).get("train_scores", [])
    val = (lc_data or {}).get("val_scores", [])
    if not sizes:
        return _empty_figure("📈 학습 곡선 (데이터 양 vs 실력)", "학습 곡선 데이터가 없습니다.", theme=theme)
    pal = get_theme_palette(theme)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=sizes, y=tr, mode="lines+markers", line=dict(color=pal["primary"], width=2.5), marker=dict(size=7), name="Train Data 점수"))
    fig.add_trace(go.Scatter(x=sizes, y=val, mode="lines+markers", line=dict(color=pal["secondary"], width=2.5), marker=dict(size=7), name="Test Data 점수"))
    fig.update_xaxes(title_text="학습에 사용한 데이터 수 (행)")
    fig.update_yaxes(title_text=lc_data.get("metric_label", "점수"))
    return apply_chart_theme(fig, theme=theme, height=380, title_text="④ 데이터 양에 따른 실력 변화 (학습 곡선 · 두 선이 가까울수록 안정적)")


def build_eval_confusion_matrix_figure(eval_res: Dict[str, Any], theme: str = "light") -> go.Figure:
    """8단계 분류 ①: 맞힘·틀림 표 (혼동 행렬 히트맵)."""
    cm = np.asarray(eval_res.get("confusion_matrix", []), dtype=int)
    labels = [str(c) for c in eval_res.get("class_labels", [])]
    if cm.size == 0 or not labels:
        return _empty_figure("🎯 맞힘·틀림 표 (혼동 행렬)", "분류 평가 데이터가 없습니다.", theme=theme)
    row_sums = np.maximum(1, cm.sum(axis=1, keepdims=True))
    pct = cm / row_sums * 100.0
    text_mat = [[f"{cm[i, j]:,}건<br>({pct[i, j]:.1f}%)" for j in range(len(labels))] for i in range(len(labels))]
    fig = go.Figure(
        go.Heatmap(
            z=cm,
            x=[f"AI 예측: {c}" for c in labels],
            y=[f"실제 정답: {c}" for c in labels],
            text=text_mat,
            texttemplate="%{text}",
            colorscale="Blues",
            showscale=True,
        )
    )
    fig.update_yaxes(autorange="reversed")
    return apply_chart_theme(fig, theme=theme, height=400, title_text="① 맞힘·틀림 표 (대각선 칸이 클수록 잘 맞힌 것)")


def build_eval_class_report_figure(eval_res: Dict[str, Any], theme: str = "light") -> go.Figure:
    """8단계 분류 ②: 종류별 정밀도·재현율·F1 성적표 히트맵 (PyCaret class_report 대응)."""
    rep = eval_res.get("class_report", [])
    if not rep:
        return _empty_figure("📋 종류별 성적표", "분류 리포트 데이터가 없습니다.", theme=theme)
    y_labels = [f"{r['class']} ({r['support']}건)" for r in rep]
    x_labels = ["정밀도 (예측의 정확함)", "재현율 (실제를 찾아낸 비율)", "균형 점수 (F1)"]
    z = [[float(r["precision"]) * 100, float(r["recall"]) * 100, float(r["f1"]) * 100] for r in rep]
    text_m = [[f"{v:.1f}%" for v in row] for row in z]
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=x_labels,
            y=y_labels,
            zmin=0,
            zmax=100,
            text=text_m,
            texttemplate="%{text}",
            colorscale="YlGnBu",
            showscale=True,
            colorbar=dict(title="%"),
        )
    )
    fig.update_yaxes(autorange="reversed")
    return apply_chart_theme(fig, theme=theme, height=max(340, min(500, 150 + 45 * len(rep))), title_text="② 종류별 성적표 (100%에 가까울수록 우수)")


def build_eval_roc_pr_figure(eval_res: Dict[str, Any], theme: str = "light") -> go.Figure:
    """8단계 분류 ③: ROC 구별력 곡선 & 임계값별 정밀도·재현율 곡선."""
    ptype = eval_res.get("problem_type", "binary")
    yt = np.asarray(eval_res.get("y_true", []), dtype=int)
    y_prob = eval_res.get("y_prob")
    labels = [str(c) for c in eval_res.get("class_labels", [])]
    if len(yt) == 0 or y_prob is None:
        return _empty_figure("📈 구별력 곡선 (ROC)", "확률 예측 데이터가 없습니다.", theme=theme)
    pal = get_theme_palette(theme)
    prob_arr = np.asarray(y_prob, dtype=float)

    if ptype == "binary":
        prob = prob_arr.ravel()
        ths = np.linspace(0.02, 0.98, 49)
        tprs, fprs, precs, f1s = [], [], [], []
        for th in ths:
            pr = (prob >= th).astype(int)
            tp = float(np.sum((pr == 1) & (yt == 1)))
            fp = float(np.sum((pr == 1) & (yt == 0)))
            fn = float(np.sum((pr == 0) & (yt == 1)))
            tn = float(np.sum((pr == 0) & (yt == 0)))
            tpr = tp / max(1.0, tp + fn)
            fpr = fp / max(1.0, fp + tn)
            prec = tp / max(1.0, tp + fp)
            f1_v = (2.0 * tp) / max(1.0, 2.0 * tp + fp + fn)
            tprs.append(tpr)
            fprs.append(fpr)
            precs.append(prec)
            f1s.append(f1_v)

        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=("ROC 구별력 곡선 (왼쪽 위가 좋음)", "판정 기준(임계값)에 따른 점수 변화"),
            horizontal_spacing=0.12,
        )
        fig.add_trace(go.Scatter(x=[1.0] + fprs + [0.0], y=[1.0] + tprs + [0.0], mode="lines", line=dict(color=pal["primary"], width=2.5), name="ROC 곡선"), row=1, col=1)
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=pal["muted_color"], dash="dash"), name="무작위 기준"), row=1, col=1)
        fig.add_trace(go.Scatter(x=ths, y=f1s, mode="lines", line=dict(color=pal["primary"], width=2.5), name="F1 균형점수"), row=1, col=2)
        fig.add_trace(go.Scatter(x=ths, y=precs, mode="lines", line=dict(color=pal["secondary"], dash="dot"), name="정밀도"), row=1, col=2)
        fig.add_trace(go.Scatter(x=ths, y=tprs, mode="lines", line=dict(color=pal["accent"], dash="dot"), name="재현율"), row=1, col=2)
        opt_th = float(eval_res.get("decision_threshold") or 0.5)
        fig.add_vline(x=opt_th, line_dash="dash", line_color=pal["danger"], annotation_text=f"적용 기준={opt_th:.2f}", row=1, col=2)
        fig.update_xaxes(title_text="오답 비율 (FPR)", row=1, col=1)
        fig.update_yaxes(title_text="정답 찾아낸 비율 (TPR)", row=1, col=1)
        fig.update_xaxes(title_text="판정 기준 확률 (Threshold)", row=1, col=2)
        fig.update_yaxes(title_text="점수", row=1, col=2)
        return apply_chart_theme(fig, theme=theme, height=390, title_text="③ 분류 구별력 곡선 (ROC) 및 판정 기준 변화")

    # 다중 분류: 클래스별 One-vs-Rest ROC 곡선
    fig = go.Figure()
    ths = np.linspace(0.02, 0.98, 40)
    if prob_arr.ndim == 2:
        for c_i, lbl in enumerate(labels[:prob_arr.shape[1]]):
            p_c = prob_arr[:, c_i]
            y_bin = (yt == c_i).astype(int)
            tprs, fprs = [], []
            for th in ths:
                pr = (p_c >= th).astype(int)
                tp = float(np.sum((pr == 1) & (y_bin == 1)))
                fp = float(np.sum((pr == 1) & (y_bin == 0)))
                fn = float(np.sum((pr == 0) & (y_bin == 1)))
                tn = float(np.sum((pr == 0) & (y_bin == 0)))
                tprs.append(tp / max(1.0, tp + fn))
                fprs.append(fp / max(1.0, fp + tn))
            fig.add_trace(go.Scatter(x=[1.0] + fprs + [0.0], y=[1.0] + tprs + [0.0], mode="lines", line=dict(width=2.2), name=f"'{lbl}' 구별 곡선"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=pal["muted_color"], dash="dash"), name="무작위 기준"))
    fig.update_xaxes(title_text="오답 비율 (FPR)")
    fig.update_yaxes(title_text="찾아낸 비율 (TPR)")
    return apply_chart_theme(fig, theme=theme, height=390, title_text="③ 종류별 구별력 곡선 (ROC · 왼쪽 위로 갈수록 우수)")


def build_feature_importance_bar_figure(fi_list: List[Dict[str, Any]], theme: str = "light") -> go.Figure:
    """9단계: 어떤 요인이 결과에 가장 큰 영향을 줬는지 순위 막대그래프."""
    if not fi_list:
        return _empty_figure("🔍 핵심 영향 요인 순위", "중요도 정보가 없습니다.", theme=theme)
    pal = get_theme_palette(theme)
    rev = list(reversed(fi_list[:15]))
    names = [str(r["feature"]) for r in rev]
    vals = [float(r.get("importance", 0.0)) for r in rev]
    errs = [float(r.get("stddev", 0.0)) for r in rev]
    colors = [pal["primary"] if r.get("is_significant") else pal["muted_color"] for r in rev]
    texts = [f"{v:.4f}" + (" ★핵심" if r.get("is_significant") else "") for v, r in zip(vals, rev)]

    fig = go.Figure(
        go.Bar(
            y=names, x=vals, orientation="h",
            error_x=dict(type="data", array=errs, visible=True),
            marker_color=colors, text=texts, textposition="auto", name="중요도",
        )
    )
    fig.update_xaxes(title_text="영향력 크기 (이 요인을 빼면 예측이 얼마나 망가지는가)")
    return apply_chart_theme(fig, theme=theme, height=max(360, min(560, 120 + 28 * len(rev))), title_text="🔍 결과에 가장 큰 영향을 준 핵심 요인 순위 (파란색=통계적으로 확실)")


def build_pdp_single_figure(
    df: pd.DataFrame,
    artifact: Any,
    summary: Dict[str, Any],
    feat1: Optional[str],
    feat2: Optional[str] = None,
    theme: str = "light",
    target_class: Optional[str] = None,
    model_name: Optional[str] = None,
) -> go.Figure:
    """9단계 / 외부 Test 평가: 사용자가 고른 1개(또는 2개) 요인이 변할 때 예측 결과가 어떻게 움직이는지 그립니다."""
    if df is None or df.empty or artifact is None or not feat1 or feat1 not in df.columns:
        return _empty_figure("📈 요인 변화에 따른 결과 곡선", "살펴볼 요인을 선택하세요.", theme=theme)
    pal = get_theme_palette(theme)
    feature_cols = [c for c in getattr(artifact, "feature_cols", []) if c in df.columns]
    if not feature_cols:
        return _empty_figure("📈 요인 변화에 따른 결과 곡선", "입력 요인 정보가 없습니다.", theme=theme)
    ptype = getattr(getattr(artifact, "cfg", None), "problem_type", summary.get("problem_type", "regression"))
    # 정렬 편향 제거: 앞 120행 고정 대신 무작위 120행 추출
    base_df = (df[feature_cols].sample(n=120, random_state=42) if len(df) > 120 else df[feature_cols]).copy()

    class_labels = list(getattr(artifact, "class_labels", []) or summary.get("class_labels", []) or [])
    cls_idx = 0
    cls_label_txt = ""
    if ptype == "binary":
        cls_label_txt = str(getattr(artifact, "positive_class", None) or (class_labels[1] if len(class_labels) == 2 else "양성"))
    elif ptype == "multiclass" and class_labels:
        if target_class and str(target_class) in class_labels:
            cls_idx = class_labels.index(str(target_class))
        cls_label_txt = str(class_labels[cls_idx])

    def _pred(eval_df: pd.DataFrame) -> np.ndarray:
        if ptype == "regression":
            return np.asarray(artifact.predict(eval_df, model_name=model_name), dtype=float).ravel()
        proba = np.asarray(artifact.predict_proba(eval_df, model_name=model_name), dtype=float)
        if ptype == "binary":
            return proba.ravel()
        if proba.ndim == 2 and cls_idx < proba.shape[1]:
            return proba[:, cls_idx]
        return proba.ravel()

    has_two = bool(
        feat2 and feat2 != feat1 and feat2 in base_df.columns
        and pd.api.types.is_numeric_dtype(base_df[feat1])
        and pd.api.types.is_numeric_dtype(base_df[feat2])
    )
    if has_two:
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=(f"① '{feat1}' 이 변할 때 평균 예측값", f"② '{feat1}' × '{feat2}' 동시 변화 지도"),
            horizontal_spacing=0.14,
        )
    else:
        fig = make_subplots(rows=1, cols=1, subplot_titles=(f"'{feat1}' 이 변할 때 평균 예측값",))

    if pd.api.types.is_numeric_dtype(base_df[feat1]) and base_df[feat1].nunique(dropna=True) >= 3:
        vals = base_df[feat1].dropna()
        grid = np.linspace(float(vals.quantile(0.02)), float(vals.quantile(0.98)), 25)
        ys = []
        for g in grid:
            tmp = base_df.copy()
            tmp[feat1] = g
            ys.append(float(np.mean(_pred(tmp))))
        fig.add_trace(go.Scatter(x=grid, y=ys, mode="lines+markers", line=dict(color=pal["primary"], width=2.5), name=feat1), row=1, col=1)
    else:
        cats = base_df[feat1].astype(str).dropna().value_counts().head(12).index.tolist()
        ys = []
        for c_v in cats:
            tmp = base_df.copy()
            tmp[feat1] = c_v
            ys.append(float(np.mean(_pred(tmp))))
        fig.add_trace(go.Bar(x=cats, y=ys, marker_color=pal["primary"], text=[f"{v:.3f}" for v in ys], textposition="auto", name=feat1), row=1, col=1)

    fig.update_xaxes(title_text=feat1, row=1, col=1)
    y_title = "평균 예측 결과" if ptype == "regression" else f"'{cls_label_txt}' 예측 확률"
    fig.update_yaxes(title_text=y_title, row=1, col=1)

    if has_two:
        v1 = base_df[feat1].dropna()
        v2 = base_df[feat2].dropna()
        if len(v1) >= 3 and len(v2) >= 3:
            g1 = np.linspace(float(v1.quantile(0.05)), float(v1.quantile(0.95)), 16)
            g2 = np.linspace(float(v2.quantile(0.05)), float(v2.quantile(0.95)), 16)
            rep = base_df.iloc[[0]].copy()
            for c in feature_cols:
                if pd.api.types.is_numeric_dtype(base_df[c]):
                    rep[c] = float(base_df[c].median())
                else:
                    md = base_df[c].mode()
                    rep[c] = md.iloc[0] if len(md) > 0 else base_df[c].iloc[0]
            rows = []
            for a2 in g2:
                for a1 in g1:
                    r = rep.copy()
                    r[feat1] = a1
                    r[feat2] = a2
                    rows.append(r)
            z = _pred(pd.concat(rows, ignore_index=True)).reshape(len(g2), len(g1))
            fig.add_trace(
                go.Contour(x=g1, y=g2, z=z, colorscale="Viridis", contours=dict(coloring="heatmap", showlabels=True)),
                row=1, col=2,
            )
            fig.update_xaxes(title_text=feat1, row=1, col=2)
            fig.update_yaxes(title_text=feat2, row=1, col=2)

    fig.update_layout(showlegend=False)
    return apply_chart_theme(fig, theme=theme, height=400, title_text=f"📈 요인 변화에 따른 예측 결과 시뮬레이션 ({feat1})")


def build_nn_loss_curve_figure(nn_diag: Optional[Dict[str, Any]], theme: str = "light") -> go.Figure:
    """8단계: 신경망(MLP · Tabular ResNet)의 Epoch별 Train/Val 손실 곡선과 조기 종료 지점을 표시합니다."""
    if not nn_diag or not nn_diag.get("available") or not nn_diag.get("epochs"):
        return _empty_figure("🧠 신경망 Epoch별 손실 곡선", "신경망(MLP) 모델 학습 이력이 없습니다.", theme=theme)

    pal = get_theme_palette(theme)
    epochs = list(nn_diag.get("epochs") or [])
    tr_loss = [float(x) for x in (nn_diag.get("train_loss") or [])]
    va_loss = [float(x) for x in (nn_diag.get("val_loss") or [])]
    va_std = [float(x) for x in (nn_diag.get("val_loss_std") or [])]
    best_ep = int(nn_diag.get("best_epoch", 0) or 0)
    arch_info = nn_diag.get("architecture") or {}

    fig = go.Figure()
    if va_std and len(va_std) == len(va_loss):
        hi = [v + s for v, s in zip(va_loss, va_std)]
        lo = [max(0.0, v - s) for v, s in zip(va_loss, va_std)]
        fig.add_trace(
            go.Scatter(
                x=epochs + epochs[::-1],
                y=hi + lo[::-1],
                fill="toself",
                fillcolor="rgba(16, 185, 129, 0.14)",
                line=dict(color="rgba(0,0,0,0)"),
                name="검증 손실 ±1σ (Fold 편차)",
                hoverinfo="skip",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=tr_loss,
            mode="lines",
            name="학습 손실 (Train Loss)",
            line=dict(color=pal["primary"], width=2.4),
            hovertemplate="Epoch %{x}<br>Train Loss: <b>%{y:.4f}</b><extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=epochs,
            y=va_loss,
            mode="lines",
            name="검증 손실 (Val Loss)",
            line=dict(color=pal["secondary"], width=2.6),
            hovertemplate="Epoch %{x}<br>Val Loss: <b>%{y:.4f}</b><extra></extra>",
        )
    )

    if 1 <= best_ep <= len(epochs):
        tag_bg = "rgba(17, 24, 39, 0.90)" if pal["is_dark"] else "rgba(255, 255, 255, 0.94)"
        fig.add_vline(x=best_ep, line_dash="dash", line_color=pal["danger"], line_width=2.0)
        fig.add_annotation(
            x=best_ep,
            y=0.98,
            xref="x",
            yref="y domain",
            text=f"<b>★ 최적 가중치 복원 (Epoch {best_ep})</b>",
            showarrow=False,
            xanchor="right" if best_ep > len(epochs) * 0.65 else "left",
            xshift=-6 if best_ep > len(epochs) * 0.65 else 6,
            yanchor="top",
            font=dict(size=11, color=pal["danger"]),
            bgcolor=tag_bg,
            bordercolor=pal["danger"],
            borderwidth=1.2,
            borderpad=4,
        )

    arch_label = "Tabular ResNet" if arch_info.get("arch") == "resnet" else "Dense MLP"
    loss_label = str(arch_info.get("loss_type", "loss")).upper()
    fig.update_xaxes(title_text="Epoch (학습 반복 횟수)")
    fig.update_yaxes(title_text=f"손실 ({loss_label} · 낮을수록 좋음)")
    fig = apply_chart_theme(
        fig,
        theme=theme,
        height=390,
        title_text=f"🧠 신경망({arch_label}) Epoch별 학습·검증 손실 곡선 (Fold 평균)",
    )
    fig.update_layout(
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        margin=dict(l=60, r=30, t=82, b=50),
    )
    return fig


def build_pre_linear_coef_figure(
    reg_res: Dict[str, Any],
    mode: str = "preprocessed",
    sort_order: str = "desc",
    top_n: int = 25,
    theme: str = "light",
) -> go.Figure:
    """
    5단계 회귀 사전 탐색용 LinearRegression 독립 변수 회귀 계수(coef) 가로 막대 시각화.
    - mode="preprocessed": 현재 선택한 전처리 기준 실제 LinearRegression 계수(coef)
    - mode="standardized": 변수 단위·스케일 차이를 제거한 표준화 계수(Beta)
    - sort_order: "desc"(내림차순, + 큰 값 위) | "asc"(오름차순, - 큰 값 위) | "org"(원본 변수 순서) | "abs"(절댓값 크기순)
    - p-value > 0.05 비유의 변수는 반투명·점선 테두리 및 "(p>0.05)" 표기로 시각 구분합니다.
    """
    rows = list((reg_res or {}).get("coef_rows") or [])
    if not rows:
        return _empty_figure(
            "📈 사전 회귀 분석 (LinearRegression) 계수 시각화",
            "회귀 계수 결과가 없습니다. 버튼을 눌러 사전 회귀 모델링을 실행하세요.",
            theme=theme,
        )

    pal = get_theme_palette(theme)
    use_std = (str(mode or "preprocessed").lower().strip() == "standardized")
    val_key = "std_coef" if use_std else "coef"
    abs_key = "abs_std_coef" if use_std else "abs_coef"
    x_label = "표준화 회귀 계수 (Beta · 1σ 증가 시 Y의 σ 변화)" if use_std else "회귀 계수 (coef · 전처리 입력 1단위 증가 시 Y 변화)"

    order = str(sort_order or "desc").lower().strip()
    if order == "org":
        ranked = sorted(rows, key=lambda r: int(r.get("orig_idx", 0)))
        sort_lbl = "원본 순서(org)"
    elif order == "asc":
        ranked = sorted(rows, key=lambda r: float(r.get(val_key, 0.0)))
        sort_lbl = "오름차순"
    elif order == "abs":
        ranked = sorted(rows, key=lambda r: abs(float(r.get(abs_key, 0.0))), reverse=True)
        sort_lbl = "영향력 크기순(|값|)"
    else:
        order = "desc"
        ranked = sorted(rows, key=lambda r: float(r.get(val_key, 0.0)), reverse=True)
        sort_lbl = "내림차순"

    lim = int(top_n) if top_n is not None else 25
    if lim > 0 and len(ranked) > lim:
        ranked = ranked[:lim]
    # Plotly 가로 막대는 아래→위 순서이므로 1번 항목이 맨 위에 오도록 역순 배치
    disp = list(reversed(ranked))

    names = [str(r["feature"]) for r in disp]
    vals = [float(r.get(val_key, 0.0)) for r in disp]
    non_sig_flags = [bool(r.get("recommend_drop", False)) for r in disp]
    colors = [pal["primary"] if v >= 0 else pal["danger"] for v in vals]
    opacities = [0.42 if ns else 0.92 for ns in non_sig_flags]
    line_colors = [pal["accent"] if ns else c for ns, c in zip(non_sig_flags, colors)]
    line_widths = [1.8 if ns else 0.6 for ns in non_sig_flags]
    texts = [f"{v:+.4f} (p>0.05)" if ns else f"{v:+.4f}" for v, ns in zip(vals, non_sig_flags)]
    hover_custom = [
        [
            float(r.get("coef", 0.0)),
            float(r.get("std_coef", 0.0)),
            "-" if r.get("p_value") is None else f"{float(r['p_value']):.5f}",
            str(r.get("significance", "-")),
            str(r.get("recommendation", "-")),
        ]
        for r in disp
    ]

    fig = go.Figure(
        go.Bar(
            x=vals,
            y=names,
            orientation="h",
            marker=dict(
                color=colors,
                opacity=opacities,
                line=dict(color=line_colors, width=line_widths),
            ),
            text=texts,
            textposition="outside",
            cliponaxis=False,
            customdata=hover_custom,
            hovertemplate=(
                "<b>%{y}</b><br>"
                "전처리 기준 coef: <b>%{customdata[0]:+.4f}</b><br>"
                "표준화 계수(Beta): <b>%{customdata[1]:+.4f}</b><br>"
                "p-value: %{customdata[2]} (%{customdata[3]})<br>"
                "판정: <b>%{customdata[4]}</b><extra></extra>"
            ),
            name="회귀 계수",
        )
    )
    fig.add_vline(x=0.0, line_dash="dash", line_color=pal["muted_color"], line_width=1.4)

    n_total = len(rows)
    shown_note = f"{len(disp)}/{n_total}개" if len(disp) < n_total else f"전체 {n_total}개"
    tr_r2 = reg_res.get("train_r2")
    te_r2 = reg_res.get("test_r2")
    icpt = reg_res.get("intercept", 0.0)
    sub = (
        f"Train R²={tr_r2:.4f} · Test R²={te_r2:.4f} · 절편={icpt:+.4f}"
        if (tr_r2 is not None and te_r2 is not None)
        else f"절편={icpt:+.4f}"
    )
    height = max(360, min(860, 130 + len(disp) * 26))
    min_v = min(0.0, min(vals)) if vals else -1.0
    max_v = max(0.0, max(vals)) if vals else 1.0
    span = max(max_v - min_v, 1e-6)
    fig.update_xaxes(
        title_text=x_label,
        zeroline=False,
        range=[min_v - span * 0.24, max_v + span * 0.24],
    )
    fig.update_yaxes(title_text="독립 변수", automargin=True)
    fig = apply_chart_theme(
        fig,
        theme=theme,
        height=height,
        title_text=f"📈 사전 LinearRegression 회귀 계수 ({'표준화 Beta' if use_std else '전처리 coef'} · {sort_lbl} · {shown_note})<br><sup>{sub}</sup>",
    )
    fig.update_layout(showlegend=False, margin=dict(l=145, r=110, t=84, b=50))
    return fig


def build_sequence_actual_vs_pred_figure(
    y_true: Any,
    y_pred: Any,
    target_name: str = "결과값",
    dataset_label: str = "Train Data",
    model_label: str = "LinearRegression",
    theme: str = "light",
    height: int = 390,
    chart_style: str = "scatter",
    sort_by: str = "asc",
) -> go.Figure:
    """
    x축=정렬/원본 순서(1..N), y축=실제값 & 예측값 직관 비교 그래프.
    - chart_style: "scatter"(기본값, 산점도) | "line"(선 연결)
    - sort_by: "asc"(기본값, 실제값 오름차순) | "desc"(실제값 내림차순) | "org"(원본 순서)
      * 실제값 정렬 시 반드시 (실제값, 예측값, 원본 순번)을 한 쌍으로 묶어 함께 정렬합니다.
    5단계 사전 LinearRegression(Train/Test)과 8단계 최종 AI 평가(Test) 양쪽에서 공통 사용합니다.
    """
    yt = np.asarray(y_true if y_true is not None else [], dtype=float).ravel()
    yp = np.asarray(y_pred if y_pred is not None else [], dtype=float).ravel()
    n = min(len(yt), len(yp))
    if n == 0:
        return _empty_figure(
            f"📈 {dataset_label} 순서별 실제값 vs {model_label} 예측값 비교",
            "비교할 실제값·예측값 데이터가 없습니다.",
            theme=theme,
        )
    yt = yt[:n]
    yp = yp[:n]
    orig_seq = np.arange(1, n + 1, dtype=int)
    mask = np.isfinite(yt) & np.isfinite(yp)
    yt = yt[mask]
    yp = yp[mask]
    orig_seq = orig_seq[mask]
    n = len(yt)
    if n == 0:
        return _empty_figure(
            f"📈 {dataset_label} 순서별 실제값 vs {model_label} 예측값 비교",
            "유효한 수치 데이터가 없습니다.",
            theme=theme,
        )

    # 실제값 기준 정렬 (안정 정렬로 동일 값의 원본 순서 유지, 실제값·예측값·원본 순번 쌍 보존)
    sort_key = str(sort_by or "asc").lower().strip()
    if sort_key == "desc":
        order_idx = np.argsort(-yt, kind="mergesort")
        sort_lbl = "실제값 내림차순"
        x_title = f"실제값 내림차순 정렬 순번 (총 {n:,}건 · 높음 → 낮음)"
    elif sort_key == "org":
        order_idx = np.arange(n, dtype=int)
        sort_lbl = "원본 순서(org)"
        x_title = f"원본 데이터 순서 (Index · 총 {n:,}건)"
    else:
        sort_key = "asc"
        order_idx = np.argsort(yt, kind="mergesort")
        sort_lbl = "실제값 오름차순"
        x_title = f"실제값 오름차순 정렬 순번 (총 {n:,}건 · 낮음 → 높음)"

    yt = yt[order_idx]
    yp = yp[order_idx]
    orig_seq = orig_seq[order_idx]

    pal = get_theme_palette(theme)
    seq = np.arange(1, n + 1)
    errs = yt - yp
    rmse = float(np.sqrt(np.mean(errs ** 2)))
    mae = float(np.mean(np.abs(errs)))
    ss_res = float(np.sum(errs ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = (1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0

    use_line = (str(chart_style or "scatter").lower().strip() == "line")
    style_lbl = "선 연결" if use_line else "산점도"

    fig = go.Figure()
    if use_line:
        trace_mode = "lines+markers" if n <= 300 else "lines"
        mk_sz = 5 if n <= 120 else 3.5
        act_kwargs: Dict[str, Any] = dict(
            mode=trace_mode,
            line=dict(color=pal["primary"], width=2.0),
            marker=dict(size=mk_sz, color=pal["primary"]),
        )
        prd_kwargs: Dict[str, Any] = dict(
            mode=trace_mode,
            line=dict(color=pal["accent"], width=2.0, dash="dot" if n <= 200 else "solid"),
            marker=dict(size=mk_sz, symbol="diamond", color=pal["accent"]),
        )
    else:
        mk_sz = 7.0 if n <= 120 else (5.5 if n <= 400 else 4.2)
        outline_col = "rgba(15, 23, 42, 0.35)" if theme == "light" else "rgba(248, 250, 252, 0.45)"
        act_kwargs = dict(
            mode="markers",
            marker=dict(
                size=mk_sz,
                symbol="circle",
                color=pal["primary"],
                opacity=0.85,
                line=dict(width=0.6, color=outline_col),
            ),
        )
        prd_kwargs = dict(
            mode="markers",
            marker=dict(
                size=mk_sz,
                symbol="diamond",
                color=pal["accent"],
                opacity=0.85,
                line=dict(width=0.6, color=outline_col),
            ),
        )

    idx_hover = "원본 순서 #%{x}" if sort_key == "org" else "정렬 순번 #%{x} (원본 #%{customdata[2]:.0f})"

    fig.add_trace(
        go.Scatter(
            x=seq,
            y=yt,
            name="실제값 (Actual)",
            customdata=np.column_stack([yp, errs, orig_seq]),
            hovertemplate=(
                f"{idx_hover}<br>"
                f"실제 {target_name}: <b>%{{y:.4f}}</b><br>"
                f"예측 {target_name}: %{{customdata[0]:.4f}}<br>"
                "오차(실제-예측): %{customdata[1]:+.4f}<extra></extra>"
            ),
            **act_kwargs,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=seq,
            y=yp,
            name=f"예측값 ({model_label})",
            customdata=np.column_stack([yt, errs, orig_seq]),
            hovertemplate=(
                f"{idx_hover}<br>"
                f"예측 {target_name}: <b>%{{y:.4f}}</b><br>"
                f"실제 {target_name}: %{{customdata[0]:.4f}}<br>"
                "오차(실제-예측): %{customdata[1]:+.4f}<extra></extra>"
            ),
            **prd_kwargs,
        )
    )

    fig.update_xaxes(
        title_text=x_title,
        rangeslider=dict(visible=(n > 80), thickness=0.07),
    )
    fig.update_yaxes(title_text=f"{target_name} (실제값 · 예측값)")
    fig = apply_chart_theme(
        fig,
        theme=theme,
        height=height,
        title_text=f"📈 {dataset_label} 순서별 실제값 vs {model_label} 예측값 ({style_lbl} · {sort_lbl})<br><sup>R² = {r2:.4f} · RMSE = {rmse:.4f} · MAE = {mae:.4f} (총 {n:,}건)</sup>",
    )
    fig.update_layout(
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1.0),
        margin=dict(l=60, r=30, t=92, b=48),
    )
    return fig


def build_external_model_compare_figure(
    cmp_df: Optional[pd.DataFrame],
    problem_type: str = "regression",
    highlight_model: str = "",
    theme: str = "light",
    height: int = 390,
) -> go.Figure:
    """외부 Test 평가 페이지: 아티팩트 내부 후보 모델들의 외부 Test 성능 비교 가로 막대 그래프."""
    if cmp_df is None or cmp_df.empty or "모델명" not in cmp_df.columns:
        return _empty_figure("🏆 후보 모델별 외부 Test 성능 비교", "비교할 후보 모델 데이터가 없습니다.", theme=theme)

    pal = get_theme_palette(theme)
    # 대표 표시 지표 자동 선정 (회귀: R2 우선 없으면 평가 기준 점수 / 분류: F1_Score·ROC_AUC·Accuracy 우선)
    pref_cols = (
        ["R2", "RMSE", "평가 기준 점수"]
        if problem_type == "regression"
        else ["F1_Score", "F1_Macro", "ROC_AUC", "Accuracy", "평가 기준 점수"]
    )
    metric_col = next((c for c in pref_cols if c in cmp_df.columns), "평가 기준 점수")
    work = cmp_df.copy()
    work["_val"] = pd.to_numeric(work[metric_col], errors="coerce")
    work = work.dropna(subset=["_val"])
    if work.empty:
        return _empty_figure("🏆 후보 모델별 외부 Test 성능 비교", "유효한 성능 점수가 없습니다.", theme=theme)

    lower_better = str(metric_col).upper() in ("RMSE", "MAE", "MAPE(%)", "LOG_LOSS")
    work = work.sort_values(by="_val", ascending=lower_better).reset_index(drop=True)
    # Plotly 가로 막대는 아래→위이므로 1위가 맨 위에 오도록 역순 배치
    disp = work.iloc[::-1].reset_index(drop=True)

    names = [str(x) for x in disp["모델명"].tolist()]
    vals = [float(x) for x in disp["_val"].tolist()]
    hl_clean = str(highlight_model or "").strip()
    colors = []
    for idx_i, nm in enumerate(names):
        raw_nm = nm.replace("⭐ ", "").strip()
        if hl_clean and raw_nm == hl_clean:
            colors.append(pal["accent"])
        elif idx_i == len(names) - 1:
            colors.append(pal["primary"])
        else:
            colors.append(pal["secondary"])

    texts = [f"{v:.4f}" for v in vals]
    fig = go.Figure(
        go.Bar(
            x=vals,
            y=names,
            orientation="h",
            marker_color=colors,
            text=texts,
            textposition="outside",
            cliponaxis=False,
            name=metric_col,
        )
    )
    min_v = min(0.0, min(vals)) if vals else 0.0
    max_v = max(0.0, max(vals)) if vals else 1.0
    span = max(max_v - min_v, 1e-4)
    dir_note = "낮을수록 우수" if lower_better else "높을수록 우수"
    fig.update_xaxes(title_text=f"외부 Test {metric_col} ({dir_note})", range=[min_v - span * 0.08, max_v + span * 0.24])
    fig.update_yaxes(title_text="후보 모델", automargin=True)
    fig = apply_chart_theme(
        fig,
        theme=theme,
        height=max(height, min(580, 120 + len(names) * 34)),
        title_text=f"🏆 아티팩트 내부 후보 모델 외부 Test 성능 비교 ({metric_col})<br><sup>주황색 = 현재 선택 모델 · 파란색 = 외부 Test 1위</sup>",
    )
    fig.update_layout(showlegend=False, margin=dict(l=160, r=70, t=84, b=48))
    return fig
