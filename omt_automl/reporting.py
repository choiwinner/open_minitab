# -*- coding: utf-8 -*-
"""
AutoML × Minitab 통합 엔지니어링 보고서 및 한국어 자동 해설 모듈 (omt_automl.reporting)
- 외부 LLM 없이도 100% 작동하는 규칙 기반 한국어 통계/머신러닝 해설기 (Deterministic Korean Narrator)
- XSS 방어(html.escape) 및 안전한 Markdown → HTML 렌더링이 적용된 단일 파일 독립 실행형 HTML 보고서
- 수식 인젝션 및 제어문자가 정제된 경영진/품질회의 보고용 멀티 시트 Excel(.xlsx) 및 Markdown(.md)
"""

import html
import io
import math
import re
from datetime import datetime
from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.io as pio


_CTRL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_MD_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
_MD_CODE_RE = re.compile(r"`([^`]+)`")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")


def _split_sentences_md(line: str) -> str:
    """한 항목 안의 마침표 기준 문장들을 마크다운 강제 줄바꿈(줄 끝 공백 2칸 + 줄바꿈)으로 나눕니다."""
    return re.sub(r"(?<=[다요함음임됨%\)])\.\s+", ".  \n  ", line)


def _fmt_num(val: Any, fmt: str = ".4f", default: str = "-") -> str:
    """None/NaN/Inf 값을 안전하게 포맷팅하여 TypeError를 방지합니다."""
    if val is None:
        return default
    try:
        fv = float(val)
        if math.isnan(fv) or math.isinf(fv):
            return default
        return format(fv, fmt)
    except (TypeError, ValueError):
        return default


def _md_escape_cell(val: Any) -> str:
    """Markdown 표 셀 내 파이프(|) 및 줄바꿈을 안전하게 이스케이프합니다."""
    return str(val if val is not None else "-").replace("|", "\\|").replace("\n", " ")


def _sanitize_excel_cell(val: Any) -> Any:
    """Excel 수식 인젝션(=, +, -, @ 선행) 및 XML 불법 제어문자를 정제합니다."""
    if not isinstance(val, str):
        return val
    cleaned = _CTRL_CHARS_RE.sub("", val)
    if cleaned and cleaned[0] in ("=", "+", "-", "@"):
        return "'" + cleaned
    return cleaned


def _sanitize_excel_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [_sanitize_excel_cell(str(c)) for c in out.columns]
    for col in out.columns:
        if out[col].dtype == object:
            out[col] = out[col].map(_sanitize_excel_cell)
    return out


def _markdown_to_safe_html(md_text: str) -> str:
    """
    모든 사용자/데이터 입력을 html.escape()로 무력화한 뒤,
    제한된 마크다운(제목 ###, 리스트 -, 굵게 **, 인라인 코드 `, 상대 링크 평문화)만 HTML로 변환합니다.
    """
    if not md_text:
        return ""

    def _inline_fmt(raw_line: str) -> str:
        # 독립 실행형 HTML에서 깨지는 내부 상대 링크(/doe-design 등)는 굵은 텍스트로 변환
        esc = html.escape(raw_line, quote=True)
        esc = _MD_LINK_RE.sub(lambda m: f"<b>{m.group(1)}</b>", esc)
        esc = _MD_CODE_RE.sub(lambda m: f"<code>{m.group(1)}</code>", esc)
        esc = _MD_BOLD_RE.sub(lambda m: f"<b>{m.group(1)}</b>", esc)
        return esc

    html_parts: List[str] = []
    in_ul = False
    for raw_ln in str(md_text).splitlines():
        ln = raw_ln.rstrip()
        stripped = ln.strip()
        if not stripped:
            if in_ul:
                html_parts.append("</ul>")
                in_ul = False
            continue
        if stripped == "---":
            if in_ul:
                html_parts.append("</ul>")
                in_ul = False
            html_parts.append("<hr/>")
            continue
        if stripped.startswith("### "):
            if in_ul:
                html_parts.append("</ul>")
                in_ul = False
            html_parts.append(f"<h3>{_inline_fmt(stripped[4:])}</h3>")
            continue
        if stripped.startswith("## "):
            if in_ul:
                html_parts.append("</ul>")
                in_ul = False
            html_parts.append(f"<h2>{_inline_fmt(stripped[3:])}</h2>")
            continue
        if stripped.startswith("- "):
            if not in_ul:
                html_parts.append("<ul>")
                in_ul = True
            html_parts.append(f"<li>{_inline_fmt(stripped[2:])}</li>")
            continue
        if stripped.startswith("> "):
            if in_ul:
                html_parts.append("</ul>")
                in_ul = False
            html_parts.append(f"<blockquote style='margin:6px 0;padding:6px 12px;border-left:3px solid #94a3b8;'>{_inline_fmt(stripped[2:])}</blockquote>")
            continue
        if in_ul:
            # 이전 리스트 항목의 연속 줄
            html_parts.append(f"<div style='margin-left:18px;margin-bottom:4px;'>{_inline_fmt(stripped)}</div>")
        else:
            html_parts.append(f"<p style='margin:4px 0;'>{_inline_fmt(stripped)}</p>")

    if in_ul:
        html_parts.append("</ul>")
    return "\n".join(html_parts)


def generate_korean_narrative(
    diagnosis: Dict[str, Any],
    summary: Dict[str, Any],
    opt_result: Optional[Dict[str, Any]] = None,
) -> Dict[str, str]:
    """
    사전 통계 진단 결과와 AutoML 학습 요약을 결합하여
    현장 엔지니어와 관리자가 즉시 이해할 수 있는 4단 한국어 해설을 생성합니다.
    """
    target_col = summary.get("target") or diagnosis.get("target_col", "타깃")
    ptype = summary.get("problem_type") or diagnosis.get("problem_type", "regression")
    ptype_kr = {
        "regression": "연속형 수치 예측 (회귀)",
        "binary": "이진 분류 (둘 중 하나 판정)",
        "multiclass": "다중 분류 (여러 종류 중 판정)",
    }.get(ptype, ptype)

    # 1. 데이터 품질 및 통계 진단 요약
    health = diagnosis.get("health_score", 100)
    deductions = diagnosis.get("health_deductions", [])
    n_rows = diagnosis.get("n_rows", summary.get("n_train", 0) + summary.get("n_test", 0))
    tier = diagnosis.get("tier", "")

    diag_lines = [
        f"- 분석 대상 데이터는 총 **{int(n_rows):,}행** 규모({tier})입니다.",
        f"- 예측 목표는 **'{target_col}'** ({ptype_kr})입니다.",
        f"- 데이터 건강도 점수는 **{health}점 / 100점**입니다.",
    ]
    if deductions:
        diag_lines.append("- 주요 주의사항: " + " / ".join(deductions) + ".")
    else:
        diag_lines.append("- 빈칸(결측치), 튀는 값(이상점), 시간 흐름 변화(드리프트) 측면에서 양호한 품질입니다.")

    t_diag = diagnosis.get("target_diagnosis", {})
    if ptype == "regression":
        cap = t_diag.get("capability", {})
        if cap.get("cpk") is not None:
            cpk_v = float(cap["cpk"])
            ppm_v = float(cap.get("ppm_expected", cap.get("ppm_total", 0.0)) or 0.0)
            grade = "우수(≥1.33)" if cpk_v >= 1.33 else ("보통(1.0~1.33)" if cpk_v >= 1.0 else "부족(<1.0, 공정 개선 시급)")
            diag_lines.append(
                f"- 현재 데이터의 기초 공정능력 지수는 **Cpk = {cpk_v:.3f}** ({grade}, 예상 규격 이탈 {ppm_v:,.0f} PPM)입니다."
            )

    # 2. AutoML 챔피언 모델 및 성능 요약
    best_model = summary.get("best_model", "-")
    lb = summary.get("leaderboard", [])
    test_metrics = summary.get("test_metrics", {})
    dev_info = summary.get("device_status", {})

    model_lines = [
        f"- 총 **{len(lb)}종**의 모델을 교차검증한 결과, 최종 모델로 **{best_model}**이(가) 선택되었습니다.",
        f"- 데이터 분할은 '{summary.get('split_description', 'Train / Test 분할')}' 방식으로 진행했습니다.",
        f"- 연산 장치는 **{str(dev_info.get('effective_mode', 'cpu')).upper()}** 모드로 실행되었습니다.",
    ]
    if dev_info.get("fallback_triggered"):
        model_lines.append(
            f"- (참고) GPU 요청 시 '{dev_info.get('fallback_reason')}' 사유가 감지되어 중단 없이 CPU 모드로 자동 전환되었습니다."
        )

    for k, m_obj in test_metrics.items():
        if isinstance(m_obj, dict) and "value" in m_obj:
            model_lines.append(
                f"- Test Data 성적 **{k} = {_fmt_num(m_obj.get('value'))}** "
                f"(95% 신뢰구간: {_fmt_num(m_obj.get('ci_low'))} ~ {_fmt_num(m_obj.get('ci_high'))})."
            )

    tost = summary.get("model_equivalence_tost", {})
    if tost:
        if tost.get("is_equivalent"):
            model_lines.append(
                f"- **속도·정확도 동등성 비교**: 최고 모델({tost.get('best_model')})과 가장 빠른 단일 모델({tost.get('fast_model')})의 오차 차이가 통계적으로 동등합니다 (p={_fmt_num(tost.get('p_tost'))})."
            )
            model_lines.append(
                f"- 실시간 현장 적용 시 추론 속도가 **{tost.get('speedup_ratio')}배 빠른 {tost.get('fast_model')}** 사용을 권장합니다."
            )
        else:
            model_lines.append(
                f"- **속도·정확도 동등성 비교**: 앙상블 모델({tost.get('best_model')})이 단일 고속 모델({tost.get('fast_model')})보다 통계적으로 더 높은 정확도를 보입니다 (평균 오차 차이={_fmt_num(tost.get('mean_diff'), '+.4f')})."
            )

    # 3. 핵심 영향 인자(XAI) 해석
    fi_list = summary.get("feature_importance", [])
    sig_fi = [f for f in fi_list if f.get("is_significant")]
    top3 = fi_list[:3]
    fi_lines = []
    if top3:
        top_names = ", ".join([
            f"**{r.get('feature')}** (중요도={_fmt_num(r.get('importance'))}, p={_fmt_num(r.get('p_value'), '.3f')})"
            for r in top3
        ])
        fi_lines.append(f"- '{target_col}' 예측에 가장 큰 영향을 준 핵심 요인 Top 3: {top_names}.")
        fi_lines.append(f"- 전체 {len(fi_list)}개 입력 항목 중 통계적으로 유의미한(q < 0.05 또는 p < 0.05) 요인은 총 **{len(sig_fi)}개**입니다.")
    else:
        fi_lines.append("- 산출된 변수 중요도 정보가 없습니다.")

    # 4. 공정 최적화 및 후속 실험계획법(DOE) 제안
    action_lines = []
    if opt_result:
        action_lines.append(
            f"- **공정 역설계**: 기존 중앙값 조건 예측치({opt_result.get('baseline_prediction')}) 대비 최적 조건 적용 시 예측치가 **{opt_result.get('best_prediction')}**(으)로 개선됩니다."
        )
        p_cap = opt_result.get("predicted_capability", {})
        if p_cap.get("cpk") is not None:
            p_ppm = float(p_cap.get("ppm_expected", p_cap.get("ppm_total", 0.0)) or 0.0)
            action_lines.append(
                f"- 최적 조건 적용 시 예상 공정능력은 **Cpk = {_fmt_num(p_cap.get('cpk'), '.2f')}** (예상 이탈 {p_ppm:,.1f} PPM)입니다."
            )
    post_recs = summary.get("post_recommendations", [])
    for pr in post_recs[:2]:
        detail_txt = pr.get("detail") or pr.get("action_summary", "")
        action_lines.append(_split_sentences_md(f"- **후속 제안 ({pr.get('title')})**: {detail_txt}"))

    if top3:
        doe_names = ", ".join([str(r.get("feature", "")) for r in top3])
        action_lines.append(
            _split_sentences_md(
                f"- **실험계획법(DOE) 연계 권장**: 도출된 핵심 요인({doe_names})을 [DOE 설계 마법사](/doe-design)로 전달해 확인 실험을 수행하면 인과관계를 확정할 수 있습니다."
            )
        )

    sec_diag = "\n".join(diag_lines)
    sec_model = "\n".join(model_lines)
    sec_fi = "\n".join(fi_lines)
    sec_act = "\n".join(action_lines)

    full_md = (
        "### 1. 데이터 품질 및 사전 진단\n\n"
        + sec_diag
        + "\n\n### 2. 모델 학습 및 Test Data 검증 성적\n\n"
        + sec_model
        + "\n\n### 3. 핵심 영향 요인 분석\n\n"
        + sec_fi
        + "\n\n### 4. 활용 및 후속 조치 제안\n\n"
        + sec_act
    )

    return {
        "diagnosis_section": sec_diag,
        "model_section": sec_model,
        "feature_section": sec_fi,
        "action_section": sec_act,
        "full_markdown": full_md,
    }


def build_markdown_summary(
    diagnosis: Dict[str, Any],
    summary: Dict[str, Any],
    narrative: Optional[Dict[str, str]] = None,
    llm_commentary: Optional[str] = None,
) -> str:
    """전체 분석 결과를 Markdown 보고서 문자열로 생성합니다."""
    if narrative is None:
        narrative = generate_korean_narrative(diagnosis, summary)

    prep = summary.get("preprocessing") or {}
    prep_txt = (
        f"수치 `{prep.get('numeric_scaler_resolved', '-')}` (대치: `{prep.get('numeric_imputer', 'median')}`) · "
        f"범주 `{prep.get('categorical_encoder_resolved', '-')}` · 변환 차원 `{prep.get('output_dim', '-')}`"
        if prep
        else "-"
    )

    dom_ctx = summary.get("domain_context") or {}
    ds_desc = str(dom_ctx.get("dataset_description") or "").strip()
    fe_info = summary.get("feature_engineering") or {}
    fe_feats = fe_info.get("features") or []

    lines = [
        "# 📊 Open Minitab × AutoML 통합 분석 보고서",
        f"- **실험명**: {summary.get('exp_name', '-')}",
        f"- **실험 ID**: {summary.get('exp_id', '-')}",
        f"- **작성자 / 일시**: {summary.get('owner', '엔지니어')} / {summary.get('created_at', datetime.now().strftime('%Y-%m-%d %H:%M:%S'))}",
        f"- **타깃 변수 / 문제 유형**: `{summary.get('target', '-')}` ({summary.get('problem_type', '-')})",
        f"- **데이터 분할**: {summary.get('split_description', '-')}",
        f"- **전처리 파이프라인 (Fold 내부 적용)**: {prep_txt}",
        f"- **챔피언 모델**: **{summary.get('best_model', '-')}** (평가 지표: `{summary.get('eval_metric', '-')}`)",
    ]
    if ds_desc:
        lines.append(f"- **데이터/도메인 설명**: {ds_desc}")
    if fe_feats:
        lines.extend([
            "",
            f"## 🧪 채택된 파생 변수 (피처 엔지니어링 · {len(fe_feats)}개)",
            "| 파생 변수명 | 수식 | 생성 근거 | CV 개선폭(Δ) |",
            "| :--- | :--- | :--- | :---: |",
        ])
        for sp in fe_feats:
            d_v = f"{float(sp['cv_delta']):+.4f}" if sp.get("cv_delta") is not None else "-"
            lines.append(
                f"| {_md_escape_cell(sp.get('name'))} | `{_md_escape_cell(sp.get('formula', sp.get('op')))}` "
                f"| {_md_escape_cell(sp.get('rationale', '-'))} | {d_v} |"
            )
    lines.extend([
        "",
        narrative.get("full_markdown", ""),
        "",
        "---",
        "## 🏆 모델 리더보드 (Top Models)",
        "| 순위 | 모델명 | 스태킹 레벨 | 검증 점수 (CV) | 테스트 점수 (Holdout) | 학습 시간(초) | 추론 지연(ms/1k행) |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: |",
    ])
    for idx, r in enumerate(summary.get("leaderboard", []), start=1):
        lines.append(
            f"| {idx} | {_md_escape_cell(r.get('model'))} | L{r.get('stack_level', 1)} "
            f"| {_fmt_num(r.get('score_val'))} | {_fmt_num(r.get('score_test'))} "
            f"| {_fmt_num(r.get('fit_time_sec'), '.2f')}s | {_fmt_num(r.get('pred_time_ms_per_1k'), '.2f')}ms |"
        )

    lines.extend([
        "",
        "## 🔍 핵심 입력 변수 중요도 (Permutation Importance Top 10)",
        "| 순위 | 공정 인자명 | 순열 중요도 | 표준오차 | p-value | 통계적 유의성 |",
        "| :---: | :--- | :---: | :---: | :---: | :---: |",
    ])
    for idx, r in enumerate(summary.get("feature_importance", [])[:10], start=1):
        sig_str = "✅ 유의함" if r.get("is_significant") else "변동 미미"
        lines.append(
            f"| {idx} | {_md_escape_cell(r.get('feature'))} | {_fmt_num(r.get('importance'), '.5f')} "
            f"| {_fmt_num(r.get('stddev'), '.5f')} | {_fmt_num(r.get('p_value'))} | {sig_str} |"
        )

    if llm_commentary:
        lines.extend([
            "",
            "---",
            "## 🤖 AI 엔지니어링 심층 자문 코멘트",
            llm_commentary,
        ])

    return "\n".join(lines)


def build_standalone_html_report(
    diagnosis: Dict[str, Any],
    summary: Dict[str, Any],
    figures_dict: Dict[str, Any],
    narrative: Optional[Dict[str, str]] = None,
    llm_commentary: Optional[str] = None,
) -> str:
    """
    사내 폐쇄망에서도 단일 HTML 파일로 공유·인쇄가 가능하며 XSS가 차단된 보고서를 생성합니다.
    """
    if narrative is None:
        narrative = generate_korean_narrative(diagnosis, summary)

    chart_blocks: List[str] = []
    first_chart = True
    for title, fig in (figures_dict or {}).items():
        if fig is None:
            continue
        fig_html = pio.to_html(
            fig,
            full_html=False,
            include_plotlyjs=("inline" if first_chart else False),
            config={"responsive": True, "displaylogo": False},
        )
        first_chart = False
        safe_title = html.escape(str(title), quote=True)
        chart_blocks.append(f"<div class='card'><h3>{safe_title}</h3>{fig_html}</div>")

    lb_rows_html = ""
    for idx, r in enumerate(summary.get("leaderboard", []), start=1):
        safe_model = html.escape(str(r.get("model", "-")), quote=True)
        lb_rows_html += (
            f"<tr><td>{idx}</td><td><b>{safe_model}</b></td><td>L{int(r.get('stack_level', 1))}</td>"
            f"<td>{_fmt_num(r.get('score_val'))}</td><td>{_fmt_num(r.get('score_test'))}</td>"
            f"<td>{_fmt_num(r.get('fit_time_sec'), '.2f')}s</td><td>{_fmt_num(r.get('pred_time_ms_per_1k'), '.2f')}ms</td></tr>"
        )

    fi_rows_html = ""
    for idx, r in enumerate(summary.get("feature_importance", [])[:12], start=1):
        safe_feat = html.escape(str(r.get("feature", "-")), quote=True)
        badge = "<span style='color:#059669;font-weight:700;'>유의함 (p&lt;0.05)</span>" if r.get("is_significant") else "<span style='color:#64748b;'>미미</span>"
        fi_rows_html += (
            f"<tr><td>{idx}</td><td><b>{safe_feat}</b></td><td>{_fmt_num(r.get('importance'), '.5f')}</td>"
            f"<td>{_fmt_num(r.get('stddev'), '.5f')}</td><td>{_fmt_num(r.get('p_value'))}</td><td>{badge}</td></tr>"
        )

    llm_block = ""
    if llm_commentary:
        llm_html = _markdown_to_safe_html(llm_commentary)
        llm_block = f"""
        <div class="card" style="border-left: 5px solid #7c3aed; background:#f5f3ff;">
            <h2>🤖 AI 엔지니어링 심층 자문 코멘트</h2>
            <div style="line-height:1.7;">{llm_html}</div>
        </div>
        """

    safe_exp_name = html.escape(str(summary.get("exp_name", "-")), quote=True)
    safe_target = html.escape(str(summary.get("target", "-")), quote=True)
    safe_ptype = html.escape(str(summary.get("problem_type", "-")), quote=True)
    safe_best = html.escape(str(summary.get("best_model", "-")), quote=True)
    safe_created = html.escape(str(summary.get("created_at", "-")), quote=True)
    safe_owner = html.escape(str(summary.get("owner", "엔지니어")), quote=True)
    narrative_html = _markdown_to_safe_html(narrative.get("full_markdown", ""))

    html_str = f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8"/>
<title>Open Minitab × AutoML 분석 보고서 - {safe_exp_name}</title>
<style>
  body {{ font-family: 'Pretendard', 'Malgun Gothic', sans-serif; background:#f8fafc; color:#0f172a; margin:0; padding:28px; }}
  .container {{ max-width: 1180px; margin: 0 auto; }}
  .header {{ background: linear-gradient(135deg, #1e3a8a, #2563eb); color:#fff; padding:24px 28px; border-radius:12px; margin-bottom:20px; }}
  .header h1 {{ margin:0 0 8px 0; font-size:24px; }}
  .meta-grid {{ display:grid; grid-template-columns: repeat(4, 1fr); gap:12px; margin-top:14px; font-size:13px; }}
  .meta-box {{ background:rgba(255,255,255,0.14); padding:10px 12px; border-radius:8px; }}
  .card {{ background:#ffffff; border:1px solid #e2e8f0; border-radius:12px; padding:22px; margin-bottom:20px; box-shadow:0 2px 6px rgba(15,23,42,0.04); }}
  h2 {{ color:#1e293b; font-size:18px; margin-top:0; border-bottom:2px solid #e2e8f0; padding-bottom:8px; }}
  h3 {{ color:#334155; font-size:15px; margin-top:10px; margin-bottom:6px; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; margin-top:10px; }}
  th, td {{ border:1px solid #cbd5e1; padding:8px 10px; text-align:center; }}
  th {{ background:#f1f5f9; color:#0f172a; font-weight:700; }}
  .narrative-box {{ line-height:1.75; font-size:14px; background:#f8fafc; padding:16px 20px; border-radius:8px; border-left:4px solid #2563eb; }}
  .narrative-box ul {{ margin:4px 0 10px 0; padding-left:20px; }}
  .narrative-box li {{ margin-bottom:4px; }}
  code {{ background:#e2e8f0; padding:1px 5px; border-radius:4px; font-size:12.5px; }}
  @media print {{ body {{ background:#fff; padding:0; }} .card {{ break-inside: avoid; }} }}
</style>
</head>
<body>
<div class="container">
  <div class="header">
    <h1>📊 Open Minitab × AutoML 통합 엔지니어링 분석 보고서</h1>
    <div>사내 폐쇄망 호환 자동 머신러닝 및 Minitab 통계 검정 통합 리포트</div>
    <div class="meta-grid">
      <div class="meta-box"><b>실험명</b><br/>{safe_exp_name}</div>
      <div class="meta-box"><b>예측 타깃 / 유형</b><br/>{safe_target} ({safe_ptype})</div>
      <div class="meta-box"><b>챔피언 모델</b><br/>{safe_best}</div>
      <div class="meta-box"><b>생성 일시 / 작성자</b><br/>{safe_created} ({safe_owner})</div>
    </div>
  </div>

  <div class="card">
    <h2>💡 핵심 엔지니어링 요약 해설 (Executive Summary)</h2>
    <div class="narrative-box">{narrative_html}</div>
  </div>

  {llm_block}

  <div class="card">
    <h2>🏆 AutoML 모델 리더보드 및 성능 비교</h2>
    <table>
      <thead>
        <tr><th>순위</th><th>모델명</th><th>스태킹</th><th>교차검증(CV) 점수</th><th>홀드아웃 Test 점수</th><th>학습 시간</th><th>1,000건 추론 시간</th></tr>
      </thead>
      <tbody>{lb_rows_html}</tbody>
    </table>
  </div>

  <div class="card">
    <h2>🔍 순열 변수 중요도 및 통계적 유의성 (Permutation Importance)</h2>
    <table>
      <thead>
        <tr><th>순위</th><th>입력 공정 인자</th><th>중요도(Importance)</th><th>표준오차</th><th>p-value</th><th>통계적 판정</th></tr>
      </thead>
      <tbody>{fi_rows_html}</tbody>
    </table>
  </div>

  {"".join(chart_blocks)}
</div>
</body>
</html>"""
    return html_str


def build_excel_report_bytes(
    diagnosis: Dict[str, Any],
    summary: Dict[str, Any],
    opt_result: Optional[Dict[str, Any]] = None,
) -> bytes:
    """
    실험 요약, 모델 리더보드, 변수 중요도 및 사전 스크리닝, 최적 공정 레시피를
    수식 인젝션 방어가 적용된 다중 시트 Excel(.xlsx) 바이트 스트림으로 반환합니다.
    """
    bio = io.BytesIO()
    with pd.ExcelWriter(bio, engine="openpyxl") as writer:
        overview_rows = [
            {"항목": "실험 ID", "값": summary.get("exp_id", "-")},
            {"항목": "실험명", "값": summary.get("exp_name", "-")},
            {"항목": "작성자", "값": summary.get("owner", "-")},
            {"항목": "생성 일시", "값": summary.get("created_at", "-")},
            {"항목": "예측 타깃", "값": summary.get("target", "-")},
            {"항목": "문제 유형", "값": summary.get("problem_type", "-")},
            {"항목": "평가 지표", "값": summary.get("eval_metric", "-")},
            {"항목": "챔피언 모델", "값": summary.get("best_model", "-")},
            {"항목": "데이터 건강도 점수", "값": diagnosis.get("health_score", 100)},
            {"항목": "학습 샘플 수 / 테스트 샘플 수", "값": f"{summary.get('n_train', 0)} / {summary.get('n_test', 0)}"},
            {"항목": "총 학습 소요 시간(초)", "값": summary.get("elapsed_sec", 0.0)},
        ]
        for m_name, m_obj in summary.get("test_metrics", {}).items():
            if isinstance(m_obj, dict) and "value" in m_obj:
                overview_rows.append({
                    "항목": f"Test {m_name} (95% CI)",
                    "값": f"{_fmt_num(m_obj.get('value'))} ({_fmt_num(m_obj.get('ci_low'))} ~ {_fmt_num(m_obj.get('ci_high'))})",
                })
        _sanitize_excel_df(pd.DataFrame(overview_rows)).to_excel(writer, sheet_name="1_실험요약", index=False)

        lb_df = pd.DataFrame(summary.get("leaderboard", []))
        if not lb_df.empty:
            _sanitize_excel_df(lb_df).to_excel(writer, sheet_name="2_모델리더보드", index=False)

        fi_df = pd.DataFrame(summary.get("feature_importance", []))
        if not fi_df.empty:
            _sanitize_excel_df(fi_df).to_excel(writer, sheet_name="3_변수중요도", index=False)

        scr_df = pd.DataFrame(diagnosis.get("feature_screening", []))
        if not scr_df.empty:
            _sanitize_excel_df(scr_df).to_excel(writer, sheet_name="4_통계스크리닝", index=False)

        if opt_result and opt_result.get("top_candidates"):
            cand_rows = []
            for c in opt_result["top_candidates"]:
                r_dict = {
                    "순위": c.get("rank"),
                    "예측_반응값": c.get("predicted_response"),
                    "불확실성_표준편차": c.get("uncertainty_std"),
                }
                r_dict.update(c.get("conditions", {}))
                cand_rows.append(r_dict)
            _sanitize_excel_df(pd.DataFrame(cand_rows)).to_excel(writer, sheet_name="5_최적공정레시피", index=False)

    return bio.getvalue()
