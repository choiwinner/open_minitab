# -*- coding: utf-8 -*-
"""
Open Minitab 공통 UI · 보안 리포트 · 다크모드 차트 · 데이터 파서 유틸리티 (omt_ui.common)
- 1) XSS 방어가 적용된 안전한 component_to_html()
- 2) 100% 폐쇄망 호환(include_plotlyjs=True) 독립 실행형 HTML 보고서 빌더
- 3) 멀티유저 격리(TemporaryDirectory + uuid4) 및 lazy import 기반 Html2Image 래퍼
- 4) 통계/품질/DOE 전 페이지 공용 Plotly 라이트/다크 테마 적용기
- 5) 엑셀 복사·붙여넣기(헤더 자동 스킵, 천단위 쉼표 제거) 공통 숫자 파서
"""

import html
import os
import re
import tempfile
import uuid
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import plotly.graph_objects as go


# ---------------------------------------------------------------------
# 1. XSS 방어 적용 Dash 컴포넌트 → 안전 HTML 직렬화
# ---------------------------------------------------------------------
_SAFE_TAGS = {
    "div", "span", "p", "h1", "h2", "h3", "h4", "h5", "h6",
    "table", "thead", "tbody", "tfoot", "tr", "th", "td",
    "ul", "ol", "li", "b", "strong", "i", "em", "u", "small",
    "br", "hr", "pre", "code", "details", "summary", "blockquote",
}

_SAFE_STYLE_KEY_RE = re.compile(r"^[a-zA-Z0-9\-]+$")
_DANGEROUS_STYLE_VAL_RE = re.compile(r"(expression\s*\(|javascript:|vbscript:|url\s*\(|@import|behavior\s*:)", re.I)


def _camel_to_kebab(name: str) -> str:
    return re.sub(r"([A-Z])", lambda m: "-" + m.group(1).lower(), str(name))


def _sanitize_style(style_dict: Any) -> str:
    if not isinstance(style_dict, dict):
        return ""
    parts: List[str] = []
    for k, v in style_dict.items():
        css_k = _camel_to_kebab(k).strip()
        if not _SAFE_STYLE_KEY_RE.match(css_k):
            continue
        css_v = str(v).strip()
        if not css_v or _DANGEROUS_STYLE_VAL_RE.search(css_v):
            continue
        # 따옴표 및 세미콜론 탈출 방지
        css_v = css_v.replace('"', "").replace(";", "").replace("<", "").replace(">", "")
        parts.append(f"{css_k}:{css_v}")
    return ";".join(parts)


def component_to_html(comp: Any) -> str:
    """Dash html 컴포넌트 객체 또는 직렬화된 JSON dict 트리를 XSS 방지 이스케이프 HTML로 변환합니다."""
    if comp is None or isinstance(comp, bool):
        return ""
    if isinstance(comp, (int, float, np.number)):
        return html.escape(str(comp), quote=True)
    if isinstance(comp, str):
        return html.escape(comp, quote=True)
    if isinstance(comp, (list, tuple)):
        return "".join(component_to_html(c) for c in comp)

    if isinstance(comp, dict):
        tag = comp.get("type")
        props = comp.get("props") if isinstance(comp.get("props"), dict) else {}
        if not isinstance(tag, str):
            return html.escape(str(comp), quote=True)
        style_val = props.get("style")
        class_name = props.get("className")
        col_span = props.get("colSpan")
        row_span = props.get("rowSpan")
        children = props.get("children")
    else:
        tag = getattr(comp, "_type", None)
        if not isinstance(tag, str):
            return html.escape(str(comp), quote=True)
        style_val = getattr(comp, "style", None)
        class_name = getattr(comp, "className", None)
        col_span = getattr(comp, "colSpan", None)
        row_span = getattr(comp, "rowSpan", None)
        children = getattr(comp, "children", None)

    tag_low = tag.lower()
    if tag_low == "markdown":
        ch = children
        if isinstance(ch, list):
            ch = "\n".join(str(x) for x in ch)
        return f"<div style='white-space:pre-wrap;'>{html.escape(str(ch or ''), quote=True)}</div>"

    if tag_low not in _SAFE_TAGS:
        tag_low = "div"

    attrs: List[str] = []
    if isinstance(style_val, dict):
        css_str = _sanitize_style(style_val)
        if css_str:
            attrs.append(f'style="{html.escape(css_str, quote=True)}"')

    if isinstance(class_name, str) and class_name.strip():
        clean_cls = re.sub(r"[^a-zA-Z0-9_\-\s]", "", class_name)
        if clean_cls.strip():
            attrs.append(f'class="{html.escape(clean_cls.strip(), quote=True)}"')

    if isinstance(col_span, int) and col_span > 0:
        attrs.append(f'colspan="{col_span}"')
    if isinstance(row_span, int) and row_span > 0:
        attrs.append(f'rowspan="{row_span}"')

    attr_str = (" " + " ".join(attrs)) if attrs else ""
    if tag_low in ("br", "hr"):
        return f"<{tag_low}{attr_str}/>"

    inner = component_to_html(children)
    return f"<{tag_low}{attr_str}>{inner}</{tag_low}>"


# ---------------------------------------------------------------------
# 2. 폐쇄망 100% 오프라인 HTML 리포트 빌더 & 안전한 PNG 캡처 래퍼
# ---------------------------------------------------------------------
_REPORT_CSS = """
body {
  font-family: 'Malgun Gothic', 'Pretendard', 'Noto Sans KR', sans-serif;
  background-color: #ffffff;
  color: #0f172a;
  margin: 0;
  padding: 24px 32px;
  line-height: 1.6;
}
.report-wrap { max-width: 1120px; margin: 0 auto; }
h1, h2, h3, h4 { color: #0f172a; }
table { border-collapse: collapse; width: 100%; margin: 12px 0; font-size: 13px; }
th, td { border: 1px solid #cbd5e1; padding: 7px 10px; text-align: left; }
thead th { background-color: #f1f5f9; font-weight: 700; }
.chart-section { margin-top: 22px; }
"""


def build_offline_html_report(
    title: str,
    stats_html: str,
    fig: Optional[go.Figure] = None,
    extra_html: str = "",
) -> str:
    """외부 CDN 없이 사내 폐쇄망에서도 완벽히 열리는 독립 실행형 HTML 보고서를 생성합니다."""
    safe_title = html.escape(str(title or "Open Minitab 분석 보고서"), quote=True)
    chart_block = ""
    if fig is not None:
        try:
            chart_html = fig.to_html(full_html=False, include_plotlyjs=True)
            chart_block = f'<div class="chart-section">{chart_html}</div>'
        except Exception:
            chart_block = ""

    return f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8"/>
<title>{safe_title}</title>
<style>{_REPORT_CSS}</style>
</head>
<body>
<div class="report-wrap">
  <h2>{safe_title}</h2>
  <div class="stats-section">{stats_html}</div>
  {extra_html}
  {chart_block}
</div>
</body>
</html>"""


def render_html_to_png_bytes(
    html_body: str,
    width: int = 900,
    height: int = 1200,
) -> Tuple[Optional[bytes], str]:
    """
    Html2Image를 lazy import + 격리된 임시 디렉토리 + 고유 파일명으로 안전하게 실행합니다.
    (멀티유저 CWD 충돌·Race Condition 방지 및 미설치 환경 graceful fallback)
    """
    try:
        from html2image import Html2Image  # lazy import
    except ImportError:
        return None, "html2image 패키지가 설치되어 있지 않습니다."

    full_html = f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8"/>
<style>{_REPORT_CSS}</style>
</head>
<body style="padding:20px; width:{max(400, int(width) - 40)}px;">
{html_body}
</body>
</html>"""

    try:
        with tempfile.TemporaryDirectory(prefix="omt_hti_") as tmp_dir:
            fname = f"report_{uuid.uuid4().hex}.png"
            hti = Html2Image(output_path=tmp_dir)
            hti.screenshot(html_str=full_html, save_as=fname, size=(int(width), int(height)))
            out_path = os.path.join(tmp_dir, fname)
            if not os.path.exists(out_path):
                return None, "PNG 이미지 파일 생성에 실패했습니다."
            with open(out_path, "rb") as f:
                return f.read(), ""
    except Exception as e:
        return None, f"PNG 변환 오류 ({type(e).__name__}): {e}"


# ---------------------------------------------------------------------
# 3. 전 페이지 공용 Plotly 라이트/다크 테마 적용기
# ---------------------------------------------------------------------
def apply_plotly_theme(fig: go.Figure, theme: Optional[str] = "light") -> go.Figure:
    """통계/품질/DOE 페이지의 Plotly Figure에 라이트/다크 테마를 일관되게 적용합니다."""
    if fig is None:
        return fig
    is_dark = str(theme or "light").lower() == "dark"
    if is_dark:
        paper_bg = "#111827"
        plot_bg = "#1f2937"
        font_color = "#f3f4f6"
        grid_color = "#374151"
        zero_color = "#4b5563"
        tmpl = "plotly_dark"
    else:
        paper_bg = "#ffffff"
        plot_bg = "#f8fafc"
        font_color = "#0f172a"
        grid_color = "#e2e8f0"
        zero_color = "#cbd5e1"
        tmpl = "plotly_white"

    fig.update_layout(
        template=tmpl,
        paper_bgcolor=paper_bg,
        plot_bgcolor=plot_bg,
        font=dict(color=font_color),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=font_color)),
    )
    fig.update_xaxes(
        gridcolor=grid_color,
        zerolinecolor=zero_color,
        tickfont=dict(color=font_color),
        title_font=dict(color=font_color),
    )
    fig.update_yaxes(
        gridcolor=grid_color,
        zerolinecolor=zero_color,
        tickfont=dict(color=font_color),
        title_font=dict(color=font_color),
    )
    if fig.layout.title and fig.layout.title.text:
        fig.update_layout(title_font=dict(color=font_color))
    if fig.layout.annotations:
        for ann in fig.layout.annotations:
            if ann.font is None:
                ann.font = dict(color=font_color)
            else:
                cur_c = str(ann.font.color or "").lower()
                if is_dark and cur_c in ("", "black", "#000", "#000000", "#333", "#333333", "#0f172a", "#1e293b", "#475569"):
                    ann.font.color = font_color
                elif not is_dark and cur_c in ("", "#f3f4f6", "#f1f5f9", "white", "#fff", "#ffffff"):
                    ann.font.color = font_color
    return fig


# ---------------------------------------------------------------------
# 4. 공통 숫자 리스트 파서 (엑셀 헤더 자동 스킵 · 천단위 쉼표 · 공백/탭 허용)
# ---------------------------------------------------------------------
def parse_numeric_text(text: Optional[str]) -> np.ndarray:
    """
    텍스트 영역 입력에서 숫자 1차원 배열을 안전하게 추출합니다.
    - 첫 줄이 문자로 된 헤더인 경우 자동으로 건너뜁니다.
    - 천단위 쉼표('1,234.56')와 전각/여분 공백을 자동 정제합니다.
    - 비숫자 문자열이 데이터 중간에 섞여 있으면 ValueError를 발생시킵니다.
    """
    if not text or not str(text).strip():
        return np.array([], dtype=float)

    raw_lines = [ln.strip() for ln in str(text).strip().splitlines() if ln.strip()]
    vals: List[float] = []
    for idx, ln in enumerate(raw_lines):
        # 줄 안에 탭/세미콜론/공백으로 여러 숫자가 들어있는 경우도 허용 (단 천단위 쉼표 '1,234.5' 보존)
        cleaned_line = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", ln)
        tokens = [t.strip() for t in re.split(r"[\t;\s,]+", cleaned_line) if t.strip()]
        line_nums: List[float] = []
        failed = False
        for tok in tokens:
            try:
                v = float(tok)
                if not np.isfinite(v):
                    failed = True
                    break
                line_nums.append(v)
            except ValueError:
                failed = True
                break
        if failed:
            if idx == 0:
                # 첫 줄 헤더 자동 스킵
                continue
            raise ValueError(f"{idx + 1}번째 줄에 숫자가 아닌 값이 포함되어 있습니다: '{ln}'")
        vals.extend(line_nums)
    return np.asarray(vals, dtype=float)
