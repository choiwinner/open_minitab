# -*- coding: utf-8 -*-
"""
플러그형 AI/LLM 엔지니어링 어시스턴트 브릿지 (omt_automl.llm_assist)
- 1) LLM 없이도 100% 작동하는 규칙 기반 심층 자문 모드 (mode="off")
- 2) Google Gemini REST API 연동 모드 (mode="gemini", 모델 선택 및 키 기반 모델 목록 조회 지원)
- 3) 사내 폐쇄망 LLM(vLLM, Ollama 등 OpenAI 호환 엔드포인트) 연동 모드 (mode="internal")
- 보안 원칙: 원본 데이터 행(Raw Rows)은 절대 외부로 전송하지 않으며, 오직 집계된 통계량과 모델 요약 지표만 프롬프트에 포함합니다.
"""

import asyncio
import concurrent.futures
import importlib.metadata
import json
import os
import re
import time
from typing import Any, Dict, List, Optional
import requests

from omt_automl.reporting import generate_korean_narrative


LLM_CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "config",
    "llm_config.json",
)

# 모델 목록 조회 시 확보한 모델별 최대 출력 토큰 상한 캐시
_GEMINI_MODEL_OUTPUT_LIMITS: Dict[str, int] = {}

# 토큰 잘림 발생 시 자동 이어쓰기 최대 횟수
_MAX_CONTINUATIONS = 2


def _parse_gemini_version(model_id: str) -> float:
    """Gemini 모델 ID에서 메이저.마이너 버전 숫자를 추출합니다."""
    m = re.search(r"gemini-(\d+(?:\.\d+)?)", (model_id or "").lower())
    return float(m.group(1)) if m else 0.0


def _resolve_gemini_api_key(api_key_override: Optional[str] = None) -> str:
    """입력값 → 환경변수(GEMINI_API_KEY) → 설정 파일 순으로 API 키를 찾습니다."""
    cfg = load_llm_config()
    gem_cfg = cfg.get("gemini", {})
    return (
        (api_key_override or "").strip()
        or os.environ.get(gem_cfg.get("api_key_env", "GEMINI_API_KEY"), "").strip()
        or (gem_cfg.get("api_key_inline", "")).strip()
        or (gem_cfg.get("api_key_override", "")).strip()
    )


def _model_sort_key(model_id: str) -> tuple:
    """실제 조회된 모델 ID를 최신 버전 우선, 정식(non-preview/exp) 우선으로 정렬합니다."""
    low = model_id.lower()
    ver = _parse_gemini_version(low)
    is_preview = ("preview" in low) or ("exp" in low) or ("image" in low)
    return (-ver, is_preview, low)


def load_llm_config() -> Dict[str, Any]:
    """config/llm_config.json 설정을 로드합니다."""
    default_cfg = {
        "mode": "off",
        "timeout_sec": 360,
        "gemini": {
            "model": "gemini-2.5-flash",
            "api_key_env": "GEMINI_API_KEY",
            "api_key_inline": "",
            "api_key_override": "",
            "temperature": 0.2,
            "max_output_tokens": 16384,
            "thinking_budget": 2048,
        },
        "internal": {
            "base_url": "http://localhost:8000/v1/chat/completions",
            "model": "qwen2.5-72b-instruct",
            "api_key": "EMPTY",
            "temperature": 0.2,
            "max_tokens": 4096,
        },
    }
    try:
        if os.path.exists(LLM_CONFIG_PATH):
            with open(LLM_CONFIG_PATH, "r", encoding="utf-8") as f:
                loaded = json.load(f)
                for k, v in loaded.items():
                    if isinstance(v, dict) and isinstance(default_cfg.get(k), dict):
                        default_cfg[k].update(v)
                    else:
                        default_cfg[k] = v
    except Exception:
        pass
    return default_cfg


def list_available_gemini_models(api_key: Optional[str] = None, timeout_sec: int = 12) -> Dict[str, Any]:
    """실제 API에서 generateContent 호출이 가능한 모델 목록을 실시간 조회합니다."""
    key = _resolve_gemini_api_key(api_key)
    if not key:
        return {"ok": False, "models": [], "message": "API Key가 설정되어 있지 않습니다. API Key를 입력하거나 환경변수 GEMINI_API_KEY를 설정해 주세요."}

    url = "https://generativelanguage.googleapis.com/v1beta/models"
    try:
        resp = requests.get(
            url,
            headers={"x-goog-api-key": key},
            params={"pageSize": 100},
            timeout=timeout_sec,
        )
        if not resp.ok:
            err_msg = _extract_http_error(resp)
            return {"ok": False, "models": [], "message": f"모델 조회 실패 (HTTP {resp.status_code}): {err_msg}"}

        data = resp.json()
        models = []
        for item in data.get("models", []):
            methods = item.get("supportedGenerationMethods", [])
            name = str(item.get("name", ""))
            short_id = name.split("/")[-1] if "/" in name else name
            if "generateContent" in methods and "gemini" in short_id.lower():
                disp = item.get("displayName") or short_id
                out_limit = item.get("outputTokenLimit")
                if isinstance(out_limit, int) and out_limit > 0:
                    _GEMINI_MODEL_OUTPUT_LIMITS[short_id] = out_limit
                models.append({"label": f"{disp} ({short_id})", "value": short_id})
        if not models:
            return {"ok": False, "models": [], "message": "호출 가능한 Gemini 모델을 찾지 못했습니다."}
        models.sort(key=lambda m: _model_sort_key(m["value"]))
        return {"ok": True, "models": models, "message": f"실제 호출 가능한 모델 {len(models)}개를 불러왔습니다."}
    except Exception as e:
        return {"ok": False, "models": [], "message": f"네트워크 오류 ({type(e).__name__}): {e}"}


def list_available_antigravity_models(api_key: Optional[str] = None, timeout_sec: int = 12) -> Dict[str, Any]:
    """Antigravity SDK에서 실제로 호출 가능한 모델 목록을 조회합니다."""
    sdk_default = "auto"
    try:
        from google.antigravity import models as agy_models
        sdk_default = str(getattr(agy_models, "DEFAULT_MODEL", "auto"))
    except Exception:
        pass

    base_opt = [{"label": f"⭐ 자동 선택 (SDK 기본: {sdk_default})", "value": "auto"}]
    res = list_available_gemini_models(api_key=api_key, timeout_sec=timeout_sec)
    if not res["ok"]:
        return {"ok": False, "models": base_opt, "message": res["message"]}
    return {
        "ok": True,
        "models": base_opt + res["models"],
        "message": f"실제 호출 가능한 모델 {len(res['models'])}개를 불러왔습니다.",
    }


def _extract_http_error(resp: requests.Response) -> str:
    """HTTP 응답에서 사람이 읽기 쉬운 오류 메시지를 추출합니다."""
    try:
        j = resp.json()
        if isinstance(j, dict) and "error" in j:
            err = j["error"]
            if isinstance(err, dict):
                return str(err.get("message") or err.get("status") or resp.text[:300])
            return str(err)
    except Exception:
        pass
    return (resp.text or f"HTTP {resp.status_code}")[:300]


def build_sanitized_prompt(
    diagnosis: Dict[str, Any],
    summary: Dict[str, Any],
    user_question: str = "",
    domain_context_override: Optional[Dict[str, Any]] = None,
) -> str:
    """
    원본 데이터 행(Raw Data)을 완전히 배제하고,
    오직 통계 요약 수치(summary.json & diagnosis.json 핵심 지표)와
    (선택적으로 입력된) 도메인·컬럼 설명 및 파생 변수 정보만으로 한국어 엔지니어링 프롬프트를 생성합니다.
    """
    domain_ctx = domain_context_override if isinstance(domain_context_override, dict) else (summary.get("domain_context") or {})
    ds_desc = str(domain_ctx.get("dataset_description") or "").strip()
    raw_col_desc = domain_ctx.get("column_descriptions") or {}
    clean_col_desc = {
        str(k): {
            "desc": str(v.get("desc") or "").strip(),
            "unit": str(v.get("unit") or "").strip(),
        }
        for k, v in raw_col_desc.items()
        if isinstance(v, dict) and (str(v.get("desc") or "").strip() or str(v.get("unit") or "").strip())
    }
    fe_info = summary.get("feature_engineering") or {}
    fe_list = fe_info.get("features") or []

    safe_payload = {
        "target": summary.get("target"),
        "problem_type": summary.get("problem_type"),
        "n_train": summary.get("n_train"),
        "n_test": summary.get("n_test"),
        "health_score": diagnosis.get("health_score"),
        "health_deductions": diagnosis.get("health_deductions", []),
        "best_model": summary.get("best_model"),
        "eval_metric": summary.get("eval_metric"),
        "split_description": summary.get("split_description"),
        "preprocessing": summary.get("preprocessing", {}),
        "nn_diagnostics": (
            {
                "architecture": (summary.get("nn_diagnostics") or {}).get("architecture", {}),
                "best_epoch": (summary.get("nn_diagnostics") or {}).get("best_epoch"),
                "converged_folds": (summary.get("nn_diagnostics") or {}).get("converged_folds"),
                "total_folds": (summary.get("nn_diagnostics") or {}).get("total_folds"),
                "cat_embeddings": (summary.get("nn_diagnostics") or {}).get("cat_embeddings", []),
            }
            if (summary.get("nn_diagnostics") or {}).get("available")
            else {}
        ),
        "test_metrics": summary.get("test_metrics", {}),
        "top_leaderboard": summary.get("leaderboard", [])[:5],
        "top_feature_importance": summary.get("feature_importance", [])[:8],
        "model_equivalence_tost": summary.get("model_equivalence_tost", {}),
    }

    domain_section = ""
    if ds_desc or clean_col_desc:
        domain_lines = ["[도메인 배경 및 컬럼 사전 (사용자 제공)]"]
        if ds_desc:
            domain_lines.append(f"- 데이터/공정 설명: {ds_desc}")
        if clean_col_desc:
            domain_lines.append("- 주요 컬럼 의미 및 단위:")
            for cname, meta in list(clean_col_desc.items())[:30]:
                unit_txt = f" [단위: {meta['unit']}]" if meta["unit"] else ""
                domain_lines.append(f"  * {cname}: {meta['desc']}{unit_txt}")
        domain_section = "\n".join(domain_lines) + "\n\n"

    fe_section = ""
    if fe_list:
        fe_lines = [f"[채택된 파생 변수 · 피처 엔지니어링 ({len(fe_list)}개, 모드: {fe_info.get('mode', '-')})]"]
        for f_sp in fe_list[:12]:
            d_txt = f" (CV Δ={f_sp['cv_delta']:+.4f})" if f_sp.get("cv_delta") is not None else ""
            fe_lines.append(f"- {f_sp.get('name')}: `{f_sp.get('formula', f_sp.get('op'))}` — {f_sp.get('rationale', '')}{d_txt}")
        fe_section = "\n".join(fe_lines) + "\n\n"

    domain_rule = (
        "- [도메인 배경 및 컬럼 사전]이 제공된 경우, 단순 영문 컬럼 약어 대신 실제 물리적 의미와 단위를 적극 인용해 현장 엔지니어 관점으로 전문 해석하세요.\n"
        if (ds_desc or clean_col_desc)
        else ""
    )
    fe_req = (
        "4) 채택된 파생 변수(피처 엔지니어링)의 물리적 의미와 추가 피처 설계·현장 계측 제안\n"
        if fe_list
        else ""
    )

    prompt = (
        "당신은 대한민국 제조/품질 데이터 사이언스 및 Minitab 통계 엔지니어링 수석 자문가입니다.\n"
        "아래의 AutoML 모델링 및 Minitab 통계 검증 요약 JSON(원본 데이터 미포함, 집계 통계량만 포함)을 바탕으로 "
        "현장 엔지니어를 위한 명확하고 실용적인 한국어 분석 코멘트를 작성해 주세요.\n\n"
        "[작성 형식 규칙]\n"
        "- 마크다운 소제목(`###`)과 글머리 기호(`- `)를 사용하고, 한 문장이 끝나면 줄을 바꿔 읽기 쉽게 작성하세요.\n"
        "- 아래 [작성 요청 사항]의 모든 항목을 빠짐없이 완결된 문장으로 끝까지 작성하세요.\n"
        "- 중복 설명을 줄이고 핵심 수치와 실무 조치 중심으로 간결하고 명료하게 정리하세요.\n"
        f"{domain_rule}\n"
        f"{domain_section}"
        f"{fe_section}"
        "[분석 요약 JSON]\n"
        f"{json.dumps(safe_payload, ensure_ascii=False, indent=2)}\n\n"
        "[작성 요청 사항]\n"
        "1) 모델 신뢰성 및 현업 배포 적합성 평가 (과적합 여부, TOST 동등성 검정 결과 기반 추천 모델)\n"
        "2) 핵심 공정 인자(Feature Importance 상위 변수)에 대한 물리적/공정적 관리 포인트\n"
        "3) 후속 하이퍼파라미터 튜닝 또는 확인 실험계획법(DOE) 진행 시 구체적인 권장 사항\n"
        f"{fe_req}"
    )
    if user_question and user_question.strip():
        prompt += f"\n[엔지니어 추가 질문]\n{user_question.strip()}\n"
    return prompt


def _build_offline_question_guide(user_question: str, summary: Dict[str, Any]) -> str:
    """오프라인 모드에서 사용자 질문 키워드와 실험 결과에 맞춘 문장별 가이드를 생성합니다."""
    q = (user_question or "").strip()
    if not q:
        return ""

    fi_list = summary.get("feature_importance", [])
    top_feats = [r["feature"] for r in fi_list[:3] if r.get("is_significant")] or [r["feature"] for r in fi_list[:3]]
    top_txt = ", ".join(f"**{f}**" for f in top_feats) if top_feats else "상위 중요 요인"
    best_m = summary.get("best_model", "-")
    target_col = summary.get("target", "결과")
    tost = summary.get("model_equivalence_tost", {})
    post_recs = summary.get("post_recommendations", [])

    lines = [
        "",
        "---",
        f"### 💬 질문에 대한 규칙 기반 가이드 (`{q}`)",
        "",
    ]
    if any(k in q for k in ("불량", "줄이", "개선", "높이", "낮추", "최적", "만족")):
        lines.append(f"- **'{target_col}'** 개선(불량 감소/목표 달성)을 위해 가장 먼저 점검할 핵심 요인은 {top_txt} 입니다.")
        lines.append("- 위 **9단계 요인 변화 곡선(PDP)** 에서 핵심 요인 값을 바꿀 때 예측 확률/수치가 어느 구간에서 급격히 좋아지는지 확인하세요.")
        lines.append("- 실제 최적 조건 조합과 예상 불량률(Cpk)은 [예측·공정 역설계](/automl/predict) 메뉴에서 자동으로 역추적할 수 있습니다.")
        if post_recs:
            lines.append(f"- 모델 자체 정확도를 더 높이려면 '{post_recs[0].get('title', '후속 제안')}' 을 5단계에서 적용해 재학습해 보세요.")
        lines.append("- 도출된 핵심 요인의 효과를 현장에서 최종 확정하려면 [실험계획법(DOE)](/doe-design)으로 확인 실험을 설계하세요.")
    elif any(k in q for k in ("변수", "요인", "인자", "원인", "중요")):
        lines.append(f"- 현재 데이터에서 가장 영향이 큰 요인은 {top_txt} 순입니다.")
        lines.append("- 9단계의 **요인 변화 곡선(PDP)** 에서 위 요인들의 값을 바꿀 때 예측값이 어떻게 움직이는지 확인하세요.")
        lines.append("- 원인과 결과를 실제로 검증하려면 [실험계획법(DOE)](/doe-design)으로 핵심 요인을 전달해 확인 실험표를 만드는 것을 권장합니다.")
    elif any(k in q for k in ("속도", "배포", "모델", "선택", "튜닝")):
        lines.append(f"- 현재 선택된 최종 모델은 **{best_m}** 입니다.")
        if tost.get("is_equivalent"):
            lines.append(f"- 속도가 중요한 현장 적용에는 **{tost.get('fast_model')}** ({tost.get('speedup_ratio')}배 빠름)을 7단계에서 선택해도 정확도 차이가 거의 없습니다.")
        lines.append("- 추가 개선이 필요하면 7단계의 **세부 조정(튜닝)** 을 실행해 조정 전·후 오차 비교 그래프를 확인하세요.")
    else:
        lines.append(f"- 현재 오프라인 규칙 기반 모드로 동작 중이며, 최종 모델은 **{best_m}** 입니다.")
        lines.append(f"- 핵심 관리 대상 요인은 {top_txt} 입니다.")
        lines.append("- 조건 최적화는 [예측·공정 역설계](/automl/predict) 화면에서, 실제 확인 실험은 [실험계획법(DOE)](/doe-design) 화면에서 바로 이어서 진행할 수 있습니다.")
    return "\n".join(lines)


def _resolve_gemini_max_output_tokens(model_name: str, cfg_max_tokens: int) -> int:
    """모델 버전과 실제 조회된 outputTokenLimit을 기준으로 안전한 maxOutputTokens를 결정합니다."""
    low = (model_name or "").lower()
    ver = _parse_gemini_version(low)
    safe_cfg = max(2048, int(cfg_max_tokens or 16384))

    # Gemini 2.5 이상(사고/추론 모델 포함)은 사고 토큰과 출력 토큰이 maxOutputTokens를 공유하므로 넉넉히 확보
    if ver >= 2.5 or "thinking" in low:
        desired = min(max(16384, safe_cfg), 65536)
    elif 0.0 < ver < 2.5:
        # 구형 2.0/1.5 계열은 8192 상한 초과 시 HTTP 400이 발생할 수 있으므로 안전 클램핑
        desired = min(max(8192, safe_cfg), 8192)
    else:
        desired = min(max(8192, safe_cfg), 16384)

    cached_limit = _GEMINI_MODEL_OUTPUT_LIMITS.get(model_name)
    if isinstance(cached_limit, int) and cached_limit > 0:
        desired = min(desired, cached_limit)
    return desired


def _build_gemini_generation_config(
    model_name: str,
    gem_cfg: Dict[str, Any],
    include_thinking_config: bool = True,
    max_tokens_override: Optional[int] = None,
    thinking_budget_override: Optional[int] = None,
) -> Dict[str, Any]:
    """모델 버전에 맞춰 출력 잘림과 파라미터 호환 오류(HTTP 400)를 모두 방지하는 generationConfig를 구성합니다."""
    cfg_max = int(gem_cfg.get("max_output_tokens", 16384) or 16384)
    max_tokens = (
        int(max_tokens_override)
        if max_tokens_override
        else _resolve_gemini_max_output_tokens(model_name, cfg_max)
    )
    gen_cfg: Dict[str, Any] = {
        "temperature": float(gem_cfg.get("temperature", 0.25)),
        "maxOutputTokens": max_tokens,
    }

    if include_thinking_config:
        low = (model_name or "").lower()
        ver = _parse_gemini_version(low)
        is_special = any(tok in low for tok in ("image", "tts", "audio", "embedding"))
        # Gemini 2.5 계열은 내부 사고(thinking) 토큰이 maxOutputTokens를 함께 소비하므로
        # 사고 예산을 합리적으로 제한해 본문 출력 토큰 공간을 충분히 보장합니다.
        if 2.5 <= ver < 3.0 and not is_special:
            raw_budget = (
                gem_cfg.get("thinking_budget", 2048)
                if thinking_budget_override is None
                else thinking_budget_override
            )
            try:
                budget = int(raw_budget)
            except (TypeError, ValueError):
                budget = 2048
            if budget >= 0:
                # 본문 출력 공간을 최소 75% 이상 확보하도록 사고 상한 제한
                max_safe_budget = max(512, max_tokens // 4)
                budget = min(budget, max_safe_budget)
                # gemini-2.5-pro 계열은 thinkingBudget=0을 지원하지 않음(최소 128)
                if "pro" in low and budget < 128:
                    budget = 128
                gen_cfg["thinkingConfig"] = {"thinkingBudget": budget}

    return gen_cfg


def _merge_continuation_text(prev: str, cont: str) -> str:
    """출력 길이 제한으로 끊긴 앞부분 텍스트와 이어쓰기 텍스트를 중복 없이 자연스럽게 결합합니다."""
    if not prev:
        return (cont or "").strip()
    if not cont or not cont.strip():
        return prev

    prev_clean = prev.rstrip()
    cont_r = cont.rstrip()
    cont_lead = cont_r.lstrip()

    # 이어쓰기 응답이 직전 끝 문구를 일부 반복한 경우 중복 접두사를 제거
    max_check = min(len(prev_clean), len(cont_lead), 120)
    overlap = 0
    for k in range(max_check, 3, -1):
        if prev_clean[-k:] == cont_lead[:k]:
            overlap = k
            break
    if overlap > 0:
        tail = cont_lead[overlap:]
        return prev_clean + tail if tail else prev_clean

    # 마크다운 소제목·글머리 기호·번호 목록·인용구·표로 시작하면 줄바꿈으로 연결
    if re.match(r"^(#{1,6}\s|[-*+]\s|\d+\.\s|>|\|)", cont_lead):
        return prev_clean + "\n" + cont_lead

    # 이어쓰기 원문에 선행 개행이나 공백이 있으면 의도를 보존
    if cont_r != cont_lead:
        if cont_r.startswith("\n"):
            return prev_clean + "\n" + cont_lead
        return prev_clean + " " + cont_lead

    # 문장부호나 닫는 괄호로 시작하면 공백 없이 바로 연결
    if cont_lead[0] in ".,!?:;)]}%”’\"'":
        return prev_clean + cont_lead

    # 한국어 조사/어미로 시작하면 앞 어절에 바로 붙임
    if re.match(r"^([을를은는이가의에로와과도만]|에서|으로|까지|부터|처럼|보다|입니다|합니다|됩니다)(\s|[.,!?:;)]|$)", cont_lead):
        return prev_clean + cont_lead

    # 그 외 단어 경계에서는 공백 1칸을 넣어 단어가 붙는 현상을 방지
    if prev_clean[-1] in "([{“‘\"'/-":
        return prev_clean + cont_lead
    return prev_clean + " " + cont_lead


def _call_gemini_once(
    model_name: str,
    api_key: str,
    payload: Dict[str, Any],
    timeout_sec: int,
) -> tuple[bool, int, str, str, Dict[str, Any]]:
    """단일 Gemini 모델에 1회 요청하여 (성공여부, HTTP코드, 본문/오류, finishReason, usageMetadata)를 반환합니다."""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
    resp = requests.post(
        url,
        headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
        json=payload,
        timeout=timeout_sec,
    )
    if not resp.ok:
        return False, resp.status_code, _extract_http_error(resp), "HTTP_ERROR", {}

    data = resp.json()
    usage_meta = data.get("usageMetadata") or {}
    candidates = data.get("candidates", [])
    if not candidates:
        block_reason = (data.get("promptFeedback") or {}).get("blockReason")
        return False, 200, f"응답 후보 없음 (blockReason={block_reason or 'unknown'})", str(block_reason or "NO_CANDIDATES"), usage_meta

    cand = candidates[0]
    finish_reason = str(cand.get("finishReason") or "UNKNOWN").upper()
    parts = (cand.get("content") or {}).get("parts", [])
    text_parts = [p.get("text", "") for p in parts if isinstance(p, dict) and not p.get("thought") and p.get("text")]
    raw_text = "".join(text_parts).rstrip()
    if not raw_text.strip():
        return False, 200, f"생성된 텍스트가 비어 있습니다 (finishReason={finish_reason})", finish_reason, usage_meta
    return True, 200, raw_text, finish_reason, usage_meta


def _generate_gemini_complete(
    model_name: str,
    api_key: str,
    prompt: str,
    gem_cfg: Dict[str, Any],
    timeout_sec: int,
) -> tuple[bool, int, str, str, int]:
    """
    Gemini 모델 호출 시 파라미터 호환 폴백(400), 빈 MAX_TOKENS 복구,
    그리고 본문 중간 잘림(finishReason=MAX_TOKENS) 시 자동 이어쓰기를 수행합니다.
    반환값: (성공여부, HTTP코드, 최종텍스트/오류메시지, 최종finishReason, 이어쓰기횟수)
    """
    gen_cfg = _build_gemini_generation_config(model_name, gem_cfg, include_thinking_config=True)
    base_contents = [{"role": "user", "parts": [{"text": prompt}]}]
    ok, status_code, text_or_err, finish_reason, _usage = _call_gemini_once(
        model_name,
        api_key,
        {"contents": base_contents, "generationConfig": gen_cfg},
        timeout_sec,
    )

    # HTTP 400(미지원 thinkingConfig 또는 maxOutputTokens 상한 초과) 발생 시 안전 설정으로 폴백 재시도
    if not ok and status_code == 400:
        if "thinkingConfig" in gen_cfg or int(gen_cfg.get("maxOutputTokens", 0)) > 8192:
            gen_cfg = _build_gemini_generation_config(
                model_name,
                gem_cfg,
                include_thinking_config=False,
                max_tokens_override=min(int(gen_cfg.get("maxOutputTokens", 8192)), 8192),
            )
            ok, status_code, text_or_err, finish_reason, _usage = _call_gemini_once(
                model_name,
                api_key,
                {"contents": base_contents, "generationConfig": gen_cfg},
                timeout_sec,
            )
        if not ok and status_code == 400:
            gen_cfg = {"temperature": float(gem_cfg.get("temperature", 0.25))}
            ok, status_code, text_or_err, finish_reason, _usage = _call_gemini_once(
                model_name,
                api_key,
                {"contents": base_contents, "generationConfig": gen_cfg},
                timeout_sec,
            )

    # 사고 토큰이 maxOutputTokens를 전부 소진해 본문이 비어 있는 경우(MAX_TOKENS) 예산 재조정 후 1회 재시도
    if not ok and status_code == 200 and finish_reason == "MAX_TOKENS":
        cur_max = int(gen_cfg.get("maxOutputTokens", 16384) or 16384)
        boosted_max = min(max(cur_max * 2, 16384), 32768)
        cached_limit = _GEMINI_MODEL_OUTPUT_LIMITS.get(model_name)
        if isinstance(cached_limit, int) and cached_limit > 0:
            boosted_max = min(boosted_max, cached_limit)
        gen_cfg = _build_gemini_generation_config(
            model_name,
            gem_cfg,
            include_thinking_config=("thinkingConfig" in gen_cfg),
            max_tokens_override=boosted_max,
            thinking_budget_override=512,
        )
        ok, status_code, text_or_err, finish_reason, _usage = _call_gemini_once(
            model_name,
            api_key,
            {"contents": base_contents, "generationConfig": gen_cfg},
            timeout_sec,
        )

    if not ok:
        return False, status_code, text_or_err, finish_reason, 0

    accumulated = text_or_err.strip()
    continuations = 0

    # 본문이 토큰 제한(MAX_TOKENS)으로 중간에 끊긴 경우 최대 _MAX_CONTINUATIONS회 자동 이어쓰기
    while finish_reason == "MAX_TOKENS" and continuations < _MAX_CONTINUATIONS:
        continuations += 1
        tail_preview = accumulated[-60:]
        cont_prompt = (
            "방금 작성한 분석 리포트가 출력 길이 제한으로 아래 지점에서 중단되었습니다:\n"
            f"...{tail_preview}\n\n"
            "앞에서 이미 작성한 내용은 반복하지 말고, 끊긴 지점 바로 다음부터 자연스럽게 이어서 "
            "남은 요청 항목을 모두 끝까지 완결해 주세요."
        )
        cont_contents = [
            {"role": "user", "parts": [{"text": prompt}]},
            {"role": "model", "parts": [{"text": accumulated}]},
            {"role": "user", "parts": [{"text": cont_prompt}]},
        ]
        ok_cont, _sc_cont, next_text, next_reason, _u_cont = _call_gemini_once(
            model_name,
            api_key,
            {"contents": cont_contents, "generationConfig": gen_cfg},
            timeout_sec,
        )
        if not ok_cont or not next_text.strip():
            break
        accumulated = _merge_continuation_text(accumulated, next_text)
        finish_reason = next_reason

    return True, 200, accumulated, finish_reason, continuations


def check_antigravity_sdk_status() -> Dict[str, Any]:
    """google-antigravity Python SDK 설치 여부와 버전을 점검합니다."""
    try:
        import google.antigravity  # noqa: F401
        try:
            ver = importlib.metadata.version("google-antigravity")
        except Exception:
            ver = "설치됨"
        return {
            "installed": True,
            "version": ver,
            "message": f"Antigravity SDK 감지됨 (v{ver}) · 환경변수 GEMINI_API_KEY 할당량 기준으로 동작합니다.",
        }
    except Exception as e:
        return {
            "installed": False,
            "version": "",
            "message": f"google-antigravity 패키지가 설치되어 있지 않습니다. (`uv pip install google-antigravity`) · 상세: {type(e).__name__}",
        }


def _call_antigravity_sdk(prompt: str, model_name: Optional[str] = None, timeout_sec: int = 360) -> tuple[bool, str]:
    """google-antigravity Python SDK의 Agent를 도구 없는 순수 해설 모드로 호출해 응답을 받아옵니다."""
    try:
        from google.antigravity import Agent, CapabilitiesConfig, LocalAgentConfig
    except Exception as e:
        return False, f"google-antigravity SDK를 불러올 수 없습니다 ({type(e).__name__}). `uv pip install google-antigravity`를 실행해 주세요."

    clean_model = (model_name or "").strip()
    if clean_model.startswith("models/"):
        clean_model = clean_model.split("/", 1)[1]
    model_arg = None if (not clean_model or clean_model == "auto") else clean_model

    async def _run_agent() -> str:
        config = LocalAgentConfig(
            system_instructions=(
                "당신은 대한민국 제조/품질 데이터 사이언스 및 Minitab 통계 엔지니어링 수석 자문가입니다. "
                "도구를 호출하지 말고, 전달받은 집계 통계 요약 JSON을 바탕으로 모든 요청 항목을 빠짐없이 "
                "완결된 한국어 마크다운 분석 코멘트로 작성하세요."
            ),
            capabilities=CapabilitiesConfig(enable_subagents=False, enabled_tools=[]),
            model=model_arg,
        )
        chunks: List[str] = []
        async with Agent(config) as agent:
            response = await agent.chat(prompt)
            async for token in response:
                chunks.append(str(token))
        return "".join(chunks).strip()

    def _run_in_fresh_loop() -> str:
        return asyncio.run(asyncio.wait_for(_run_agent(), timeout=timeout_sec))

    try:
        try:
            asyncio.get_running_loop()
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                text = pool.submit(_run_in_fresh_loop).result(timeout=timeout_sec + 5)
        except RuntimeError:
            text = _run_in_fresh_loop()

        if not text:
            return False, "Antigravity 응답이 비어 있습니다."
        return True, text
    except asyncio.TimeoutError:
        return False, f"Antigravity 응답 시간 초과 ({timeout_sec}초). 잠시 후 다시 시도하거나 '프롬프트 복사' 버튼을 이용해 주세요."
    except Exception as e:
        return False, f"Antigravity 호출 오류 ({type(e).__name__}): {e}"


def _dispatch_llm_commentary(
    prompt: str,
    fallback_text: str,
    mode_override: Optional[str] = None,
    api_key_override: Optional[str] = None,
    gemini_model_override: Optional[str] = None,
    internal_url_override: Optional[str] = None,
    internal_model_override: Optional[str] = None,
) -> Dict[str, Any]:
    """공통 4모드(off / antigravity / gemini / internal) AI 자문 호출 및 안전 폴백 디스패처."""
    cfg = load_llm_config()
    raw_mode = (mode_override or cfg.get("mode", "off")).lower().strip()
    mode = {"offline": "off", "internal_llm": "internal"}.get(raw_mode, raw_mode)
    timeout_sec = max(360, int(cfg.get("timeout_sec", 360)))

    if mode == "off":
        return {
            "mode_used": "off (내장 규칙 엔진)",
            "success": True,
            "fallback_used": False,
            "error_detail": "",
            "commentary": fallback_text,
        }

    # 0. Antigravity Python SDK 모드 (내부적으로 GEMINI_API_KEY 할당량 사용)
    if mode == "antigravity":
        agy_model = (gemini_model_override or "auto").strip()
        ok, agy_out = _call_antigravity_sdk(prompt, model_name=agy_model, timeout_sec=max(360, timeout_sec))
        used_model = "기본 자동 선택" if (not agy_model or agy_model == "auto") else agy_model
        switch_note = ""

        # 429(무료 티어 limit: 0 / 할당량 초과) 또는 503(일시 혼잡) 발생 시 무료 호출 가능 모델로 자동 전환
        if not ok and any(tok in agy_out for tok in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE", "high demand", "limit: 0")):
            reason = "무료 티어 할당량 미지원(429)" if ("429" in agy_out or "RESOURCE_EXHAUSTED" in agy_out or "limit: 0" in agy_out) else "서버 일시 혼잡(503)"
            for alt in ("gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash"):
                if alt == agy_model:
                    continue
                ok_alt, out_alt = _call_antigravity_sdk(prompt, model_name=alt, timeout_sec=max(360, timeout_sec))
                if ok_alt:
                    ok, agy_out = True, out_alt
                    switch_note = (
                        f"> ℹ️ 선택하신 `{used_model}` 모델에서 {reason}이(가) 발생해 "
                        f"`{alt}` 모델로 자동 전환하여 응답을 생성했습니다.\n\n"
                    )
                    used_model = alt
                    break

        if ok:
            return {
                "mode_used": f"Antigravity ({used_model})",
                "success": True,
                "fallback_used": False,
                "error_detail": "",
                "commentary": f"✨ **Antigravity ({used_model}) 심층 분석 리포트**\n\n{switch_note}{agy_out}",
            }

        quota_hint = ""
        if "429" in agy_out or "RESOURCE_EXHAUSTED" in agy_out or "limit: 0" in agy_out:
            quota_hint = (
                "- **원인 안내**: `google-antigravity` Python SDK는 Gemini Pro 월정액 구독이 아니라 "
                "환경변수 `GEMINI_API_KEY`(Google AI Studio 무료 플랜) 할당량을 사용합니다. "
                "`gemini-4-neon` 등 일부 최신 모델은 무료 플랜 할당량이 `0`으로 제한되어 있습니다.\n"
            )
        return {
            "mode_used": f"antigravity ({used_model}) → off (실행 실패)",
            "success": False,
            "fallback_used": True,
            "error_detail": agy_out,
            "commentary": (
                f"⚠️ **Antigravity SDK 호출에 실패해 내장 오프라인 해설로 대체했습니다.**\n\n"
                f"- **오류 내용**: `{agy_out[:400]}`\n"
                f"{quota_hint}"
                "- **해결 방법 1 (앱 내 무료 호출)**: 모델을 `gemini-2.5-flash` 또는 `gemini-2.0-flash`로 선택해 주세요.\n"
                "- **해결 방법 2 (Gemini Pro 구독 활용)**: 위의 **'📋 분석 요약 프롬프트 복사'** 버튼으로 복사해 Antigravity 채팅이나 Gemini Pro 웹에 바로 붙여넣으면 추가 과금 없이 최신 모델로 답변을 받을 수 있습니다.\n\n"
                "---\n\n"
                + fallback_text
            ),
        }

    # 1. Google Gemini API 모드
    if mode == "gemini":
        gem_cfg = cfg.get("gemini", {})
        model_name = (gemini_model_override or gem_cfg.get("model") or "gemini-2.5-flash").strip()
        if model_name.startswith("models/"):
            model_name = model_name.split("/", 1)[1]

        api_key = (
            (api_key_override or "").strip()
            or os.environ.get(gem_cfg.get("api_key_env", "GEMINI_API_KEY"), "").strip()
            or (gem_cfg.get("api_key_inline", "")).strip()
            or (gem_cfg.get("api_key_override", "")).strip()
        )
        if not api_key:
            return {
                "mode_used": "gemini → off (API Key 미설정)",
                "success": False,
                "fallback_used": True,
                "error_detail": "Gemini API 키가 비어 있습니다.",
                "commentary": (
                    "⚠️ **Gemini API 키가 입력되지 않아 내장 오프라인 해설로 자동 전환되었습니다.**\n\n"
                    "- Gemini 결과를 보시려면 API Key 입력란에 키를 입력하거나 환경변수 `GEMINI_API_KEY`를 설정해 주세요.\n\n"
                    "---\n\n"
                    + fallback_text
                ),
            }

        try:
            ok, status_code, result_msg, finish_reason, continuations = _generate_gemini_complete(
                model_name, api_key, prompt, gem_cfg, timeout_sec
            )
            used_model = model_name
            switch_note = ""

            # HTTP 503(일시 수요 폭주) 또는 429 발생 시 1회 재시도 후, 여전히 혼잡하면 안정 모델로 자동 전환
            if not ok and status_code in (429, 503):
                time.sleep(1.2)
                ok, status_code, result_msg, finish_reason, continuations = _generate_gemini_complete(
                    model_name, api_key, prompt, gem_cfg, timeout_sec
                )
                if not ok and status_code in (429, 503):
                    for alt in ("gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash"):
                        if alt == model_name:
                            continue
                        ok_alt, sc_alt, msg_alt, fr_alt, cont_alt = _generate_gemini_complete(
                            alt, api_key, prompt, gem_cfg, timeout_sec
                        )
                        if ok_alt:
                            ok, status_code, result_msg = True, sc_alt, msg_alt
                            finish_reason, continuations = fr_alt, cont_alt
                            used_model = alt
                            switch_note = f"> ℹ️ 선택하신 `{model_name}` 서버가 일시적으로 혼잡해 `{alt}` 모델로 자동 전환하여 응답을 받아왔습니다.\n\n"
                            break

            if not ok:
                raise RuntimeError(f"HTTP {status_code} · {result_msg}" if status_code != 200 else result_msg)

            truncated = finish_reason == "MAX_TOKENS"
            trunc_note = (
                "\n\n---\n> ⚠️ **출력 길이 안내**: 모델의 최대 출력 토큰 한도(`MAX_TOKENS`)에 도달해 일부 내용이 생략되었을 수 있습니다. "
                "필요 시 `config/llm_config.json`의 `max_output_tokens` 값을 늘리거나 질문을 나누어 요청해 주세요."
                if truncated
                else ""
            )

            return {
                "mode_used": f"Google Gemini ({used_model})",
                "success": True,
                "fallback_used": False,
                "error_detail": "",
                "truncated": truncated,
                "finish_reason": finish_reason,
                "continuations": continuations,
                "commentary": f"✨ **Google Gemini ({used_model}) 심층 분석 리포트**\n\n{switch_note}{result_msg}{trunc_note}",
            }
        except Exception as e:
            err_str = str(e)
            return {
                "mode_used": f"gemini ({model_name}) → off (호출 실패)",
                "success": False,
                "fallback_used": True,
                "error_detail": err_str,
                "commentary": (
                    f"⚠️ **Google Gemini (`{model_name}`) 호출 중 오류가 발생해 내장 오프라인 해설로 대체했습니다.**\n\n"
                    f"- **오류 내용**: `{err_str}`\n"
                    "- **해결 방법**: 일시적인 혼잡(503)일 수 있으니 잠시 후 다시 시도하거나, 위의 **'🔄 호출 가능한 모델 불러오기'** 버튼으로 `gemini-2.5-flash` 또는 `gemini-2.5-flash-lite`를 선택해 보세요.\n\n"
                    "---\n\n"
                    + fallback_text
                ),
            }

    # 2. 사내 LLM (OpenAI 호환 /v1/chat/completions) 모드
    if mode == "internal":
        from urllib.parse import urlparse
        int_cfg = cfg.get("internal", {})
        base_url = (internal_url_override or int_cfg.get("base_url", "http://localhost:8000/v1/chat/completions")).strip()
        parsed_u = urlparse(base_url)
        host_l = (parsed_u.hostname or "").lower()
        if parsed_u.scheme not in ("http", "https") or not host_l or host_l in ("169.254.169.254", "metadata.google.internal"):
            return {
                "mode_used": "internal → off (URL 검증 실패)",
                "success": False,
                "fallback_used": True,
                "error_detail": "허용되지 않는 엔드포인트 URL입니다 (http/https만 허용, 메타데이터 주소 차단).",
                "commentary": (
                    "⚠️ **허용되지 않는 사내 LLM URL이 입력되어 내장 오프라인 해설로 대체했습니다.**\n\n"
                    "---\n\n"
                    + fallback_text
                ),
            }
        if not base_url.endswith("/chat/completions"):
            base_url = base_url.rstrip("/") + "/chat/completions"
        model_name = (internal_model_override or int_cfg.get("model", "qwen2.5-72b-instruct")).strip()
        api_key = (
            (api_key_override or "").strip()
            or os.environ.get(int_cfg.get("api_key_env", "INTERNAL_LLM_API_KEY"), "").strip()
            or str(int_cfg.get("api_key", "EMPTY")).strip()
        )
        verify_ssl = bool(int_cfg.get("verify_ssl", False))
        int_temp = float(int_cfg.get("temperature", 0.25))
        int_max_tokens = max(4096, int(int_cfg.get("max_tokens", 4096) or 4096))

        headers = {"Content-Type": "application/json"}
        custom_headers = int_cfg.get("custom_headers")
        if isinstance(custom_headers, dict):
            for hk, hv in custom_headers.items():
                if isinstance(hk, str) and isinstance(hv, str) and hk.strip():
                    headers[hk.strip()] = hv
        if api_key and api_key != "EMPTY":
            headers["Authorization"] = f"Bearer {api_key}"

        messages: List[Dict[str, str]] = [
            {
                "role": "system",
                "content": (
                    "당신은 제조 품질 통계 및 머신러닝 엔지니어링 전문 한국어 어시스턴트입니다. "
                    "각 항목은 마크다운 불릿과 줄바꿈으로 읽기 쉽게 작성하고 모든 요청 항목을 끝까지 완결하세요."
                ),
            },
            {"role": "user", "content": prompt},
        ]
        try:
            accumulated = ""
            finish_reason = "stop"
            continuations = 0
            for turn in range(_MAX_CONTINUATIONS + 1):
                payload = {
                    "model": model_name,
                    "messages": messages,
                    "temperature": int_temp,
                    "max_tokens": int_max_tokens,
                }
                resp = requests.post(base_url, headers=headers, json=payload, timeout=timeout_sec, verify=verify_ssl)
                if not resp.ok:
                    if turn == 0:
                        err_detail = _extract_http_error(resp)
                        raise RuntimeError(f"HTTP {resp.status_code} · {err_detail}")
                    break
                data = resp.json()
                choices = data.get("choices", [])
                if not choices or "message" not in choices[0]:
                    if turn == 0:
                        raise RuntimeError("사내 LLM 응답에 메시지 본문이 없습니다.")
                    break
                raw_chunk = (choices[0]["message"].get("content") or "").rstrip()
                if not raw_chunk.strip():
                    if turn == 0:
                        raise RuntimeError("사내 LLM 응답 본문이 비어 있습니다.")
                    break

                finish_reason = str(choices[0].get("finish_reason") or "stop").lower()
                if turn == 0:
                    accumulated = raw_chunk.strip()
                else:
                    accumulated = _merge_continuation_text(accumulated, raw_chunk)

                if finish_reason != "length" or turn >= _MAX_CONTINUATIONS:
                    break

                continuations += 1
                tail_preview = accumulated[-60:]
                messages = [
                    messages[0],
                    messages[1],
                    {"role": "assistant", "content": accumulated},
                    {
                        "role": "user",
                        "content": (
                            "방금 작성한 분석 리포트가 출력 길이 제한으로 아래 지점에서 중단되었습니다:\n"
                            f"...{tail_preview}\n\n"
                            "이미 작성한 앞부분은 반복하지 말고, 끊긴 지점 바로 다음부터 자연스럽게 이어서 끝까지 완결해 주세요."
                        ),
                    },
                ]

            truncated = finish_reason == "length"
            trunc_note = (
                "\n\n---\n> ⚠️ **출력 길이 안내**: 사내 LLM의 최대 출력 토큰 한도(`length`)에 도달해 일부 내용이 생략되었을 수 있습니다."
                if truncated
                else ""
            )
            return {
                "mode_used": f"사내 LLM ({model_name})",
                "success": True,
                "fallback_used": False,
                "error_detail": "",
                "truncated": truncated,
                "finish_reason": finish_reason,
                "continuations": continuations,
                "commentary": f"🏢 **[사내 LLM ({model_name}) 심층 분석 리포트]**\n\n{accumulated}{trunc_note}",
            }
        except Exception as e:
            err_str = str(e)
            return {
                "mode_used": "internal → off (사내 LLM 미연결)",
                "success": False,
                "fallback_used": True,
                "error_detail": err_str,
                "commentary": (
                    f"⚠️ **사내 LLM 엔드포인트(`{base_url}`) 연결에 실패해 내장 오프라인 해설로 대체했습니다.**\n\n"
                    f"- **오류 내용**: `{err_str}`\n\n"
                    "---\n\n"
                    + fallback_text
                ),
            }

    return {
        "mode_used": "off",
        "success": True,
        "fallback_used": False,
        "error_detail": "",
        "commentary": fallback_text,
    }


def generate_ai_engineering_commentary(
    diagnosis: Dict[str, Any],
    summary: Dict[str, Any],
    mode_override: Optional[str] = None,
    api_key_override: Optional[str] = None,
    gemini_model_override: Optional[str] = None,
    internal_url_override: Optional[str] = None,
    internal_model_override: Optional[str] = None,
    user_question: str = "",
    domain_context_override: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    선택된 모드(off / antigravity / gemini / internal)에 따라 AI 엔지니어링 자문 코멘트를 생성합니다.
    API 키가 없거나 네트워크/호출 오류가 발생하더라도 절대 중단되지 않고, 정확한 원인 안내와 함께 내장 규칙 기반 해설로 안전하게 폴백합니다.
    """
    rule_narrative = generate_korean_narrative(diagnosis, summary)
    q_guide = _build_offline_question_guide(user_question, summary)
    fallback_text = (
        "📌 **내장 규칙 기반 통계·ML 전문가 해설 (Offline 단독 모드)**\n\n"
        + rule_narrative.get("full_markdown", "")
        + q_guide
    )
    prompt = build_sanitized_prompt(
        diagnosis,
        summary,
        user_question=user_question,
        domain_context_override=domain_context_override,
    )
    return _dispatch_llm_commentary(
        prompt=prompt,
        fallback_text=fallback_text,
        mode_override=mode_override,
        api_key_override=api_key_override,
        gemini_model_override=gemini_model_override,
        internal_url_override=internal_url_override,
        internal_model_override=internal_model_override,
    )


def build_external_eval_sanitized_prompt(
    model_info: Dict[str, Any],
    eval_res: Dict[str, Any],
    model_compare_rows: Optional[List[Dict[str, Any]]] = None,
    fi_rows: Optional[List[Dict[str, Any]]] = None,
    test_source_name: str = "외부 Test Data",
    user_question: str = "",
) -> str:
    """
    외부 Test 평가 페이지 전용 익명 집계 프롬프트 빌더.
    원본 데이터 행(Raw Rows)은 절대 포함하지 않고, 오직 모델 메타·외부 Test 집계 지표·
    학습 시 Hold-out 대비 변화(Δ)·분포 이탈(Data Drift)·후보 모델 비교·핵심 요인 순위만 포함합니다.
    """
    det = eval_res.get("detailed_metrics") or {}
    ref = model_info.get("reference_test_metrics") or {}
    metrics_cmp: Dict[str, Any] = {}
    for k, v in det.items():
        if not isinstance(v, dict) or "value" not in v:
            continue
        entry: Dict[str, Any] = {
            "external_test": v["value"],
            "ci_95": [v.get("ci_low"), v.get("ci_high")],
        }
        r_obj = ref.get(k) if isinstance(ref, dict) else None
        if isinstance(r_obj, dict) and r_obj.get("value") is not None:
            rv = float(r_obj["value"])
            entry["train_holdout_ref"] = round(rv, 5)
            entry["delta"] = round(float(v["value"]) - rv, 5)
        metrics_cmp[k] = entry

    sdiag = eval_res.get("schema_diag") or {}
    drift_warns = [
        {
            "feature": r.get("변수명"),
            "status": r.get("상태"),
            "detail": r.get("학습 범위 대비 이탈/미지 범주"),
        }
        for r in (sdiag.get("drift_rows") or [])
        if "양호" not in str(r.get("상태", ""))
    ][:12]

    dom_ctx = model_info.get("domain_context") or {}
    fe_summary = [
        {"name": f.get("name"), "formula": f.get("formula"), "source": f.get("source"), "cv_delta": f.get("cv_delta")}
        for f in (model_info.get("engineered_features") or [])[:10]
    ]
    top_fi = [
        {
            "feature": r.get("feature"),
            "importance": r.get("importance"),
            "is_significant": bool(r.get("is_significant")),
        }
        for r in (fi_rows or [])[:10]
    ]

    # 오차 요약 통계 (원본 행 미포함, 집계치만 포함)
    err_summary: Dict[str, Any] = {}
    if eval_res.get("has_target") and eval_res.get("problem_type") == "regression":
        resids = eval_res.get("residuals") or []
        if resids:
            import numpy as _np
            arr = _np.asarray(resids, dtype=float)
            err_summary = {
                "residual_mean": round(float(_np.mean(arr)), 4),
                "residual_std": round(float(_np.std(arr)), 4),
                "abs_err_p90": round(float(_np.quantile(_np.abs(arr), 0.90)), 4),
                "abs_err_max": round(float(_np.max(_np.abs(arr))), 4),
            }
    elif eval_res.get("has_target") and eval_res.get("class_report"):
        err_summary = {"class_report": eval_res["class_report"][:10]}

    payload = {
        "model_alias": model_info.get("exp_name"),
        "evaluated_model": eval_res.get("model_name") or model_info.get("best_model"),
        "problem_type": model_info.get("problem_type"),
        "target_col": model_info.get("target"),
        "external_test_source": test_source_name,
        "n_rows": eval_res.get("n_rows"),
        "n_evaluated": eval_res.get("n_evaluated"),
        "has_target": bool(eval_res.get("has_target")),
        "preprocessing": {
            "scaler": (model_info.get("preprocessing") or {}).get("scaler_label"),
            "encoder": (model_info.get("preprocessing") or {}).get("encoder_label"),
            "n_input_features": len(model_info.get("feature_cols") or []),
        },
        "engineered_features": fe_summary,
        "domain_context": {
            "dataset_description": dom_ctx.get("dataset_description", ""),
            "column_descriptions": dom_ctx.get("column_descriptions", {}),
        },
        "external_vs_reference_metrics": metrics_cmp,
        "schema_and_drift": {
            "required_features": sdiag.get("required_count"),
            "matched_features": sdiag.get("matched_count"),
            "missing_features": sdiag.get("missing_features") or [],
            "drift_warn_count": sdiag.get("drift_warn_count", 0),
            "drift_warnings": drift_warns,
        },
        "candidate_models_external_comparison": (model_compare_rows or [])[:8],
        "top_feature_importance": top_fi,
        "error_summary": err_summary,
    }
    q_sec = (
        f"\n\n[사용자 추가 질문]\n{user_question.strip()}\n"
        "위 질문에 대해서도 수치 근거를 들어 별도 섹션으로 구체적으로 답변해 주세요."
        if (user_question or "").strip()
        else ""
    )
    return (
        "당신은 제조 품질 통계·공정 데이터 사이언스 수석 엔지니어입니다.\n"
        "아래 JSON은 저장된 AutoML 모델을 별도의 외부 Test Data에 적용해 평가한 집계 요약입니다 "
        "(원본 데이터 행은 포함되지 않았습니다).\n\n"
        "```json\n"
        f"{json.dumps(payload, ensure_ascii=False, indent=2)}\n"
        "```\n\n"
        "아래 5개 항목을 현장 엔지니어가 바로 의사결정할 수 있도록 명확하고 완결된 한국어 마크다운으로 작성해 주세요:\n"
        "1. **외부 Test 실전 성능 평가**: 학습 시 Hold-out 기준 대비 유지/개선/저하 여부와 현장 투입 가능성 판정\n"
        "2. **데이터 드리프트·외삽 위험 진단**: 학습 범위 이탈·미지 범주·누락 변수가 예측 신뢰도에 미치는 영향\n"
        "3. **후보 모델 비교 및 모델 선택 권고**: 아티팩트 내 다른 모델로 교체할 필요가 있는지 근거 제시\n"
        "4. **핵심 영향 요인 기반 공정/비즈니스 개선 포인트**: 순열 중요도와 저장된 도메인/컬럼 설명을 연결해 해석\n"
        "5. **재학습·모니터링·DOE 실행 로드맵**: 현장에서 바로 실행할 우선순위 3가지"
        f"{q_sec}"
    )


def generate_external_eval_ai_commentary(
    model_info: Dict[str, Any],
    eval_res: Dict[str, Any],
    narrative_md: str,
    model_compare_rows: Optional[List[Dict[str, Any]]] = None,
    fi_rows: Optional[List[Dict[str, Any]]] = None,
    test_source_name: str = "외부 Test Data",
    mode_override: Optional[str] = None,
    api_key_override: Optional[str] = None,
    gemini_model_override: Optional[str] = None,
    internal_url_override: Optional[str] = None,
    internal_model_override: Optional[str] = None,
    user_question: str = "",
) -> Dict[str, Any]:
    """외부 Test 평가 결과에 대해 4모드(off / antigravity / gemini / internal) AI 자문 코멘트를 생성합니다."""
    q_extra = ""
    if (user_question or "").strip():
        q_extra = (
            f"\n\n---\n### 💬 추가 질문에 대한 오프라인 가이드\n"
            f"- **질문**: {user_question.strip()}\n"
            "- 현재 내장 규칙(오프라인) 모드이므로 위 종합 평가 지표·드리프트 진단·핵심 요인 순위를 기준으로 우선 점검하시고, "
            "맞춤형 심층 답변이 필요하면 **Antigravity SDK / Google Gemini API / 사내 LLM**을 선택하거나 위 프롬프트를 복사해 활용해 보세요."
        )
    fallback_text = (
        "📌 **내장 규칙 기반 외부 Test 전문가 해설 (Offline 단독 모드)**\n\n"
        + (narrative_md or "")
        + q_extra
    )
    prompt = build_external_eval_sanitized_prompt(
        model_info=model_info,
        eval_res=eval_res,
        model_compare_rows=model_compare_rows,
        fi_rows=fi_rows,
        test_source_name=test_source_name,
        user_question=user_question,
    )
    return _dispatch_llm_commentary(
        prompt=prompt,
        fallback_text=fallback_text,
        mode_override=mode_override,
        api_key_override=api_key_override,
        gemini_model_override=gemini_model_override,
        internal_url_override=internal_url_override,
        internal_model_override=internal_model_override,
    )
