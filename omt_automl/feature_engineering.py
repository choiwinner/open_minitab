# -*- coding: utf-8 -*-
"""
안전 선언형 피처 엔지니어링 및 도메인 사전 모듈 (omt_automl.feature_engineering)

핵심 설계 원칙:
1. 완전 옵션화: 데이터 설명/컬럼 사전이나 피처 엔지니어링을 사용하지 않아도 기존 워크플로우가 그대로 진행됩니다.
2. 제로 코드 실행 보안(No eval/exec): AI·규칙 모두 허용된 화이트리스트 연산자(ALLOWED_FE_OPS)의
   선언형 스펙(dict)만 생성하며, 타깃 열 참조나 미지원 연산은 즉시 차단합니다.
3. 데이터 누수 0%: group_mean_diff / group_ratio 등 통계 기반 파생 변수는 반드시 CV Fold 내부
   Train 데이터에서만 fit()하고 Test/신규 데이터에 transform()합니다.
4. 오프라인 완결성: AI API 연결이 불가능할 때도 일반 통계·규칙 기반 피처 엔지니어링과 3-Fold CV 검증이
   100% 독립 동작하며, AI 모드 실패 시 자동으로 일반 규칙 기반으로 안전 폴백합니다.
"""

import json
import re
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold, StratifiedKFold

try:
    import lightgbm as lgb
    _HAS_LGB_FE = True
except Exception:
    lgb = None
    _HAS_LGB_FE = False


# 허용된 안전 선언형 연산 화이트리스트 (임의 코드 실행 원천 차단)
ALLOWED_UNARY_OPS = ("log1p", "sqrt", "square")
ALLOWED_BINARY_OPS = ("ratio", "product", "diff", "sum", "abs_diff")
ALLOWED_GROUP_OPS = ("group_mean_diff", "group_ratio")
ALLOWED_FE_OPS = ALLOWED_UNARY_OPS + ALLOWED_BINARY_OPS + ALLOWED_GROUP_OPS


def sanitize_feature_name(raw_name: str, fallback: str = "fe_col") -> str:
    """파생 변수명을 안전하고 읽기 쉬운 식별자로 정규화합니다."""
    txt = re.sub(r"[^0-9A-Za-z가-힣_]+", "_", str(raw_name or "").strip()).strip("_")
    if not txt or txt[0].isdigit():
        txt = f"{fallback}_{txt}" if txt else fallback
    return txt[:48]


def describe_feature_spec(spec: Dict[str, Any]) -> str:
    """선언형 파생 변수 스펙을 엔지니어가 읽기 쉬운 수식 문자열로 변환합니다."""
    op = str(spec.get("op", "")).lower().strip()
    cols = [str(c) for c in (spec.get("cols") or [])]
    if op == "log1p" and len(cols) >= 1:
        return f"sign({cols[0]})·ln(1 + |{cols[0]}|)"
    if op == "sqrt" and len(cols) >= 1:
        return f"√max(0, {cols[0]})"
    if op == "square" and len(cols) >= 1:
        return f"({cols[0]})²"
    if op == "ratio" and len(cols) >= 2:
        return f"{cols[0]} / ({cols[1]} + ε)"
    if op == "product" and len(cols) >= 2:
        return f"{cols[0]} × {cols[1]}"
    if op == "diff" and len(cols) >= 2:
        return f"{cols[0]} - {cols[1]}"
    if op == "sum" and len(cols) >= 2:
        return f"{cols[0]} + {cols[1]}"
    if op == "abs_diff" and len(cols) >= 2:
        return f"|{cols[0]} - {cols[1]}|"
    if op == "group_mean_diff" and len(cols) >= 2:
        return f"{cols[0]} - 그룹평균({cols[0]} | {cols[1]})"
    if op == "group_ratio" and len(cols) >= 2:
        return f"{cols[0]} / 그룹평균({cols[0]} | {cols[1]})"
    return f"{op}({', '.join(cols)})"


def validate_feature_specs(
    specs: List[Dict[str, Any]],
    available_cols: List[str],
    num_cols: List[str],
    cat_cols: List[str],
    target_col: str,
) -> List[Dict[str, Any]]:
    """
    AI 또는 규칙이 생성한 파생 변수 스펙을 엄격하게 검증합니다.
    - 허용 연산자 외 차단, 타깃 열 포함(누수) 차단, 타입 불일치/중복 수식 제거.
    """
    avail_set = set(available_cols)
    num_set = set(num_cols)
    cat_set = set(cat_cols)
    valid_out: List[Dict[str, Any]] = []
    seen_sigs = set()
    used_names = set(available_cols)

    for raw in (specs or []):
        if not isinstance(raw, dict):
            continue
        op = str(raw.get("op", "")).lower().strip()
        if op not in ALLOWED_FE_OPS:
            continue
        cols = [str(c) for c in (raw.get("cols") or []) if str(c) in avail_set and str(c) != target_col]

        if op in ALLOWED_UNARY_OPS:
            if len(cols) < 1 or cols[0] not in num_set:
                continue
            cols = [cols[0]]
        elif op in ALLOWED_BINARY_OPS:
            if len(cols) < 2 or cols[0] not in num_set or cols[1] not in num_set or cols[0] == cols[1]:
                continue
            cols = [cols[0], cols[1]]
        elif op in ALLOWED_GROUP_OPS:
            if len(cols) < 2 or cols[0] not in num_set or cols[1] not in cat_set:
                continue
            cols = [cols[0], cols[1]]

        # 교환법칙 성립 연산(product, sum, abs_diff)은 (A,B)==(B,A) 중복 제거
        sig_cols = tuple(sorted(cols)) if op in ("product", "sum", "abs_diff") else tuple(cols)
        sig = (op, sig_cols)
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)

        base_nm = sanitize_feature_name(raw.get("name") or f"{cols[0]}_{op}" + (f"_{cols[1]}" if len(cols) > 1 else ""))
        nm = base_nm
        k = 2
        while nm in used_names:
            nm = f"{base_nm}_{k}"
            k += 1
        used_names.add(nm)

        clean_spec = {
            "name": nm,
            "op": op,
            "cols": cols,
            "formula": describe_feature_spec({"op": op, "cols": cols}),
            "rationale": str(raw.get("rationale") or "").strip()[:220],
            "source": str(raw.get("source") or "rule"),
        }
        valid_out.append(clean_spec)
    return valid_out


class FeatureEngineeringTransformer:
    """
    CV Fold 내부에서 fit()/transform()되는 누수 차단 선언형 파생 변수 변환기.
    - group_mean_diff / group_ratio의 그룹 평균은 반드시 fit(train_df)에서만 학습합니다.
    - 원본 컬럼만 있는 신규 DataFrame을 받아도 파생 변수를 자동으로 재계산합니다.
    """

    def __init__(self, specs: Optional[List[Dict[str, Any]]] = None):
        self.specs: List[Dict[str, Any]] = [dict(s) for s in (specs or []) if isinstance(s, dict)]
        self.output_cols_: List[str] = []
        self.group_stats_: Dict[str, Tuple[Dict[str, float], float]] = {}

    def fit(self, df: pd.DataFrame) -> "FeatureEngineeringTransformer":
        self.output_cols_ = []
        self.group_stats_ = {}
        if not self.specs or df is None or df.empty:
            return self

        work = df.loc[:, ~df.columns.duplicated()]
        for sp in self.specs:
            op = str(sp.get("op", "")).lower().strip()
            cols = [str(c) for c in (sp.get("cols") or [])]
            nm = str(sp.get("name", "")).strip()
            if not nm or op not in ALLOWED_FE_OPS:
                continue
            if any(c not in work.columns for c in cols):
                continue
            if op in ALLOWED_GROUP_OPS and len(cols) >= 2:
                num_c, cat_c = cols[0], cols[1]
                s_num = pd.to_numeric(work[num_c], errors="coerce").replace([np.inf, -np.inf], np.nan)
                s_cat = work[cat_c].where(work[cat_c].notna(), "_MISSING_").astype(str)
                global_mean = float(s_num.mean()) if s_num.notna().any() else 0.0
                if not np.isfinite(global_mean):
                    global_mean = 0.0
                tmp = pd.DataFrame({"g": s_cat, "v": s_num}).dropna(subset=["v"])
                gmap = {str(k): float(v) for k, v in tmp.groupby("g")["v"].mean().items()} if not tmp.empty else {}
                self.group_stats_[nm] = (gmap, global_mean)
            self.output_cols_.append(nm)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.specs or not self.output_cols_ or df is None or df.empty:
            return df
        work = df.loc[:, ~df.columns.duplicated()].copy()
        new_cols: Dict[str, np.ndarray] = {}

        def _num_arr(col_name: str) -> np.ndarray:
            if col_name not in work.columns:
                return np.zeros(len(work), dtype=float)
            return pd.to_numeric(work[col_name], errors="coerce").replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)

        for sp in self.specs:
            nm = str(sp.get("name", "")).strip()
            if nm not in self.output_cols_:
                continue
            op = str(sp.get("op", "")).lower().strip()
            cols = [str(c) for c in (sp.get("cols") or [])]

            if op == "log1p":
                a = _num_arr(cols[0])
                val = np.sign(a) * np.log1p(np.abs(a))
            elif op == "sqrt":
                a = _num_arr(cols[0])
                val = np.sqrt(np.maximum(0.0, a))
            elif op == "square":
                a = _num_arr(cols[0])
                val = np.clip(a, -1e6, 1e6) ** 2
            elif op == "ratio":
                a, b = _num_arr(cols[0]), _num_arr(cols[1])
                denom = np.where(np.abs(b) < 1e-6, np.where(b >= 0, 1e-6, -1e-6), b)
                val = np.clip(a / denom, -1e6, 1e6)
            elif op == "product":
                a, b = _num_arr(cols[0]), _num_arr(cols[1])
                val = np.clip(a * b, -1e9, 1e9)
            elif op == "diff":
                a, b = _num_arr(cols[0]), _num_arr(cols[1])
                val = a - b
            elif op == "sum":
                a, b = _num_arr(cols[0]), _num_arr(cols[1])
                val = a + b
            elif op == "abs_diff":
                a, b = _num_arr(cols[0]), _num_arr(cols[1])
                val = np.abs(a - b)
            elif op in ALLOWED_GROUP_OPS:
                a = _num_arr(cols[0])
                cat_c = cols[1]
                gmap, gmean = self.group_stats_.get(nm, ({}, 0.0))
                if cat_c in work.columns:
                    s_cat = work[cat_c].where(work[cat_c].notna(), "_MISSING_").astype(str).to_numpy()
                else:
                    s_cat = np.full(len(work), "_MISSING_", dtype=object)
                ref = np.array([gmap.get(str(g), gmean) for g in s_cat], dtype=float)
                if op == "group_mean_diff":
                    val = a - ref
                else:
                    denom = np.where(np.abs(ref) < 1e-6, 1e-6, ref)
                    val = np.clip(a / denom, -1e6, 1e6)
            else:
                continue

            val = np.where(np.isfinite(val), val, np.nan)
            new_cols[nm] = val

        if new_cols:
            aug = pd.DataFrame(new_cols, index=work.index)
            return pd.concat([work, aug], axis=1)
        return work

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)


# =====================================================================
# 1. 일반 통계·규칙 기반 자동 피처 엔지니어링 (완전 오프라인 · API 불필요)
# =====================================================================
# 일반(오프라인) 피처 엔지니어링 변환 종류 → 허용 연산 매핑 (사용자가 UI에서 종류별로 켜고 끌 수 있음)
RULE_FE_KINDS: Dict[str, Tuple[str, ...]] = {
    "dist": ("log1p", "sqrt"),                    # 분포 치우침 완화
    "poly": ("square",),                          # 2차 비선형 항
    "interact": ("ratio", "product", "diff", "sum", "abs_diff"),  # 변수 간 상호작용
    "group": ("group_mean_diff", "group_ratio"),  # 범주 그룹 평균 대비 편차
}
RULE_FE_KIND_LABELS: Dict[str, str] = {
    "dist": "분포 변환 (log1p·√)",
    "poly": "비선형 2차항 (x²)",
    "interact": "상호작용 (비율·곱·차이)",
    "group": "범주 그룹 평균 대비 편차",
}


def op_kind_label(op: str) -> str:
    """연산자를 엔지니어용 변환 종류 라벨로 변환합니다."""
    op_l = str(op or "").lower().strip()
    for k, ops in RULE_FE_KINDS.items():
        if op_l in ops:
            return RULE_FE_KIND_LABELS[k]
    return op_l


def generate_rule_based_candidates(
    df: pd.DataFrame,
    target_col: str,
    problem_type: str = "regression",
    column_descriptions: Optional[Dict[str, Dict[str, str]]] = None,
    max_candidates: int = 10,
    kinds: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """
    AI 연결 없이도 데이터 통계(왜도, 타깃 연관성, 핵심 범주 그룹 편차, 상호작용)를 분석해
    안전한 선언형 파생 변수 후보 목록을 자동 생성합니다.
    - kinds: 생성할 변환 종류 목록 (RULE_FE_KINDS의 키, None이면 전체)
    """
    if df is None or df.empty or target_col not in df.columns:
        return []
    sel_kinds = [k for k in (kinds if kinds is not None else list(RULE_FE_KINDS)) if k in RULE_FE_KINDS]
    if not sel_kinds:
        return []
    allowed_ops = {op for k in sel_kinds for op in RULE_FE_KINDS[k]}

    feat_cols = [c for c in df.columns if c != target_col]
    num_cols = [
        c for c in feat_cols
        if pd.api.types.is_numeric_dtype(df[c])
        and not pd.api.types.is_bool_dtype(df[c])
        and df[c].nunique(dropna=True) > 2
    ]
    cat_cols = [
        c for c in feat_cols
        if (not pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c]))
        and 2 <= df[c].nunique(dropna=True) <= 150
    ]
    if not num_cols:
        return []

    col_desc = column_descriptions or {}

    def _lbl(c: str) -> str:
        d = (col_desc.get(c) or {}).get("desc", "").strip()
        return f"{c}({d})" if d else c

    # 타깃 연관도 기준으로 핵심 수치 변수 순위 산출
    if problem_type == "regression":
        y_num = pd.to_numeric(df[target_col], errors="coerce")
    else:
        y_codes, _ = pd.factorize(df[target_col].astype(str))
        y_num = pd.Series(y_codes, index=df.index, dtype=float)

    rel_scores: List[Tuple[str, float]] = []
    skew_list: List[Tuple[str, float]] = []      # 강한 오른쪽 치우침 (log1p 대상)
    mild_skew_list: List[Tuple[str, float]] = []  # 중간 오른쪽 치우침 + 음수 없음 (√ 대상)
    for c in num_cols:
        s = pd.to_numeric(df[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
        if s.dropna().nunique() < 3:
            continue
        r = abs(float(s.corr(y_num))) if y_num.notna().any() else 0.0
        if not np.isfinite(r):
            r = 0.0
        rel_scores.append((c, r))
        sk = float(s.skew()) if s.dropna().shape[0] >= 5 else 0.0
        if not np.isfinite(sk):
            continue
        # 로그·제곱근은 오른쪽(양의) 치우침 완화에만 효과가 있으므로 양의 왜도만 대상
        if sk >= 1.5:
            skew_list.append((c, sk))
        elif sk >= 0.75 and float(s.min()) >= 0:
            mild_skew_list.append((c, sk))

    rel_scores.sort(key=lambda kv: kv[1], reverse=True)
    skew_list.sort(key=lambda kv: kv[1], reverse=True)
    mild_skew_list.sort(key=lambda kv: kv[1], reverse=True)
    top_nums = [c for c, _ in rel_scores[:4]]

    raw_specs: List[Dict[str, Any]] = []

    # (1) 강한 치우침(왜도) 완화용 log1p 변환 (상위 2개) + 중간 치우침 √ 변환 (상위 1개)
    for c, sk in skew_list[:2]:
        raw_specs.append({
            "name": f"{c}_log1p",
            "op": "log1p",
            "cols": [c],
            "rationale": f"{_lbl(c)}의 강한 오른쪽 치우침(왜도 {sk:+.2f})을 완화해 선형·신경망 학습 안정성 개선",
            "source": "rule",
        })
    for c, sk in mild_skew_list[:1]:
        raw_specs.append({
            "name": f"{c}_sqrt",
            "op": "sqrt",
            "cols": [c],
            "rationale": f"{_lbl(c)}의 중간 정도 오른쪽 치우침(왜도 {sk:+.2f})을 제곱근으로 부드럽게 완화",
            "source": "rule",
        })

    # (2) 핵심 수치 변수 × 범주 변수 그룹 평균 대비 편차 (Fold 내부 누수 차단 · 우선 배정)
    if top_nums and cat_cols:
        # 타깃 평균 차이가 가장 큰 대표 범주 변수 선택
        best_g_col = cat_cols[0]
        if len(cat_cols) > 1 and y_num.notna().any():
            best_g_spread = -1.0
            for gc in cat_cols:
                try:
                    tmp_g = pd.DataFrame({"g": df[gc].astype(str), "y": y_num}).dropna(subset=["y"])
                    g_means = tmp_g.groupby("g")["y"].mean()
                    spread = float(g_means.std()) if len(g_means) >= 2 else 0.0
                    if np.isfinite(spread) and spread > best_g_spread:
                        best_g_spread = spread
                        best_g_col = gc
                except Exception:
                    continue
        for c_num in top_nums[:2]:
            raw_specs.append({
                "name": f"{c_num}_vs_{best_g_col}_mean",
                "op": "group_mean_diff",
                "cols": [c_num, best_g_col],
                "rationale": f"같은 {_lbl(best_g_col)} 그룹 평균 대비 {_lbl(c_num)}의 상대적 높낮이(편차) 포착",
                "source": "rule",
            })
        # 양수 전용 핵심 변수는 그룹 평균 대비 '배율(비)'도 제안 (스케일이 다른 그룹 간 비교에 유리)
        c_top = top_nums[0]
        s_top = pd.to_numeric(df[c_top], errors="coerce")
        if s_top.notna().any() and float(s_top.min()) > 0:
            raw_specs.append({
                "name": f"{c_top}_ratio_{best_g_col}_mean",
                "op": "group_ratio",
                "cols": [c_top, best_g_col],
                "rationale": f"같은 {_lbl(best_g_col)} 그룹 평균 대비 {_lbl(c_top)}의 배율(1보다 크면 그룹 평균 초과)",
                "source": "rule",
            })

    # (3) 최상위 핵심 수치 변수의 2차 비선형 항
    if top_nums:
        c0 = top_nums[0]
        raw_specs.append({
            "name": f"{c0}_sq",
            "op": "square",
            "cols": [c0],
            "rationale": f"최상위 영향 변수 {_lbl(c0)}의 곡선형(2차) 비선형 관계 보강",
            "source": "rule",
        })

    # (4) 핵심 상위 수치 변수 쌍의 비율(ratio) · 상호작용 곱(product) · 유사 스케일 차이(diff)
    if len(top_nums) >= 2:
        pairs = [(top_nums[0], top_nums[1])]
        if len(top_nums) >= 3:
            pairs.append((top_nums[0], top_nums[2]))
            pairs.append((top_nums[1], top_nums[2]))
        for a, b in pairs[:3]:
            raw_specs.append({
                "name": f"{a}_per_{b}",
                "op": "ratio",
                "cols": [a, b],
                "rationale": f"타깃 핵심 변수 {_lbl(a)}와 {_lbl(b)}의 상대 비율(비선형 효율/밀도 지표)",
                "source": "rule",
            })
            raw_specs.append({
                "name": f"{a}_x_{b}",
                "op": "product",
                "cols": [a, b],
                "rationale": f"{_lbl(a)}와 {_lbl(b)}의 동시 상승·결합 상호작용 효과 포착",
                "source": "rule",
            })
            # 두 변수의 스케일이 5배 이내로 유사하면 차이(diff)도 제안
            sa = float(pd.to_numeric(df[a], errors="coerce").abs().median() or 1.0)
            sb = float(pd.to_numeric(df[b], errors="coerce").abs().median() or 1.0)
            if 0.2 <= (sa / max(1e-6, sb)) <= 5.0:
                raw_specs.append({
                    "name": f"{a}_minus_{b}",
                    "op": "diff",
                    "cols": [a, b],
                    "rationale": f"유사 스케일 변수 {_lbl(a)}와 {_lbl(b)}의 편차(차이) 포착",
                    "source": "rule",
                })

    raw_specs = [sp for sp in raw_specs if sp["op"] in allowed_ops]
    valid = validate_feature_specs(raw_specs, feat_cols, num_cols, cat_cols, target_col)
    return valid[: max(1, int(max_candidates or 10))]


# =====================================================================
# 2. AI 도메인 기반 피처 엔지니어링 제안 (옵션 · 실패 시 일반 규칙 자동 폴백)
# =====================================================================
def _extract_json_array_from_text(text: str) -> Optional[List[Dict[str, Any]]]:
    """LLM 응답 문자열에서 JSON 배열을 안전하게 추출합니다."""
    if not text:
        return None
    cleaned = re.sub(r"```(?:json)?", "", text, flags=re.IGNORECASE).replace("```", "").strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, list):
            return parsed
        if isinstance(parsed, dict):
            for k in ("features", "candidates", "columns", "items"):
                if isinstance(parsed.get(k), list):
                    return parsed[k]
    except Exception:
        pass
    m = re.search(r"\[[\s\S]*\]", cleaned)
    if m:
        try:
            parsed = json.loads(m.group(0))
            if isinstance(parsed, list):
                return parsed
        except Exception:
            pass
    return None


def _call_llm_for_json(
    prompt: str,
    mode: str = "gemini",
    api_key_override: str = "",
    gemini_model_override: str = "",
    internal_url_override: str = "",
    internal_model_override: str = "",
) -> Tuple[bool, str, str]:
    """기존 llm_assist 설정을 재사용해 Gemini 또는 사내 LLM에서 JSON 응답을 받아옵니다."""
    from omt_automl.llm_assist import (
        _extract_http_error,
        _generate_gemini_complete,
        _resolve_gemini_api_key,
        load_llm_config,
    )

    cfg = load_llm_config()
    m = str(mode or "gemini").lower().strip()

    if m == "gemini":
        gem_cfg = cfg.get("gemini", {})
        api_key = _resolve_gemini_api_key(api_key_override)
        if not api_key:
            return False, "Gemini API Key가 설정되어 있지 않습니다.", "gemini"
        model_name = (gemini_model_override or gem_cfg.get("model") or "gemini-2.5-flash").strip()
        if model_name.startswith("models/"):
            model_name = model_name.split("/", 1)[1]
        try:
            ok, sc, txt, _fr, _cnt = _generate_gemini_complete(model_name, api_key, prompt, gem_cfg, timeout_sec=60)
            if ok:
                return True, txt, f"Google Gemini ({model_name})"
            return False, f"HTTP {sc} · {txt}", f"Google Gemini ({model_name})"
        except Exception as e:
            return False, f"Gemini 호출 오류 ({type(e).__name__}): {e}", f"Google Gemini ({model_name})"

    if m == "internal":
        from urllib.parse import urlparse
        int_cfg = cfg.get("internal", {})
        base_url = (internal_url_override or int_cfg.get("base_url", "http://localhost:8000/v1/chat/completions")).strip()
        pu = urlparse(base_url)
        host_l = (pu.hostname or "").lower()
        if pu.scheme not in ("http", "https") or not host_l or host_l in ("169.254.169.254", "metadata.google.internal"):
            return False, "허용되지 않는 사내 LLM URL입니다.", "internal"
        if not base_url.endswith("/chat/completions"):
            base_url = base_url.rstrip("/") + "/chat/completions"
        model_name = (internal_model_override or int_cfg.get("model", "qwen2.5-72b-instruct")).strip()
        api_key = (api_key_override or "").strip() or str(int_cfg.get("api_key", "EMPTY")).strip()
        headers = {"Content-Type": "application/json"}
        if api_key and api_key != "EMPTY":
            headers["Authorization"] = f"Bearer {api_key}"
        payload = {
            "model": model_name,
            "messages": [
                {"role": "system", "content": "당신은 제조·품질 데이터 사이언스 피처 엔지니어링 전문가입니다. 반드시 유효한 JSON 배열만 응답하세요."},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.2,
            "max_tokens": 2048,
        }
        try:
            resp = requests.post(base_url, headers=headers, json=payload, timeout=60, verify=bool(int_cfg.get("verify_ssl", False)))
            if not resp.ok:
                return False, f"HTTP {resp.status_code} · {_extract_http_error(resp)}", f"사내 LLM ({model_name})"
            data = resp.json()
            txt = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
            if txt.strip():
                return True, txt, f"사내 LLM ({model_name})"
            return False, "사내 LLM 응답이 비어 있습니다.", f"사내 LLM ({model_name})"
        except Exception as e:
            return False, f"사내 LLM 연결 오류 ({type(e).__name__}): {e}", f"사내 LLM ({model_name})"

    if m == "antigravity":
        from omt_automl.llm_assist import _call_antigravity_sdk
        agy_model = (gemini_model_override or "").strip() or None
        label = f"Antigravity SDK ({agy_model or 'auto'})"
        try:
            ok, out = _call_antigravity_sdk(prompt, model_name=agy_model, timeout_sec=180)
            return (True, out, label) if ok else (False, out, label)
        except Exception as e:
            return False, f"Antigravity 호출 오류 ({type(e).__name__}): {e}", label

    return False, f"지원하지 않는 LLM 모드({m})", m


def _split_fe_column_kinds(df: pd.DataFrame, target_col: str) -> Tuple[List[str], List[str], List[str]]:
    """피처 엔지니어링 대상 입력 열 / 수치형 열 / 범주형 열을 분류합니다."""
    feat_cols = [c for c in df.columns if c != target_col]
    num_cols = [
        c for c in feat_cols
        if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c]) and df[c].nunique(dropna=True) > 2
    ]
    cat_cols = [
        c for c in feat_cols
        if (not pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c]))
        and 2 <= df[c].nunique(dropna=True) <= 150
    ]
    return feat_cols, num_cols, cat_cols


def build_ai_fe_prompt(
    df: pd.DataFrame,
    target_col: str,
    problem_type: str = "regression",
    dataset_description: str = "",
    column_descriptions: Optional[Dict[str, Dict[str, str]]] = None,
    max_candidates: int = 8,
) -> str:
    """
    AI 피처 엔지니어링 요청 프롬프트를 생성합니다.
    원본 데이터 행은 절대 포함하지 않고 컬럼명·설명·단위·집계 통계(평균/최소/최대/왜도/고유값 수)만 담습니다.
    UI의 '전송 내용 미리보기'에서도 동일 함수를 사용해 실제 전송 내용과 100% 일치시킵니다.
    """
    feat_cols, num_cols, cat_cols = _split_fe_column_kinds(df, target_col)
    col_meta = []
    cd = column_descriptions or {}
    for c in feat_cols:
        s = df[c]
        entry: Dict[str, Any] = {
            "column": c,
            "kind": "numeric" if c in num_cols else ("categorical" if c in cat_cols else "other"),
            "nunique": int(s.nunique(dropna=True)),
            "desc": (cd.get(c) or {}).get("desc", ""),
            "unit": (cd.get(c) or {}).get("unit", ""),
        }
        if c in num_cols:
            sn = pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
            if not sn.empty:
                entry["mean"] = round(float(sn.mean()), 3)
                entry["min"] = round(float(sn.min()), 3)
                entry["max"] = round(float(sn.max()), 3)
                sk = float(sn.skew()) if len(sn) >= 5 else 0.0
                entry["skew"] = round(sk, 2) if np.isfinite(sk) else 0.0
        col_meta.append(entry)

    return (
        "당신은 제조·품질·도메인 데이터 사이언스 피처 엔지니어링 수석 전문가입니다.\n"
        "아래의 도메인 설명과 컬럼 요약(원본 데이터 행 미포함)을 보고 예측 성능과 해석력을 높일 수 있는 "
        f"파생 변수 후보를 최대 {max_candidates}개 JSON 배열로만 제안해 주세요.\n\n"
        "[보안 및 형식 규칙]\n"
        "- 절대로 파이썬 코드를 쓰지 말고, 오직 아래 허용된 연산자(op)만 사용하는 JSON 배열을 반환하세요.\n"
        "- 허용 단항 연산(cols에 numeric 1개): \"log1p\", \"sqrt\", \"square\"\n"
        "- 허용 이항 연산(cols에 서로 다른 numeric 2개): \"ratio\", \"product\", \"diff\", \"sum\", \"abs_diff\"\n"
        "- 허용 그룹 연산(cols에 [numeric 1개, categorical 1개]): \"group_mean_diff\", \"group_ratio\"\n"
        f"- 타깃 변수('{target_col}')는 절대 cols에 넣지 마세요.\n"
        "- 물리적·도메인적으로 의미가 있는 조합(예: 밀도=질량/부피, 효율=출력/입력, 단위 면적당 값)을 우선 제안하세요.\n"
        "- 출력 JSON 스키마 예시:\n"
        '[{"name":"영문_또는_한글_변수명","op":"ratio","cols":["A","B"],"rationale":"물리적/도메인 근거 1문장"}]\n\n'
        f"[예측 목표]\n타깃: {target_col} ({problem_type})\n"
        f"[데이터 전체 설명]\n{dataset_description or '(별도 설명 미입력 — 컬럼명과 통계 특성으로 추론)'}\n\n"
        f"[입력 컬럼 요약 JSON]\n{json.dumps(col_meta, ensure_ascii=False, indent=2)}\n"
    )


def generate_ai_fe_candidates(
    df: pd.DataFrame,
    target_col: str,
    problem_type: str = "regression",
    dataset_description: str = "",
    column_descriptions: Optional[Dict[str, Dict[str, str]]] = None,
    llm_mode: str = "gemini",
    api_key_override: str = "",
    gemini_model_override: str = "",
    internal_url_override: str = "",
    internal_model_override: str = "",
    max_candidates: int = 8,
    merge_rule_candidates: bool = False,
    rule_kinds: Optional[List[str]] = None,
    rule_max_candidates: int = 10,
) -> Dict[str, Any]:
    """
    도메인 설명 + 컬럼 사전 + 집계 통계(원본 행 미포함)를 바탕으로 AI에게 안전한 선언형 파생 변수를 제안받습니다.
    - merge_rule_candidates=True: AI 제안 + 일반 통계·규칙 후보를 함께(하이브리드) CV 검증 대상으로 반환
    - AI 호출 불가·오류·유효 후보 0건 시 자동으로 일반 통계·규칙 기반 피처 엔지니어링으로 안전 폴백합니다.
    """
    feat_cols, num_cols, cat_cols = _split_fe_column_kinds(df, target_col)
    prompt = build_ai_fe_prompt(
        df, target_col, problem_type, dataset_description, column_descriptions, max_candidates
    )

    ok, resp_text, engine_label = _call_llm_for_json(
        prompt=prompt,
        mode=llm_mode,
        api_key_override=api_key_override,
        gemini_model_override=gemini_model_override,
        internal_url_override=internal_url_override,
        internal_model_override=internal_model_override,
    )

    def _rule_list() -> List[Dict[str, Any]]:
        return generate_rule_based_candidates(
            df, target_col, problem_type=problem_type, column_descriptions=column_descriptions,
            max_candidates=rule_max_candidates, kinds=rule_kinds,
        )

    if ok:
        arr = _extract_json_array_from_text(resp_text) or []
        for item in arr:
            if isinstance(item, dict):
                item["source"] = "ai"
        validated = validate_feature_specs(arr, feat_cols, num_cols, cat_cols, target_col)[:max_candidates]
        if validated:
            n_ai = len(validated)
            n_rule = 0
            final = validated
            if merge_rule_candidates:
                # AI 후보를 우선 배치하고 규칙 후보 중 수식이 겹치지 않는 것만 추가 (validate가 중복 제거)
                final = validate_feature_specs(validated + _rule_list(), feat_cols, num_cols, cat_cols, target_col)
                n_rule = sum(1 for c in final if c.get("source") != "ai")
            merge_txt = f" + 일반 규칙 후보 {n_rule}개(하이브리드)" if merge_rule_candidates else ""
            return {
                "candidates": final,
                "used_mode": "ai",
                "engine_label": engine_label,
                "fallback_used": False,
                "ai_count": n_ai,
                "rule_count": n_rule,
                "message": f"✨ [{engine_label}] AI 도메인 제안 {n_ai}개{merge_txt}를 안전 검증했습니다.",
            }
        err_reason = "AI 응답에서 허용 연산·유효 컬럼 조건을 만족하는 파생 변수를 찾지 못했습니다."
    else:
        err_reason = resp_text

    # AI 실패 시 일반 통계·규칙 기반 자동 폴백
    rule_cands = _rule_list()
    return {
        "candidates": rule_cands,
        "used_mode": "rule_fallback",
        "engine_label": f"{engine_label} → 오프라인 규칙 폴백",
        "fallback_used": True,
        "ai_count": 0,
        "rule_count": len(rule_cands),
        "fallback_reason": str(err_reason)[:300],
        "message": f"⚠️ AI 연결/응답 실패 → 일반 통계·규칙 기반 후보 {len(rule_cands)}개로 자동 전환했습니다. (사유: {str(err_reason)[:140]})",
    }


def draft_column_descriptions_with_ai(
    df: pd.DataFrame,
    dataset_description: str = "",
    llm_mode: str = "off",
    api_key_override: str = "",
    gemini_model_override: str = "",
    internal_url_override: str = "",
    internal_model_override: str = "",
) -> Dict[str, Any]:
    """
    1단계 옵션 기능: 컬럼명과 집계 통계(원본 행 미포함)만으로 컬럼 설명·단위 초안을 작성합니다.
    llm_mode='off'이거나 AI 호출 실패 시 오프라인 휴리스틱 초안을 생성합니다.
    """
    cols = [str(c) for c in df.columns]
    # 기본 오프라인 초안 (컬럼명·통계 기반 힌트)
    offline_map: Dict[str, Dict[str, str]] = {}
    for c in cols:
        s = df[c]
        is_num = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
        low = c.lower()
        unit = ""
        if any(k in low for k in ("temp", "온도")):
            unit = "°C"
        elif any(k in low for k in ("press", "압력")):
            unit = "Torr/bar"
        elif any(k in low for k in ("rate", "ratio", "pct", "비율", "수율", "lstat", "ptratio")):
            unit = "%"
        elif any(k in low for k in ("time", "sec", "시간")):
            unit = "sec"
        elif any(k in low for k in ("nm", "두께")):
            unit = "nm"
        desc = f"{'연속 수치형' if is_num else '범주/문자형'} 항목 (고유값 {int(s.nunique(dropna=True))}개)"
        offline_map[c] = {"desc": desc, "unit": unit}

    if str(llm_mode or "off").lower().strip() == "off":
        return {
            "descriptions": offline_map,
            "used_ai": False,
            "message": "📐 오프라인 규칙 기반 컬럼 설명 초안을 채웠습니다. 필요한 항목만 자유롭게 수정하세요.",
        }

    col_summary = []
    for c in cols[:40]:
        s = df[c]
        is_num = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
        item: Dict[str, Any] = {"column": c, "dtype": str(s.dtype), "nunique": int(s.nunique(dropna=True))}
        if is_num:
            sn = pd.to_numeric(s, errors="coerce").dropna()
            if not sn.empty:
                item["min"] = round(float(sn.min()), 3)
                item["max"] = round(float(sn.max()), 3)
        col_summary.append(item)

    prompt = (
        "아래 데이터셋의 컬럼명과 타입·범위 요약(원본 행 미포함)을 보고 각 컬럼의 한국어 의미(desc)와 추정 단위(unit)를 "
        "간결한 JSON 배열로 작성해 주세요. 확실하지 않으면 추측임을 짧게 표시하거나 빈 단위로 두세요.\n"
        '출력 형식: [{"column":"컬럼명","desc":"15자~40자 핵심 설명","unit":"단위 또는 빈문자열"}]\n\n'
        f"[데이터 설명]\n{dataset_description or '(미입력)'}\n"
        f"[컬럼 요약]\n{json.dumps(col_summary, ensure_ascii=False, indent=2)}\n"
    )
    ok, txt, eng = _call_llm_for_json(
        prompt=prompt,
        mode=llm_mode,
        api_key_override=api_key_override,
        gemini_model_override=gemini_model_override,
        internal_url_override=internal_url_override,
        internal_model_override=internal_model_override,
    )
    if ok:
        arr = _extract_json_array_from_text(txt) or []
        merged = dict(offline_map)
        hit = 0
        for row in arr:
            if isinstance(row, dict) and str(row.get("column", "")) in merged:
                cn = str(row["column"])
                merged[cn] = {
                    "desc": str(row.get("desc") or merged[cn]["desc"]).strip()[:120],
                    "unit": str(row.get("unit") or "").strip()[:24],
                }
                hit += 1
        if hit > 0:
            return {
                "descriptions": merged,
                "used_ai": True,
                "message": f"✨ [{eng}] {hit}개 컬럼 설명 초안을 자동 작성했습니다. 내용을 검토·수정해 보세요.",
            }

    return {
        "descriptions": offline_map,
        "used_ai": False,
        "message": f"⚠️ AI 초안 작성 실패({txt[:100]}) → 오프라인 기본 초안으로 대체했습니다.",
    }


# =====================================================================
# 3. 3-Fold CV 파생 변수 자동 검증기 (Train 분할 내부 전용 · 누수 0%)
# =====================================================================
def _quick_cv_score(
    train_df: pd.DataFrame,
    y_arr: np.ndarray,
    feature_cols: List[str],
    problem_type: str,
    n_classes: int,
    specs: List[Dict[str, Any]],
    splits: List[Tuple[np.ndarray, np.ndarray]],
) -> float:
    """경량 3-Fold CV로 파생 변수 스펙 적용 시 검증 점수(높을수록 좋음)를 빠르게 측정합니다."""
    from omt_automl.engine_runner import TabularPreprocessor, compute_eval_score

    metric = "root_mean_squared_error" if problem_type == "regression" else ("roc_auc" if problem_type == "binary" else "accuracy")
    n = len(train_df)
    oof = np.zeros((n, n_classes if problem_type == "multiclass" else 1), dtype=float)
    seen = np.zeros(n, dtype=bool)

    for tr_i, va_i in splits:
        tr_sub = train_df.iloc[tr_i]
        va_sub = train_df.iloc[va_i]
        fe = FeatureEngineeringTransformer(specs)
        tr_aug = fe.fit_transform(tr_sub)
        va_aug = fe.transform(va_sub)
        ext_cols = feature_cols + fe.output_cols_

        prep = TabularPreprocessor(
            numeric_scaler="robust",
            categorical_encoder="auto",
            problem_type=problem_type,
            n_classes=n_classes,
            random_seed=42,
        )
        X_tr = prep.fit_transform(tr_aug, ext_cols, y=y_arr[tr_i])
        X_va = prep.transform(va_aug)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if _HAS_LGB_FE and lgb is not None:
                kw = dict(n_estimators=60, learning_rate=0.07, num_leaves=15, min_child_samples=max(3, min(12, len(X_tr) // 8)),
                          subsample=0.85, colsample_bytree=0.85, random_state=42, n_jobs=2, verbose=-1, force_col_wise=True)
                if problem_type == "regression":
                    est = lgb.LGBMRegressor(**kw)
                else:
                    kw["objective"] = "binary" if problem_type == "binary" else "multiclass"
                    if problem_type == "multiclass":
                        kw["num_class"] = max(2, n_classes)
                    est = lgb.LGBMClassifier(**kw)
            else:
                est = Ridge(alpha=1.0) if problem_type == "regression" else LogisticRegression(max_iter=400)
            est.fit(X_tr, y_arr[tr_i])

            if problem_type == "regression":
                oof[va_i] = np.asarray(est.predict(X_va), dtype=float).reshape(-1, 1)
            else:
                proba = np.asarray(est.predict_proba(X_va), dtype=float)
                if problem_type == "binary":
                    oof[va_i] = proba[:, -1].reshape(-1, 1)
                else:
                    full_p = np.full((len(va_i), n_classes), 1e-6, dtype=float)
                    cls_a = getattr(est, "classes_", None)
                    if cls_a is not None:
                        for ci, cv in enumerate(cls_a):
                            if 0 <= int(cv) < n_classes and ci < proba.shape[1]:
                                full_p[:, int(cv)] = proba[:, ci]
                    else:
                        full_p[:, : min(n_classes, proba.shape[1])] = proba[:, :n_classes]
                    oof[va_i] = full_p
            seen[va_i] = True

    if not np.any(seen):
        return -1e9
    return float(compute_eval_score(y_arr[seen], oof[seen], problem_type, metric))


def evaluate_fe_candidates_cv(
    train_df: pd.DataFrame,
    target_col: str,
    problem_type: str,
    candidates: List[Dict[str, Any]],
    random_seed: int = 42,
) -> Dict[str, Any]:
    """
    Train 분할 데이터에서만 3-Fold CV로 각 파생 변수 후보의 실제 성능 개선 폭(Δ)을 검증합니다.
    - 개선된(delta > 0) 후보만 '추천 채택' 표시하며, 통합 적용 시 CV 점수도 함께 계산합니다.
    """
    if train_df is None or train_df.empty or not candidates or target_col not in train_df.columns:
        return {
            "baseline_score": None,
            "combined_score": None,
            "metric_label": "",
            "evaluated": [],
            "recommended_names": [],
        }

    # 빠른 검증을 위해 3,000행 초과 시 표본 추출
    work = train_df if len(train_df) <= 3000 else train_df.sample(n=3000, random_state=random_seed)
    work = work.reset_index(drop=True)
    feature_cols = [c for c in work.columns if c != target_col]

    if problem_type == "regression":
        y_arr = pd.to_numeric(work[target_col], errors="coerce").to_numpy(dtype=float)
        valid_mask = np.isfinite(y_arr)
        work = work.loc[valid_mask].reset_index(drop=True)
        y_arr = y_arr[valid_mask]
        n_classes = 1
        metric_label = "CV -RMSE (클수록 오차 작음)"
    else:
        cats = sorted(work[target_col].astype(str).unique().tolist())
        ymap = {v: i for i, v in enumerate(cats)}
        y_arr = np.array([ymap.get(str(v), 0) for v in work[target_col]], dtype=int)
        n_classes = max(2, len(cats))
        metric_label = "CV ROC AUC" if problem_type == "binary" else "CV 정확도"

    n = len(work)
    if n < 15:
        return {
            "baseline_score": None,
            "combined_score": None,
            "metric_label": metric_label,
            "evaluated": candidates,
            "recommended_names": [],
        }

    n_splits = 3
    if problem_type != "regression":
        _, cnts = np.unique(y_arr, return_counts=True)
        n_splits = min(3, int(np.min(cnts)))
    if n_splits < 2:
        splits = list(KFold(n_splits=2, shuffle=True, random_state=random_seed).split(work))
    else:
        splitter = (
            StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_seed)
            if problem_type != "regression"
            else KFold(n_splits=n_splits, shuffle=True, random_state=random_seed)
        )
        splits = list(splitter.split(work, y_arr))

    base_sc = _quick_cv_score(work, y_arr, feature_cols, problem_type, n_classes, [], splits)
    evaluated: List[Dict[str, Any]] = []
    rec_specs: List[Dict[str, Any]] = []

    for sp in candidates:
        sc = _quick_cv_score(work, y_arr, feature_cols, problem_type, n_classes, [sp], splits)
        delta = sc - base_sc
        improved = bool(delta > 1e-4)
        item = dict(sp)
        item["cv_score"] = round(sc, 5)
        item["cv_delta"] = round(delta, 5)
        item["improved"] = improved
        evaluated.append(item)
        if improved:
            rec_specs.append(item)

    evaluated.sort(key=lambda r: float(r.get("cv_delta", -1e9)), reverse=True)

    # 탐욕적 전진 선택(Greedy Forward Selection):
    # 개별로는 개선되었더라도 함께 넣으면 중복/과적합으로 점수가 떨어지는 후보를 걸러내어
    # 통합 CV 성능이 실제로 향상되는 시너지 조합만 기본 추천 채택합니다.
    improved_pool = [r for r in evaluated if r["improved"]][:6]
    rec_specs: List[Dict[str, Any]] = []
    comb_sc = base_sc
    for cand in improved_pool:
        trial_specs = rec_specs + [cand]
        trial_sc = (
            float(cand["cv_score"])
            if not rec_specs
            else _quick_cv_score(work, y_arr, feature_cols, problem_type, n_classes, trial_specs, splits)
        )
        if trial_sc > comb_sc + 1e-4:
            rec_specs.append(cand)
            comb_sc = trial_sc
    rec_names = [r["name"] for r in rec_specs]
    rec_set = set(rec_names)
    for r in evaluated:
        r["recommended"] = r["name"] in rec_set

    return {
        "baseline_score": round(base_sc, 5),
        "combined_score": round(comb_sc, 5),
        "combined_delta": round(comb_sc - base_sc, 5),
        "metric_label": metric_label,
        "evaluated": evaluated,
        "recommended_names": rec_names,
    }
