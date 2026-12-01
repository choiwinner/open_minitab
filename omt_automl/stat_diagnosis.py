# -*- coding: utf-8 -*-
"""
Open Minitab × AutoML 데이터 프로파일러 및 Minitab 통계 사전진단 모듈 (omt_automl.stat_diagnosis)
- 변수-타깃 유형별 정규 통계 검정 매트릭스 적용:
  * (수치 X, 수치 Y) → Pearson / Spearman
  * (범주 X, 수치 Y) → One-way ANOVA + 자유도 보정 효과크기(ω²)
  * (수치 X, 범주 Y) → One-way ANOVA (클래스별 X 분포 비교 + ω²)
  * (범주 X, 범주 Y) → 카이제곱 검정 + 편향 보정 Cramér's V
- 분류 타깃 결측치(-1) 오염 차단, ID 정규식 단어 경계 강화, 시계열 정렬 후 드리프트 진단
"""
import io
import json
import math
import os
import re
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats

import omt_stats


_ID_NAME_RE = re.compile(r"(^|[\s_\-])(id|serial|uuid|seq|index)$|^id[\s_\-]|바코드|웨이퍼id|일련번호", re.I)
_TIME_NAME_RE = re.compile(r"(일시|시각|날짜|시간$|date|datetime|timestamp|_time$|^time_)", re.I)
_GROUP_NAME_RE = re.compile(r"(^|[\s_\-])(lot|batch|wafer_lot|group)([\s_\-]|$)|로트|배치", re.I)
_LEAK_NAME_RE = re.compile(r"(사후|누수|leak|판정|검출|post_)", re.I)


def _load_max_diag_rows() -> int:
    policy_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "config", "policy.json")
    try:
        with open(policy_path, "r", encoding="utf-8") as f:
            pol = json.load(f)
            return int(pol.get("adaptive_tiers", {}).get("max_rows_for_diagnosis", 12000))
    except Exception:
        return 12000


def _clean_json_val(obj: Any) -> Any:
    """NaN/Inf 및 NumPy 스칼라를 표준 JSON 안전 값으로 재귀 정제합니다."""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        return None if (math.isnan(fv) or math.isinf(fv)) else fv
    if isinstance(obj, dict):
        return {str(k): _clean_json_val(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json_val(v) for v in obj]
    return obj


def _omega_sq_root(groups: List[np.ndarray], all_vals: np.ndarray) -> float:
    """고카디널리티 과대추정을 억제한 자유도 보정 효과크기 sqrt(omega^2)를 계산합니다."""
    k = len(groups)
    n = len(all_vals)
    if k < 2 or n <= k:
        return 0.0
    grand_mean = float(np.mean(all_vals))
    ss_tot = float(np.sum((all_vals - grand_mean) ** 2))
    if ss_tot <= 1e-12:
        return 0.0
    ss_btw = float(sum(len(g) * ((float(np.mean(g)) - grand_mean) ** 2) for g in groups))
    ss_err = max(0.0, ss_tot - ss_btw)
    ms_err = ss_err / max(1, n - k)
    omega_sq = (ss_btw - (k - 1) * ms_err) / max(1e-12, ss_tot + ms_err)
    return float(np.sqrt(max(0.0, min(1.0, omega_sq))))


def _bias_corrected_cramers_v(ct: pd.DataFrame) -> tuple[float, float, float]:
    """분할표에 대한 카이제곱 통계량, p-value, Bergsma(2013) 편향 보정 Cramér's V를 계산합니다."""
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        return 0.0, 1.0, 0.0
    chi2, p_val, _, _ = stats.chi2_contingency(ct.to_numpy(dtype=float))
    n = float(ct.to_numpy(dtype=float).sum())
    if n <= 1.0:
        return float(chi2), float(p_val), 0.0
    phi2 = float(chi2) / n
    r, k = ct.shape
    phi2_corr = max(0.0, phi2 - ((k - 1) * (r - 1)) / max(1.0, n - 1.0))
    r_corr = r - ((r - 1) ** 2) / max(1.0, n - 1.0)
    k_corr = k - ((k - 1) ** 2) / max(1.0, n - 1.0)
    denom = min(k_corr - 1.0, r_corr - 1.0)
    v = float(np.sqrt(max(0.0, min(1.0, phi2_corr / denom)))) if denom > 1e-12 else 0.0
    return float(chi2), float(p_val), v


def infer_problem_type(s: pd.Series) -> str:
    """타깃 시리즈로부터 문제 유형(binary / multiclass / regression)을 추론합니다."""
    clean = s.dropna()
    n_uniq = clean.nunique()
    if n_uniq <= 2:
        return "binary"
    if pd.api.types.is_numeric_dtype(clean):
        arr = clean.to_numpy(dtype=float)
        arr = arr[np.isfinite(arr)]
        if len(arr) > 0 and n_uniq <= 10 and np.all(np.equal(np.mod(arr, 1), 0)):
            return "multiclass"
        return "regression"
    return "multiclass"


def infer_column_roles(df: pd.DataFrame, target_col: str) -> List[Dict[str, Any]]:
    """각 컬럼의 데이터 타입, 결측률, 고유값 비율 및 추천 역할을 추론합니다."""
    n_rows = max(1, len(df))
    profiles = []

    for col in df.columns:
        s = df[col]
        n_miss = int(s.isna().sum())
        miss_ratio = float(n_miss / n_rows)
        n_uniq = int(s.nunique(dropna=True))
        uniq_ratio = float(n_uniq / max(1, n_rows - n_miss))
        col_str = str(col)
        col_lower = col_str.lower()

        is_monotonic_int_id = False
        if pd.api.types.is_integer_dtype(s) and uniq_ratio > 0.98 and n_rows >= 50:
            non_na = s.dropna()
            if non_na.is_monotonic_increasing or non_na.is_monotonic_decreasing:
                is_monotonic_int_id = True

        is_string_id = (
            (not pd.api.types.is_numeric_dtype(s))
            and (not pd.api.types.is_datetime64_any_dtype(s))
            and uniq_ratio > 0.95
            and n_rows >= 50
        )

        if col == target_col:
            role = "target"
            dtype_cat = "numeric" if pd.api.types.is_numeric_dtype(s) else "categorical"
            reason = "예측 목표(타깃 Y) 변수"
        elif n_uniq <= 1:
            role = "ignore"
            dtype_cat = "constant"
            reason = "모든 값이 동일한 상수열 (학습 제외 권장)"
        elif miss_ratio > 0.65:
            role = "ignore"
            dtype_cat = "high_missing"
            reason = f"결측률 과다 ({miss_ratio * 100:.1f}% 결측)"
        elif _ID_NAME_RE.search(col_lower) or is_monotonic_int_id or is_string_id:
            role = "id"
            dtype_cat = "id"
            reason = f"고유 식별자 (고유값 비율 {uniq_ratio * 100:.1f}% → 학습 제외)"
        elif pd.api.types.is_datetime64_any_dtype(s) or (_TIME_NAME_RE.search(col_lower) and not pd.api.types.is_numeric_dtype(s)):
            role = "time"
            dtype_cat = "datetime"
            reason = "시간/날짜 순서 컬럼 (시계열 드리프트 및 분할 기준)"
        elif _GROUP_NAME_RE.search(col_lower) and 2 <= n_uniq <= max(5, n_rows // 3):
            role = "group"
            dtype_cat = "categorical"
            reason = f"그룹/Lot 단위 컬럼 ({n_uniq}개 그룹 → Group K-Fold 분할 권장)"
        elif pd.api.types.is_numeric_dtype(s):
            role = "feature"
            dtype_cat = "numeric" if n_uniq > 12 else "categorical_numeric"
            reason = "수치형 공정 인자"
        else:
            role = "feature"
            dtype_cat = "categorical"
            reason = f"범주형 인자 ({n_uniq}개 범주)"

        sample_vals = [str(v) for v in s.dropna().head(3).tolist()]
        profiles.append({
            "column": col_str,
            "dtype": str(s.dtype),
            "dtype_category": dtype_cat,
            "role": role,
            "missing_count": n_miss,
            "missing_ratio": round(miss_ratio, 4),
            "unique_count": n_uniq,
            "unique_ratio": round(uniq_ratio, 4),
            "sample_values": ", ".join(sample_vals),
            "reason": reason,
        })

    return profiles


def profile_and_diagnose_dataframe(
    df: pd.DataFrame,
    target_col: str,
    problem_type: Optional[str] = None,
    lsl: Optional[float] = None,
    usl: Optional[float] = None,
    target_val: Optional[float] = None,
) -> Dict[str, Any]:
    """
    데이터프레임 전체에 대한 Minitab 통계 사전진단을 수행하고 표준 JSON 안전 딕셔너리를 반환합니다.
    """
    if df is None or df.empty:
        raise ValueError("진단할 데이터프레임이 비어 있습니다.")
    n_rows, n_cols = df.shape
    if target_col not in df.columns:
        raise ValueError(f"지정한 타깃 컬럼 '{target_col}'이 데이터에 존재하지 않습니다.")

    if n_rows < 5000:
        tier = "Tier 1 (소형 < 5,000행 — 정밀 교차검증 모드)"
        tier_code = "small"
    elif n_rows < 50000:
        tier = "Tier 2 (중형 5,000~50,000행 — 표준 앙상블 모드)"
        tier_code = "medium"
    else:
        tier = "Tier 3 (대형 ≥ 50,000행 — 고속·메모리 보호 모드)"
        tier_code = "large"

    y_series = df[target_col]
    inferred_ptype = infer_problem_type(y_series)
    ptype = problem_type if problem_type in ("regression", "binary", "multiclass") else inferred_ptype

    col_profiles = infer_column_roles(df, target_col)
    role_map = {p["column"]: p["role"] for p in col_profiles}
    time_cols = [p["column"] for p in col_profiles if p["role"] == "time"]

    # 시계열 컬럼이 있으면 시간순 정렬된 뷰로 드리프트 진단
    max_diag_rows = _load_max_diag_rows()
    if n_rows > max_diag_rows:
        work_df = df.sample(n=max_diag_rows, random_state=42).sort_index()
    else:
        work_df = df

    target_diag: Dict[str, Any] = {"problem_type": ptype, "target_col": target_col}
    health_score = 100
    health_deductions: List[str] = []

    if ptype == "regression":
        y_seq_series = y_series
        if time_cols:
            try:
                t_parsed = pd.to_datetime(df[time_cols[0]], errors="coerce")
                if t_parsed.notna().sum() >= 10:
                    y_seq_series = df.loc[t_parsed.sort_values(kind="mergesort").index, target_col]
            except Exception:
                pass
        y_num = pd.to_numeric(y_series, errors="coerce").replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)
        y_seq_num = pd.to_numeric(y_seq_series, errors="coerce").replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)

        desc = omt_stats.compute_descriptive(y_num)
        norm = omt_stats.test_normality(y_num)
        outliers = omt_stats.detect_outliers_grubbs(y_num)
        spc = omt_stats.check_spc_drift(y_seq_num)
        cap = omt_stats.compute_capability(y_num, lsl=lsl, usl=usl, target=target_val)

        target_diag.update({
            "descriptive": desc,
            "normality": norm,
            "outliers": outliers,
            "spc_drift": spc,
            "capability": cap,
        })

        skew_val = desc.get("skew")
        if skew_val is not None and not np.isnan(skew_val) and abs(float(skew_val)) > 1.2:
            health_score -= 8
            health_deductions.append(f"타깃 왜도 큼 (Skew={float(skew_val):.2f})")
        if outliers.get("grubbs_count", 0) > 0:
            health_score -= 7
            health_deductions.append(f"타깃 Grubbs 이상점 {outliers['grubbs_count']}건 감지")
        if spc.get("has_drift", False):
            health_score -= 8
            health_deductions.append("시간 순서에 따른 타깃 평균 이동(드리프트) 감지")
    else:
        val_counts = y_series.value_counts(dropna=True)
        total_valid = max(1, int(val_counts.sum()))
        class_dist = [
            {"class": str(k), "count": int(v), "ratio": round(float(v / total_valid), 4)}
            for k, v in val_counts.items()
        ]
        min_ratio = float(val_counts.min() / total_valid) if len(val_counts) > 0 else 0.0
        is_imbalanced = (min_ratio < 0.15)
        target_diag.update({
            "class_distribution": class_dist,
            "num_classes": len(class_dist),
            "minority_ratio": round(min_ratio, 4),
            "is_imbalanced": is_imbalanced,
        })
        if is_imbalanced:
            health_score -= 10
            health_deductions.append(f"클래스 불균형 (소수 클래스 비율 {min_ratio * 100:.1f}%)")

    # 2. 입력 특성 통계 스크리닝 & 누수(Leakage) 탐지
    feature_cols = [p["column"] for p in col_profiles if p["role"] in ("feature", "group")]
    num_feature_cols = [
        c for c in feature_cols
        if pd.api.types.is_numeric_dtype(work_df[c]) and work_df[c].nunique(dropna=True) > 2
    ]

    vif_map = omt_stats.compute_vif(work_df[num_feature_cols]) if len(num_feature_cols) >= 2 else {}

    screening_rows = []
    raw_p_values = []
    leakage_suspects = []
    high_vif_cols = []

    if ptype == "regression":
        y_work_num = pd.to_numeric(work_df[target_col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        y_work_cat = None
    else:
        # 결측치(-1) 오염 차단: factorize 없이 원본 결측 유지한 문자열 범주 Series 사용
        y_work_num = None
        y_work_cat = work_df[target_col].where(work_df[target_col].notna(), np.nan)
        y_work_cat = y_work_cat.map(lambda v: np.nan if pd.isna(v) else str(v))

    for col in feature_cols:
        s_col = work_df[col]
        is_num = bool(pd.api.types.is_numeric_dtype(s_col) and s_col.nunique(dropna=True) > 5)
        stat_name = ""
        corr_r = 0.0
        p_val = 1.0

        if ptype == "regression":
            valid_df = pd.DataFrame({"x": s_col, "y": y_work_num}).dropna()
            if len(valid_df) >= 6:
                if is_num:
                    x_arr = pd.to_numeric(valid_df["x"], errors="coerce").replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)
                    y_arr = valid_df["y"].to_numpy(dtype=float)
                    fin = np.isfinite(x_arr) & np.isfinite(y_arr)
                    x_arr, y_arr = x_arr[fin], y_arr[fin]
                    if len(x_arr) >= 6 and np.std(x_arr) > 1e-12 and np.std(y_arr) > 1e-12:
                        r_p, p_p = stats.pearsonr(x_arr, y_arr)
                        r_s, _ = stats.spearmanr(x_arr, y_arr)
                        corr_r = float(r_p) if np.isfinite(r_p) else 0.0
                        sp_r = float(r_s) if np.isfinite(r_s) else 0.0
                        p_val = float(p_p) if np.isfinite(p_p) else 1.0
                        stat_name = f"Pearson r={corr_r:+.3f} (Spearman={sp_r:+.3f})"
                else:
                    # (범주 X, 수치 Y) → One-way ANOVA + 자유도 보정 ω
                    groups = [grp["y"].to_numpy(dtype=float) for _, grp in valid_df.groupby(valid_df["x"].astype(str)) if len(grp) >= 2]
                    if len(groups) >= 2:
                        try:
                            f_st, p_f = stats.f_oneway(*groups)
                            f_val = float(f_st) if np.isfinite(f_st) else 0.0
                            p_val = float(p_f) if np.isfinite(p_f) else 1.0
                            corr_r = _omega_sq_root(groups, valid_df["y"].to_numpy(dtype=float))
                            stat_name = f"ANOVA F={f_val:.2f} (ω={corr_r:.3f})"
                        except Exception:
                            stat_name = "범주 비교"
        else:
            # 분류 타깃 (binary / multiclass)
            valid_df = pd.DataFrame({"x": s_col, "y": y_work_cat}).dropna()
            if len(valid_df) >= 6:
                if is_num:
                    # (수치 X, 범주 Y) → Y 클래스별 X 분포에 대한 One-way ANOVA (클래스 순서 독립!)
                    x_num_s = pd.to_numeric(valid_df["x"], errors="coerce").replace([np.inf, -np.inf], np.nan)
                    v2 = pd.DataFrame({"x": x_num_s, "y": valid_df["y"]}).dropna()
                    groups = [grp["x"].to_numpy(dtype=float) for _, grp in v2.groupby("y") if len(grp) >= 2]
                    if len(groups) >= 2 and np.std(v2["x"].to_numpy(dtype=float)) > 1e-12:
                        try:
                            f_st, p_f = stats.f_oneway(*groups)
                            f_val = float(f_st) if np.isfinite(f_st) else 0.0
                            p_val = float(p_f) if np.isfinite(p_f) else 1.0
                            corr_r = _omega_sq_root(groups, v2["x"].to_numpy(dtype=float))
                            stat_name = f"ANOVA F={f_val:.2f} (ω={corr_r:.3f})"
                        except Exception:
                            stat_name = "클래스별 평균 비교"
                else:
                    # (범주 X, 범주 Y) → 카이제곱 검정 + 편향 보정 Cramér's V
                    try:
                        # 고카디널리티(50 초과)는 상위 30개 범주로 압축해 검정 안정성 확보
                        x_cat = valid_df["x"].astype(str)
                        if x_cat.nunique() > 30:
                            top_c = set(x_cat.value_counts().head(30).index)
                            x_cat = x_cat.where(x_cat.isin(top_c), "_OTHER_")
                        ct = pd.crosstab(x_cat, valid_df["y"].astype(str))
                        chi2_v, p_c, cramers_v = _bias_corrected_cramers_v(ct)
                        corr_r = cramers_v
                        p_val = p_c if np.isfinite(p_c) else 1.0
                        stat_name = f"Chi²={chi2_v:.2f} (Cramér's V={cramers_v:.3f})"
                    except Exception:
                        stat_name = "카이제곱 검정"

        raw_vif = float(vif_map.get(col, 1.0))
        vif_display = 9999.0 if math.isinf(raw_vif) else round(raw_vif, 2)
        if raw_vif > 10.0:
            high_vif_cols.append(col)

        is_leak = bool(
            abs(corr_r) >= 0.94
            or (_LEAK_NAME_RE.search(str(col).lower()) and abs(corr_r) >= 0.80)
        )
        if is_leak:
            leakage_suspects.append(col)

        raw_p_values.append(p_val)
        screening_rows.append({
            "column": col,
            "role": role_map.get(col, "feature"),
            "is_numeric": is_num,
            "stat_summary": stat_name or "변동 미미",
            "abs_corr": round(abs(corr_r), 4),
            "corr_r": round(corr_r, 4),
            "p_value": p_val,
            "vif": vif_display,
            "is_leakage_suspect": is_leak,
        })

    q_values = omt_stats.bh_fdr_correction(raw_p_values)
    for row, q_v in zip(screening_rows, q_values):
        row["q_value"] = round(q_v, 5)
        row["is_significant"] = bool(q_v < 0.05)

    screening_rows.sort(key=lambda r: r["abs_corr"], reverse=True)

    if leakage_suspects:
        health_score -= 20
        health_deductions.append(f"🚨 타깃 누수(Leakage) 의심 변수 발견: {', '.join(leakage_suspects)}")
    if high_vif_cols:
        health_score -= 5
        health_deductions.append(f"다중공선성(VIF>10) 변수 {len(high_vif_cols)}개 존재")

    health_score = max(35, min(100, health_score))

    return _clean_json_val({
        "n_rows": n_rows,
        "n_cols": n_cols,
        "tier": tier,
        "tier_code": tier_code,
        "target_col": target_col,
        "problem_type": ptype,
        "health_score": health_score,
        "health_deductions": health_deductions,
        "column_profiles": col_profiles,
        "target_diagnosis": target_diag,
        "feature_screening": screening_rows,
        "leakage_suspects": leakage_suspects,
        "high_vif_columns": high_vif_cols,
    })


def _format_memory_bytes(n_bytes: int) -> str:
    """메모리 바이트 수를 읽기 쉬운 단위(B / KB / MB / GB) 문자열로 변환합니다."""
    if n_bytes < 1024:
        return f"{n_bytes} B"
    if n_bytes < 1024 ** 2:
        return f"{n_bytes / 1024:.1f} KB"
    if n_bytes < 1024 ** 3:
        return f"{n_bytes / (1024 ** 2):.2f} MB"
    return f"{n_bytes / (1024 ** 3):.2f} GB"


def _safe_round(val: Any, digits: int = 4) -> Optional[float]:
    """유한한 실수만 지정 자릿수로 반올림해 반환하고, NaN/Inf는 None으로 정제합니다."""
    try:
        fv = float(val)
        if math.isnan(fv) or math.isinf(fv):
            return None
        return round(fv, digits)
    except (TypeError, ValueError):
        return None


def build_dataset_overview(df: pd.DataFrame) -> Dict[str, Any]:
    """
    2단계(전체 데이터 요약)용 데이터프레임 전체 프로파일을 생성합니다.
    - df.info() 정보(Dtype, Non-Null, 메모리, 원문 텍스트)
    - df.isnull().sum() 전체 결측치 수·비율
    - df.describe() 수치형·범주형 전체 기술통계 (행=컬럼 및 pandas 기본 열=컬럼 양방향)
    - 중복 행, 상수열/준상수열, 0값(Zero) 비율 및 자동 품질 진단 알림
    """
    if df is None or df.empty:
        return {
            "empty": True,
            "n_rows": 0,
            "n_cols": 0,
            "memory_bytes": 0,
            "memory_text": "0 B",
            "dtype_counts": {},
            "dtype_summary_text": "-",
            "total_missing": 0,
            "missing_pct": 0.0,
            "cols_with_missing": [],
            "high_missing_cols": [],
            "all_missing_cols": [],
            "dup_count": 0,
            "dup_pct": 0.0,
            "dup_sample_df": pd.DataFrame(),
            "constant_cols": [],
            "quasi_constant_cols": [],
            "num_cols": [],
            "cat_cols": [],
            "total_zero_cells": 0,
            "total_num_cells": 0,
            "overall_zero_pct": 0.0,
            "cols_with_zeros": [],
            "high_zero_cols": [],
            "info_missing_df": pd.DataFrame(),
            "numeric_describe_rows_df": pd.DataFrame(),
            "numeric_describe_pandas_df": pd.DataFrame(),
            "categorical_describe_df": pd.DataFrame(),
            "df_info_text": "",
            "quality_alerts": [],
        }

    n_rows, n_cols = df.shape
    total_cells = max(1, n_rows * n_cols)
    mem_bytes = int(df.memory_usage(deep=True).sum())
    mem_text = _format_memory_bytes(mem_bytes)

    # 실제 pandas df.info() 원문 출력 확보
    info_buf = io.StringIO()
    df.info(buf=info_buf, verbose=True, show_counts=True)
    df_info_text = info_buf.getvalue()

    # Dtype 분포 집계
    dtype_vc = df.dtypes.astype(str).value_counts()
    dtype_counts = {str(k): int(v) for k, v in dtype_vc.items()}
    top_dt_items = list(dtype_counts.items())
    if len(top_dt_items) <= 3:
        dtype_summary_text = " · ".join(f"{k} {v}" for k, v in top_dt_items)
    else:
        dtype_summary_text = " · ".join(f"{k} {v}" for k, v in top_dt_items[:3]) + f" 외 {len(top_dt_items) - 3}종"

    # 중복 행 분석 (해시 불가능 객체 포함 데이터에도 예외 안전 처리)
    try:
        dup_mask = df.duplicated(keep="first")
        dup_count = int(dup_mask.sum())
        dup_all_mask = df.duplicated(keep=False) if dup_count > 0 else pd.Series(False, index=df.index)
    except TypeError:
        str_df = df.astype(str)
        dup_mask = str_df.duplicated(keep="first")
        dup_count = int(dup_mask.sum())
        dup_all_mask = str_df.duplicated(keep=False) if dup_count > 0 else pd.Series(False, index=df.index)

    dup_pct = round(dup_count / max(1, n_rows) * 100.0, 2)
    dup_sample_df = df.loc[dup_all_mask].head(20).copy() if dup_count > 0 else pd.DataFrame()
    if not dup_sample_df.empty:
        dup_sample_df.insert(0, "원본 행번호", dup_sample_df.index.astype(int) + 1)

    num_cols: List[str] = []
    cat_cols: List[str] = []
    cols_with_missing: List[str] = []
    high_missing_cols: List[str] = []
    all_missing_cols: List[str] = []
    constant_cols: List[str] = []
    quasi_constant_cols: List[str] = []
    cols_with_zeros: List[str] = []
    high_zero_cols: List[str] = []

    info_rows: List[Dict[str, Any]] = []
    num_desc_rows: List[Dict[str, Any]] = []
    cat_desc_rows: List[Dict[str, Any]] = []
    pandas_desc_cols: Dict[str, List[Any]] = {}

    total_missing = 0
    total_zero_cells = 0
    total_num_cells = 0

    for idx, col in enumerate(df.columns, start=1):
        col_str = str(col)
        s = df[col]
        dtype_str = str(s.dtype)
        n_miss = int(s.isna().sum())
        n_valid = int(n_rows - n_miss)
        miss_pct = round(n_miss / max(1, n_rows) * 100.0, 2)
        total_missing += n_miss

        if n_miss > 0:
            cols_with_missing.append(col_str)
        if n_miss == n_rows:
            all_missing_cols.append(col_str)
        elif miss_pct >= 30.0:
            high_missing_cols.append(col_str)

        s_non_null = s.dropna()
        try:
            n_uniq = int(s_non_null.nunique())
        except TypeError:
            n_uniq = int(s_non_null.astype(str).nunique())

        # 최빈값 비율로 상수열·준상수열 판별
        top_val_str = "-"
        top_freq = 0
        top_ratio_pct = 0.0
        if n_valid > 0:
            try:
                vc = s_non_null.value_counts()
            except TypeError:
                vc = s_non_null.astype(str).value_counts()
            if len(vc) > 0:
                top_val_str = str(vc.index[0])
                if len(top_val_str) > 36:
                    top_val_str = top_val_str[:33] + "..."
                top_freq = int(vc.iloc[0])
                top_ratio_pct = round(top_freq / max(1, n_valid) * 100.0, 2)

        is_const = (n_valid > 0 and n_uniq <= 1)
        is_quasi_const = (not is_const and n_valid >= 20 and top_ratio_pct >= 99.0)
        if is_const:
            constant_cols.append(col_str)
        elif is_quasi_const:
            quasi_constant_cols.append(col_str)

        # 수치형 판별 (bool 제외)
        is_num = bool(pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s))
        zero_cnt: Optional[int] = None
        zero_pct: Optional[float] = None

        if is_num:
            num_cols.append(col_str)
            total_num_cells += n_rows
            num_ser = pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan)
            num_valid = num_ser.dropna()
            zero_cnt = int((num_valid == 0).sum())
            zero_pct = round(zero_cnt / max(1, n_rows) * 100.0, 2)
            total_zero_cells += zero_cnt
            if zero_cnt > 0:
                cols_with_zeros.append(col_str)
            if zero_pct >= 30.0:
                high_zero_cols.append(col_str)

            if len(num_valid) > 0:
                arr = num_valid.to_numpy(dtype=float)
                mean_v = _safe_round(np.mean(arr), 4)
                std_v = _safe_round(np.std(arr, ddof=1), 4) if len(arr) > 1 else 0.0
                min_v = _safe_round(np.min(arr), 4)
                q25_v = _safe_round(np.percentile(arr, 25), 4)
                q50_v = _safe_round(np.percentile(arr, 50), 4)
                q75_v = _safe_round(np.percentile(arr, 75), 4)
                max_v = _safe_round(np.max(arr), 4)
            else:
                mean_v = std_v = min_v = q25_v = q50_v = q75_v = max_v = None

            num_desc_rows.append({
                "컬럼명": col_str,
                "Dtype": dtype_str,
                "count (유효)": len(num_valid),
                "결측 (NaN)": n_miss,
                "mean (평균)": mean_v,
                "std (표준편차)": std_v,
                "min (최소)": min_v,
                "25% (Q1)": q25_v,
                "50% (중앙값)": q50_v,
                "75% (Q3)": q75_v,
                "max (최대)": max_v,
                "0값 수": zero_cnt,
                "0값 비율(%)": zero_pct,
            })
            pandas_desc_cols[col_str] = [
                len(num_valid),
                n_miss,
                mean_v,
                std_v,
                min_v,
                q25_v,
                q50_v,
                q75_v,
                max_v,
                zero_cnt,
                zero_pct,
            ]
        else:
            cat_cols.append(col_str)
            cat_desc_rows.append({
                "컬럼명": col_str,
                "Dtype": dtype_str,
                "count (유효)": n_valid,
                "결측 (NaN)": n_miss,
                "unique (고유값)": n_uniq,
                "top (최빈값)": top_val_str,
                "freq (최빈 건수)": top_freq,
                "최빈 비율(%)": top_ratio_pct,
            })

        # 컬럼 상태 태그 생성
        flags: List[str] = []
        if n_miss == n_rows:
            flags.append("⛔ 전체 결측")
        else:
            if is_const:
                flags.append("⚠️ 상수열")
            elif is_quasi_const:
                flags.append("⚠️ 준상수열(≥99%)")
            if miss_pct >= 30.0:
                flags.append(f"🚨 고결측({miss_pct:.1f}%)")
            elif n_miss > 0:
                flags.append(f"🔸 결측({miss_pct:.1f}%)")
            if is_num and zero_pct is not None and zero_pct >= 30.0:
                flags.append(f"0️⃣ 0값 과다({zero_pct:.1f}%)")
            if n_rows >= 20 and n_valid > 0 and n_uniq == n_valid and not pd.api.types.is_float_dtype(s):
                flags.append("🔑 고유ID 의심")
        status_txt = " · ".join(flags) if flags else "✅ 정상"

        # 예시값 추출 (상위 3개 고유값)
        sample_vals = [str(v) for v in s_non_null.drop_duplicates().head(3).tolist()]
        sample_txt = ", ".join(sample_vals) if sample_vals else "-"
        if len(sample_txt) > 40:
            sample_txt = sample_txt[:37] + "..."

        info_rows.append({
            "No": idx,
            "컬럼명": col_str,
            "Dtype": dtype_str,
            "유효 건수 (Non-Null)": n_valid,
            "결측 수 (isnull)": n_miss,
            "결측률(%)": miss_pct,
            "고유값 수 (nunique)": n_uniq,
            "0값 수": zero_cnt,
            "0값 비율(%)": zero_pct,
            "상태 요약": status_txt,
            "예시값": sample_txt,
        })

    info_missing_df = pd.DataFrame(info_rows)
    numeric_describe_rows_df = pd.DataFrame(num_desc_rows)
    categorical_describe_df = pd.DataFrame(cat_desc_rows)

    if pandas_desc_cols:
        stat_index = [
            "count (유효)",
            "결측 (NaN)",
            "mean (평균)",
            "std (표준편차)",
            "min (최소)",
            "25% (Q1)",
            "50% (중앙값)",
            "75% (Q3)",
            "max (최대)",
            "0값 수",
            "0값 비율(%)",
        ]
        numeric_describe_pandas_df = pd.DataFrame(pandas_desc_cols, index=stat_index).reset_index()
        numeric_describe_pandas_df.rename(columns={"index": "통계량"}, inplace=True)
    else:
        numeric_describe_pandas_df = pd.DataFrame()

    missing_pct_total = round(total_missing / total_cells * 100.0, 2)
    overall_zero_pct = round(total_zero_cells / max(1, total_num_cells) * 100.0, 2) if total_num_cells > 0 else 0.0

    # 전체 데이터 품질 즉시 알림 메시지 생성
    quality_alerts: List[Dict[str, str]] = []
    if all_missing_cols:
        quality_alerts.append({
            "level": "danger",
            "text": f"⛔ 모든 값이 비어 있는 열이 {len(all_missing_cols)}개 있습니다: {', '.join(all_missing_cols[:8])} — 5단계에서 제외하세요.",
        })
    if high_missing_cols:
        quality_alerts.append({
            "level": "warning",
            "text": f"🚨 결측률 30% 이상 고결측 열이 {len(high_missing_cols)}개 감지되었습니다: {', '.join(high_missing_cols[:8])}",
        })
    if dup_count > 0:
        quality_alerts.append({
            "level": "warning",
            "text": f"📑 완전히 동일한 중복 행이 {dup_count:,}건({dup_pct:.2f}%) 존재합니다. 5단계에서 중복 행 제거를 권장합니다.",
        })
    if constant_cols:
        quality_alerts.append({
            "level": "info",
            "text": f"🧱 모든 값이 동일한 상수열이 {len(constant_cols)}개 있습니다: {', '.join(constant_cols[:8])} (예측에 기여하지 않아 5단계에서 자동 제외됩니다.)",
        })
    if quasi_constant_cols:
        quality_alerts.append({
            "level": "info",
            "text": f"🔎 값의 99% 이상이 한 값으로 쏠린 준상수열이 {len(quasi_constant_cols)}개 있습니다: {', '.join(quasi_constant_cols[:8])}",
        })
    if high_zero_cols:
        quality_alerts.append({
            "level": "info",
            "text": f"0️⃣ 0값 비율이 30% 이상인 수치형 열이 {len(high_zero_cols)}개 있습니다: {', '.join(high_zero_cols[:8])} (실제 0인지 미측정/결측 대체값인지 확인하세요.)",
        })
    if not quality_alerts:
        quality_alerts.append({
            "level": "success",
            "text": "✅ 전체 데이터 점검 완료 — 고결측 열(≥30%), 완전 중복 행, 상수열, 0값 과다 열이 감지되지 않은 깨끗한 데이터셋입니다.",
        })

    return {
        "empty": False,
        "n_rows": int(n_rows),
        "n_cols": int(n_cols),
        "memory_bytes": mem_bytes,
        "memory_text": mem_text,
        "dtype_counts": dtype_counts,
        "dtype_summary_text": dtype_summary_text,
        "total_missing": int(total_missing),
        "missing_pct": missing_pct_total,
        "cols_with_missing": cols_with_missing,
        "high_missing_cols": high_missing_cols,
        "all_missing_cols": all_missing_cols,
        "dup_count": dup_count,
        "dup_pct": dup_pct,
        "dup_sample_df": dup_sample_df,
        "constant_cols": constant_cols,
        "quasi_constant_cols": quasi_constant_cols,
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "total_zero_cells": int(total_zero_cells),
        "total_num_cells": int(total_num_cells),
        "overall_zero_pct": overall_zero_pct,
        "cols_with_zeros": cols_with_zeros,
        "high_zero_cols": high_zero_cols,
        "info_missing_df": info_missing_df,
        "numeric_describe_rows_df": numeric_describe_rows_df,
        "numeric_describe_pandas_df": numeric_describe_pandas_df,
        "categorical_describe_df": categorical_describe_df,
        "df_info_text": df_info_text,
        "quality_alerts": quality_alerts,
    }
