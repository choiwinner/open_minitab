"""
Open Minitab 공통 순수 통계 계산 모듈 (omt_stats.core)
- Dash UI 의존성이 전혀 없는 순수 NumPy / SciPy / Pandas 함수 모음입니다.
- AutoML 사전 데이터 진단, 가설검정, 동등성 검정(TOST), 공정능력(Cpk), 관리도 드리프트, Bootstrap 신뢰구간 산출에 사용됩니다.
"""
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy import stats


def compute_descriptive(arr: np.ndarray) -> Dict[str, Any]:
    """연속형 배열의 기술통계량(평균, 표준편차, 중앙값, 사분위수, 왜도, 첨도)을 계산합니다."""
    clean = np.asarray(arr, dtype=float)
    clean = clean[~np.isnan(clean)]
    n = int(len(clean))
    if n == 0:
        return {
            "n": 0, "mean": np.nan, "std": np.nan, "median": np.nan,
            "q25": np.nan, "q75": np.nan, "iqr": np.nan,
            "min": np.nan, "max": np.nan, "skew": np.nan, "kurtosis": np.nan
        }
    q25, med, q75 = np.percentile(clean, [25, 50, 75])
    std_val = float(np.std(clean, ddof=1)) if n > 1 else 0.0
    skew_val = float(stats.skew(clean, bias=False)) if n > 2 and std_val > 0 else 0.0
    kurt_val = float(stats.kurtosis(clean, bias=False)) if n > 3 and std_val > 0 else 0.0
    return {
        "n": n,
        "mean": float(np.mean(clean)),
        "std": std_val,
        "median": float(med),
        "q25": float(q25),
        "q75": float(q75),
        "iqr": float(q75 - q25),
        "min": float(np.min(clean)),
        "max": float(np.max(clean)),
        "skew": skew_val,
        "kurtosis": kurt_val,
    }


def test_normality(arr: np.ndarray, alpha: float = 0.05) -> Dict[str, Any]:
    """Shapiro-Wilk (5,000건 이하) 및 Anderson-Darling 정규성 검정을 수행합니다."""
    clean = np.asarray(arr, dtype=float)
    clean = clean[~np.isnan(clean)]
    n = len(clean)
    if n < 3 or np.std(clean) == 0:
        return {"is_normal": False, "test_name": "표본 부족/상수", "stat": np.nan, "p_value": np.nan}

    # 5,000건 초과 시 층화/균등 표본 추출로 Shapiro 수행
    if n > 4800:
        rng = np.random.default_rng(42)
        sample = rng.choice(clean, size=4800, replace=False)
    else:
        sample = clean

    sh_stat, sh_p = stats.shapiro(sample)
    ad_res = stats.anderson(sample, dist='norm')
    return {
        "is_normal": bool(sh_p >= alpha),
        "test_name": "Shapiro-Wilk",
        "stat": float(sh_stat),
        "p_value": float(sh_p),
        "ad_stat": float(ad_res.statistic),
        "skew": float(stats.skew(clean, bias=False)),
    }


def detect_outliers_grubbs(arr: np.ndarray, alpha: float = 0.05, max_iter: int = 10) -> Dict[str, Any]:
    """반복적 Grubbs 이상점 검정과 IQR 기준 이상점 개수를 함께 반환합니다."""
    clean = np.asarray(arr, dtype=float)
    valid_mask = ~np.isnan(clean)
    vals = clean[valid_mask]
    orig_indices = np.where(valid_mask)[0]

    if len(vals) < 6 or np.std(vals, ddof=1) == 0:
        return {"grubbs_outliers": [], "grubbs_count": 0, "iqr_count": 0, "iqr_ratio": 0.0}

    # IQR 기준 이상점
    q25, q75 = np.percentile(vals, [25, 75])
    iqr = q75 - q25
    if iqr > 0:
        iqr_mask = (vals < (q25 - 1.5 * iqr)) | (vals > (q75 + 1.5 * iqr))
        iqr_count = int(np.sum(iqr_mask))
    else:
        iqr_count = 0

    # 반복적 양측 Grubbs 검정
    work_vals = vals.copy()
    work_idx = orig_indices.copy()
    detected = []

    for _ in range(max_iter):
        n_cur = len(work_vals)
        if n_cur < 6:
            break
        s = float(np.std(work_vals, ddof=1))
        if s == 0:
            break
        m = float(np.mean(work_vals))
        abs_dev = np.abs(work_vals - m)
        max_pos = int(np.argmax(abs_dev))
        g_stat = float(abs_dev[max_pos] / s)

        t_dist = stats.t.ppf(1.0 - alpha / (2.0 * n_cur), n_cur - 2)
        g_crit = float(((n_cur - 1) / np.sqrt(n_cur)) * np.sqrt((t_dist ** 2) / (n_cur - 2 + t_dist ** 2)))

        if g_stat > g_crit:
            detected.append({
                "row_index": int(work_idx[max_pos]),
                "value": float(work_vals[max_pos]),
                "g_stat": g_stat,
                "g_crit": g_crit,
            })
            work_vals = np.delete(work_vals, max_pos)
            work_idx = np.delete(work_idx, max_pos)
        else:
            break

    return {
        "grubbs_outliers": detected,
        "grubbs_count": len(detected),
        "iqr_count": iqr_count,
        "iqr_ratio": float(iqr_count / len(vals)),
    }


def check_spc_drift(arr: np.ndarray) -> Dict[str, Any]:
    """I-MR 관리도 기준 및 Nelson Rules(1: 3시그마 이탈, 2: 9점 연속 편측, 3: 6점 연속 증감)로 시계열 드리프트를 진단합니다."""
    clean = np.asarray(arr, dtype=float)
    clean = clean[~np.isnan(clean)]
    n = len(clean)
    if n < 10:
        return {"has_drift": False, "rule1_count": 0, "rule2_count": 0, "rule3_count": 0, "summary": "데이터 10건 미만"}

    # 원본 인접 데이터로 정확한 단기 변동(I-MR, d2=1.128379167) 산출 (대용량도 O(n) 1ms 이내)
    series = clean
    mean_v = float(np.mean(series))
    mr = np.abs(np.diff(series))
    sigma_st = float(np.mean(mr) / 1.128379167) if len(mr) > 0 else float(np.std(series, ddof=1))
    if sigma_st <= 1e-12:
        return {"has_drift": False, "rule1_count": 0, "rule2_count": 0, "rule3_count": 0, "summary": "변동 없음"}

    tol = 1e-12 * max(1.0, abs(mean_v))
    ucl = mean_v + 3.0 * sigma_st
    lcl = mean_v - 3.0 * sigma_st

    # Rule 1: 3시그마 관리한계선 이탈
    r1 = int(np.sum((series > ucl + tol) | (series < lcl - tol)))

    # Rule 2: 중심선 한쪽에 9개 연속
    sides = np.where(series > mean_v + tol, 1, np.where(series < mean_v - tol, -1, 0))
    r2 = 0
    run_len = 0
    prev_s = 0
    for s in sides:
        if s != 0 and s == prev_s:
            run_len += 1
        else:
            run_len = 1 if s != 0 else 0
            prev_s = s
        if run_len >= 9:
            r2 += 1

    # Rule 3: 6개 연속 증가 또는 감소
    diffs = np.sign(np.diff(series))
    r3 = 0
    d_len = 0
    prev_d = 0
    for d in diffs:
        if d != 0 and d == prev_d:
            d_len += 1
        else:
            d_len = 1 if d != 0 else 0
            prev_d = d
        if d_len >= 5:
            r3 += 1

    # 전반부 vs 후반부 평균 이동 검정
    half = len(series) // 2
    _, shift_p = stats.ttest_ind(series[:half], series[half:], equal_var=False)
    has_drift = (r2 >= 3) or (r3 >= 2) or (float(shift_p) < 0.001 and abs(np.mean(series[:half]) - np.mean(series[half:])) > 0.8 * sigma_st)

    return {
        "has_drift": bool(has_drift),
        "center_line": mean_v,
        "ucl": ucl,
        "lcl": lcl,
        "sigma_within": sigma_st,
        "rule1_count": r1,
        "rule2_count": r2,
        "rule3_count": r3,
        "shift_p_value": float(shift_p) if not np.isnan(shift_p) else 1.0,
    }


def compute_capability(arr: np.ndarray, lsl: Optional[float] = None, usl: Optional[float] = None, target: Optional[float] = None) -> Dict[str, Any]:
    """규격 한계(LSL, USL) 대비 공정능력 지수(Cp, Cpk, Pp, Ppk)와 예상 불량률(PPM)을 산출합니다."""
    clean = np.asarray(arr, dtype=float)
    clean = clean[~np.isnan(clean)]
    n = len(clean)
    if n < 2 or (lsl is None and usl is None):
        return {"available": False}
    if lsl is not None and usl is not None and float(usl) <= float(lsl):
        return {"available": False}

    mean_v = float(np.mean(clean))
    sd_long = float(np.std(clean, ddof=1))
    mr = np.abs(np.diff(clean))
    sd_short = float(np.mean(mr) / 1.128379167) if len(mr) > 0 and np.mean(mr) > 0 else sd_long

    if sd_long <= 1e-12:
        return {"available": False}

    cp, cpk, pp, ppk = None, None, None, None
    cpu = (usl - mean_v) / (3.0 * sd_short) if usl is not None else None
    cpl = (mean_v - lsl) / (3.0 * sd_short) if lsl is not None else None
    ppu = (usl - mean_v) / (3.0 * sd_long) if usl is not None else None
    ppl = (mean_v - lsl) / (3.0 * sd_long) if lsl is not None else None

    if lsl is not None and usl is not None and usl > lsl:
        cp = float((usl - lsl) / (6.0 * sd_short))
        cpk = float(min(cpu, cpl))
        pp = float((usl - lsl) / (6.0 * sd_long))
        ppk = float(min(ppu, ppl))
    elif usl is not None:
        cpk = float(cpu)
        ppk = float(ppu)
    elif lsl is not None:
        cpk = float(cpl)
        ppk = float(ppl)

    # 기대 불량률 (PPM)
    prob_below = float(stats.norm.cdf(lsl, loc=mean_v, scale=sd_long)) if lsl is not None else 0.0
    prob_above = float(stats.norm.sf(usl, loc=mean_v, scale=sd_long)) if usl is not None else 0.0
    ppm_expected = (prob_below + prob_above) * 1_000_000.0

    obs_defects = 0
    if lsl is not None:
        obs_defects += int(np.sum(clean < lsl))
    if usl is not None:
        obs_defects += int(np.sum(clean > usl))
    ppm_observed = (obs_defects / n) * 1_000_000.0

    grade = "우수 (Cpk ≥ 1.33)" if (cpk or 0) >= 1.33 else ("보통 (1.0 ≤ Cpk < 1.33)" if (cpk or 0) >= 1.0 else "부족 (Cpk < 1.0 — 개선 필요)")

    return {
        "available": True,
        "n": n,
        "mean": mean_v,
        "sd_short": sd_short,
        "sd_long": sd_long,
        "lsl": lsl,
        "usl": usl,
        "target": target,
        "cp": cp,
        "cpk": cpk,
        "pp": pp,
        "ppk": ppk,
        "ppm_expected": float(ppm_expected),
        "ppm_total": float(ppm_expected),
        "ppm_observed": float(ppm_observed),
        "grade": grade,
    }


def test_tost_equivalence(
    arr_a: np.ndarray,
    arr_b: Optional[np.ndarray] = None,
    delta: float = 0.05,
    paired: bool = False,
    alpha: float = 0.05
) -> Dict[str, Any]:
    """
    동등성 검정 (Two One-Sided Tests, TOST)을 수행합니다.
    - 최고 앙상블 모델과 단일 경량 모델의 예측 오차 차이가 허용 범위(-delta ~ +delta) 이내로 동등한지 검정할 때 활용합니다.
    """
    raw_a = np.asarray(arr_a, dtype=float)
    if arr_b is not None:
        raw_b = np.asarray(arr_b, dtype=float)
        if paired and len(raw_a) == len(raw_b):
            # 대응 표본은 쌍 단위로 결측치(NaN)를 동시에 제거해 행 밀림을 방지합니다.
            valid = (~np.isnan(raw_a)) & (~np.isnan(raw_b))
            diff = raw_a[valid] - raw_b[valid]
            n = len(diff)
            if n == 0:
                return {"is_equivalent": False, "mean_diff": 0.0, "delta": abs(float(delta)), "ci_low": 0.0, "ci_high": 0.0, "p_tost": 1.0}
            mean_diff = float(np.mean(diff))
            se = float(np.std(diff, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
            df = float(max(1, n - 1))
        else:
            a = raw_a[~np.isnan(raw_a)]
            b = raw_b[~np.isnan(raw_b)]
            n1, n2 = len(a), len(b)
            if n1 == 0 or n2 == 0:
                return {"is_equivalent": False, "mean_diff": 0.0, "delta": abs(float(delta)), "ci_low": 0.0, "ci_high": 0.0, "p_tost": 1.0}
            mean_diff = float(np.mean(a) - np.mean(b))
            v1 = float(np.var(a, ddof=1)) if n1 > 1 else 0.0
            v2 = float(np.var(b, ddof=1)) if n2 > 1 else 0.0
            s1_term = v1 / max(1, n1)
            s2_term = v2 / max(1, n2)
            se = float(np.sqrt(s1_term + s2_term))
            # Welch-Satterthwaite 자유도
            denom = (s1_term ** 2 / max(1, n1 - 1) if n1 > 1 else 0.0) + (s2_term ** 2 / max(1, n2 - 1) if n2 > 1 else 0.0)
            df = float(((s1_term + s2_term) ** 2) / denom) if denom > 1e-18 else float(max(1, n1 + n2 - 2))
            df = max(1.0, df)
    else:
        a = raw_a[~np.isnan(raw_a)]
        n = len(a)
        if n == 0:
            return {"is_equivalent": False, "mean_diff": 0.0, "delta": abs(float(delta)), "ci_low": 0.0, "ci_high": 0.0, "p_tost": 1.0}
        mean_diff = float(np.mean(a))
        se = float(np.std(a, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
        df = float(max(1, n - 1))

    delta_abs = abs(float(delta))
    if se <= 1e-15:
        is_eq = abs(mean_diff) < delta_abs
        return {
            "is_equivalent": bool(is_eq),
            "mean_diff": mean_diff,
            "delta": delta_abs,
            "ci_low": mean_diff,
            "ci_high": mean_diff,
            "p_tost": 0.0 if is_eq else 1.0,
        }

    # H01: diff <= -delta  vs  H11: diff > -delta
    t_lower = (mean_diff - (-delta_abs)) / se
    p_lower = float(stats.t.sf(t_lower, df))

    # H02: diff >= +delta  vs  H12: diff < +delta
    t_upper = (delta_abs - mean_diff) / se
    p_upper = float(stats.t.sf(t_upper, df))

    p_tost = max(p_lower, p_upper)
    t_crit = float(stats.t.ppf(1.0 - alpha, df))  # (1 - 2*alpha) 신뢰구간
    ci_low = mean_diff - t_crit * se
    ci_high = mean_diff + t_crit * se

    return {
        "is_equivalent": bool(p_tost < alpha),
        "mean_diff": mean_diff,
        "delta": delta_abs,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "p_lower": p_lower,
        "p_upper": p_upper,
        "p_tost": float(p_tost),
        "alpha": alpha,
    }


def test_paired_comparison(err_a: np.ndarray, err_b: np.ndarray) -> Dict[str, Any]:
    """두 모델의 샘플별 오차(또는 손실)에 대해 Paired t-검정과 Wilcoxon 부호순위 검정을 수행합니다."""
    a = np.asarray(err_a, dtype=float)
    b = np.asarray(err_b, dtype=float)
    mask = (~np.isnan(a)) & (~np.isnan(b))
    a, b = a[mask], b[mask]
    if len(a) < 5:
        return {"t_stat": 0.0, "t_p": 1.0, "wilcoxon_p": 1.0, "mean_diff": 0.0}

    diff = a - b
    if np.std(diff) <= 1e-12:
        return {"t_stat": 0.0, "t_p": 1.0, "wilcoxon_p": 1.0, "mean_diff": float(np.mean(diff))}

    t_stat, t_p = stats.ttest_rel(a, b)
    try:
        _, w_p = stats.wilcoxon(diff)
    except ValueError:
        w_p = 1.0

    return {
        "t_stat": float(t_stat),
        "t_p": float(t_p),
        "wilcoxon_p": float(w_p),
        "mean_diff": float(np.mean(diff)),
    }


def test_mcnemar(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> Dict[str, Any]:
    """분류 모델 A와 B의 정오답 불일치 표로부터 McNemar 카이제곱/정확 검정을 수행합니다."""
    yt = np.asarray(y_true)
    pa = np.asarray(pred_a)
    pb = np.asarray(pred_b)
    ca = (pa == yt)
    cb = (pb == yt)

    # b_cnt: A는 맞고 B는 틀림, c_cnt: A는 틀리고 B는 맞음
    b_cnt = int(np.sum(ca & (~cb)))
    c_cnt = int(np.sum((~ca) & cb))
    n_disc = b_cnt + c_cnt
    if n_disc == 0:
        return {"b_only_a_correct": 0, "c_only_b_correct": 0, "stat": 0.0, "p_value": 1.0}

    stat = float((max(0.0, abs(b_cnt - c_cnt) - 1.0) ** 2) / n_disc) if n_disc > 0 else 0.0
    p_val = float(stats.binomtest(min(b_cnt, c_cnt), n=n_disc, p=0.5).pvalue)
    return {
        "b_only_a_correct": b_cnt,
        "c_only_b_correct": c_cnt,
        "stat": stat,
        "p_value": p_val,
    }


def bh_fdr_correction(p_values: List[float]) -> List[float]:
    """Benjamini-Hochberg 다중검정 FDR 보정 q-value를 계산합니다."""
    m = len(p_values)
    if m == 0:
        return []
    arr = np.array([1.0 if (p is None or np.isnan(p)) else float(p) for p in p_values], dtype=float)
    order = np.argsort(arr)
    ranked = arr[order]
    q_vals = np.zeros(m, dtype=float)
    prev_q = 1.0
    for i in range(m - 1, -1, -1):
        rank = i + 1
        q = min(prev_q, ranked[i] * m / rank)
        q_vals[order[i]] = q
        prev_q = q
    return [float(x) for x in q_vals]


def compute_vif(df_num: pd.DataFrame) -> Dict[str, float]:
    """수치형 특성들의 분산팽창계수(VIF = 1 / (1 - R_j^2))를 QR/최소제곱 기반으로 정확히 계산합니다."""
    if df_num.shape[1] < 2 or len(df_num) < 5:
        return {col: 1.0 for col in df_num.columns}
    clean = df_num.replace([np.inf, -np.inf], np.nan)
    clean = clean.fillna(clean.median(numeric_only=True)).fillna(0.0)
    stds = clean.std(ddof=1)
    valid_cols = [c for c in clean.columns if stds[c] > 1e-12]
    if len(valid_cols) < 2:
        return {col: 1.0 for col in df_num.columns}

    # 표준화 행렬 구성 (수치 안정성 확보)
    X_raw = clean[valid_cols].to_numpy(dtype=float)
    X_std = (X_raw - X_raw.mean(axis=0, keepdims=True)) / np.maximum(X_raw.std(axis=0, ddof=1, keepdims=True), 1e-12)
    n_samples, k_cols = X_std.shape

    out = {col: 1.0 for col in df_num.columns}
    for j, col in enumerate(valid_cols):
        y_j = X_std[:, j]
        X_other = np.delete(X_std, j, axis=1)
        ss_tot = float(np.sum((y_j - y_j.mean()) ** 2))
        if ss_tot <= 1e-12:
            out[col] = 1.0
            continue
        coef, _, _, _ = np.linalg.lstsq(X_other, y_j, rcond=None)
        resid = y_j - X_other @ coef
        ss_res = float(np.sum(resid ** 2))
        r2 = max(0.0, min(1.0, 1.0 - ss_res / ss_tot))
        if 1.0 - r2 <= 1e-10:
            out[col] = float("inf")
        else:
            out[col] = float(max(1.0, 1.0 / (1.0 - r2)))
    return out


def bootstrap_metric_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn,
    n_boot: int = 200,
    alpha: float = 0.05,
    seed: int = 42
) -> Tuple[float, float, float]:
    """평가지표 함수(metric_fn)에 대해 점추정치와 Bootstrap (1-alpha) 신뢰구간 (하한, 상한)을 반환합니다."""
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    n = len(yt)
    point = float(metric_fn(yt, yp))
    if n < 5:
        return point, point, point

    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        try:
            s = float(metric_fn(yt[idx], yp[idx]))
            if not np.isnan(s):
                scores.append(s)
        except Exception:
            continue

    if not scores:
        return point, point, point
    low = float(np.percentile(scores, (alpha / 2.0) * 100.0))
    high = float(np.percentile(scores, (1.0 - alpha / 2.0) * 100.0))
    return point, low, high
