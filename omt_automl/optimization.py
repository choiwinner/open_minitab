# -*- coding: utf-8 -*-
"""
AutoML 모델 기반 실시간 What-If 시뮬레이터 및 공정 조건 역설계(Inverse Optimization) 모듈 (omt_automl.optimization)
- 1) 단일/인터랙티브 공정 조건 예측 + 95% 불확실성 구간 + 수치/범주 외삽(Extrapolation) 경고
- 2) 목표값 수렴(Target) / 최대화(Maximize) / 최소화(Minimize) 공정 역설계
     * 이진 분류 양성 클래스(positive_class) 명시 반영
     * 다중 분류 목표 클래스(target_class) 지정 기반 1·2·3단계 일관 최적화 & 몬테카를로
     * 정수형 변수 이산 제약 및 범주형 변수 혼합 탐색 지원
     * 2단계 국소 최적화에 불확실성 페널티 반영 및 개선 시에만 업데이트 + 다양성 Top-5 추출
- 3) feature_importance 기반 핵심 상위 인자 DOE 핸드오프 생성
"""

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import optimize
import plotly.graph_objects as go

import omt_stats
from omt_automl.plots import apply_chart_theme, get_theme_palette


def run_whatif_prediction(
    artifact: Any,
    input_values: Dict[str, Any],
) -> Dict[str, Any]:
    """
    단일 공정 조건(1행)에 대해 예측값, 95% 불확실성 구간, 수치/범주 외삽 경고를 반환합니다.
    """
    if not isinstance(input_values, dict):
        input_values = {}

    row_data: Dict[str, Any] = {}
    extrapolation_warnings: List[str] = []

    for col in artifact.feature_cols:
        f_info = artifact.feature_ranges.get(col, {})
        val = input_values.get(col)
        if f_info.get("type") == "numeric":
            med = float(f_info.get("median", 0.0))
            try:
                num_v = float(val) if val is not None else med
                if not math.isfinite(num_v):
                    num_v = med
            except Exception:
                num_v = med
            row_data[col] = num_v
            f_min = float(f_info.get("min", num_v))
            f_max = float(f_info.get("max", num_v))
            if num_v < f_min or num_v > f_max:
                extrapolation_warnings.append(
                    f"'{col}' 입력값({num_v:.3f})이 학습 데이터 범위[{f_min:.3f} ~ {f_max:.3f}]를 벗어났습니다 (외삽 구간 주의)."
                )
        else:
            cats = [str(c) for c in f_info.get("categories", [])]
            cat_v = str(val) if val is not None else str(f_info.get("default", ""))
            row_data[col] = cat_v
            if cats and cat_v not in cats:
                extrapolation_warnings.append(
                    f"'{col}' 입력 범주('{cat_v}')는 학습 데이터에 없던 미지의 범주입니다 (외삽 주의)."
                )

    one_df = pd.DataFrame([row_data])
    pred_label_or_val = artifact.predict(one_df)[0]
    unc_std = float(artifact.predict_uncertainty_std(one_df)[0])

    ptype = artifact.cfg.problem_type
    result: Dict[str, Any] = {
        "problem_type": ptype,
        "input_row": row_data,
        "uncertainty_std": round(unc_std, 4),
        "extrapolation_warnings": extrapolation_warnings,
    }

    if ptype == "regression":
        p_val = float(pred_label_or_val)
        ci_half = 1.96 * max(unc_std, 1e-4)
        result.update({
            "predicted_value": round(p_val, 4),
            "ci_95_low": round(p_val - ci_half, 4),
            "ci_95_high": round(p_val + ci_half, 4),
            "display_text": f"{p_val:.4f} (95% 예측구간: {p_val - ci_half:.4f} ~ {p_val + ci_half:.4f})",
        })
    elif ptype == "binary":
        prob_pos = float(artifact.predict_proba(one_df)[0])
        pos_lbl = getattr(artifact, "positive_class", None) or (artifact.class_labels[1] if len(artifact.class_labels) == 2 else "양성")
        result.update({
            "predicted_class": str(pred_label_or_val),
            "positive_class": str(pos_lbl),
            "positive_probability": round(prob_pos, 4),
            "decision_threshold": float(artifact.decision_threshold),
            "display_text": f"판정: {pred_label_or_val} ('{pos_lbl}' 확률: {prob_pos * 100:.2f}%, 기준 임계값: {artifact.decision_threshold:.2f})",
        })
    else:
        prob_vec = np.asarray(artifact.predict_proba(one_df)[0], dtype=float)
        class_probs = {
            str(lbl): round(float(p), 4)
            for lbl, p in zip(artifact.class_labels, prob_vec)
        }
        result.update({
            "predicted_class": str(pred_label_or_val),
            "class_probabilities": class_probs,
            "display_text": f"예측 클래스: {pred_label_or_val} (최대 확률: {float(np.max(prob_vec)) * 100:.1f}%)",
        })

    return result


def optimize_process_conditions(
    artifact: Any,
    goal: str = "target",  # "target" | "maximize" | "minimize"
    target_val: Optional[float] = None,
    fixed_features: Optional[Dict[str, Any]] = None,
    bounds_override: Optional[Dict[str, Tuple[float, float]]] = None,
    lsl: Optional[float] = None,
    usl: Optional[float] = None,
    n_candidates: int = 600,
    seed: int = 42,
    target_class: Optional[str] = None,
    feature_importance: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    학습된 AutoML 모델을 대리 모델로 활용해 목표 품질을 달성하는 최적 공정 조건 Top 5를 역설계합니다.
    - 다중 분류에서는 target_class(미지정 시 첫 번째 클래스)의 예측 확률을 1·2·3단계 모두 일관 최적화합니다.
    - 정수형 변수는 반올림 제약을 적용하고, 범주형 변수도 1단계 혼합 공간 탐색에 포함합니다.
    """
    rng = np.random.default_rng(seed)
    fixed_features = fixed_features or {}
    bounds_override = bounds_override or {}
    ptype = artifact.cfg.problem_type

    if lsl is None:
        lsl = artifact.cfg.lsl
    if usl is None:
        usl = artifact.cfg.usl

    # 타깃 기본 목표값: 학습 데이터 실제 중앙값 우선 (근거 없는 100.0 하드코딩 제거)
    t_stats = getattr(artifact, "target_stats", {}) or {}
    if target_val is None:
        if artifact.cfg.target_goal_value is not None:
            target_val = float(artifact.cfg.target_goal_value)
        elif lsl is not None and usl is not None:
            target_val = 0.5 * (float(lsl) + float(usl))
        elif "median" in t_stats:
            target_val = float(t_stats["median"])
        else:
            target_val = 0.0

    # 다중 분류 목표 클래스 인덱스 결정
    target_cls_idx = 0
    target_cls_label = None
    if ptype == "multiclass" and artifact.class_labels:
        if target_class is not None and str(target_class) in artifact.class_labels:
            target_cls_idx = artifact.class_labels.index(str(target_class))
        else:
            target_cls_idx = 0
        target_cls_label = artifact.class_labels[target_cls_idx]
    elif ptype == "binary":
        target_cls_label = getattr(artifact, "positive_class", None) or (artifact.class_labels[1] if len(artifact.class_labels) == 2 else "양성")

    def _eval_scalar_response(df_in: pd.DataFrame) -> np.ndarray:
        if ptype == "regression":
            return np.asarray(artifact.predict(df_in), dtype=float).ravel()
        proba = np.asarray(artifact.predict_proba(df_in), dtype=float)
        if ptype == "binary":
            return proba.ravel()
        if proba.ndim == 2 and target_cls_idx < proba.shape[1]:
            return proba[:, target_cls_idx]
        return proba.ravel()

    def _compute_loss(pred_v: np.ndarray, unc_v: np.ndarray) -> np.ndarray:
        if goal == "maximize":
            return -pred_v + 0.15 * unc_v
        if goal == "minimize":
            return pred_v + 0.15 * unc_v
        return np.abs(pred_v - float(target_val)) + 0.15 * unc_v

    tunable_num_cols: List[str] = []
    tunable_cat_cols: List[str] = []
    bounds_list: List[Tuple[float, float]] = []
    is_int_map: Dict[str, bool] = {}
    baseline_row: Dict[str, Any] = {}
    bound_warnings: List[str] = []

    for col in artifact.feature_cols:
        f_info = artifact.feature_ranges.get(col, {})
        if f_info.get("type") == "numeric":
            med = float(f_info.get("median", 0.0))
            tr_min = float(f_info.get("min", med - 1.0))
            tr_max = float(f_info.get("max", med + 1.0))
            is_int_col = bool(f_info.get("is_integer", False))
            is_int_map[col] = is_int_col
            baseline_row[col] = float(fixed_features[col]) if col in fixed_features else (round(med) if is_int_col else med)
            if col not in fixed_features:
                if col in bounds_override:
                    b_min, b_max = float(bounds_override[col][0]), float(bounds_override[col][1])
                    if b_min < tr_min or b_max > tr_max:
                        bound_warnings.append(f"'{col}' 탐색 범위가 학습 데이터 범위[{tr_min:.3f}~{tr_max:.3f}]를 벗어납니다.")
                else:
                    b_min, b_max = tr_min, tr_max
                if b_max <= b_min:
                    b_max = b_min + (1.0 if is_int_col else 1e-3)
                tunable_num_cols.append(col)
                bounds_list.append((b_min, b_max))
        else:
            cats = [str(c) for c in f_info.get("categories", ["기본값"])]
            default_cat = str(fixed_features.get(col, f_info.get("default", cats[0])))
            baseline_row[col] = default_cat
            if col not in fixed_features and len(cats) >= 2:
                tunable_cat_cols.append(col)

    base_df = pd.DataFrame([baseline_row])
    base_pred = float(_eval_scalar_response(base_df)[0])

    # 1단계: 혼합 공간(수치 + 정수 + 범주형) 글로벌 Latin-Hypercube 근사 탐색
    cand_df = pd.DataFrame([baseline_row] * n_candidates)
    for col, (b_min, b_max) in zip(tunable_num_cols, bounds_list):
        u = (np.arange(n_candidates) + rng.uniform(0.0, 1.0, size=n_candidates)) / n_candidates
        rng.shuffle(u)
        vals = b_min + u * (b_max - b_min)
        if is_int_map.get(col):
            vals = np.clip(np.round(vals), math.ceil(b_min), math.floor(b_max) if math.floor(b_max) >= math.ceil(b_min) else math.ceil(b_min))
        cand_df[col] = vals

    for col in tunable_cat_cols:
        cats = [str(c) for c in artifact.feature_ranges.get(col, {}).get("categories", ["기본값"])]
        cand_df[col] = rng.choice(cats, size=n_candidates)

    preds = _eval_scalar_response(cand_df)
    unc_stds = artifact.predict_uncertainty_std(cand_df)
    losses = _compute_loss(preds, unc_stds)
    order = np.argsort(losses)

    # 2단계: 최우수 후보점에서 경계 제약 Powell 국소 최적화 (동일 손실함수 적용 + 개선 시에만 반영)
    if tunable_num_cols:
        best_init_idx = int(order[0])
        best_init_row = cand_df.iloc[best_init_idx].to_dict()
        x0 = np.array([float(best_init_row[c]) for c in tunable_num_cols], dtype=float)
        best_init_loss = float(losses[best_init_idx])

        def _vec_to_row(x_vec: np.ndarray) -> Dict[str, Any]:
            r_dict = dict(best_init_row)
            for idx_c, c_name in enumerate(tunable_num_cols):
                b_l, b_u = bounds_list[idx_c]
                v = float(np.clip(x_vec[idx_c], b_l, b_u))
                if is_int_map.get(c_name):
                    v = float(round(v))
                r_dict[c_name] = v
            return r_dict

        def _obj_fn(x_vec: np.ndarray) -> float:
            df_1 = pd.DataFrame([_vec_to_row(x_vec)])
            p_1 = _eval_scalar_response(df_1)
            u_1 = artifact.predict_uncertainty_std(df_1)
            return float(_compute_loss(p_1, u_1)[0])

        try:
            opt_res = optimize.minimize(
                _obj_fn,
                x0,
                method="Powell",
                bounds=bounds_list,
                options={"maxiter": 40, "maxfev": 160},
            )
            refined_row = _vec_to_row(opt_res.x)
            ref_df = pd.DataFrame([refined_row])
            ref_pred = float(_eval_scalar_response(ref_df)[0])
            ref_unc = float(artifact.predict_uncertainty_std(ref_df)[0])
            ref_loss = float(_compute_loss(np.array([ref_pred]), np.array([ref_unc]))[0])
            # 실제로 손실이 개선된 경우에만 반영하고 순위 재정렬!
            if ref_loss < best_init_loss:
                for k_col, v_col in refined_row.items():
                    cand_df.at[best_init_idx, k_col] = v_col
                preds[best_init_idx] = ref_pred
                unc_stds[best_init_idx] = ref_unc
                losses[best_init_idx] = ref_loss
                order = np.argsort(losses)
        except Exception:
            pass

    # 다양성 필터를 적용한 상위 5개 최적 공정 레시피 추출
    selected_indices: List[int] = []
    spans = np.array([max(1e-9, b_u - b_l) for b_l, b_u in bounds_list], dtype=float)
    for idx in order:
        if len(selected_indices) >= 5:
            break
        if not selected_indices or not tunable_num_cols:
            selected_indices.append(int(idx))
            continue
        vec = np.array([float(cand_df.iloc[idx][c]) for c in tunable_num_cols], dtype=float)
        too_close = False
        for prev_i in selected_indices:
            p_vec = np.array([float(cand_df.iloc[prev_i][c]) for c in tunable_num_cols], dtype=float)
            norm_dist = float(np.sqrt(np.mean(((vec - p_vec) / spans) ** 2)))
            if norm_dist < 0.08:
                too_close = True
                break
        if not too_close:
            selected_indices.append(int(idx))
    # 다양성 필터 후 5개 미만이면 남은 상위 후보 보충
    for idx in order:
        if len(selected_indices) >= 5:
            break
        if int(idx) not in selected_indices:
            selected_indices.append(int(idx))

    top_candidates: List[Dict[str, Any]] = []
    for rank_i, idx in enumerate(selected_indices, start=1):
        row_dict = {}
        for c in artifact.feature_cols:
            val = cand_df.iloc[idx][c]
            if c in tunable_num_cols:
                row_dict[c] = int(round(float(val))) if is_int_map.get(c) else round(float(val), 4)
            else:
                row_dict[c] = val
        top_candidates.append({
            "rank": rank_i,
            "predicted_response": round(float(preds[idx]), 4),
            "uncertainty_std": round(float(unc_stds[idx]), 4),
            "conditions": row_dict,
        })

    best_recipe = top_candidates[0]["conditions"] if top_candidates else baseline_row
    best_pred_val = top_candidates[0]["predicted_response"] if top_candidates else round(base_pred, 4)

    # 3단계: 최적 레시피 주변 몬테카를로 시뮬레이션 (동일 target_class 일관 적용)
    mc_n = 400
    mc_df = pd.DataFrame([best_recipe] * mc_n)
    for col, (b_min, b_max) in zip(tunable_num_cols, bounds_list):
        sigma_x = max(1e-5, (b_max - b_min) * 0.025)
        noisy = np.clip(rng.normal(float(best_recipe[col]), sigma_x, size=mc_n), b_min, b_max)
        if is_int_map.get(col):
            noisy = np.round(noisy)
        mc_df[col] = noisy

    if ptype == "regression":
        mc_preds = _eval_scalar_response(mc_df)
        mc_preds = mc_preds + rng.normal(0.0, max(1e-4, float(top_candidates[0]["uncertainty_std"]) * 0.5), size=mc_n)
        predicted_capability = omt_stats.compute_capability(mc_preds, lsl=lsl, usl=usl, target=target_val)
    else:
        mc_preds = _eval_scalar_response(mc_df)
        predicted_capability = {
            "target_class": target_cls_label,
            "mean": round(float(np.mean(mc_preds)), 4),
            "std_overall": round(float(np.std(mc_preds, ddof=1)), 4),
            "expected_target_prob_pct": round(float(np.mean(mc_preds) * 100.0), 2),
            "expected_defect_rate_pct": round(float(np.mean(mc_preds) * 100.0), 2),
        }

    # 4단계: DOE 핸드오프용 핵심 인자 (feature_importance 상위 순 우선 정렬!)
    if feature_importance:
        fi_order = [r["feature"] for r in feature_importance if r.get("feature") in tunable_num_cols]
        ordered_num_cols = fi_order + [c for c in tunable_num_cols if c not in fi_order]
    else:
        ordered_num_cols = list(tunable_num_cols)

    doe_handoff_factors: List[Dict[str, Any]] = []
    for col in ordered_num_cols[:5]:
        f_info = artifact.feature_ranges.get(col, {})
        b_min = float(f_info.get("min", 0.0))
        b_max = float(f_info.get("max", 1.0))
        opt_center = float(best_recipe.get(col, f_info.get("median", 0.5)))
        half_span = max(1e-4, (b_max - b_min) * 0.15)
        low_v = round(max(b_min, opt_center - half_span), 3)
        high_v = round(min(b_max, opt_center + half_span), 3)
        if high_v <= low_v:
            low_v, high_v = round(b_min, 3), round(b_max, 3)
        doe_handoff_factors.append({
            "name": col,
            "low": low_v,
            "center": round(opt_center, 3),
            "high": high_v,
            "baseline": round(float(baseline_row.get(col, opt_center)), 3),
            "span": max(1e-6, b_max - b_min),
        })

    return {
        "goal": goal,
        "target_val": target_val,
        "target_class": target_cls_label,
        "lsl": lsl,
        "usl": usl,
        "bound_warnings": bound_warnings,
        "baseline_prediction": round(base_pred, 4),
        "best_prediction": best_pred_val,
        "baseline_conditions": baseline_row,
        "best_conditions": best_recipe,
        "top_candidates": top_candidates,
        "predicted_capability": predicted_capability,
        "mc_simulated_values": np.round(mc_preds[:300], 4).tolist(),
        "doe_handoff_factors": doe_handoff_factors,
    }


def build_optimization_figure(opt_result: Dict[str, Any], theme: str = "light") -> go.Figure:
    """공정 최적화 전/후 비교 및 몬테카를로 예상 품질 분포 차트 (1x2)"""
    from plotly.subplots import make_subplots

    pal = get_theme_palette(theme)
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "① 최적 레시피 적용 시 예상 품질 분포 (Monte Carlo 시뮬레이션)",
            "② 주요 공정 인자 조정 폭 (기존 중앙값 → 최적 추천값)",
        ),
        horizontal_spacing=0.14,
    )

    mc_vals = np.array(opt_result.get("mc_simulated_values", []), dtype=float)
    if len(mc_vals) > 0:
        fig.add_trace(
            go.Histogram(
                x=mc_vals,
                nbinsx=25,
                marker_color=pal["secondary"],
                opacity=0.82,
                name="최적 조건 예상 분포",
            ),
            row=1,
            col=1,
        )
        fig.add_vline(
            x=float(opt_result.get("baseline_prediction", np.mean(mc_vals))),
            line_dash="dot",
            line_color=pal["muted_color"],
            annotation_text="기존 기준치",
            row=1,
            col=1,
        )
        fig.add_vline(
            x=float(opt_result.get("best_prediction", np.mean(mc_vals))),
            line_dash="dash",
            line_color=pal["primary"],
            annotation_text="최적 예측치",
            row=1,
            col=1,
        )
        if opt_result.get("lsl") is not None:
            fig.add_vline(x=float(opt_result["lsl"]), line_dash="dot", line_color=pal["danger"], annotation_text="LSL", row=1, col=1)
        if opt_result.get("usl") is not None:
            fig.add_vline(x=float(opt_result["usl"]), line_dash="dot", line_color=pal["danger"], annotation_text="USL", row=1, col=1)

    factors = opt_result.get("doe_handoff_factors", [])
    if factors:
        names = [f["name"] for f in factors]
        base_v = [float(f["baseline"]) for f in factors]
        opt_v = [float(f["center"]) for f in factors]
        spans = [float(f.get("span") or max(1e-6, abs(f["high"] - f["low"]))) for f in factors]
        # baseline == 0일 때 수억 % 폭발 방지: 학습 범위(span) 대비 정규화 이동폭(%) 사용
        pct_changes = [
            round(((o - b) / max(1e-6, abs(b) if abs(b) > 1e-3 else sp)) * 100.0, 2)
            for b, o, sp in zip(base_v, opt_v, spans)
        ]
        fig.add_trace(
            go.Bar(
                y=names,
                x=pct_changes,
                orientation="h",
                marker_color=[pal["primary"] if p >= 0 else pal["accent"] for p in pct_changes],
                text=[f"{p:+.1f}% ({b}→{o})" for p, b, o in zip(pct_changes, base_v, opt_v)],
                textposition="auto",
                name="변경률(%)",
            ),
            row=1,
            col=2,
        )
        fig.update_xaxes(title_text="기존 대비 조정 폭 (%)", row=1, col=2)

    fig.update_layout(showlegend=False)
    cap = opt_result.get("predicted_capability", {})
    cpk_txt = f" | 예상 Cpk={cap['cpk']:.2f}" if cap.get("cpk") is not None else ""
    cls_txt = f" [대상: {opt_result['target_class']}]" if opt_result.get("target_class") else ""
    return apply_chart_theme(
        fig,
        theme=theme,
        height=420,
        title_text=f"🎯 최적 공정 조건 시뮬레이션{cls_txt} (기존: {opt_result.get('baseline_prediction')} → 최적: {opt_result.get('best_prediction')}{cpk_txt})",
    )
