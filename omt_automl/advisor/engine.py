# -*- coding: utf-8 -*-
"""
Open Minitab × AutoML 엔지니어 맞춤형 하이퍼파라미터 튜닝 Advisor 엔진 (omt_automl.advisor.engine)
- 학습 전 데이터 진단 기반 추천(Pre-Advisor), 실시간 설정 검증(Linter),
  데이터 규모별 모델 하이퍼파라미터 탐색 공간(순수 파라미터 전용), 학습 후 개선 제안(Post-Advisor)
"""
import json
import os
from typing import Any, Dict, List, Tuple

from omt_automl.schemas import ExperimentConfig, Recommendation
from omt_automl.device_manager import detect_device_status


SEARCH_HINTS: Dict[str, str] = {
    "GBM": "소형 데이터는 num_leaves(16~64)를 줄이고 min_child_samples(15~50)를 높여 과적합을 억제하세요.",
    "CAT": "범주형 변수가 많을 때 강하며, depth는 4~7 사이가 속도와 일반화에 가장 유리합니다.",
    "XGB": "비선형 교호작용 포착에 강하며 reg_lambda(1~10)와 min_child_weight로 분산을 제어합니다.",
    "RF": "이상점과 노이즈에 매우 강건(Robust)한 배깅 트리입니다.",
    "XT": "랜덤 포레스트보다 분기 무작위성을 높여 분산을 한층 더 줄입니다.",
    "NN_TORCH": "연속형 공학 변수의 매끄러운 곡선 관계 학습에 유리하며, 트리 앙상블과 결합 시 시너지가 큽니다.",
    "LR": "빠른 기준선(Baseline) 모델이며 다중공선성이 높을 때 L2(Ridge) 규제가 작동합니다.",
}


def load_policy() -> Dict[str, Any]:
    policy_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "config", "policy.json")
    try:
        with open(policy_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def get_default_search_spaces(tier_code: str = "small", problem_type: str = "regression") -> Dict[str, Dict[str, Any]]:
    """
    데이터 규모(small / medium / large)에 맞춘 순수 모델 하이퍼파라미터 기본값을 반환합니다.
    (메타 힌트 키 '_search_hint'를 분리해 ML 라이브러리에 바로 전달 가능하도록 정합성 확보)
    """
    is_small = (tier_code == "small")
    is_large = (tier_code == "large")

    return {
        "GBM": {
            "learning_rate": 0.04 if is_small else 0.06,
            "num_leaves": 23 if is_small else (63 if is_large else 31),
            "min_child_samples": 12 if is_small else 20,
            "colsample_bytree": 0.8,
            "n_estimators": 160 if is_small else 220,
        },
        "CAT": {
            "learning_rate": 0.05 if is_small else 0.07,
            "depth": 5 if is_small else 6,
            "l2_leaf_reg": 5.0 if is_small else 3.0,
            "iterations": 220 if is_small else 320,
        },
        "XGB": {
            "learning_rate": 0.05 if is_small else 0.07,
            "max_depth": 4 if is_small else 6,
            "min_child_weight": 3 if is_small else 2,
            "subsample": 0.85,
            "colsample_bytree": 0.8,
            "reg_lambda": 2.0 if is_small else 1.0,
            "n_estimators": 160 if is_small else 220,
        },
        "RF": {
            "n_estimators": 150 if not is_large else 100,
            "max_depth": 10 if is_small else 16,
            "min_samples_leaf": 3 if is_small else 2,
            "max_features": "sqrt" if problem_type != "regression" else 0.7,
        },
        "XT": {
            "n_estimators": 150 if not is_large else 100,
            "max_depth": 12 if is_small else 18,
            "min_samples_leaf": 3 if is_small else 2,
        },
        "NN_TORCH": {
            "arch": "resnet",
            "hidden_layer_sizes": (128, 64) if is_small else (192, 128),
            "activation": "silu",
            "norm_type": "layernorm",
            "dropout": 0.15 if is_small else 0.20,
            "learning_rate_init": 2e-3,
            "weight_decay": 1e-3 if is_small else 5e-4,
            "max_epochs": 180 if is_small else 140,
            "patience": 24,
            "batch_size": 64 if is_small else 128,
            "loss_type": "huber",
            "n_ensemble": 3,
            "use_cat_embeddings": True,
        },
        "LR": {
            "C": 1.0,
        },
    }


def generate_pre_recommendations(diagnosis: Dict[str, Any]) -> Tuple[List[Recommendation], ExperimentConfig]:
    """통계 사전진단 결과를 분석해 엔지니어용 튜닝 추천 리스트와 초기 ExperimentConfig를 생성합니다."""
    recs: List[Recommendation] = []
    n_rows = int(diagnosis.get("n_rows", 1000))
    tier_code = diagnosis.get("tier_code", "small")
    ptype = diagnosis.get("problem_type", "regression")
    target_col = diagnosis.get("target_col", "")
    col_profiles = diagnosis.get("column_profiles", [])
    t_diag = diagnosis.get("target_diagnosis", {})
    leak_cols = list(diagnosis.get("leakage_suspects", []))
    high_vif_cols = list(diagnosis.get("high_vif_columns", []))

    default_metric = {
        "regression": "root_mean_squared_error",
        "binary": "roc_auc",
        "multiclass": "accuracy",
    }.get(ptype, "root_mean_squared_error")

    cfg = ExperimentConfig(
        exp_name=f"{target_col}_AutoML_분석",
        target=target_col,
        problem_type=ptype,
        eval_metric=default_metric,
        split_method="stratified" if ptype != "regression" else "random",
        custom_hyperparameters=get_default_search_spaces(tier_code, ptype),
    )

    if leak_cols:
        for lc in leak_cols:
            if lc not in cfg.ignore_columns:
                cfg.ignore_columns.append(lc)
        recs.append(Recommendation(
            rule_id="R08",
            severity="critical",
            category="🚨 데이터누수",
            title=f"타깃 누수(Leakage) 의심 변수 {len(leak_cols)}개 제외 권고",
            evidence=f"'{', '.join(leak_cols)}' 변수가 타깃({target_col})과 비정상적으로 높은 상관(|r| ≥ 0.94 또는 사후 계측 변수)을 보입니다.",
            action_summary=f"학습 제외 목록(ignore_columns)에 {', '.join(leak_cols)} 추가",
            param_changes={"ignore_columns": list(cfg.ignore_columns)},
            ignore_columns=leak_cols,
        ))
        cfg.applied_rule_ids.append("R08")

    auto_ignore = [
        p["column"] for p in col_profiles
        if p["role"] in ("id", "ignore") and p["column"] != target_col
    ]
    if auto_ignore:
        for ic in auto_ignore:
            if ic not in cfg.ignore_columns:
                cfg.ignore_columns.append(ic)
        recs.append(Recommendation(
            rule_id="R09",
            severity="recommend",
            category="전처리",
            title=f"고유 ID·상수·결측과다 컬럼 {len(auto_ignore)}개 학습 제외",
            evidence=f"'{', '.join(auto_ignore)}' 열은 행마다 값이 고유한 식별자이거나 유효 정보가 부족하여 과적합을 유발합니다.",
            action_summary=f"학습 특성에서 {', '.join(auto_ignore)} 제외",
            param_changes={"ignore_columns": list(cfg.ignore_columns)},
            ignore_columns=auto_ignore,
        ))
        cfg.applied_rule_ids.append("R09")

    group_cols = [p["column"] for p in col_profiles if p["role"] == "group"]
    time_cols = [p["column"] for p in col_profiles if p["role"] == "time"]
    has_drift = bool(t_diag.get("spc_drift", {}).get("has_drift", False))

    if has_drift and time_cols:
        t_col = time_cols[0]
        cfg.split_method = "time"
        cfg.time_col = t_col
        if t_col not in cfg.ignore_columns:
            cfg.ignore_columns.append(t_col)
        recs.append(Recommendation(
            rule_id="R07",
            severity="warn",
            category="검증전략",
            title=f"공정 시간 드리프트 감지 → 시간순 분할(TimeSeriesSplit: '{t_col}') 추천",
            evidence="I-MR 관리도 진단에서 시간 흐름에 따른 타깃 평균 이동(드리프트)이 감지되었습니다.",
            action_summary=f"split_method='time', 기준 시간열='{t_col}'",
            param_changes={"split_method": "time", "time_col": t_col},
        ))
        cfg.applied_rule_ids.append("R07")
    elif group_cols:
        g_col = group_cols[0]
        cfg.split_method = "group"
        cfg.group_col = g_col
        if g_col not in cfg.ignore_columns:
            cfg.ignore_columns.append(g_col)
        for tc in time_cols:
            if tc not in cfg.ignore_columns:
                cfg.ignore_columns.append(tc)
        recs.append(Recommendation(
            rule_id="R06",
            severity="recommend",
            category="검증전략",
            title=f"Lot/배치 그룹 컬럼('{g_col}') 감지 → Group K-Fold 분할 적용",
            evidence=f"동일 '{g_col}' 내 샘플들이 학습셋과 평가셋에 동시에 섞이면 점수가 부풀려집니다.",
            action_summary=f"split_method='group', group_col='{g_col}'",
            param_changes={"split_method": "group", "group_col": g_col},
        ))
        cfg.applied_rule_ids.append("R06")
    elif time_cols:
        for tc in time_cols:
            if tc not in cfg.ignore_columns:
                cfg.ignore_columns.append(tc)

    if tier_code == "small":
        cfg.presets = "best_quality"
        cfg.num_bag_folds = 5
        cfg.num_bag_sets = 2 if n_rows < 1500 else 1
        cfg.num_stack_levels = 1
        cfg.time_limit_sec = 90
        recs.append(Recommendation(
            rule_id="R01",
            severity="recommend",
            category="모델·앙상블",
            title=f"소형 데이터({n_rows:,}행) 맞춤 정밀 교차검증(Bagging & Stacking) 구성",
            evidence=f"표본 수가 5,000건 미만이므로 {cfg.num_bag_folds}-Fold 교차검증 앙상블로 분산을 줄입니다.",
            action_summary=f"presets='best_quality', num_bag_folds={cfg.num_bag_folds}, num_stack_levels=1",
            param_changes={"presets": "best_quality", "num_bag_folds": cfg.num_bag_folds, "num_stack_levels": 1},
        ))
        cfg.applied_rule_ids.append("R01")
    elif tier_code == "medium":
        cfg.presets = "high_quality"
        cfg.num_bag_folds = 5
        cfg.num_bag_sets = 1
        cfg.num_stack_levels = 1
        cfg.time_limit_sec = 180
        recs.append(Recommendation(
            rule_id="R02M",
            severity="info",
            category="모델·앙상블",
            title=f"중형 데이터({n_rows:,}행) 표준 고성능 앙상블 구성",
            evidence="정확도와 학습 속도의 균형이 가장 좋은 high_quality 프리셋과 5-Fold 스태킹을 적용합니다.",
            action_summary="presets='high_quality', num_bag_folds=5",
            param_changes={"presets": "high_quality", "num_bag_folds": 5},
        ))
    else:
        cfg.presets = "good_quality"
        cfg.num_bag_folds = 5
        cfg.num_stack_levels = 0
        cfg.excluded_model_types = ["KNN"]
        cfg.time_limit_sec = 300
        recs.append(Recommendation(
            rule_id="R02L",
            severity="warn",
            category="모델·앙상블",
            title=f"대용량 데이터({n_rows:,}행) 메모리 보호 및 고속 학습 구성",
            evidence="50,000행 이상에서는 거리 기반 모델(KNN)과 다단 스태킹이 메모리를 과다 사용하므로 제외합니다.",
            action_summary="presets='good_quality', num_stack_levels=0, KNN 제외",
            param_changes={"presets": "good_quality", "num_stack_levels": 0, "excluded_model_types": ["KNN"]},
        ))

    if ptype == "binary" and t_diag.get("is_imbalanced", False):
        min_r = float(t_diag.get("minority_ratio", 0.05))
        cfg.eval_metric = "average_precision" if min_r < 0.10 else "f1"
        cfg.sample_weight_strategy = "balance_weight"
        cfg.calibrate_decision_threshold = True
        recs.append(Recommendation(
            rule_id="R03",
            severity="warn",
            category="평가지표",
            title=f"불균형 이진 분류 감지 (소수 클래스 {min_r * 100:.1f}%) → PR-AUC/F1 및 임계값 보정 적용",
            evidence=f"소수 클래스 비율이 {min_r * 100:.1f}%로 낮아 Accuracy 대신 불균형에 강한 지표를 사용합니다.",
            action_summary=f"eval_metric='{cfg.eval_metric}', sample_weight='balance_weight', 임계값 자동 보정 ON",
            param_changes={
                "eval_metric": cfg.eval_metric,
                "sample_weight_strategy": "balance_weight",
                "calibrate_decision_threshold": True,
            },
        ))
        cfg.applied_rule_ids.append("R03")

    if ptype == "regression":
        desc = t_diag.get("descriptive", {})
        outliers = t_diag.get("outliers", {})
        skew_v = float(desc.get("skew") or 0.0)
        min_v = float(desc.get("min") or 0.0)
        g_cnt = int(outliers.get("grubbs_count", 0))

        # 양의 왜도(우측 긴 꼬리)이고 최솟값이 0 이상일 때만 log1p 추천 (음의 왜도는 log1p 시 악화됨)
        if skew_v > 1.2 and min_v >= 0.0:
            recs.append(Recommendation(
                rule_id="R04",
                severity="recommend",
                category="전처리",
                title=f"타깃 우측 꼬리 비대칭(왜도={skew_v:+.2f}) → 로그 변환(log1p) 옵션 검토",
                evidence="타깃 분포가 오른쪽으로 긴 꼬리를 가져 로그 변환 후 학습하면 큰 값에 의한 회귀 오차 쏠림을 줄일 수 있습니다.",
                action_summary="target_transform='log1p' 적용 가능",
                param_changes={"target_transform": "log1p"},
            ))
        if g_cnt >= 3:
            recs.append(Recommendation(
                rule_id="R05",
                severity="warn",
                category="평가지표",
                title=f"타깃에 Grubbs 통계적 이상점 {g_cnt}건 감지 → 강건 지표(MAE) 검토 권장",
                evidence=f"극단 이상점 {g_cnt}건이 포함되어 있어 제곱오차(RMSE) 대신 절대오차(MAE)가 더 안정적일 수 있습니다.",
                action_summary="eval_metric='mean_absolute_error' 전환 가능",
                param_changes={"eval_metric": "mean_absolute_error"},
            ))

        cap = t_diag.get("capability", {})
        if cap.get("available"):
            cfg.lsl = cap.get("lsl")
            cfg.usl = cap.get("usl")
            cfg.target_goal_value = cap.get("target")
            cur_cpk = cap.get("cpk")
            cpk_str = f"{cur_cpk:.3f}" if cur_cpk is not None else "N/A"
            recs.append(Recommendation(
                rule_id="R14",
                severity="info",
                category="공정최적화",
                title=f"현재 공정능력 Cpk = {cpk_str} → 학습 후 최적 조건 예측 Cpk 시뮬레이션 연동",
                evidence=f"규격(LSL={cfg.lsl}, USL={cfg.usl})이 설정되어 있어 학습된 ML 모델로 최적 세팅 시 예상 Cpk를 산출합니다.",
                action_summary="사후 최적화 및 예측 Cpk 활성화",
                param_changes={},
            ))

    if high_vif_cols:
        recs.append(Recommendation(
            rule_id="R11",
            severity="info",
            category="전처리",
            title=f"다중공선성(VIF > 10) 변수 {len(high_vif_cols)}개 감지 ({', '.join(high_vif_cols[:4])})",
            evidence="서로 강하게 연동되는 공정 변수들이 존재합니다. 순열 변수 중요도가 두 변수로 분산될 수 있으니 함께 해석하세요.",
            action_summary="선형 모델 L2 규제 유지 및 중요도 공동 해석",
            param_changes={},
        ))

    dev = detect_device_status()
    recs.append(Recommendation(
        rule_id="R15",
        severity="info",
        category="하드웨어",
        title=f"연산 장치 자동 감지: {dev.status_badge_text}",
        evidence=dev.fallback_reason or f"현재 서버에서 {dev.device_name} 장치를 사용할 수 있습니다.",
        action_summary=f"권장 연산 모드: {dev.recommended_mode.upper()} (GPU 불가 시 CPU 자동 전환 보장)",
        param_changes={"device_preference": "auto"},
    ))

    return recs, cfg


def lint_and_estimate_config(cfg: ExperimentConfig, n_rows: int = 1000, n_features: int = 10) -> Dict[str, Any]:
    """ExperimentConfig의 정책 위반·모순 여부를 대소문자 정규화 기반으로 검사하고 예상 시간/메모리를 추정합니다."""
    policy_root = load_policy()
    policy = policy_root.get("commercial_license_policy", {})
    strict_comm = bool(policy.get("strict_commercial_only", True))
    allowed_presets = {str(p).lower() for p in policy.get("allowed_presets", ["best_quality", "high_quality", "good_quality", "medium_quality", "optimize_for_deployment"])}
    blocked_presets = {str(p).lower() for p in policy.get("blocked_presets", ["noncommercial", "extreme"])}
    blocked_models = {str(m).upper() for m in policy.get("blocked_model_types", ["TABPFN", "TABPFNV2", "TABICL", "MITRA"])}

    errors: List[str] = []
    warnings: List[str] = []

    preset_low = str(cfg.presets or "").lower().strip()
    if preset_low in blocked_presets or (strict_comm and allowed_presets and preset_low not in allowed_presets):
        errors.append(f"라이선스 정책 위반: '{cfg.presets}' 프리셋은 허용 목록에 없습니다. 'best_quality', 'high_quality', 'good_quality' 중 선택하세요.")

    bad_models = [m for m in cfg.included_model_types if str(m).upper() in blocked_models]
    if bad_models:
        errors.append(f"라이선스 정책 위반: {', '.join(bad_models)} 모델은 사내 상업용 정책상 차단되어 있습니다.")

    reg_metrics = {"root_mean_squared_error", "mean_absolute_error", "r2", "mean_squared_error", "median_absolute_error"}
    cls_metrics = {"roc_auc", "average_precision", "f1", "f1_macro", "accuracy", "balanced_accuracy", "log_loss"}
    if cfg.problem_type == "regression" and cfg.eval_metric in cls_metrics:
        errors.append(f"설정 오류: 회귀(regression) 문제에는 '{cfg.eval_metric}' 지표를 사용할 수 없습니다. (RMSE, MAE, R2 중 선택)")
    elif cfg.problem_type in ("binary", "multiclass") and cfg.eval_metric in reg_metrics:
        errors.append(f"설정 오류: 분류({cfg.problem_type}) 문제에는 '{cfg.eval_metric}' 지표를 사용할 수 없습니다.")
    elif cfg.problem_type == "multiclass" and cfg.eval_metric in ("average_precision", "f1"):
        warnings.append("다중 분류(multiclass)에서는 'f1' 대신 'f1_macro'로 자동 보정되어 계산됩니다.")

    if cfg.num_stack_levels > 0 and cfg.num_bag_folds < 2:
        warnings.append("스태킹을 사용하려면 교차검증 폴드가 2 이상이어야 합니다. 실행 시 3 이상으로 자동 보정됩니다.")

    excl_upper = {str(x).upper() for x in (cfg.excluded_model_types or [])}
    active_models = [str(m).upper() for m in (cfg.included_model_types or []) if str(m).upper() not in excl_upper]
    if not active_models:
        errors.append("최소 1개 이상의 학습 알고리즘(GBM, CAT, XGB, RF 등)을 선택해야 합니다.")

    n_models = max(1, len(active_models))
    folds = max(2, cfg.num_bag_folds) * max(1, cfg.num_bag_sets)
    stack_mult = 1 + (0.4 if cfg.num_stack_levels >= 1 else 0.0)
    hpo_mult = max(1, cfg.hpo_num_trials // 3) if cfg.hpo_enabled else 1

    base_sec_per_fit = max(0.3, (n_rows / 3000.0) * (max(5, n_features) / 10.0) * 1.1)
    est_sec = int(min(cfg.time_limit_sec, round(base_sec_per_fit * n_models * folds * stack_mult * hpo_mult)))
    est_sec = max(3, est_sec)

    if cfg.hpo_enabled and cfg.num_bag_folds >= 5 and cfg.time_limit_sec < 120:
        warnings.append(f"HPO({cfg.hpo_num_trials}회)와 {cfg.num_bag_folds}-Fold를 함께 켜면 시간 예산({cfg.time_limit_sec}초)이 부족할 수 있습니다.")

    est_mem_mb = int(round(120 + (n_rows * max(5, n_features) * 8 * folds) / (1024 * 1024) * 3.5))

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "estimated_time_sec": est_sec,
        "estimated_memory_mb": est_mem_mb,
    }


def generate_post_recommendations(summary: Dict[str, Any]) -> List[Dict[str, Any]]:
    """학습 완료 후 결과를 바탕으로 다음 실험 개선 제안(Post-Advisor Q01~Q05)을 생성합니다."""
    post_advice: List[Dict[str, Any]] = []
    lb = summary.get("leaderboard", [])
    tost_info = summary.get("model_equivalence_tost", {})
    fi_list = summary.get("feature_importance", [])

    if tost_info and tost_info.get("is_equivalent"):
        fast_m = tost_info.get("fast_model", "단일 모델")
        best_m = tost_info.get("best_model", "앙상블 모델")
        speedup = tost_info.get("speedup_ratio", 2.5)
        post_advice.append({
            "rule_id": "Q03",
            "title": f"💡 배포 최적화 추천: '{fast_m}' 단일 모델이 최고 앙상블('{best_m}')과 통계적으로 동등합니다 (TOST p={tost_info.get('p_tost', 0.0):.4f})",
            "detail": f"두 모델의 예측 오차 차이가 허용 범위(±{tost_info.get('delta', 0):.4g}) 이내로 입증되었습니다. 현장 설비 탑재 시 '{fast_m}'을 사용하면 정확도 손실 없이 추론 속도를 약 {speedup:.1f}배 높일 수 있습니다.",
            "suggested_change": {"num_stack_levels": 0, "presets": "optimize_for_deployment"},
        })

    noise_cols = [
        item["feature"] for item in fi_list
        if float(item.get("importance", 0.0)) <= 0.0 or float(item.get("p_value", 0.0)) > 0.25
    ]
    if noise_cols and len(fi_list) > len(noise_cols):
        post_advice.append({
            "rule_id": "Q04",
            "title": f"🧹 불필요한 노이즈 인자 {len(noise_cols)}개 제거 후 재학습 제안 ({', '.join(noise_cols[:4])})",
            "detail": f"순열 중요도 평가 결과 {', '.join(noise_cols[:4])} 변수는 예측 기여도가 0 이하이거나 통계적으로 유의하지 않습니다(p > 0.25). 이 변수들을 제외하고 재학습하면 모델이 단순해지고 일반화 성능이 향상될 수 있습니다.",
            "suggested_change": {"add_ignore_columns": noise_cols},
        })

    # Q01: 검증 점수보다 테스트 점수가 실제로 하락한 경우(방향성 검증)만 과적합 주의
    if lb:
        best_row = lb[0]
        val_s = best_row.get("score_val")
        test_s = best_row.get("score_test")
        if val_s is not None and test_s is not None and abs(val_s) > 1e-6:
            drop = float(val_s) - float(test_s)  # 높을수록 좋은 점수 기준: val > test가 성능 하락
            rel_drop = drop / max(1e-6, abs(float(val_s)))
            if drop > 0 and rel_drop > 0.15:
                post_advice.append({
                    "rule_id": "Q01",
                    "title": "⚠️ 검증 점수 대비 테스트셋 성능 하락 감지 (과적합 주의)",
                    "detail": f"교차검증 점수({val_s:.4f}) 대비 홀드아웃 테스트 점수({test_s:.4f})가 하락했습니다. 트리 깊이를 줄이거나 규제 강도를 높여 재실험해 보세요.",
                    "suggested_change": {"num_bag_sets": 2, "num_stack_levels": 0},
                })

    if not post_advice:
        post_advice.append({
            "rule_id": "Q00",
            "title": "✅ 모델 학습 및 일반화 상태 양호",
            "detail": "교차검증 점수와 테스트셋 성능이 안정적으로 일치합니다. 우측 '예측·최적화' 페이지에서 최적 공정 조건 역설계와 확인 실험(DOE)을 진행해 보세요.",
            "suggested_change": {},
        })

    return post_advice
