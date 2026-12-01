# -*- coding: utf-8 -*-
"""
저장 모델 안전 직렬화/역직렬화 · 파라미터 인스펙터 · 순수 sklearn 재현 코드 생성 · 외부 Test 평가 모듈
(omt_automl.model_eval)

주요 기능:
1. 모델 안전 저장/불러오기:
   - TrainedExperimentArtifact에 선택 메타(saved_meta: 별칭, 메모, 학습 시 기준 성능)를 첨부해 .pkl로 저장.
     외부 Python에서도 pickle.load() 후 바로 .predict(df)가 동작하며 구버전 .pkl과 100% 호환됩니다.
   - 허용 모듈 화이트리스트 기반 _SafeModelUnpickler로 악성 pickle 페이로드(os/subprocess/eval 등) 실행을 차단합니다.
2. 모델 구조·하이퍼파라미터 인스펙터 & 순수 sklearn 등 재현 코드 생성:
   - 아티팩트 내부의 모든 모델 종류, 실제 Python 클래스, K-Fold 수, 앙상블 가중치, 전체 하이퍼파라미터,
     전처리 파이프라인 및 파생 변수 수식을 투명하게 조회합니다.
   - 동일 라이브러리 재현 코드와 순수 scikit-learn 단독 재현 코드를 자동 생성합니다.
3. 별도 외부 Test Data 정밀 평가:
   - 필수 입력 열 누락/추가, 학습 범위 이탈(외삽) 비율, 처음 보는 범주(Unseen Category)를 사전 진단합니다.
   - 정답 열이 있으면 회귀/분류 다중 지표(95% 신뢰구간), 학습 시 대비 성능 변화(Δ), 혼동행렬/잔차/ROC 데이터,
     임계값 실시간 시뮬레이션, 오차 상위·오분류 행 추출, 내부 전체 모델 비교 리더보드를 산출합니다.
   - 정답 열이 없으면 순수 예측 모드(예측값, 불확실성 Std, 분류 확률)로 안전하게 동작합니다.
"""

from datetime import datetime
import copy
import html
import io
import json
import math
import pickle
import pprint
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.io as pio
from sklearn import metrics as sk_metrics

from omt_automl.engine_runner import (
    ENCODER_GUIDE_META,
    SCALER_GUIDE_META,
    TrainedExperimentArtifact,
    _infer_family_from_model_name,
    _normalize_target_str,
    compute_detailed_metrics,
    compute_eval_score,
    compute_permutation_importance,
)
from omt_automl.feature_engineering import describe_feature_spec, op_kind_label


# =====================================================================
# 1. 안전 Pickle 직렬화 / 역직렬화 (화이트리스트 Restricted Unpickler)
# =====================================================================
_ALLOWED_MODULE_PREFIXES = (
    "omt_automl.",
    "numpy.",
    "pandas.",
    "sklearn.",
    "lightgbm.",
    "xgboost.",
    "catboost.",
    "scipy.",
    "torch.",
    "joblib.",
)

_ALLOWED_EXACT_MODULES = {
    "numpy",
    "pandas",
    "sklearn",
    "lightgbm",
    "xgboost",
    "catboost",
    "scipy",
    "torch",
    "omt_automl",
}

_ALLOWED_SAFE_BUILTINS = {
    "dict",
    "list",
    "tuple",
    "set",
    "frozenset",
    "slice",
    "range",
    "complex",
    "bytes",
    "bytearray",
    "str",
    "int",
    "float",
    "bool",
    "object",
}

_ALLOWED_STDLIB_SYMBOLS = {
    "copyreg": {"_reconstructor"},
    "copy_reg": {"_reconstructor"},
    "_codecs": {"encode"},
    "codecs": {"encode"},
    "collections": {"OrderedDict", "defaultdict", "deque", "Counter"},
    "datetime": {"datetime", "date", "time", "timedelta", "timezone"},
    "pathlib": {"PosixPath", "WindowsPath", "PurePosixPath", "PureWindowsPath"},
    "re": {"_compile", "Pattern", "RegexFlag"},
    "functools": {"partial"},
}


class _SafeModelUnpickler(pickle.Unpickler):
    """허용된 ML/과학계산 모듈과 안전 기본 타입만 역직렬화하는 제한 Unpickler."""

    def find_class(self, module: str, name: str) -> Any:
        # 보안 위험 모듈·심볼(os, subprocess, eval, exec 등)은 즉시 차단
        if module == "builtins":
            if name in _ALLOWED_SAFE_BUILTINS:
                return super().find_class(module, name)
            raise pickle.UnpicklingError(f"보안 정책에 의해 허용되지 않는 내장 심볼입니다: {module}.{name}")

        if module in _ALLOWED_STDLIB_SYMBOLS:
            if name in _ALLOWED_STDLIB_SYMBOLS[module]:
                return super().find_class(module, name)
            raise pickle.UnpicklingError(f"보안 정책에 의해 허용되지 않는 표준 라이브러리 심볼입니다: {module}.{name}")

        if module in _ALLOWED_EXACT_MODULES or any(module.startswith(p) for p in _ALLOWED_MODULE_PREFIXES):
            # 허용 모듈 내부에서도 위험한 하위 함수(system/popen 등) 차단
            if any(bad in name.lower() for bad in ("system", "popen", "eval", "exec", "__import__")):
                raise pickle.UnpicklingError(f"보안 정책에 의해 차단된 심볼입니다: {module}.{name}")
            return super().find_class(module, name)

        raise pickle.UnpicklingError(f"보안 정책에 의해 허용되지 않는 모듈입니다: {module}.{name}")


def attach_saved_meta(
    artifact: TrainedExperimentArtifact,
    alias: str = "",
    memo: str = "",
    summary: Optional[Dict[str, Any]] = None,
    selected_model: Optional[str] = None,
    exp_id: Optional[str] = None,
    domain_context_override: Optional[Dict[str, Any]] = None,
) -> TrainedExperimentArtifact:
    """
    저장용 아티팩트 복사본에 별칭·메모·학습 당시 기준 성능·도메인/컬럼 사전·피처 엔지니어링 메타(saved_meta)를 부착합니다.
    원본 TrainedExperimentArtifact 인터페이스를 유지하므로 외부에서도 바로 .predict(df)가 가능합니다.
    """
    art_copy = copy.deepcopy(artifact)
    if selected_model and (selected_model == "WeightedEnsemble_L2" or selected_model in art_copy.models_by_name):
        art_copy.best_model_name = selected_model

    prev_meta = dict(getattr(art_copy, "saved_meta", {}) or {})
    sum_d = summary or {}
    lb = sum_d.get("leaderboard") or []
    best_row = next((r for r in lb if r.get("model") == art_copy.best_model_name), lb[0] if lb else {})

    # 도메인 설명·컬럼 사전 병합 (cfg + summary + 학습 이후 1단계에서 추가 입력한 override 반영)
    cfg_ds_desc = str(getattr(art_copy.cfg, "dataset_description", "") or "").strip()
    cfg_col_desc = dict(getattr(art_copy.cfg, "column_descriptions", {}) or {})
    sum_dom = sum_d.get("domain_context") or {}
    ov_dom = domain_context_override if isinstance(domain_context_override, dict) else {}

    merged_ds_desc = (
        str(ov_dom.get("dataset_description") or "").strip()
        or cfg_ds_desc
        or str(sum_dom.get("dataset_description") or "").strip()
        or str((prev_meta.get("domain_context") or {}).get("dataset_description") or "").strip()
    )
    merged_col_desc: Dict[str, Dict[str, str]] = {}
    for src_map in (
        (prev_meta.get("domain_context") or {}).get("column_descriptions") or {},
        sum_dom.get("column_descriptions") or {},
        cfg_col_desc,
        ov_dom.get("column_descriptions") or {},
    ):
        if not isinstance(src_map, dict):
            continue
        for k, v in src_map.items():
            if not isinstance(v, dict):
                continue
            d_txt = str(v.get("desc") or "").strip()
            u_txt = str(v.get("unit") or "").strip()
            if d_txt or u_txt:
                merged_col_desc[str(k)] = {"desc": d_txt, "unit": u_txt}

    # cfg 자체에도 최신 도메인 설명/컬럼 사전 동기화
    art_copy.cfg.dataset_description = merged_ds_desc
    art_copy.cfg.column_descriptions = copy.deepcopy(merged_col_desc)

    fe_mode = str(getattr(art_copy.cfg, "feature_engineering_mode", "off") or "off")
    fe_feats = copy.deepcopy(list(getattr(art_copy.cfg, "engineered_features", []) or []))

    meta: Dict[str, Any] = {
        **prev_meta,
        "schema": "omt_model_v1",
        "alias": (alias or prev_meta.get("alias") or sum_d.get("exp_name") or art_copy.cfg.exp_name or "").strip(),
        "memo": (memo if memo is not None else prev_meta.get("memo", "")).strip(),
        "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source_exp_id": exp_id or sum_d.get("exp_id") or prev_meta.get("source_exp_id", ""),
        "selected_model": art_copy.best_model_name,
        "n_train": int(sum_d.get("n_train") or prev_meta.get("n_train") or 0),
        "n_test": int(sum_d.get("n_test") or prev_meta.get("n_test") or 0),
        "reference_test_metrics": copy.deepcopy(sum_d.get("test_metrics") or prev_meta.get("reference_test_metrics") or {}),
        "reference_score_val": best_row.get("score_val", prev_meta.get("reference_score_val")),
        "reference_score_test": best_row.get("score_test", prev_meta.get("reference_score_test")),
        "reference_leaderboard": copy.deepcopy(lb[:10] if lb else (prev_meta.get("reference_leaderboard") or [])),
        "reference_feature_importance": copy.deepcopy(
            (sum_d.get("feature_importance") or [])[:15] or (prev_meta.get("reference_feature_importance") or [])
        ),
        "domain_context": {
            "dataset_description": merged_ds_desc,
            "column_descriptions": merged_col_desc,
        },
        "feature_engineering": {
            "mode": fe_mode,
            "adopted_count": len(fe_feats),
            "features": fe_feats,
        },
    }
    art_copy.saved_meta = meta  # type: ignore[attr-defined]
    return art_copy


def serialize_model_artifact_bytes(
    artifact: TrainedExperimentArtifact,
    alias: str = "",
    memo: str = "",
    summary: Optional[Dict[str, Any]] = None,
    selected_model: Optional[str] = None,
    exp_id: Optional[str] = None,
    domain_context_override: Optional[Dict[str, Any]] = None,
) -> bytes:
    """메타데이터가 부착된 모델 아티팩트를 .pkl 바이트로 직렬화합니다."""
    enriched = attach_saved_meta(
        artifact,
        alias=alias,
        memo=memo,
        summary=summary,
        selected_model=selected_model,
        exp_id=exp_id,
        domain_context_override=domain_context_override,
    )
    return pickle.dumps(enriched, protocol=pickle.HIGHEST_PROTOCOL)


def load_model_artifact_bytes(raw_bytes: bytes, max_mb: int = 120) -> TrainedExperimentArtifact:
    """
    업로드된 .pkl 모델 바이트를 보안 검증(_SafeModelUnpickler) 후 안전하게 복원합니다.
    구버전 Open Minitab .pkl 파일과 신규 메타 포함 .pkl 파일 모두 100% 호환됩니다.
    """
    if not raw_bytes:
        raise ValueError("업로드된 모델 파일이 비어 있습니다.")
    max_bytes = max(1, int(max_mb)) * 1024 * 1024
    if len(raw_bytes) > max_bytes:
        raise ValueError(f"모델 파일 크기가 제한({max_mb}MB)을 초과했습니다 ({len(raw_bytes) / (1024 * 1024):.1f}MB).")

    try:
        obj = _SafeModelUnpickler(io.BytesIO(raw_bytes)).load()
    except pickle.UnpicklingError as exc:
        raise ValueError(f"안전 모델 검증 실패: {exc}") from exc
    except Exception as exc:
        raise ValueError(f"모델 파일(.pkl)을 해석할 수 없습니다 ({type(exc).__name__}): {exc}") from exc

    if not isinstance(obj, TrainedExperimentArtifact):
        raise ValueError(
            f"Open Minitab AutoML 모델 아티팩트(TrainedExperimentArtifact)가 아닙니다 (감지 타입: {type(obj).__name__})."
        )
    if not getattr(obj, "models_by_name", None):
        raise ValueError("아티팩트 안에 학습된 모델이 들어 있지 않습니다.")
    return obj


# =====================================================================
# 2. 모델 구조 · 전체 하이퍼파라미터 인스펙터
# =====================================================================
def _safe_param_value(v: Any) -> Any:
    """파라미터 값을 표/JSON/코드 생성에 안전하게 표시 가능한 형태로 정규화합니다."""
    if v is None or isinstance(v, (bool, int, float, str)):
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            return str(v)
        return v
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        fv = float(v)
        return str(fv) if (math.isnan(fv) or math.isinf(fv)) else fv
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, (list, tuple)):
        return tuple(_safe_param_value(x) for x in v) if isinstance(v, tuple) else [_safe_param_value(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _safe_param_value(val) for k, val in v.items()}
    return str(v)


def _extract_estimator_params(estimator: Any, fold_params: Dict[str, Any]) -> Tuple[str, str, Dict[str, Any], Dict[str, Any]]:
    """
    단일 FoldModelPipeline의 추정기에서 (라이브러리명, 전체 클래스경로, 핵심 파라미터, 전체 파라미터)를 추출합니다.
    """
    if isinstance(estimator, tuple) and estimator and estimator[0] == "CONSTANT_CLASS":
        return "ConstantFallback", "ConstantClass", {"constant_class": estimator[1]}, {"constant_class": estimator[1]}

    cls_obj = type(estimator)
    mod_name = getattr(cls_obj, "__module__", "")
    cls_name = getattr(cls_obj, "__name__", str(cls_obj))
    full_cls = f"{mod_name}.{cls_name}" if mod_name else cls_name

    if mod_name.startswith("lightgbm"):
        lib = "LightGBM"
    elif mod_name.startswith("xgboost"):
        lib = "XGBoost"
    elif mod_name.startswith("catboost"):
        lib = "CatBoost"
    elif mod_name.startswith("sklearn"):
        lib = "scikit-learn"
    elif cls_name == "TabularNeuralNetwork":
        be = getattr(estimator, "backend_used_", "") or "pytorch/numpy"
        lib = f"TabularNeuralNetwork ({be})"
    else:
        lib = mod_name.split(".")[0] if mod_name else "Python"

    all_params: Dict[str, Any] = {}
    if hasattr(estimator, "get_params") and callable(estimator.get_params):
        try:
            raw_p = estimator.get_params(deep=False)
            all_params = {str(k): _safe_param_value(v) for k, v in raw_p.items()}
        except Exception:
            all_params = {}
    elif hasattr(estimator, "get_all_params") and callable(estimator.get_all_params):
        # CatBoost는 get_params()에 명시 인자만 있고 get_all_params()에 전체 기본값이 있음
        try:
            raw_p = estimator.get_all_params()
            all_params = {str(k): _safe_param_value(v) for k, v in raw_p.items()}
        except Exception:
            all_params = {}

    if cls_name == "TabularNeuralNetwork":
        nn_keys = (
            "problem_type", "arch", "hidden_layer_sizes", "activation", "norm_type",
            "dropout", "learning_rate_init", "weight_decay", "batch_size", "max_epochs",
            "patience", "loss_type", "n_ensemble", "grad_clip", "random_state", "backend_used_",
        )
        for k in nn_keys:
            if hasattr(estimator, k):
                all_params[k.rstrip("_")] = _safe_param_value(getattr(estimator, k))
        if hasattr(estimator, "cat_cardinalities_") and getattr(estimator, "cat_cardinalities_", None):
            all_params["cat_embedding_cardinalities"] = list(getattr(estimator, "cat_cardinalities_"))
        if hasattr(estimator, "best_epoch_"):
            all_params["best_epoch_trained"] = int(getattr(estimator, "best_epoch_", 0))

    # 핵심 하이퍼파라미터 추출 (사용자 지정 fold_params 우선 + 모델별 핵심 키 보강)
    key_whitelist = {
        "n_estimators", "iterations", "learning_rate", "max_depth", "num_leaves", "depth",
        "min_child_samples", "min_child_weight", "min_samples_split", "min_samples_leaf",
        "subsample", "colsample_bytree", "max_features", "reg_alpha", "reg_lambda", "l2_leaf_reg",
        "alpha", "C", "penalty", "solver", "max_iter", "n_neighbors", "weights", "metric", "p",
        "arch", "hidden_layer_sizes", "activation", "norm_type", "dropout", "learning_rate_init",
        "weight_decay", "batch_size", "max_epochs", "patience", "loss_type", "n_ensemble",
        "use_cat_embeddings", "objective", "eval_metric", "l2_regularization", "max_leaf_nodes",
        "random_state", "random_seed",
    }
    effective: Dict[str, Any] = {}
    for k, v in (fold_params or {}).items():
        if not str(k).startswith("_") and v is not None:
            effective[str(k)] = _safe_param_value(v)
    for k in sorted(key_whitelist):
        if k not in effective and k in all_params and all_params[k] is not None:
            effective[k] = all_params[k]

    # all_params가 비어있으면 effective로 채움
    if not all_params:
        all_params = dict(effective)
    return lib, full_cls, effective, all_params


def inspect_artifact_models(artifact: TrainedExperimentArtifact) -> Dict[str, Any]:
    """
    불러온 모델 아티팩트의 전체 구조(모델 목록·클래스·앙상블 가중치·전체 하이퍼파라미터·전처리·파생변수)를
    엔지니어가 한눈에 보고 직접 구현할 수 있도록 정리해 반환합니다.
    """
    cfg = artifact.cfg
    saved_meta = dict(getattr(artifact, "saved_meta", {}) or {})
    ens_w = dict(getattr(artifact, "ensemble_weights", {}) or {})

    # 전처리 정보 (첫 번째 실제 FoldModelPipeline의 preprocessor 우선)
    prep_summary: Dict[str, Any] = {}
    sample_pipe = None
    for fms in (artifact.models_by_name or {}).values():
        if fms:
            sample_pipe = fms[0]
            break
    prep_obj = getattr(sample_pipe, "preprocessor", None) or getattr(artifact, "preprocessor", None)
    if prep_obj is not None and hasattr(prep_obj, "get_summary"):
        try:
            prep_summary = prep_obj.get_summary()
        except Exception:
            prep_summary = {}

    if not prep_summary:
        prep_summary = {
            "numeric_scaler_requested": getattr(cfg, "numeric_scaler", "standard"),
            "numeric_scaler_resolved": getattr(cfg, "resolved_numeric_scaler", "") or getattr(cfg, "numeric_scaler", "standard"),
            "numeric_imputer": getattr(cfg, "numeric_imputer", "median"),
            "add_missing_indicator": bool(getattr(cfg, "add_missing_indicator", False)),
            "categorical_encoder_requested": getattr(cfg, "categorical_encoder", "onehot"),
            "categorical_encoder_resolved": getattr(cfg, "resolved_categorical_encoder", "") or getattr(cfg, "categorical_encoder", "onehot"),
            "max_onehot_categories": int(getattr(cfg, "max_onehot_categories", 32) or 32),
            "output_dim": int(len(artifact.feature_cols or [])),
        }

    saved_fe = saved_meta.get("feature_engineering") or {}
    fe_specs = list(getattr(cfg, "engineered_features", []) or []) or list(saved_fe.get("features") or [])
    fe_mode = str(getattr(cfg, "feature_engineering_mode", "") or saved_fe.get("mode") or ("rule" if fe_specs else "off"))
    fe_rows = [
        {
            "name": sp.get("name", ""),
            "op": sp.get("op", ""),
            "kind_label": op_kind_label(sp.get("op", "")),
            "cols": list(sp.get("cols") or []),
            "formula": sp.get("formula") or describe_feature_spec(sp),
            "rationale": sp.get("rationale", ""),
            "source": str(sp.get("source") or "rule"),
            "cv_delta": sp.get("cv_delta"),
        }
        for sp in fe_specs
        if isinstance(sp, dict)
    ]

    saved_dom = saved_meta.get("domain_context") or {}
    ds_desc = str(getattr(cfg, "dataset_description", "") or saved_dom.get("dataset_description") or "").strip()
    col_descs: Dict[str, Dict[str, str]] = {}
    for src_d in (saved_dom.get("column_descriptions") or {}, getattr(cfg, "column_descriptions", {}) or {}):
        if isinstance(src_d, dict):
            for ck, cv in src_d.items():
                if isinstance(cv, dict):
                    d_t = str(cv.get("desc") or "").strip()
                    u_t = str(cv.get("unit") or "").strip()
                    if d_t or u_t:
                        col_descs[str(ck)] = {"desc": d_t, "unit": u_t}

    sklearn_notes = {
        "GBM": "lightgbm.LGBM* (순수 sklearn 대응: sklearn.ensemble.HistGradientBoosting*)",
        "XGB": "xgboost.XGB* (순수 sklearn 대응: sklearn.ensemble.HistGradientBoosting*)",
        "CAT": "catboost.CatBoost* (순수 sklearn 대응: sklearn.ensemble.HistGradientBoosting*)",
        "RF": "sklearn.ensemble.RandomForest* (순수 sklearn 기본 지원)",
        "XT": "sklearn.ensemble.ExtraTrees* (순수 sklearn 기본 지원)",
        "LR": "sklearn.linear_model.Ridge / LogisticRegression (순수 sklearn 기본 지원)",
        "KNN": "sklearn.neighbors.KNeighbors* (순수 sklearn 기본 지원)",
        "NN_TORCH": "TabularNeuralNetwork(ResNet/MLP) (순수 sklearn 대응: sklearn.neural_network.MLP*)",
        "FASTAI": "TabularNeuralNetwork(ResNet/MLP) (순수 sklearn 대응: sklearn.neural_network.MLP*)",
        "ENSEMBLE": "sklearn.ensemble.VotingRegressor / VotingClassifier(voting='soft', weights=...)",
    }

    models_info: List[Dict[str, Any]] = []

    # 앙상블 항목 먼저 정리 (있는 경우)
    if ens_w:
        models_info.append({
            "model_name": "WeightedEnsemble_L2",
            "family": "ENSEMBLE",
            "library": "Weighted Ensemble (Caruana Greedy)",
            "estimator_class": "sklearn.ensemble.VotingRegressor / VotingClassifier 대응",
            "n_folds": max((len(v) for v in artifact.models_by_name.values()), default=1),
            "ensemble_weight": 1.0,
            "is_champion": artifact.best_model_name == "WeightedEnsemble_L2",
            "effective_params": {
                "voting": "soft" if cfg.problem_type != "regression" else "average",
                "weights": {k: round(float(v), 4) for k, v in ens_w.items()},
                "member_models": list(ens_w.keys()),
            },
            "all_params": {
                "voting": "soft" if cfg.problem_type != "regression" else "average",
                "weights": {k: round(float(v), 4) for k, v in ens_w.items()},
            },
            "sklearn_note": sklearn_notes["ENSEMBLE"],
        })

    for m_name, fold_list in (artifact.models_by_name or {}).items():
        if not fold_list:
            continue
        fm0 = fold_list[0]
        fam = getattr(fm0, "family", "") or _infer_family_from_model_name(m_name, ens_w)
        lib, full_cls, eff_p, all_p = _extract_estimator_params(getattr(fm0, "estimator", None), getattr(fm0, "params", {}))
        models_info.append({
            "model_name": m_name,
            "family": fam,
            "library": lib,
            "estimator_class": full_cls,
            "n_folds": len(fold_list),
            "ensemble_weight": round(float(ens_w.get(m_name, 0.0)), 4),
            "is_champion": artifact.best_model_name == m_name,
            "effective_params": eff_p,
            "all_params": all_p,
            "sklearn_note": sklearn_notes.get(fam, full_cls),
        })

    # 입력 피처 메타 정리
    num_features: List[str] = []
    cat_features: List[str] = []
    f_ranges = getattr(artifact, "feature_ranges", {}) or {}
    for c in (artifact.feature_cols or []):
        info = f_ranges.get(c, {})
        if info.get("type") == "numeric":
            num_features.append(c)
        else:
            cat_features.append(c)

    sc_key = str(prep_summary.get("numeric_scaler_resolved") or getattr(cfg, "numeric_scaler", "standard"))
    en_key = str(prep_summary.get("categorical_encoder_resolved") or getattr(cfg, "categorical_encoder", "onehot"))

    return {
        "exp_name": saved_meta.get("alias") or cfg.exp_name,
        "memo": saved_meta.get("memo", ""),
        "saved_at": saved_meta.get("saved_at", ""),
        "source_exp_id": saved_meta.get("source_exp_id", ""),
        "target": cfg.target,
        "problem_type": cfg.problem_type,
        "eval_metric": cfg.eval_metric,
        "best_model": artifact.best_model_name,
        "decision_threshold": float(getattr(artifact, "decision_threshold", 0.5)),
        "target_transform": str(getattr(cfg, "target_transform", "none")),
        "class_labels": list(getattr(artifact, "class_labels", []) or []),
        "positive_class": getattr(artifact, "positive_class", None),
        "feature_cols": list(artifact.feature_cols or []),
        "num_features": num_features,
        "cat_features": cat_features,
        "preprocessing": {
            **prep_summary,
            "scaler_label": SCALER_GUIDE_META.get(sc_key, {}).get("name", sc_key),
            "encoder_label": ENCODER_GUIDE_META.get(en_key, {}).get("name", en_key),
        },
        "feature_engineering_mode": fe_mode,
        "engineered_features": fe_rows,
        "models": models_info,
        "reference_test_metrics": saved_meta.get("reference_test_metrics") or {},
        "reference_score_val": saved_meta.get("reference_score_val"),
        "reference_score_test": saved_meta.get("reference_score_test"),
        "domain_context": {
            "dataset_description": ds_desc,
            "column_descriptions": col_descs,
        },
    }


# =====================================================================
# 3. 순수 Python / scikit-learn 재현 코드 자동 생성기
# =====================================================================
def _py_repr(v: Any) -> str:
    return pprint.pformat(v, width=90, sort_dicts=False)


def _build_estimator_code_expr(
    model_info: Dict[str, Any],
    problem_type: str,
    pure_sklearn_only: bool,
    imports_out: set,
) -> Tuple[str, List[str]]:
    """
    단일 모델 정보로부터 (Python 생성식 문자열, 보조 설명 주석 리스트)를 생성합니다.
    """
    fam = str(model_info.get("family", "")).upper()
    ep = dict(model_info.get("effective_params") or {})
    notes: List[str] = []
    is_reg = (problem_type == "regression")

    def _pick(keys: Tuple[str, ...]) -> Dict[str, Any]:
        return {k: ep[k] for k in keys if k in ep and ep[k] is not None}

    if pure_sklearn_only and fam in ("GBM", "XGB", "CAT"):
        cls_nm = "HistGradientBoostingRegressor" if is_reg else "HistGradientBoostingClassifier"
        imports_out.add(f"from sklearn.ensemble import {cls_nm}")
        kw: Dict[str, Any] = {
            "learning_rate": float(ep.get("learning_rate", 0.05)),
            "max_iter": int(ep.get("n_estimators", ep.get("iterations", 200)) or 200),
            "random_state": 42,
        }
        if ep.get("max_depth") not in (None, -1):
            kw["max_depth"] = int(ep["max_depth"])
        elif ep.get("depth") is not None:
            kw["max_depth"] = int(ep["depth"])
        if ep.get("num_leaves") is not None:
            kw["max_leaf_nodes"] = max(2, int(ep["num_leaves"]))
        if ep.get("l2_leaf_reg") is not None:
            kw["l2_regularization"] = float(ep["l2_leaf_reg"])
        elif ep.get("reg_lambda") is not None:
            kw["l2_regularization"] = float(ep["reg_lambda"])
        notes.append(f"원본 {model_info['model_name']}({model_info['library']})을 순수 scikit-learn {cls_nm}로 대응 구현")
        args_str = ", ".join(f"{k}={_py_repr(v)}" for k, v in kw.items())
        return f"{cls_nm}({args_str})", notes

    if fam == "GBM":
        cls_nm = "LGBMRegressor" if is_reg else "LGBMClassifier"
        imports_out.add(f"from lightgbm import {cls_nm}")
        kw = _pick(("n_estimators", "learning_rate", "num_leaves", "max_depth", "min_child_samples",
                    "subsample", "colsample_bytree", "reg_alpha", "reg_lambda"))
        kw["random_state"] = 42
        kw["verbose"] = -1
        args_str = ", ".join(f"{k}={_py_repr(v)}" for k, v in kw.items())
        return f"{cls_nm}({args_str})", notes

    if fam == "XGB":
        cls_nm = "XGBRegressor" if is_reg else "XGBClassifier"
        imports_out.add(f"from xgboost import {cls_nm}")
        kw = _pick(("n_estimators", "learning_rate", "max_depth", "min_child_weight",
                    "subsample", "colsample_bytree", "reg_alpha", "reg_lambda"))
        kw["random_state"] = 42
        args_str = ", ".join(f"{k}={_py_repr(v)}" for k, v in kw.items())
        return f"{cls_nm}({args_str})", notes

    if fam == "CAT":
        cls_nm = "CatBoostRegressor" if is_reg else "CatBoostClassifier"
        imports_out.add(f"from catboost import {cls_nm}")
        kw = _pick(("iterations", "learning_rate", "depth", "l2_leaf_reg"))
        kw["random_seed"] = 42
        kw["verbose"] = 0
        args_str = ", ".join(f"{k}={_py_repr(v)}" for k, v in kw.items())
        return f"{cls_nm}({args_str})", notes

    if fam == "RF":
        cls_nm = "RandomForestRegressor" if is_reg else "RandomForestClassifier"
        imports_out.add(f"from sklearn.ensemble import {cls_nm}")
        kw = _pick(("n_estimators", "max_depth", "min_samples_split", "min_samples_leaf", "max_features"))
        kw["random_state"] = 42
        kw["n_jobs"] = -1
        args_str = ", ".join(f"{k}={_py_repr(v)}" for k, v in kw.items())
        return f"{cls_nm}({args_str})", notes

    if fam == "XT":
        cls_nm = "ExtraTreesRegressor" if is_reg else "ExtraTreesClassifier"
        imports_out.add(f"from sklearn.ensemble import {cls_nm}")
        kw = _pick(("n_estimators", "max_depth", "min_samples_split", "min_samples_leaf", "max_features"))
        kw["random_state"] = 42
        kw["n_jobs"] = -1
        args_str = ", ".join(f"{k}={_py_repr(v)}" for k, v in kw.items())
        return f"{cls_nm}({args_str})", notes

    if fam == "LR":
        if is_reg:
            imports_out.add("from sklearn.linear_model import Ridge")
            c_v = float(ep.get("C", 1.0) or 1.0)
            alpha_v = float(ep.get("alpha", round(1.0 / max(1e-6, c_v), 6)))
            return f"Ridge(alpha={_py_repr(alpha_v)}, random_state=42)", notes
        imports_out.add("from sklearn.linear_model import LogisticRegression")
        kw = _pick(("C", "max_iter"))
        kw.setdefault("max_iter", 800)
        kw["random_state"] = 42
        args_str = ", ".join(f"{k}={_py_repr(v)}" for k, v in kw.items())
        return f"LogisticRegression({args_str})", notes

    if fam == "KNN":
        cls_nm = "KNeighborsRegressor" if is_reg else "KNeighborsClassifier"
        imports_out.add(f"from sklearn.neighbors import {cls_nm}")
        kw = _pick(("n_neighbors", "weights", "p", "metric"))
        args_str = ", ".join(f"{k}={_py_repr(v)}" for k, v in kw.items())
        return f"{cls_nm}({args_str})", notes

    # NN_TORCH / FASTAI / 기타 → 순수 sklearn MLP 대응 + 원본 신경망 아키텍처 상세 주석 병기
    cls_nm = "MLPRegressor" if is_reg else "MLPClassifier"
    imports_out.add(f"from sklearn.neural_network import {cls_nm}")
    hls = ep.get("hidden_layer_sizes", (128, 64))
    if isinstance(hls, list):
        hls = tuple(hls)
    act_raw = str(ep.get("activation", "relu")).lower()
    sk_act = act_raw if act_raw in ("relu", "tanh", "logistic", "identity") else "relu"
    kw = {
        "hidden_layer_sizes": hls,
        "activation": sk_act,
        "alpha": float(ep.get("weight_decay", ep.get("alpha", 1e-3)) or 1e-3),
        "learning_rate_init": float(ep.get("learning_rate_init", 2e-3) or 2e-3),
        "max_iter": int(ep.get("max_epochs", ep.get("max_iter", 200)) or 200),
        "early_stopping": True,
        "random_state": 42,
    }
    notes.append(
        f"원본 신경망({model_info['library']}): arch={ep.get('arch', 'resnet')}, "
        f"hidden={hls}, activation={act_raw}, norm={ep.get('norm_type', 'layernorm')}, "
        f"dropout={ep.get('dropout', 0.15)}, loss={ep.get('loss_type', 'huber')}, "
        f"n_ensemble={ep.get('n_ensemble', 1)}"
    )
    args_str = ", ".join(f"{k}={_py_repr(v)}" for k, v in kw.items())
    return f"{cls_nm}({args_str})", notes


def generate_model_reproduction_code(
    artifact: TrainedExperimentArtifact,
    model_name: Optional[str] = None,
    pure_sklearn_only: bool = False,
) -> str:
    """
    불러온 모델과 전처리·파생변수·하이퍼파라미터를 그대로 보고
    순수 Python / scikit-learn 등으로 직접 구현해 볼 수 있는 실행 가능 코드를 자동 생성합니다.
    """
    info = inspect_artifact_models(artifact)
    target_m = model_name or info["best_model"]
    ptype = info["problem_type"]
    is_reg = (ptype == "regression")
    prep = info["preprocessing"]
    sc_key = str(prep.get("numeric_scaler_resolved") or "standard").lower()
    en_key = str(prep.get("categorical_encoder_resolved") or "onehot").lower()
    imp_key = str(prep.get("numeric_imputer") or "median").lower()
    add_ind = bool(prep.get("add_missing_indicator", False))
    max_cats = int(prep.get("max_onehot_categories", 32) or 32)
    fe_list = info["engineered_features"]

    model_map = {m["model_name"]: m for m in info["models"]}
    sel_info = model_map.get(target_m) or (info["models"][0] if info["models"] else None)

    imports: set = {
        "import numpy as np",
        "import pandas as pd",
        "from sklearn.compose import ColumnTransformer",
        "from sklearn.impute import SimpleImputer",
        "from sklearn.pipeline import Pipeline",
    }

    # Scaler 선택 코드
    scaler_expr = None
    if sc_key == "standard":
        imports.add("from sklearn.preprocessing import StandardScaler")
        scaler_expr = "StandardScaler()"
    elif sc_key == "robust":
        imports.add("from sklearn.preprocessing import RobustScaler")
        scaler_expr = "RobustScaler()"
    elif sc_key == "minmax":
        imports.add("from sklearn.preprocessing import MinMaxScaler")
        scaler_expr = "MinMaxScaler()"
    elif sc_key == "maxabs":
        imports.add("from sklearn.preprocessing import MaxAbsScaler")
        scaler_expr = "MaxAbsScaler()"
    elif sc_key == "yeo_johnson":
        imports.add("from sklearn.preprocessing import PowerTransformer")
        scaler_expr = 'PowerTransformer(method="yeo-johnson", standardize=True)'
    elif sc_key == "quantile":
        imports.add("from sklearn.preprocessing import QuantileTransformer")
        scaler_expr = 'QuantileTransformer(output_distribution="normal", random_state=42)'

    # Encoder 선택 코드
    if en_key == "target":
        imports.add("from sklearn.preprocessing import TargetEncoder")
        t_type = "continuous" if is_reg else ("binary" if ptype == "binary" else "multiclass")
        encoder_expr = f'TargetEncoder(target_type="{t_type}", random_state=42)'
    elif en_key == "ordinal":
        imports.add("from sklearn.preprocessing import OrdinalEncoder")
        encoder_expr = "OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)"
    else:
        imports.add("from sklearn.preprocessing import OneHotEncoder")
        encoder_expr = f'OneHotEncoder(handle_unknown="ignore", max_categories={max_cats}, sparse_output=False)'

    # 모델 표현식 생성
    model_notes: List[str] = []
    if sel_info and sel_info["model_name"] == "WeightedEnsemble_L2" and artifact.ensemble_weights:
        vote_cls = "VotingRegressor" if is_reg else "VotingClassifier"
        imports.add(f"from sklearn.ensemble import {vote_cls}")
        est_entries = []
        weights_list = []
        for idx, (m_k, w_v) in enumerate(artifact.ensemble_weights.items()):
            if w_v <= 0 or m_k not in model_map:
                continue
            expr, m_notes = _build_estimator_code_expr(model_map[m_k], ptype, pure_sklearn_only, imports)
            model_notes.extend(m_notes)
            est_entries.append(f'        ("m{idx}_{m_k}", {expr}),')
            weights_list.append(round(float(w_v), 4))
        extra_v = "" if is_reg else '    voting="soft",\n'
        model_code = (
            f"model = {vote_cls}(\n"
            f"    estimators=[\n"
            + "\n".join(est_entries)
            + "\n    ],\n"
            f"{extra_v}"
            f"    weights={weights_list},\n"
            f")"
        )
    elif sel_info:
        expr, m_notes = _build_estimator_code_expr(sel_info, ptype, pure_sklearn_only, imports)
        model_notes.extend(m_notes)
        model_code = f"model = {expr}"
    else:
        imports.add("from sklearn.ensemble import RandomForestRegressor")
        model_code = "model = RandomForestRegressor(random_state=42)"

    if is_reg and info["target_transform"] == "log1p":
        imports.add("from sklearn.compose import TransformedTargetRegressor")

    if is_reg:
        imports.add("from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error")
    else:
        imports.add("from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, roc_auc_score")

    mode_title = "순수 scikit-learn 단독 재현 코드" if pure_sklearn_only else "동일 알고리즘·파라미터 재현 코드"
    bin_num_cols = list(prep.get("binary_str_to_num_cols") or getattr(artifact.cfg, "binary_str_to_num_cols", []) or [])
    skip_bin_sc = bool(prep.get("skip_binary_scaling", getattr(artifact.cfg, "skip_binary_scaling", False)))
    unscaled_bin_cols = [c for c in (prep.get("unscaled_binary_cols") or []) if c in info["num_features"]]
    dom_ctx = info.get("domain_context") or {}
    ds_desc = str(dom_ctx.get("dataset_description") or "").strip()
    col_descs = dom_ctx.get("column_descriptions") or {}
    lines: List[str] = [
        "# -*- coding: utf-8 -*-",
        '"""',
        f"Open Minitab AutoML 모델 재현 스크립트 ({mode_title})",
        f"- 모델명: {target_m} | 문제 유형: {ptype} | 타깃: {info['target']}",
        f"- 수치 전처리: {prep.get('scaler_label')} (결측 대치: {imp_key}, 결측 플래그: {add_ind}, 0/1 스케일링 제외: {skip_bin_sc})",
        f"- 범주 전처리: {prep.get('encoder_label')} (원본 입력 열 {len(info['feature_cols'])}개)",
    ]
    if bin_num_cols:
        lines.append(f"- 초반 숫자 변환(0/1 문자형→수치형): {', '.join(bin_num_cols)}")
    if ds_desc:
        lines.append(f"- 데이터 설명: {ds_desc}")
    if col_descs:
        lines.append("- 컬럼 사전:")
        for cname, cmeta in list(col_descs.items())[:25]:
            ut = f" [{cmeta['unit']}]" if cmeta.get("unit") else ""
            lines.append(f"    * {cname}: {cmeta.get('desc', '')}{ut}")
    for nt in model_notes:
        lines.append(f"- 참고: {nt}")
    lines.append('"""')
    lines.append("")
    lines.extend(sorted(imports))
    lines.append("")
    lines.append(f"TARGET_COL = {_py_repr(info['target'])}")
    lines.append(f"NUM_COLS = {_py_repr(info['num_features'])}")
    lines.append(f"CAT_COLS = {_py_repr(info['cat_features'])}")
    if bin_num_cols:
        lines.append(f"BINARY_STR_TO_NUM_COLS = {_py_repr(bin_num_cols)}")
    if skip_bin_sc and unscaled_bin_cols:
        lines.append(f"UNSCALED_BINARY_COLS = {_py_repr(unscaled_bin_cols)}")
    lines.append("")

    if bin_num_cols:
        lines.append("# 0/1 문자형(·bool) 독립 변수를 전처리 초반에 수치형으로 변환")
        lines.append("def coerce_binary_cols(df: pd.DataFrame) -> pd.DataFrame:")
        lines.append("    out = df.copy()")
        lines.append("    for c in BINARY_STR_TO_NUM_COLS:")
        lines.append("        if c in out.columns:")
        lines.append("            s = out[c].astype(str).str.strip().str.lower()")
        lines.append("            out[c] = s.map({'0': 0.0, '0.0': 0.0, 'false': 0.0, '1': 1.0, '1.0': 1.0, 'true': 1.0})")
        lines.append("    return out")
        lines.append("")

    # 파생 변수가 있으면 순수 pandas/numpy 변환 함수 포함
    if fe_list:
        lines.append("# ---------------------------------------------------------------------")
        lines.append("# 1. 파생 변수(피처 엔지니어링) 계산 함수 (그룹 통계는 Train에서만 학습)")
        lines.append("# ---------------------------------------------------------------------")
        lines.append("def fit_transform_features(train_df: pd.DataFrame, test_df: pd.DataFrame):")
        lines.append("    tr, te = train_df.copy(), test_df.copy()")
        lines.append("    added_num = []")
        for sp in fe_list:
            nm, op, cols = sp["name"], sp["op"], sp["cols"]
            if op == "log1p":
                lines.append(f"    for d in (tr, te): d[{nm!r}] = np.sign(d[{cols[0]!r}]) * np.log1p(np.abs(d[{cols[0]!r}]))")
            elif op == "sqrt":
                lines.append(f"    for d in (tr, te): d[{nm!r}] = np.sqrt(np.maximum(0.0, d[{cols[0]!r}]))")
            elif op == "square":
                lines.append(f"    for d in (tr, te): d[{nm!r}] = d[{cols[0]!r}] ** 2")
            elif op == "ratio":
                lines.append(f"    for d in (tr, te): d[{nm!r}] = d[{cols[0]!r}] / np.where(np.abs(d[{cols[1]!r}]) < 1e-6, 1e-6, d[{cols[1]!r}])")
            elif op == "product":
                lines.append(f"    for d in (tr, te): d[{nm!r}] = d[{cols[0]!r}] * d[{cols[1]!r}]")
            elif op == "diff":
                lines.append(f"    for d in (tr, te): d[{nm!r}] = d[{cols[0]!r}] - d[{cols[1]!r}]")
            elif op == "sum":
                lines.append(f"    for d in (tr, te): d[{nm!r}] = d[{cols[0]!r}] + d[{cols[1]!r}]")
            elif op == "abs_diff":
                lines.append(f"    for d in (tr, te): d[{nm!r}] = np.abs(d[{cols[0]!r}] - d[{cols[1]!r}])")
            elif op in ("group_mean_diff", "group_ratio"):
                lines.append(f"    _gmean = float(tr[{cols[0]!r}].mean())")
                lines.append(f"    _gmap = tr.groupby(tr[{cols[1]!r}].astype(str))[{cols[0]!r}].mean().to_dict()")
                if op == "group_mean_diff":
                    lines.append(f"    for d in (tr, te): d[{nm!r}] = d[{cols[0]!r}] - d[{cols[1]!r}].astype(str).map(_gmap).fillna(_gmean)")
                else:
                    lines.append(f"    for d in (tr, te): d[{nm!r}] = d[{cols[0]!r}] / d[{cols[1]!r}].astype(str).map(_gmap).fillna(_gmean).replace(0, 1e-6)")
            lines.append(f"    added_num.append({nm!r})")
        lines.append("    return tr, te, added_num")
        lines.append("")

    # 전처리 파이프라인 구성
    lines.append("# ---------------------------------------------------------------------")
    lines.append("# 2. 전처리 파이프라인 (ColumnTransformer — 누수 방지를 위해 Pipeline 내부 배치)")
    lines.append("# ---------------------------------------------------------------------")
    num_steps = [f'("imputer", SimpleImputer(strategy={imp_key!r}, add_indicator={add_ind}))']
    if scaler_expr:
        num_steps.append(f'("scaler", {scaler_expr})')
    lines.append("num_pipeline = Pipeline([")
    for st in num_steps:
        lines.append(f"    {st},")
    lines.append("])")
    lines.append("")
    lines.append("cat_pipeline = Pipeline([")
    lines.append('    ("imputer", SimpleImputer(strategy="most_frequent")),')
    lines.append(f'    ("encoder", {encoder_expr}),')
    lines.append("])")
    lines.append("")
    lines.append("def build_pipeline(num_cols, cat_cols):")
    lines.append("    transformers = []")
    if skip_bin_sc and unscaled_bin_cols:
        lines.append("    bin_keep = [c for c in num_cols if c in UNSCALED_BINARY_COLS]")
        lines.append("    scale_num = [c for c in num_cols if c not in UNSCALED_BINARY_COLS]")
        lines.append("    if scale_num:")
        lines.append('        transformers.append(("num", num_pipeline, scale_num))')
        lines.append("    if bin_keep:")
        lines.append(f'        transformers.append(("bin_keep", SimpleImputer(strategy={imp_key!r}), bin_keep))')
    else:
        lines.append("    if num_cols:")
        lines.append('        transformers.append(("num", num_pipeline, num_cols))')
    lines.append("    if cat_cols:")
    lines.append('        transformers.append(("cat", cat_pipeline, cat_cols))')
    lines.append("    preprocessor = ColumnTransformer(transformers=transformers, remainder='drop')")
    lines.append("")
    for m_line in model_code.splitlines():
        lines.append(f"    {m_line}")
    lines.append("")
    lines.append('    pipe = Pipeline([("prep", preprocessor), ("model", model)])')
    if is_reg and info["target_transform"] == "log1p":
        lines.append("    return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)")
    else:
        lines.append("    return pipe")
    lines.append("")
    lines.append("# ---------------------------------------------------------------------")
    lines.append("# 3. 학습 및 별도 Test Data 평가 예시")
    lines.append("# ---------------------------------------------------------------------")
    lines.append('if __name__ == "__main__":')
    lines.append('    train_df = pd.read_csv("train_data.csv")  # 학습 데이터 경로로 변경하세요')
    lines.append('    test_df = pd.read_csv("test_data.csv")    # 평가할 Test Data 경로로 변경하세요')
    lines.append("")
    if bin_num_cols:
        lines.append("    train_df = coerce_binary_cols(train_df)")
        lines.append("    test_df = coerce_binary_cols(test_df)")
    if fe_list:
        lines.append("    train_df, test_df, added_num = fit_transform_features(train_df, test_df)")
        lines.append("    use_num_cols = NUM_COLS + added_num")
    else:
        lines.append("    use_num_cols = NUM_COLS")
    lines.append("    feature_cols = use_num_cols + CAT_COLS")
    lines.append("    X_train, y_train = train_df[feature_cols], train_df[TARGET_COL]")
    lines.append("    X_test, y_test = test_df[feature_cols], test_df[TARGET_COL]")
    lines.append("")
    lines.append("    pipe = build_pipeline(use_num_cols, CAT_COLS)")
    lines.append("    pipe.fit(X_train, y_train)")
    if is_reg:
        lines.append("    y_pred = pipe.predict(X_test)")
        lines.append('    print(f"RMSE: {root_mean_squared_error(y_test, y_pred):.4f}")')
        lines.append('    print(f"MAE : {mean_absolute_error(y_test, y_pred):.4f}")')
        lines.append('    print(f"R2  : {r2_score(y_test, y_pred):.4f}")')
    elif ptype == "binary":
        th = round(float(info["decision_threshold"]), 3)
        lines.append(f"    THRESHOLD = {th}  # AutoML OOF 최적화 결정 임계값")
        lines.append("    y_prob = pipe.predict_proba(X_test)[:, 1]")
        lines.append("    y_pred = np.where(y_prob >= THRESHOLD, pipe.classes_[1], pipe.classes_[0])")
        lines.append('    print(f"ROC AUC : {roc_auc_score((y_test == pipe.classes_[1]).astype(int), y_prob):.4f}")')
        lines.append('    print(f"F1 Score: {f1_score(y_test, y_pred, pos_label=pipe.classes_[1]):.4f}")')
        lines.append('    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")')
        lines.append('    print("혼동행렬:\\n", confusion_matrix(y_test, y_pred))')
    else:
        lines.append("    y_pred = pipe.predict(X_test)")
        lines.append('    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")')
        lines.append('    print(f"F1 Macro: {f1_score(y_test, y_pred, average=\'macro\'):.4f}")')
        lines.append('    print(classification_report(y_test, y_pred))')

    return "\n".join(lines) + "\n"


# =====================================================================
# 4. 외부 Test Data 스키마·드리프트 점검 및 정밀 평가기
# =====================================================================
def check_external_schema_and_drift(
    artifact: TrainedExperimentArtifact,
    test_df: pd.DataFrame,
    target_col: Optional[str] = None,
) -> Dict[str, Any]:
    """외부 Test Data의 컬럼 일치 여부, 범위 이탈(외삽), 신규 범주(Unseen)를 사전 진단합니다."""
    req_cols = list(artifact.feature_cols or [])
    df_cols = set(test_df.columns)
    missing_cols = [c for c in req_cols if c not in df_cols]
    matched_cols = [c for c in req_cols if c in df_cols]
    ignore_extra = set(req_cols) | ({target_col} if target_col else set()) | {artifact.cfg.target}
    extra_cols = [c for c in test_df.columns if c not in ignore_extra]

    f_ranges = getattr(artifact, "feature_ranges", {}) or {}
    drift_rows: List[Dict[str, Any]] = []
    warn_count = 0

    for c in matched_cols:
        info = f_ranges.get(c, {})
        s = test_df[c]
        miss_pct = float(s.isna().mean() * 100.0) if len(s) > 0 else 0.0
        if info.get("type") == "numeric":
            sn = pd.to_numeric(s, errors="coerce").dropna()
            lo = info.get("min")
            hi = info.get("max")
            if len(sn) > 0 and lo is not None and hi is not None:
                out_cnt = int(((sn < float(lo)) | (sn > float(hi))).sum())
                out_pct = out_cnt / len(sn) * 100.0
            else:
                out_cnt, out_pct = 0, 0.0
            status = "🔴 외삽 많음" if out_pct >= 10.0 else ("🟡 일부 외삽" if out_pct > 0 else "🟢 정상 범위")
            if out_pct > 0:
                warn_count += 1
            drift_rows.append({
                "입력 변수": c,
                "유형": "수치형",
                "학습 범위 / 범주": f"[{float(lo):.3g} ~ {float(hi):.3g}]" if (lo is not None and hi is not None) else "-",
                "Test 범위 / 고유값": f"[{float(sn.min()):.3g} ~ {float(sn.max()):.3g}]" if len(sn) > 0 else "전부 결측",
                "결측률(%)": round(miss_pct, 1),
                "범위 이탈 / 미지 범주": f"{out_cnt:,}건 ({out_pct:.1f}%)",
                "상태": status,
            })
        else:
            known = {str(v) for v in (info.get("categories") or [])}
            test_vals = s.dropna().astype(str)
            unseen = sorted(set(test_vals.unique()) - known) if known else []
            unseen_cnt = int(test_vals.isin(unseen).sum()) if unseen else 0
            unseen_pct = (unseen_cnt / len(test_vals) * 100.0) if len(test_vals) > 0 else 0.0
            status = "🟡 미지 범주 포함" if unseen else "🟢 학습 범주 내"
            if unseen:
                warn_count += 1
            sample_u = ", ".join(unseen[:3]) + (" 외" if len(unseen) > 3 else "")
            drift_rows.append({
                "입력 변수": c,
                "유형": "범주형",
                "학습 범위 / 범주": f"{len(known)}개 범주" if known else "-",
                "Test 범위 / 고유값": f"{int(test_vals.nunique())}개 범주",
                "결측률(%)": round(miss_pct, 1),
                "범위 이탈 / 미지 범주": f"신규 {len(unseen)}종 · {unseen_cnt:,}건 ({unseen_pct:.1f}%)" + (f" [{sample_u}]" if unseen else ""),
                "상태": status,
            })

    return {
        "required_count": len(req_cols),
        "matched_count": len(matched_cols),
        "missing_features": missing_cols,
        "extra_columns": extra_cols,
        "drift_warn_count": warn_count,
        "drift_rows": drift_rows,
    }


def _fill_missing_required_cols(df: pd.DataFrame, req_cols: List[str]) -> pd.DataFrame:
    """일부 입력 열이 누락된 외부 데이터라도 결측치(NaN)로 보충해 안전 예측을 시도합니다."""
    work = df.copy()
    for c in req_cols:
        if c not in work.columns:
            work[c] = np.nan
    return work


def evaluate_artifact_on_dataframe(
    artifact: TrainedExperimentArtifact,
    test_df: pd.DataFrame,
    model_name: Optional[str] = None,
    target_col: Optional[str] = None,
    threshold_override: Optional[float] = None,
) -> Dict[str, Any]:
    """
    저장된 모델 아티팩트를 임의의 외부 Test DataFrame에 대해 정밀 평가합니다.
    - target_col이 존재하고 유효 값이 있으면 평가 모드(지표·신뢰구간·잔차/혼동행렬/ROC·오차 상위 행).
    - target_col이 None이거나 데이터에 없으면 순수 예측 모드(예측값·불확실성·확률).
    """
    if test_df is None or test_df.empty:
        raise ValueError("평가할 Test Data가 비어 있습니다.")

    cfg = artifact.cfg
    use_model = model_name or artifact.best_model_name
    ptype = cfg.problem_type
    eff_th = float(threshold_override) if threshold_override is not None else float(getattr(artifact, "decision_threshold", 0.5))

    schema_diag = check_external_schema_and_drift(artifact, test_df, target_col=target_col)
    if schema_diag["matched_count"] == 0:
        raise ValueError(
            "모델이 학습한 입력 컬럼과 일치하는 열이 하나도 없습니다. "
            f"(필요 입력 열 예시: {', '.join((artifact.feature_cols or [])[:6])})"
        )

    work_df = _fill_missing_required_cols(test_df, list(artifact.feature_cols or []))
    pred_std = np.asarray(artifact.predict_uncertainty_std(work_df, model_name=use_model), dtype=float).ravel()

    y_prob = artifact.predict_proba(work_df, model_name=use_model) if ptype != "regression" else None
    if ptype == "binary" and y_prob is not None:
        prob_vec = np.asarray(y_prob, dtype=float).ravel()
        pred_idx = (prob_vec >= eff_th).astype(int)
        labels = list(artifact.class_labels or [])
        y_pred_out = np.array([labels[i] for i in pred_idx]) if len(labels) == 2 else pred_idx
    else:
        y_pred_out = artifact.predict(work_df, model_name=use_model)

    out_df = test_df.copy()
    out_df["AI_예측값"] = y_pred_out
    out_df["예측불확실성_Std"] = np.round(pred_std, 4)
    if ptype == "binary" and y_prob is not None:
        out_df["양성_예측확률"] = np.round(np.asarray(y_prob, dtype=float).ravel(), 4)
    elif ptype == "multiclass" and y_prob is not None and np.asarray(y_prob).ndim == 2:
        out_df["최대_예측확률"] = np.round(np.max(np.asarray(y_prob, dtype=float), axis=1), 4)

    has_target = bool(target_col and target_col in test_df.columns and test_df[target_col].notna().any())
    base_res: Dict[str, Any] = {
        "has_target": has_target,
        "target_col": target_col if has_target else None,
        "model_name": use_model,
        "problem_type": ptype,
        "eval_metric": cfg.eval_metric,
        "decision_threshold": eff_th,
        "n_rows": int(len(test_df)),
        "n_evaluated": 0,
        "schema_diag": schema_diag,
        "detailed_metrics": {},
        "score_test": None,
        "y_true": [],
        "y_pred": [],
        "y_prob": None,
        "residuals": [],
        "class_labels": list(artifact.class_labels or []),
        "confusion_matrix": [],
        "class_report": [],
        "pred_df": out_df,
        "worst_df": pd.DataFrame(),
    }

    if not has_target:
        base_res["y_pred"] = np.asarray(y_pred_out).tolist()
        return base_res

    valid_mask = test_df[target_col].notna().to_numpy()
    if ptype == "regression":
        y_true_ser = pd.to_numeric(test_df.loc[valid_mask, target_col], errors="coerce")
        fin_m = y_true_ser.notna().to_numpy() & np.isfinite(y_true_ser.fillna(np.nan).to_numpy(dtype=float))
        if not np.any(fin_m):
            base_res["has_target"] = False
            return base_res

        yt = y_true_ser.to_numpy(dtype=float)[fin_m]
        yp = np.asarray(y_pred_out[valid_mask], dtype=float).ravel()[fin_m]
        residuals = yt - yp

        full_err = np.full(len(out_df), np.nan, dtype=float)
        valid_idx = np.flatnonzero(valid_mask)[fin_m]
        full_err[valid_idx] = residuals
        out_df["오차(실제-예측)"] = np.round(full_err, 4)
        out_df["절대오차"] = np.round(np.abs(full_err), 4)

        det = compute_detailed_metrics(yt, yp, None, "regression")
        sc = compute_eval_score(yt, yp, "regression", cfg.eval_metric)
        worst_df = out_df.iloc[valid_idx].sort_values(by="절대오차", ascending=False).head(30).reset_index(drop=True)

        base_res.update({
            "n_evaluated": int(len(yt)),
            "detailed_metrics": det,
            "score_test": round(float(sc), 5),
            "y_true": yt.tolist(),
            "y_pred": yp.tolist(),
            "residuals": residuals.tolist(),
            "pred_df": out_df,
            "worst_df": worst_df,
        })
        return base_res

    # 분류 (이진 / 다중)
    labels = list(artifact.class_labels or [])
    if not labels:
        labels = sorted(test_df.loc[valid_mask, target_col].astype(str).unique().tolist())
    valid_set = set(labels)
    lmap = {lbl: i for i, lbl in enumerate(labels)}

    raw_y_vals = test_df.loc[valid_mask, target_col].tolist()
    unseen_targets = sorted({_normalize_target_str(v, valid_set) for v in raw_y_vals} - valid_set)
    yt_int = np.array([lmap.get(_normalize_target_str(v, valid_set), 0) for v in raw_y_vals], dtype=int)
    yp_int = np.array([lmap.get(_normalize_target_str(v, valid_set), 0) for v in y_pred_out[valid_mask]], dtype=int)
    y_prob_v = np.asarray(y_prob[valid_mask], dtype=float) if y_prob is not None else None

    full_ok = np.full(len(out_df), "", dtype=object)
    valid_idx = np.flatnonzero(valid_mask)
    full_ok[valid_idx] = np.where(yt_int == yp_int, "정답", "오답")
    out_df["정오답"] = full_ok

    det = compute_detailed_metrics(yt_int, yp_int, y_prob_v, ptype, class_labels=labels)
    sc = compute_eval_score(
        yt_int,
        y_prob_v if y_prob_v is not None else yp_int,
        ptype,
        cfg.eval_metric,
        threshold=eff_th,
    )
    n_cls = len(labels)
    cm = sk_metrics.confusion_matrix(yt_int, yp_int, labels=list(range(n_cls)))
    prec_a, rec_a, f1_a, sup_a = sk_metrics.precision_recall_fscore_support(
        yt_int, yp_int, labels=list(range(n_cls)), zero_division=0
    )
    cls_report = [
        {
            "class": labels[i],
            "precision": round(float(prec_a[i]), 4),
            "recall": round(float(rec_a[i]), 4),
            "f1": round(float(f1_a[i]), 4),
            "support": int(sup_a[i]),
        }
        for i in range(n_cls)
    ]
    wrong_mask = (yt_int != yp_int)
    worst_df = out_df.iloc[valid_idx[wrong_mask]].head(50).reset_index(drop=True)

    base_res.update({
        "n_evaluated": int(len(yt_int)),
        "detailed_metrics": det,
        "score_test": round(float(sc), 5),
        "y_true": yt_int.tolist(),
        "y_pred": yp_int.tolist(),
        "y_prob": y_prob_v.tolist() if y_prob_v is not None else None,
        "class_labels": labels,
        "unseen_target_labels": unseen_targets,
        "confusion_matrix": cm.tolist(),
        "class_report": cls_report,
        "pred_df": out_df,
        "worst_df": worst_df,
    })
    return base_res


def compare_all_models_on_dataframe(
    artifact: TrainedExperimentArtifact,
    test_df: pd.DataFrame,
    target_col: Optional[str],
    threshold_override: Optional[float] = None,
) -> pd.DataFrame:
    """아티팩트 내부의 모든 모델(앙상블 포함)을 동일한 외부 Test Data로 일괄 채점해 비교표를 반환합니다."""
    if not target_col or target_col not in test_df.columns or not test_df[target_col].notna().any():
        return pd.DataFrame()

    model_names: List[str] = []
    if artifact.ensemble_weights:
        model_names.append("WeightedEnsemble_L2")
    for m in (artifact.models_by_name or {}).keys():
        if m not in model_names:
            model_names.append(m)

    rows: List[Dict[str, Any]] = []
    for m_name in model_names:
        try:
            ev = evaluate_artifact_on_dataframe(
                artifact, test_df, model_name=m_name, target_col=target_col, threshold_override=threshold_override
            )
            row: Dict[str, Any] = {
                "모델명": ("⭐ " + m_name) if m_name == artifact.best_model_name else m_name,
                "_raw_model": m_name,
                "평가 기준 점수": ev["score_test"],
            }
            for k, v in (ev.get("detailed_metrics") or {}).items():
                if isinstance(v, dict) and "value" in v:
                    row[k] = v["value"]
            rows.append(row)
        except Exception:
            continue

    if not rows:
        return pd.DataFrame()
    df_cmp = pd.DataFrame(rows).sort_values(by="평가 기준 점수", ascending=False).reset_index(drop=True)
    df_cmp.insert(0, "순위", range(1, len(df_cmp) + 1))
    return df_cmp.drop(columns=["_raw_model"])


def compute_external_permutation_importance(
    artifact: TrainedExperimentArtifact,
    test_df: pd.DataFrame,
    target_col: Optional[str] = None,
    model_name: Optional[str] = None,
    n_repeats: int = 6,
    max_rows: int = 400,
) -> Dict[str, Any]:
    """
    외부 Test Data에서 선택 모델의 순열 중요도(+ FDR 보정)를 계산합니다.
    - 외부 Test 파일의 정답 열 이름이 학습 당시 target과 달라도 안전하게 매핑해 계산합니다.
    - 정답 열이 없거나 유효 행이 부족한 경우 아티팩트 saved_meta의 학습 시 기준 중요도로 폴백합니다.
    """
    saved_ref = list((getattr(artifact, "saved_meta", {}) or {}).get("reference_feature_importance") or [])
    use_model = model_name or artifact.best_model_name

    if target_col and test_df is not None and not test_df.empty and target_col in test_df.columns:
        work = test_df.copy()
        orig_target = artifact.cfg.target
        if target_col != orig_target:
            work[orig_target] = work[target_col]
        for c in (artifact.feature_cols or []):
            if c not in work.columns:
                work[c] = np.nan
        try:
            fi_rows = compute_permutation_importance(
                artifact=artifact,
                eval_df=work,
                model_name=use_model,
                n_repeats=max(5, int(n_repeats)),
                max_rows=max(50, int(max_rows)),
            )
            if fi_rows:
                return {
                    "source": "external_test",
                    "source_label": f"외부 Test Data 기준 실시간 순열 중요도 ({min(len(work), max_rows):,}행 · {max(5, int(n_repeats))}회 반복 · BH-FDR 보정)",
                    "rows": fi_rows,
                }
        except Exception:
            pass

    if saved_ref:
        return {
            "source": "saved_reference",
            "source_label": "학습 시 저장된 Hold-out 기준 순열 중요도 (정답 열 없음/행 부족으로 저장 메타 표시)",
            "rows": saved_ref,
        }
    return {
        "source": "none",
        "source_label": "정답 열이 있는 외부 Test Data를 올리면 순열 중요도를 자동 계산합니다.",
        "rows": [],
    }


def build_external_eval_narrative(
    artifact: TrainedExperimentArtifact,
    eval_res: Dict[str, Any],
    model_compare_df: Optional[pd.DataFrame] = None,
    fi_rows: Optional[List[Dict[str, Any]]] = None,
    test_source_name: str = "외부 Test Data",
) -> str:
    """
    저장 모델의 외부 Test Data 평가 결과를 비전공자·현장 엔지니어도 바로 이해할 수 있는
    한국어 종합 분석 해설 보고서(Markdown)로 자동 작성합니다.
    """
    info = inspect_artifact_models(artifact)
    ptype = info["problem_type"]
    target = info["target"]
    model_name = eval_res.get("model_name") or info["best_model"]
    sdiag = eval_res.get("schema_diag") or {}
    det = eval_res.get("detailed_metrics") or {}
    ref = info.get("reference_test_metrics") or {}
    dom_ctx = info.get("domain_context") or {}
    col_descs = dom_ctx.get("column_descriptions") or {}
    fe_list = info.get("engineered_features") or []

    def _feat_label(c: str) -> str:
        cm = col_descs.get(c)
        if isinstance(cm, dict) and cm.get("desc"):
            u = f", {cm['unit']}" if cm.get("unit") else ""
            return f"`{c}`({cm['desc']}{u})"
        return f"`{c}`"

    ptype_kr = {"regression": "연속형 수치 예측(회귀)", "binary": "이진 분류", "multiclass": "다중 분류"}.get(ptype, ptype)
    lines: List[str] = [
        f"### 1. 외부 Test 평가 요약 ({info['exp_name']})",
        f"- **평가 대상 모델**: `{model_name}` ({ptype_kr} · 목표 `{target}`)",
        f"- **외부 Test 데이터**: `{test_source_name}` (전체 **{eval_res.get('n_rows', 0):,}행**"
        + (f" · 채점 유효 **{eval_res.get('n_evaluated', 0):,}행**" if eval_res.get("has_target") else " · 정답 열 없음 / 순수 예측 모드")
        + ")",
        f"- **전처리·피처 구성**: 수치 `{info['preprocessing'].get('scaler_label')}` · 범주 `{info['preprocessing'].get('encoder_label')}` · 입력 {len(info['feature_cols'])}열 (파생 변수 {len(fe_list)}개 포함)",
    ]
    if dom_ctx.get("dataset_description"):
        lines.append(f"- **저장된 공정/데이터 배경**: {dom_ctx['dataset_description']}")

    # 2. 성능 진단 및 학습 시 Hold-out 대비 변화(Δ)
    lines.append("")
    lines.append("### 2. 성능 수준 및 학습 시 기준 대비 변화(Δ) 진단")
    if eval_res.get("has_target") and det:
        degraded_notes: List[str] = []
        for k, v in det.items():
            if not isinstance(v, dict) or "value" not in v:
                continue
            val = float(v["value"])
            ci_s = f"95% CI [{v['ci_low']:.4f} ~ {v['ci_high']:.4f}]"
            r_obj = ref.get(k) if isinstance(ref, dict) else None
            cmp_txt = ""
            if isinstance(r_obj, dict) and r_obj.get("value") is not None:
                rv = float(r_obj["value"])
                dv = val - rv
                lower_better = str(k).upper() in ("RMSE", "MAE", "MAPE(%)", "LOG_LOSS")
                better = (dv <= 0) if lower_better else (dv >= 0)
                badge = "개선/유지" if better else "저하 주의"
                cmp_txt = f" (학습 Hold-out `{rv:.4f}` 대비 `Δ={dv:+.4f}`, **{badge}**)"
                if not better:
                    rel_drop = abs(dv) / max(abs(rv), 1e-6)
                    if (lower_better and rel_drop >= 0.15) or ((not lower_better) and abs(dv) >= 0.05):
                        degraded_notes.append(f"`{k}`({rv:.4f} → {val:.4f})")
            lines.append(f"- **{k}**: **`{val:.4f}`** ({ci_s}){cmp_txt}")

        if ptype == "regression" and "R2" in det and isinstance(det["R2"], dict):
            r2v = float(det["R2"]["value"])
            if r2v >= 0.85:
                lines.append("- **종합 판정**: 외부 Test에서도 설명력(`R² ≥ 0.85`)이 매우 높아 **현장 실전 투입에 충분한 수준**입니다.")
            elif r2v >= 0.65:
                lines.append("- **종합 판정**: 외부 Test에서 실무 활용 가능한 양호한 설명력을 보이나, 오차 상위 표본의 이상치/공정 조건을 함께 점검하면 신뢰도가 더 높아집니다.")
            else:
                lines.append("- **종합 판정**: 외부 Test 설명력이 낮아져 있으므로, 아래 **분포 이탈(Data Drift)** 여부 확인 후 신규 데이터 포함 재학습을 권장합니다.")
        elif ptype != "regression":
            key_m = "F1_Score" if "F1_Score" in det else ("F1_Macro" if "F1_Macro" in det else "Accuracy")
            if key_m in det and isinstance(det[key_m], dict):
                fv = float(det[key_m]["value"])
                if fv >= 0.85:
                    lines.append(f"- **종합 판정**: 외부 Test `{key_m}={fv:.4f}`로 우수한 분류 일관성을 유지하고 있습니다.")
                elif fv >= 0.70:
                    lines.append(f"- **종합 판정**: 외부 Test `{key_m}={fv:.4f}`로 양호하며, 이진 분류라면 위 임계값(Threshold) 슬라이더로 현장 비용에 맞춰 정밀도·재현율 균형을 미세 조정할 수 있습니다.")
                else:
                    lines.append(f"- **종합 판정**: 외부 Test `{key_m}={fv:.4f}`로 오분류가 증가했습니다. 오분류 표본과 분포 이탈 변수를 확인한 뒤 재학습을 권장합니다.")

        if degraded_notes:
            lines.append(f"- **⚠️ 성능 저하 감지**: 학습 시 Hold-out 대비 {', '.join(degraded_notes)}에서 유의미한 성능 하락이 관찰되었습니다. 데이터 드리프트 또는 신규 운전 조건 외삽 가능성을 확인하세요.")
    else:
        lines.append("- 정답 열이 없는 **순수 예측 모드**로 실행되었습니다. 예측값 분포와 **예측 불확실성(Fold/앙상블 표준편차 Std)**이 유독 큰 행을 우선 점검하세요.")

    # 3. 입력 스키마 & 분포 이탈(Data Drift) 진단
    lines.append("")
    lines.append("### 3. 입력 데이터 적합성 & 분포 이탈(Data Drift) 진단")
    miss_f = sdiag.get("missing_features") or []
    drift_w = int(sdiag.get("drift_warn_count") or 0)
    if not miss_f and drift_w == 0:
        lines.append("- **✅ 양호**: 모든 필수 입력 변수가 일치하며 학습 시 관측된 수치 범위 및 범주 안에서 안정적으로 예측되었습니다.")
    else:
        if miss_f:
            lines.append(f"- **⚠️ 누락 입력 열 ({len(miss_f)}개)**: {', '.join(_feat_label(c) for c in miss_f[:6])} — 결측 대치값으로 보정되어 예측 정확도가 떨어질 수 있습니다.")
        if drift_w > 0:
            warn_rows = [r for r in (sdiag.get("drift_rows") or []) if "양호" not in str(r.get("상태", ""))][:6]
            w_desc = ", ".join(f"{_feat_label(str(r.get('변수명', '')))}({r.get('학습 범위 대비 이탈/미지 범주', '-')})" for r in warn_rows)
            lines.append(f"- **⚠️ 학습 범위 외삽/미지 범주 ({drift_w}개 변수)**: {w_desc}. 트리·앙상블 모델은 학습 범위 밖 구간(외삽)에서 예측 오차가 급증할 수 있으므로 주의가 필요합니다.")

    # 4. 후보 모델 외부 Test 일괄 비교
    if model_compare_df is not None and not model_compare_df.empty and len(model_compare_df) >= 2:
        lines.append("")
        lines.append("### 4. 아티팩트 내부 후보 모델 외부 Test 비교")
        top1 = model_compare_df.iloc[0]
        top2 = model_compare_df.iloc[1]
        lines.append(
            f"- **외부 Test 1위 모델**: `{top1['모델명']}` (평가 기준 점수 `{top1['평가 기준 점수']}`), "
            f"2위 `{top2['모델명']}` (`{top2['평가 기준 점수']}`)"
        )
        top1_raw = str(top1["모델명"]).replace("⭐ ", "").strip()
        if top1_raw != model_name:
            lines.append(f"- **💡 모델 교체 검토**: 현재 선택 모델(`{model_name}`)보다 `{top1_raw}`가 이번 외부 Test 데이터에서 더 우수한 점수를 기록했습니다. 상단 '내부 모델 선택' 드롭다운에서 `{top1_raw}`로 바꿔 상세 비교해 보세요.")

    # 5. 핵심 영향 요인 (순열 중요도)
    if fi_rows:
        lines.append("")
        lines.append("### 5. 예측에 가장 큰 영향을 준 핵심 요인")
        top_fi = fi_rows[:5]
        fi_txt = ", ".join(
            f"{_feat_label(str(r['feature']))} (`{float(r.get('importance', 0.0)):.4f}`"
            + (" ★FDR유의)" if r.get("is_significant") else ")")
            for r in top_fi
        )
        lines.append(f"- **상위 핵심 요인**: {fi_txt}")
        lines.append("- 아래 **1D/2D PDP 요인 변화 곡선**에서 상위 1~2개 핵심 요인의 값이 바뀔 때 예측 결과가 어떻게 움직이는지 확인하고, 필요 시 **실험 설계(DOE)**로 바로 넘겨 최적 운전 조건을 탐색하세요.")

    # 6. 실무 권고 액션
    lines.append("")
    lines.append("### 6. 현장 엔지니어 권장 다음 조치")
    if miss_f or drift_w > 0:
        lines.append("1. **데이터 드리프트 대응**: 외삽·미지 범주가 감지된 신규 외부 데이터를 기존 학습 데이터에 합쳐 AutoML에서 재학습하세요.")
    else:
        lines.append("1. **오차 상위 표본 점검**: 하단 '오차가 가장 큰 표본 / 오분류 목록'에서 특이 공정 조건이나 계측 이상 여부를 확인하세요.")
    lines.append("2. **조건 시뮬레이션 & DOE 연계**: 아래 XAI(PDP)에서 핵심 인자 민감도를 확인한 뒤, '핵심 요인 DOE로 보내기' 또는 '예측·역설계' 메뉴로 목표 품질 달성 조건을 도출하세요.")
    return "\n".join(lines)


# =====================================================================
# 5. 외부 Test 평가 Markdown / 독립 HTML 보고서 생성기
# =====================================================================
def build_external_eval_markdown(
    artifact: TrainedExperimentArtifact,
    eval_res: Dict[str, Any],
    model_compare_df: Optional[pd.DataFrame] = None,
    test_source_name: str = "외부 Test Data",
    narrative_md: str = "",
    llm_commentary: Optional[str] = None,
) -> str:
    """저장된 모델의 외부 Test Data 평가 결과를 Markdown 보고서로 작성합니다."""
    info = inspect_artifact_models(artifact)
    sdiag = eval_res.get("schema_diag") or {}
    lines = [
        "# 🧪 저장 모델 외부 Test Data 독립 평가 보고서",
        f"- **평가 일시**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **모델 별칭**: {info['exp_name']} (평가 모델: `{eval_res['model_name']}`)",
        f"- **문제 유형 / 타깃**: `{info['problem_type']}` / `{info['target']}` (외부 매핑 타깃: `{eval_res.get('target_col') or '없음(예측 전용)'}`)",
        f"- **외부 Test 데이터**: {test_source_name} ({eval_res['n_rows']:,}행 · 채점 유효 {eval_res['n_evaluated']:,}행)",
        f"- **전처리**: 수치 `{info['preprocessing'].get('scaler_label')}` · 범주 `{info['preprocessing'].get('encoder_label')}` · 파생변수 {len(info['engineered_features'])}개",
    ]
    if info.get("memo"):
        lines.append(f"- **모델 메모**: {info['memo']}")
    dom_ctx = info.get("domain_context") or {}
    if dom_ctx.get("dataset_description"):
        lines.append(f"- **데이터/도메인 설명**: {dom_ctx['dataset_description']}")
    if sdiag.get("missing_features"):
        lines.append(f"- **⚠️ 누락 입력 열**: {', '.join(sdiag['missing_features'])}")

    col_descs = dom_ctx.get("column_descriptions") or {}
    if col_descs:
        lines.extend([
            "",
            "## 📖 저장된 컬럼 사전",
            "| 컬럼명 | 설명 | 단위 |",
            "| :--- | :--- | :---: |",
        ])
        for ck, cv in col_descs.items():
            lines.append(f"| `{ck}` | {cv.get('desc', '-') or '-'} | {cv.get('unit', '-') or '-'} |")

    if info.get("engineered_features"):
        lines.extend([
            "",
            f"## 🧪 저장된 피처 엔지니어링 (모드: `{info.get('feature_engineering_mode', 'rule')}` · {len(info['engineered_features'])}개)",
            "| 파생 변수명 | 수식 | 변환 종류 | 출처 | CV Δ | 생성 근거 |",
            "| :--- | :--- | :---: | :---: | :---: | :--- |",
        ])
        for sp in info["engineered_features"]:
            d_v = f"{float(sp['cv_delta']):+.4f}" if sp.get("cv_delta") is not None else "-"
            src_v = "AI 제안" if sp.get("source") == "ai" else "일반 규칙"
            lines.append(
                f"| `{sp['name']}` | `{sp['formula']}` | {sp.get('kind_label', sp['op'])} | {src_v} | {d_v} | {sp.get('rationale') or '-'} |"
            )

    det = eval_res.get("detailed_metrics") or {}
    ref = info.get("reference_test_metrics") or {}
    if det:
        lines.extend([
            "",
            "## 1. 외부 Test 성능 지표 요약",
            "| 지표 | 외부 Test 값 | 95% 신뢰구간 | 학습 시 Hold-out 값 | 변화(Δ) |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ])
        for k, v in det.items():
            if not isinstance(v, dict) or "value" not in v:
                continue
            r_obj = ref.get(k) if isinstance(ref, dict) else None
            if isinstance(r_obj, dict) and r_obj.get("value") is not None:
                rv = float(r_obj["value"])
                dv = float(v["value"]) - rv
                ref_s, d_s = f"{rv:.4f}", f"{dv:+.4f}"
            else:
                ref_s, d_s = "-", "-"
            lines.append(f"| {k} | **{v['value']:.4f}** | [{v['ci_low']:.4f}, {v['ci_high']:.4f}] | {ref_s} | {d_s} |")

    if model_compare_df is not None and not model_compare_df.empty:
        lines.extend(["", "## 2. 아티팩트 내부 모델별 외부 Test 비교"])
        cols = list(model_compare_df.columns)
        lines.append("| " + " | ".join(str(c) for c in cols) + " |")
        lines.append("| " + " | ".join(["---"] * len(cols)) + " |")
        for _, r in model_compare_df.iterrows():
            lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")

    # 사용 모델 하이퍼파라미터
    sel_m = next((m for m in info["models"] if m["model_name"] == eval_res["model_name"]), None)
    if sel_m:
        lines.extend([
            "",
            f"## 3. 평가 모델 구조 및 주요 파라미터 (`{sel_m['model_name']}`)",
            f"- **라이브러리 / 클래스**: `{sel_m['library']}` / `{sel_m['estimator_class']}`",
            f"- **Fold 수 / 앙상블 가중치**: {sel_m['n_folds']} Fold / {sel_m['ensemble_weight']}",
            "```json",
            json.dumps(sel_m["effective_params"], ensure_ascii=False, indent=2),
            "```",
        ])

    if narrative_md and narrative_md.strip():
        lines.extend(["", "## 4. 자동 작성 종합 분석 해설", narrative_md.strip()])

    if llm_commentary and llm_commentary.strip():
        lines.extend(["", "## 5. AI 엔지니어링 자문 리포트", llm_commentary.strip()])

    return "\n".join(lines) + "\n"


def build_external_eval_html(
    artifact: TrainedExperimentArtifact,
    eval_res: Dict[str, Any],
    figures_dict: Dict[str, Any],
    model_compare_df: Optional[pd.DataFrame] = None,
    test_source_name: str = "외부 Test Data",
    narrative_md: str = "",
    llm_commentary: Optional[str] = None,
) -> str:
    """외부 Test 평가 지표·파라미터·Plotly 그래프를 담은 독립 실행형 HTML 보고서를 생성합니다."""
    info = inspect_artifact_models(artifact)
    det = eval_res.get("detailed_metrics") or {}
    ref = info.get("reference_test_metrics") or {}

    metric_rows = ""
    for k, v in det.items():
        if not isinstance(v, dict) or "value" not in v:
            continue
        r_obj = ref.get(k) if isinstance(ref, dict) else None
        ref_s = f"{float(r_obj['value']):.4f}" if (isinstance(r_obj, dict) and r_obj.get("value") is not None) else "-"
        delta_s = f"{float(v['value']) - float(r_obj['value']):+.4f}" if ref_s != "-" else "-"
        metric_rows += (
            f"<tr><td><b>{html.escape(str(k))}</b></td><td>{v['value']:.4f}</td>"
            f"<td>[{v['ci_low']:.4f}, {v['ci_high']:.4f}]</td><td>{ref_s}</td><td>{delta_s}</td></tr>"
        )

    cmp_html = ""
    if model_compare_df is not None and not model_compare_df.empty:
        ths = "".join(f"<th>{html.escape(str(c))}</th>" for c in model_compare_df.columns)
        trs = ""
        for _, r in model_compare_df.iterrows():
            trs += "<tr>" + "".join(f"<td>{html.escape(str(r[c]))}</td>" for c in model_compare_df.columns) + "</tr>"
        cmp_html = f"<div class='card'><h2>🏆 내부 모델별 외부 Test 비교</h2><table><thead><tr>{ths}</tr></thead><tbody>{trs}</tbody></table></div>"

    chart_blocks = []
    first = True
    for title, fig in (figures_dict or {}).items():
        if fig is None:
            continue
        fig_html = pio.to_html(fig, full_html=False, include_plotlyjs=("inline" if first else False), config={"responsive": True, "displaylogo": False})
        first = False
        chart_blocks.append(f"<div class='card'><h3>{html.escape(str(title))}</h3>{fig_html}</div>")

    sel_m = next((m for m in info["models"] if m["model_name"] == eval_res["model_name"]), None)
    param_json = html.escape(json.dumps(sel_m["effective_params"], ensure_ascii=False, indent=2)) if sel_m else "{}"

    dom_ctx = info.get("domain_context") or {}
    dom_html = ""
    if dom_ctx.get("dataset_description") or dom_ctx.get("column_descriptions") or info.get("engineered_features"):
        parts = []
        if dom_ctx.get("dataset_description"):
            parts.append(f"<p><b>데이터 설명:</b> {html.escape(str(dom_ctx['dataset_description']))}</p>")
        if dom_ctx.get("column_descriptions"):
            c_rows = "".join(
                f"<tr><td><b>{html.escape(str(ck))}</b></td><td>{html.escape(str(cv.get('desc') or '-'))}</td>"
                f"<td>{html.escape(str(cv.get('unit') or '-'))}</td></tr>"
                for ck, cv in dom_ctx["column_descriptions"].items()
            )
            parts.append(f"<h3>컬럼 사전</h3><table><thead><tr><th>컬럼명</th><th>설명</th><th>단위</th></tr></thead><tbody>{c_rows}</tbody></table>")
        if info.get("engineered_features"):
            fe_rows_h_list = []
            for sp in info["engineered_features"]:
                d_txt = f"{float(sp['cv_delta']):+.4f}" if sp.get("cv_delta") is not None else "-"
                src_txt = "AI 제안" if sp.get("source") == "ai" else "일반 규칙"
                fe_rows_h_list.append(
                    f"<tr><td><b>{html.escape(str(sp['name']))}</b></td><td><code>{html.escape(str(sp['formula']))}</code></td>"
                    f"<td>{html.escape(str(sp.get('kind_label', sp['op'])))}</td>"
                    f"<td>{src_txt}</td><td>{d_txt}</td>"
                    f"<td>{html.escape(str(sp.get('rationale') or '-'))}</td></tr>"
                )
            fe_rows_h = "".join(fe_rows_h_list)
            parts.append(
                f"<h3>적용된 피처 엔지니어링 (모드: {html.escape(str(info.get('feature_engineering_mode', '-')))})</h3>"
                f"<table><thead><tr><th>파생 변수명</th><th>수식</th><th>종류</th><th>출처</th><th>CV Δ</th><th>근거</th></tr></thead><tbody>{fe_rows_h}</tbody></table>"
            )
        dom_html = f"<div class='card'><h2>📖 데이터 설명 · 컬럼 사전 · 피처 엔지니어링</h2>{''.join(parts)}</div>"

    narr_html = (
        f"<div class='card'><h2>📑 자동 작성 종합 분석 해설</h2>"
        f"<div style='white-space:pre-wrap; line-height:1.65; font-size:13.5px;'>{html.escape(narrative_md.strip())}</div></div>"
        if (narrative_md and narrative_md.strip())
        else ""
    )
    llm_html = (
        f"<div class='card'><h2>🤖 AI 엔지니어링 자문 리포트</h2>"
        f"<div style='white-space:pre-wrap; line-height:1.65; font-size:13.5px;'>{html.escape(llm_commentary.strip())}</div></div>"
        if (llm_commentary and llm_commentary.strip())
        else ""
    )

    return f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8"/>
<title>외부 Test 평가 보고서 - {html.escape(str(info['exp_name']))}</title>
<style>
  body {{ font-family: 'Malgun Gothic', 'Apple SD Gothic Neo', sans-serif; background:#f8fafc; color:#0f172a; margin:0; padding:24px; }}
  .wrap {{ max-width:1100px; margin:0 auto; }}
  .hero {{ background:linear-gradient(135deg,#1e3a8a,#2563eb); color:#fff; padding:20px 24px; border-radius:12px; margin-bottom:18px; }}
  .card {{ background:#fff; border:1px solid #e2e8f0; border-radius:10px; padding:18px; margin-bottom:16px; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th, td {{ border:1px solid #e2e8f0; padding:8px; text-align:center; }}
  th {{ background:#f1f5f9; }}
  pre {{ background:#0f172a; color:#e2e8f0; padding:12px; border-radius:8px; overflow-x:auto; font-size:12px; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="hero">
    <h1 style="margin:0 0 6px 0;">🧪 저장 모델 외부 Test Data 독립 평가 보고서</h1>
    <div>모델: <b>{html.escape(str(info['exp_name']))}</b> ({html.escape(str(eval_res['model_name']))}) |
    타깃: <b>{html.escape(str(info['target']))}</b> ({html.escape(str(info['problem_type']))}) |
    Test 데이터: <b>{html.escape(str(test_source_name))}</b> ({eval_res['n_rows']:,}행)</div>
  </div>
  <div class="card">
    <h2>📊 외부 Test 성능 지표</h2>
    <table>
      <thead><tr><th>지표</th><th>외부 Test 값</th><th>95% 신뢰구간</th><th>학습 시 Hold-out</th><th>변화(Δ)</th></tr></thead>
      <tbody>{metric_rows or '<tr><td colspan="5">정답 열 없음 (순수 예측 모드)</td></tr>'}</tbody>
    </table>
  </div>
  {cmp_html}
  {dom_html}
  <div class="card">
    <h2>⚙️ 모델 주요 파라미터 ({html.escape(str(eval_res['model_name']))})</h2>
    <pre>{param_json}</pre>
  </div>
  {"".join(chart_blocks)}
  {narr_html}
  {llm_html}
</div>
</body>
</html>"""
