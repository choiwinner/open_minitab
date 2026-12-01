# -*- coding: utf-8 -*-
"""
Open Minitab × AutoML 데이터 계약 및 스키마 정의 (omt_automl.schemas)
"""
import copy
import json
from dataclasses import MISSING, asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class Recommendation:
    """튜닝 Advisor가 생성하는 개별 추천 항목"""
    rule_id: str
    severity: str               # "critical" | "warn" | "info" | "recommend"
    category: str               # "데이터누수" | "검증전략" | "평가지표" | "모델·앙상블" | "전처리" | "하드웨어"
    title: str
    evidence: str               # 통계적 근거 수치 설명
    action_summary: str         # 적용될 변경 요약
    param_changes: Dict[str, Any] = field(default_factory=dict)
    ignore_columns: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ExperimentConfig:
    """AutoML 실험 전체 설정 (JSON 직렬화, 유효성 검증 및 재현성 보장)"""
    schema_version: str = "2.0"
    exp_name: str = "AutoML_품질예측_실험"
    owner: str = "엔지니어"
    dataset_id: str = ""
    target: str = ""
    problem_type: str = "regression"        # "regression" | "binary" | "multiclass"
    positive_class: Optional[str] = None    # 이진 분류 양성 클래스(미지정 시 불량 키워드/소수 클래스 자동 선택)
    eval_metric: str = "root_mean_squared_error"
    tuning_mode: str = "standard"           # "quick" | "standard" | "expert"
    presets: str = "high_quality"           # "best_quality" | "high_quality" | "good_quality" | "medium_quality" | "optimize_for_deployment"
    time_limit_sec: int = 120
    split_method: str = "random"            # "random" | "stratified" | "group" | "time"
    test_size: float = 0.2
    group_col: Optional[str] = None
    time_col: Optional[str] = None
    ignore_columns: List[str] = field(default_factory=list)
    num_bag_folds: int = 5
    num_bag_sets: int = 1
    num_stack_levels: int = 1
    dynamic_stacking: bool = True
    included_model_types: List[str] = field(
        default_factory=lambda: ["GBM", "CAT", "XGB", "RF", "XT", "LR", "NN_TORCH"]
    )
    excluded_model_types: List[str] = field(default_factory=list)
    sample_weight_strategy: str = "none"    # "none" | "balance_weight"
    calibrate_decision_threshold: bool = True
    target_transform: str = "none"          # "none" | "log1p"
    # 데이터 전처리 설정 (반드시 CV Fold 내부 Train에서만 fit하여 누수 차단)
    numeric_scaler: str = "auto"            # "auto" | "standard" | "robust" | "minmax" | "maxabs" | "yeo_johnson" | "quantile" | "none"
    numeric_imputer: str = "median"         # "median" | "mean"
    add_missing_indicator: bool = False     # 결측 여부 0/1 플래그 열 추가 여부
    binary_str_to_num_cols: List[str] = field(default_factory=list)  # 전처리 초반 숫자로 변환할 0/1 문자형(·bool) 독립 변수
    skip_binary_scaling: bool = False       # 0/1 이진 수치 변수를 스케일링에서 제외(0/1 유지)할지 여부
    categorical_encoder: str = "auto"       # "auto" | "onehot" | "target" | "frequency" | "binary" | "ordinal"
    max_onehot_categories: int = 32         # One-Hot 인코딩 최대 범주 수 (초과분은 _OTHER_ 통합)
    resolved_numeric_scaler: str = ""       # auto 선택 시 실제 적용된 스케일러 기록
    resolved_categorical_encoder: str = ""  # auto 선택 시 실제 적용된 인코더 기록
    # (선택) 도메인/컬럼 설명 및 선언형 피처 엔지니어링 스펙 (비어 있어도 그대로 진행)
    dataset_description: str = ""
    column_descriptions: Dict[str, Dict[str, str]] = field(default_factory=dict)
    feature_engineering_mode: str = "off"   # "off" | "rule" | "ai"
    engineered_features: List[Dict[str, Any]] = field(default_factory=list)
    hpo_enabled: bool = False
    hpo_num_trials: int = 10
    hpo_searcher: str = "auto"              # "auto" | "random" | "bayes"
    custom_hyperparameters: Dict[str, Any] = field(default_factory=dict)
    device_preference: str = "auto"         # "auto" | "gpu" | "cpu"
    lsl: Optional[float] = None
    usl: Optional[float] = None
    target_goal_value: Optional[float] = None
    random_seed: int = 42
    applied_rule_ids: List[str] = field(default_factory=list)
    parent_exp_id: Optional[str] = None

    def __post_init__(self) -> None:
        # 가변 필드 None 방어 및 깊은 복사
        self.ignore_columns = list(self.ignore_columns) if self.ignore_columns is not None else []
        self.included_model_types = list(self.included_model_types) if self.included_model_types is not None else ["GBM", "RF", "LR"]
        self.excluded_model_types = list(self.excluded_model_types) if self.excluded_model_types is not None else []
        self.applied_rule_ids = list(self.applied_rule_ids) if self.applied_rule_ids is not None else []
        self.custom_hyperparameters = copy.deepcopy(self.custom_hyperparameters) if isinstance(self.custom_hyperparameters, dict) else {}

        # 열거형 정규화
        self.problem_type = str(self.problem_type or "regression").lower().strip()
        if self.problem_type not in ("regression", "binary", "multiclass"):
            raise ValueError(f"허용되지 않는 problem_type입니다: '{self.problem_type}'")

        self.split_method = str(self.split_method or "random").lower().strip()
        if self.split_method not in ("random", "stratified", "group", "time"):
            self.split_method = "random"

        self.device_preference = str(self.device_preference or "auto").lower().strip()
        if self.device_preference not in ("auto", "gpu", "cpu"):
            self.device_preference = "auto"

        self.target_transform = str(self.target_transform or "none").lower().strip()
        if self.target_transform not in ("none", "log1p"):
            self.target_transform = "none"

        self.numeric_scaler = str(self.numeric_scaler or "auto").lower().strip()
        if self.numeric_scaler not in ("auto", "standard", "robust", "minmax", "maxabs", "yeo_johnson", "quantile", "none"):
            self.numeric_scaler = "auto"

        self.numeric_imputer = str(self.numeric_imputer or "median").lower().strip()
        if self.numeric_imputer not in ("median", "mean"):
            self.numeric_imputer = "median"

        self.add_missing_indicator = bool(self.add_missing_indicator)
        self.binary_str_to_num_cols = list(self.binary_str_to_num_cols) if self.binary_str_to_num_cols is not None else []
        self.skip_binary_scaling = bool(self.skip_binary_scaling)

        self.categorical_encoder = str(self.categorical_encoder or "auto").lower().strip()
        if self.categorical_encoder not in ("auto", "onehot", "target", "frequency", "binary", "ordinal"):
            self.categorical_encoder = "auto"

        self.max_onehot_categories = max(4, min(500, int(self.max_onehot_categories or 32)))
        self.resolved_numeric_scaler = str(self.resolved_numeric_scaler or "").strip()
        self.resolved_categorical_encoder = str(self.resolved_categorical_encoder or "").strip()

        self.dataset_description = str(self.dataset_description or "").strip()
        self.column_descriptions = copy.deepcopy(self.column_descriptions) if isinstance(self.column_descriptions, dict) else {}
        self.feature_engineering_mode = str(self.feature_engineering_mode or "off").lower().strip()
        if self.feature_engineering_mode not in ("off", "rule", "ai"):
            self.feature_engineering_mode = "off"
        self.engineered_features = copy.deepcopy(self.engineered_features) if isinstance(self.engineered_features, list) else []

        # 수치 경계 검증
        self.test_size = float(self.test_size)
        if not (0.05 <= self.test_size <= 0.5):
            raise ValueError(f"test_size는 0.05~0.5 범위여야 합니다 (현재: {self.test_size})")

        self.num_bag_folds = max(2, min(10, int(self.num_bag_folds or 5)))
        self.num_bag_sets = max(1, min(5, int(self.num_bag_sets or 1)))
        self.num_stack_levels = max(0, min(2, int(self.num_stack_levels if self.num_stack_levels is not None else 1)))
        self.time_limit_sec = max(10, min(3600, int(self.time_limit_sec or 120)))
        self.hpo_num_trials = max(2, min(100, int(self.hpo_num_trials or 10)))

        if self.lsl is not None:
            self.lsl = float(self.lsl)
        if self.usl is not None:
            self.usl = float(self.usl)
        if self.lsl is not None and self.usl is not None and self.lsl >= self.usl:
            raise ValueError(f"하한 규격(LSL={self.lsl})은 상한 규격(USL={self.usl})보다 작아야 합니다.")
        if self.target_goal_value is not None:
            self.target_goal_value = float(self.target_goal_value)

    def __setstate__(self, state: Dict[str, Any]) -> None:
        """구버전 pickle에 없는 신규 필드는 dataclass 기본값으로 채워 to_dict()/재튜닝이 깨지지 않게 합니다."""
        self.__dict__.update(state)
        for f in self.__dataclass_fields__.values():
            if f.name in self.__dict__:
                continue
            if f.default is not MISSING:
                self.__dict__[f.name] = f.default
            elif f.default_factory is not MISSING:  # type: ignore[misc]
                self.__dict__[f.name] = f.default_factory()  # type: ignore[misc]
        # 구버전 실험은 당시 동작(표준화 + 원-핫)을 유지
        if "numeric_scaler" not in state:
            self.__dict__["numeric_scaler"] = "standard"
        if "categorical_encoder" not in state:
            self.__dict__["categorical_encoder"] = "onehot"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ExperimentConfig":
        valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: copy.deepcopy(v) for k, v in (d or {}).items() if k in valid_keys}
        return cls(**filtered)
