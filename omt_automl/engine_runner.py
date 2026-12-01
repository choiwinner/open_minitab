# -*- coding: utf-8 -*-
"""
Open Minitab × AutoML 프로덕션 멀티모델 학습·평가·튜닝 엔진 (omt_automl.engine_runner)
- 실제 상업용 오픈소스 ML 백엔드 실행:
  * LightGBM (LGBMRegressor / LGBMClassifier)
  * XGBoost (XGBRegressor / XGBClassifier)
  * CatBoost (CatBoostRegressor / CatBoostClassifier)
  * scikit-learn (RandomForest, ExtraTrees, Ridge / LogisticRegression, MLP, KNeighbors, HistGradientBoosting)
  * (선택) autogluon.tabular 설치 환경에서 실제 TabularPredictor 호출 지원
- Data Leakage 0%: Fold 내부 Pipeline 전처리, GroupKFold / StratifiedGroupKFold / TimeSeriesSplit / StratifiedKFold 연동
- 도메인 정합성: 이진 분류 양성 클래스 명시 매핑, Log-Loss 확률, 순열중요도 10회 + BH-FDR, CV 기준 튜닝, policy.json 동시성 제어
"""

import copy
import json
import math
import os
import pickle
import re
import threading
import time
import warnings
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn import metrics as sk_metrics
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.model_selection import (
    GroupKFold,
    KFold,
    StratifiedKFold,
    TimeSeriesSplit,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import PowerTransformer, QuantileTransformer

try:
    from sklearn.model_selection import StratifiedGroupKFold
except ImportError:
    StratifiedGroupKFold = None  # type: ignore

try:
    import lightgbm as lgb
    _HAS_LGB = True
except Exception:
    lgb = None
    _HAS_LGB = False

try:
    import xgboost as xgb
    _HAS_XGB = True
except Exception:
    xgb = None
    _HAS_XGB = False

try:
    from catboost import CatBoostClassifier, CatBoostRegressor
    _HAS_CAT = True
except Exception:
    CatBoostClassifier = None  # type: ignore
    CatBoostRegressor = None  # type: ignore
    _HAS_CAT = False

import omt_stats
from omt_automl.schemas import ExperimentConfig
from omt_automl.device_manager import resolve_and_verify_device
from omt_automl.feature_engineering import FeatureEngineeringTransformer
from omt_automl.neural_mlp import TabularNeuralNetwork, get_neural_backend_status
from omt_automl.advisor.engine import (
    generate_post_recommendations,
    lint_and_estimate_config,
    load_policy,
)


# 멀티유저 동시 학습 Job Semaphore (policy.json 반영)
def _init_job_semaphore() -> threading.Semaphore:
    pol = load_policy().get("multi_user_resources", {})
    max_jobs = max(1, int(pol.get("max_concurrent_jobs", 2)))
    return threading.Semaphore(max_jobs)


_JOB_SEMAPHORE = _init_job_semaphore()

_POSITIVE_KEYWORDS = (
    "1", "1.0", "true", "yes", "y", "positive", "pos",
    "불량", "이상", "고장", "실패", "위험", "이탈", "fail", "ng", "defect", "abnormal", "fault", "bad", "dissatisfied",
)


# =====================================================================
# 1. 데이터 분할 유틸리티 (소표본 안전 가드 + 누수 없는 그룹/시간/층화 분할)
# =====================================================================
def split_train_test(
    df: pd.DataFrame,
    cfg: ExperimentConfig,
) -> Tuple[pd.DataFrame, pd.DataFrame, str]:
    """
    데이터프레임을 누수 없이 Train Data와 Test Data로 분할합니다.
    - 소표본(n < 30)에서도 빈 Train/Test가 생기지 않도록 안전 경계를 적용합니다.
    """
    n = len(df)
    if n < 10:
        raise ValueError(f"학습 가능한 유효 데이터가 너무 적습니다 (현재 {n}행, 최소 10행 이상 필요).")

    # 소표본에서도 Train >= 50%, Test >= 2행이 보장되도록 안전한 경계 순서 적용
    raw_test_n = int(round(n * float(cfg.test_size)))
    test_n = min(max(2, n // 2), max(2, raw_test_n))
    if n - test_n < 4:
        test_n = max(2, n - 4)

    rng = np.random.default_rng(cfg.random_seed)

    # 1) 시계열 순차 분할 (과거 학습 -> 최신 테스트)
    if cfg.split_method == "time" and cfg.time_col and cfg.time_col in df.columns:
        order = pd.to_datetime(df[cfg.time_col], errors="coerce").argsort(kind="mergesort").to_numpy()
        train_idx = order[:-test_n]
        test_idx = order[-test_n:]
        desc = f"시간순 분할 (기준열: {cfg.time_col}, 최근 {len(test_idx)}행 Test Data 분리)"
        return df.iloc[train_idx].copy(), df.iloc[test_idx].copy(), desc

    # 2) 그룹 단위 분할 (Lot/배치 단위 분리)
    if cfg.split_method == "group" and cfg.group_col and cfg.group_col in df.columns:
        groups = df[cfg.group_col].fillna("_MISSING_").astype(str).to_numpy()
        uniq_g = np.unique(groups)
        if len(uniq_g) >= 2:
            shuffled_g = rng.permutation(uniq_g)
            n_test_g = max(1, min(len(uniq_g) - 1, int(round(len(uniq_g) * float(cfg.test_size)))))
            test_g_set = set(shuffled_g[:n_test_g])
            mask_test = np.array([g in test_g_set for g in groups], dtype=bool)
            if mask_test.sum() >= 2 and (~mask_test).sum() >= 4:
                desc = f"그룹 단위 분할 (기준열: {cfg.group_col}, {n_test_g}개 그룹 Test Data 분리)"
                return df.loc[~mask_test].copy(), df.loc[mask_test].copy(), desc

    # 3) 층화 분할 (분류 문제에서 stratify=y로 Train/Test 타깃 클래스 비율 동일 유지)
    if cfg.problem_type != "regression" and cfg.split_method == "stratified":
        y_vals = df[cfg.target].fillna("_MISSING_").astype(str).to_numpy()
        idx_all = np.arange(n)
        uniq_cls, cls_cnts = np.unique(y_vals, return_counts=True)
        # 클래스 수가 test_n보다 작거나 같고 모든 클래스가 2건 이상이면 sklearn train_test_split(stratify=y) 직접 적용
        if len(uniq_cls) >= 2 and int(np.min(cls_cnts)) >= 2 and test_n >= len(uniq_cls):
            try:
                tr_idx, te_idx = train_test_split(
                    idx_all,
                    test_size=test_n,
                    stratify=y_vals,
                    random_state=int(cfg.random_seed),
                )
                desc = f"⚖️ 층화 분할 (stratify=y · 클래스 비율 유지, Test Data {len(te_idx)}행)"
                return df.iloc[tr_idx].copy(), df.iloc[te_idx].copy(), desc
            except ValueError:
                pass
        # 초희소 클래스(1건)가 포함된 경우: 1건 클래스는 Train에 보존하고 나머지 클래스에 stratify 적용
        rare_cls = set(uniq_cls[cls_cnts < 2].tolist())
        rare_idx = idx_all[np.isin(y_vals, list(rare_cls))]
        norm_mask = ~np.isin(y_vals, list(rare_cls))
        norm_idx = idx_all[norm_mask]
        norm_y = y_vals[norm_mask]
        norm_uniq = np.unique(norm_y)
        eff_test_n = min(max(len(norm_uniq), test_n), max(2, len(norm_idx) - len(norm_uniq)))
        if len(norm_uniq) >= 2 and len(norm_idx) >= len(norm_uniq) * 2 and eff_test_n >= len(norm_uniq):
            try:
                tr_norm, te_norm = train_test_split(
                    norm_idx,
                    test_size=eff_test_n,
                    stratify=norm_y,
                    random_state=int(cfg.random_seed),
                )
                tr_idx = np.concatenate([tr_norm, rare_idx])
                desc = f"⚖️ 층화 분할 (stratify=y · 희소 1건 클래스 Train 보존, Test Data {len(te_norm)}행)"
                return df.iloc[tr_idx].copy(), df.iloc[te_norm].copy(), desc
            except ValueError:
                pass

    # 4) 기본 무작위 분할 (sklearn train_test_split)
    idx_all = np.arange(n)
    tr_idx, te_idx = train_test_split(
        idx_all,
        test_size=test_n,
        random_state=int(cfg.random_seed),
        shuffle=True,
    )
    desc = f"무작위 홀드아웃 분할 (Train Data {len(tr_idx)}행 / Test Data {len(te_idx)}행)"
    return df.iloc[tr_idx].copy(), df.iloc[te_idx].copy(), desc


# =====================================================================
# 2. 교육형 전처리 가이드 메타 · 자동 추천 · VIF 다중공선성 심층 분석
# =====================================================================
SCALER_GUIDE_META: Dict[str, Dict[str, str]] = {
    "auto": {
        "name": "⭐ 데이터 맞춤 자동 추천 (Auto)",
        "principle": "수치형 변수들의 이상치 비율·왜도(치우침)·0 비율을 진단해 가장 안정적인 스케일러를 자동 선택합니다.",
        "when": "어떤 스케일러를 써야 할지 고민될 때(가장 안전한 기본값).",
        "caution": "실제 학습 시 Train Data(CV Fold 내부)에서만 통계량을 계산해 데이터 누수를 원천 차단합니다.",
    },
    "standard": {
        "name": "StandardScaler (표준화 · Z-Score)",
        "principle": "각 값을 평균 0, 표준편차 1이 되도록 변환합니다: (x - 평균) / 표준편차.",
        "when": "분포가 종 모양(정규분포)에 가깝고 극단 이상치가 적을 때. 선형회귀(Ridge/LR)·신경망(MLP)의 기본 표준입니다.",
        "caution": "극단적인 이상치가 있으면 평균과 표준편차가 크게 끌려가 나머지 값들이 좁게 뭉칠 수 있습니다.",
    },
    "robust": {
        "name": "RobustScaler (이상치 강건 스케일링)",
        "principle": "평균 대신 중앙값(Q2)과 사분위범위(IQR = Q3 - Q1)를 사용합니다: (x - 중앙값) / IQR.",
        "when": "센서 튀는 값, 불량 극단치, CRIM처럼 이상치 비율이 높은(≥5%) 제조·품질 데이터에 가장 강력합니다.",
        "caution": "값의 75% 이상이 똑같아 IQR이 0인 열은 자동으로 표준편차 기반 안전 스케일로 보정됩니다.",
    },
    "minmax": {
        "name": "MinMaxScaler (0 ~ 1 정규화)",
        "principle": "최솟값을 0, 최댓값을 1로 선형 압축합니다: (x - 최소) / (최대 - 최소).",
        "when": "상·하한 경계가 뚜렷하고 이상치가 거의 없는 비율/센서 데이터, 신경망(MLP)·KNN 모델에 직관적입니다.",
        "caution": "단 1개의 극단치만 있어도 정상 구간 전체가 0 부근으로 지나치게 압축됩니다.",
    },
    "maxabs": {
        "name": "MaxAbsScaler (최대 절댓값 스케일링)",
        "principle": "각 열의 최대 절댓값으로 나누어 [-1, 1] 범위로 맞추되, 0 값은 그대로 0을 유지합니다.",
        "when": "0이 많이 포함된 희소(Sparse) 공정 데이터(예: 특정 옵션 미사용 시 0)에서 0의 의미를 보존하고 싶을 때.",
        "caution": "최댓값/최솟값 이상치에 민감할 수 있습니다.",
    },
    "yeo_johnson": {
        "name": "Yeo-Johnson (왜도 완화·정규화 멱변환)",
        "principle": "로그 변환을 음수와 0까지 일반화한 멱변환(Power Transform) 후 표준화해 치우친 분포를 종 모양으로 폅니다.",
        "when": "CRIM처럼 한쪽으로 강하게 치우친(|왜도| ≥ 2) 수치 열이 많고 선형/신경망 성능을 끌어올리고 싶을 때.",
        "caution": "비선형 변환이므로 변환된 숫자의 1단위 간격은 원본 단위와 다릅니다(본 앱의 예측·PDP는 원본 단위로 자동 복원 표시).",
    },
    "quantile": {
        "name": "QuantileTransformer (분위수 정규화)",
        "principle": "값의 순위(백분위)를 정규분포에 매핑해 극단 이상치와 다봉 분포를 강하게 완화합니다.",
        "when": "표본이 충분(≥300행)하면서 극단치와 비선형 분포가 심하게 섞여 있을 때.",
        "caution": "소표본에서는 학습 데이터 순위에 과적합될 수 있으며 값 간의 원래 거리 비율이 달라집니다.",
    },
    "none": {
        "name": "스케일링 안 함 (원본 값 유지)",
        "principle": "결측치 대치와 ±inf 정제만 수행하고 수치 단위를 그대로 유지합니다.",
        "when": "트리 계열(LightGBM·XGBoost·CatBoost·RandomForest) 단독으로 학습하거나 이미 전처리된 데이터를 올렸을 때.",
        "caution": "선형(Ridge/LR)·신경망(MLP)·KNN 모델이 함께 포함되면 단위 큰 변수가 지배해 정확도가 크게 떨어질 수 있습니다.",
    },
}

ENCODER_GUIDE_META: Dict[str, Dict[str, str]] = {
    "auto": {
        "name": "⭐ 카디널리티 맞춤 자동 추천 (Auto 적응형)",
        "principle": "범주 종류가 15개 이하인 열은 One-Hot, 16개 이상(예: 도시 92개)은 누수 차단 Target 인코딩을 자동 적용합니다.",
        "when": "소수 범주(설비호기)와 다수 범주(도시·Lot번호)가 섞여 있는 대부분의 실무 데이터(기본 추천).",
        "caution": "고범주 열의 정보 손실(_OTHER_ 뭉개짐)과 차원 폭발을 동시에 방지합니다.",
    },
    "onehot": {
        "name": "One-Hot 인코딩 (원-핫 더미화)",
        "principle": "각 범주를 0 또는 1의 독립된 열로 펼칩니다(예: A/B/C호기 → 3개 0/1 열). 최대 범주 초과분은 _OTHER_로 통합합니다.",
        "when": "범주 종류가 적은(2~15개) 순서 없는 명목 변수, 선형·신경망 모델에서 해석력을 높이고 싶을 때.",
        "caution": "TOWN(92개)처럼 종류가 많으면 열 수가 폭발하거나 상위 N개 외 범주가 _OTHER_로 합쳐져 정보가 손실됩니다.",
    },
    "target": {
        "name": "Target 인코딩 (Out-of-Fold 스무딩)",
        "principle": "각 범주가 가진 정답(Y)의 평균(분류는 클래스 확률)을 스무딩(m=10)해 1개 수치 열로 압축합니다.",
        "when": "도시명(92개), Lot번호, 자재코드처럼 종류가 매우 많은 고카디널리티 범주형 변수의 예측력을 극대화할 때.",
        "caution": "본 앱은 CV Fold 내부 Out-of-Fold 계산으로 자기 정답을 제외해 타깃 인코딩 특유의 과적합·데이터 누수를 차단합니다.",
    },
    "frequency": {
        "name": "Frequency 인코딩 (출현 빈도·비율)",
        "principle": "각 범주가 학습 데이터에서 차지하는 등장 비율(빈도/전체행수)로 치환해 1개 수치 열로 만듭니다.",
        "when": "종류가 많은 범주형에서 타깃 누수 위험 없이 '자주 등장하는 항목 vs 희귀 항목' 정보 자체가 중요할 때.",
        "caution": "등장 빈도가 비슷한 서로 다른 범주는 같은 숫자로 매핑되어 구분력이 줄어들 수 있습니다.",
    },
    "binary": {
        "name": "Binary 인코딩 (이진 비트 압축)",
        "principle": "범주 번호를 2진수 비트 열로 변환합니다(예: 92개 도시 → One-Hot 92열 대신 단 7열로 압축).",
        "when": "범주 종류가 수십~수천 개로 매우 많고, 타깃 인코딩의 과적합 위험 없이 차원을 크게 줄이고 싶을 때.",
        "caution": "개별 비트 열 자체는 직관적 해석이 어렵지만 트리·신경망 모두에서 빠르고 안정적으로 작동합니다.",
    },
    "ordinal": {
        "name": "Ordinal 인코딩 (정수 번호 매핑)",
        "principle": "범주를 빈도 순으로 0, 1, 2, ... 정수로 바꿉니다(처음 보는 값은 -1).",
        "when": "트리 계열 모델(LightGBM·XGBoost·CatBoost·RF) 중심이거나 순서가 있는 등급 변수(하/중/상)일 때.",
        "caution": "순서가 없는 명목 변수에 적용하면 선형·신경망 모델이 숫자 크기를 서열(0 < 1 < 2)로 오해할 수 있습니다.",
    },
}


def recommend_preprocessing_plan(
    df: pd.DataFrame,
    target_col: str,
    problem_type: str = "regression",
) -> Dict[str, Any]:
    """
    데이터의 수치형(이상치·왜도·0비율)과 범주형(카디널리티) 특성을 진단해
    최적의 Scaler / Encoder와 엔지니어용 한국어 추천 근거를 반환합니다.
    """
    if df is None or df.empty:
        return {
            "recommended_scaler": "standard",
            "scaler_reason": "데이터가 없어 기본 StandardScaler를 제안합니다.",
            "recommended_encoder": "onehot",
            "encoder_reason": "범주형 변수가 없으면 인코딩이 필요하지 않습니다.",
            "num_cols": [],
            "cat_cols": [],
            "high_card_cats": [],
            "skewed_cols": [],
            "outlier_cols": [],
            "sparse_cols": [],
        }

    feat_cols = [c for c in df.columns if c != target_col]
    num_cols: List[str] = []
    cat_cols: List[str] = []
    high_card_cats: List[Tuple[str, int]] = []
    skewed_cols: List[Tuple[str, float]] = []
    extreme_skew_cols: List[Tuple[str, float]] = []
    outlier_cols: List[Tuple[str, float]] = []
    sparse_cols: List[Tuple[str, float]] = []
    missing_num_cols: List[str] = []

    for c in feat_cols:
        s = df[c]
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            num_cols.append(c)
            if s.isna().any():
                missing_num_cols.append(c)
            arr = pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
            if len(arr) < 5:
                continue
            std_v = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
            if std_v > 1e-12:
                sk = float(pd.Series(arr).skew())
                if np.isfinite(sk):
                    if abs(sk) >= 2.0:
                        extreme_skew_cols.append((c, round(sk, 2)))
                    if abs(sk) >= 1.5:
                        skewed_cols.append((c, round(sk, 2)))
            q1, q3 = np.percentile(arr, [25, 75])
            iqr = float(q3 - q1)
            if iqr > 1e-12:
                out_pct = float(np.mean((arr < q1 - 1.5 * iqr) | (arr > q3 + 1.5 * iqr))) * 100.0
                if out_pct >= 5.0:
                    outlier_cols.append((c, round(out_pct, 1)))
            zero_pct = float(np.mean(arr == 0.0)) * 100.0
            if zero_pct >= 40.0:
                sparse_cols.append((c, round(zero_pct, 1)))
        else:
            cat_cols.append(c)
            u = int(s.nunique(dropna=True))
            if u > 15:
                high_card_cats.append((c, u))

    # 수치형 스케일러 추천 규칙
    n_num = max(1, len(num_cols))
    if len(extreme_skew_cols) >= 2 or (len(extreme_skew_cols) >= 1 and len(extreme_skew_cols) / n_num >= 0.25):
        rec_scaler = "yeo_johnson"
        ex_txt = ", ".join(f"{c}(왜도 {sk:+.1f})" for c, sk in extreme_skew_cols[:3])
        scaler_reason = (
            f"수치형 {len(num_cols)}개 중 {ex_txt} 등 강한 치우침(|왜도|≥2) 변수가 감지되었습니다. "
            "Yeo-Johnson 변환으로 분포를 정규형에 가깝게 펴주면 선형·신경망 모델의 안정성이 크게 향상됩니다."
        )
    elif outlier_cols or skewed_cols:
        rec_scaler = "robust"
        parts = []
        if outlier_cols:
            parts.append("이상치 다수: " + ", ".join(f"{c}({p:.1f}%)" for c, p in outlier_cols[:3]))
        if skewed_cols:
            parts.append("치우침: " + ", ".join(f"{c}({sk:+.1f})" for c, sk in skewed_cols[:2]))
        scaler_reason = (
            f"수치형 변수에서 {' / '.join(parts)} 특성이 감지되었습니다. "
            "평균 대신 중앙값·IQR을 쓰는 RobustScaler가 극단치 영향을 막아주어 가장 안전합니다."
        )
    elif len(sparse_cols) >= max(2, int(n_num * 0.4)):
        rec_scaler = "maxabs"
        sp_txt = ", ".join(f"{c}(0비율 {p:.0f}%)" for c, p in sparse_cols[:3])
        scaler_reason = f"{sp_txt} 등 0 비율이 높은 희소 변수가 많아 0의 위치를 보존하는 MaxAbsScaler를 추천합니다."
    else:
        rec_scaler = "standard"
        scaler_reason = (
            f"수치형 {len(num_cols)}개 변수의 이상치와 치우침이 크지 않아 "
            "가장 표준적이고 해석이 명확한 StandardScaler(평균 0·표준편차 1)를 추천합니다."
        )

    # 범주형 인코더 추천 규칙
    if not cat_cols:
        rec_encoder = "onehot"
        encoder_reason = "현재 선택된 학습 열에 문자/범주형 변수가 없어 범주형 인코딩은 건너뜁니다."
    elif high_card_cats:
        rec_encoder = "auto"
        hc_txt = ", ".join(f"{c}({u}종)" for c, u in high_card_cats[:3])
        encoder_reason = (
            f"{hc_txt}처럼 고유 범주가 16개 이상인 고카디널리티 변수가 있습니다. "
            "원-핫 인코딩은 차원 폭발이나 _OTHER_ 정보 손실이 생기므로, "
            "적응형 자동(≤15개 One-Hot / >15개 누수차단 Target 인코딩) 또는 Binary 인코딩을 추천합니다."
        )
    else:
        rec_encoder = "onehot"
        c_txt = ", ".join(f"{c}({df[c].nunique(dropna=True)}종)" for c in cat_cols[:3])
        encoder_reason = (
            f"범주형 변수({c_txt})의 고유 종류가 모두 15개 이하입니다. "
            "해석이 직관적이고 정보 손실이 없는 One-Hot 인코딩이 가장 적합합니다."
        )

    return {
        "recommended_scaler": rec_scaler,
        "scaler_reason": scaler_reason,
        "recommended_encoder": rec_encoder,
        "encoder_reason": encoder_reason,
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "high_card_cats": high_card_cats,
        "skewed_cols": skewed_cols,
        "outlier_cols": outlier_cols,
        "sparse_cols": sparse_cols,
        "missing_num_cols": missing_num_cols,
    }


def analyze_multicollinearity_vif(
    df: pd.DataFrame,
    target_col: str,
    threshold: float = 10.0,
) -> Dict[str, Any]:
    """
    독립 변수(수치형) 간 다중공선성(VIF)을 정밀 진단하고,
    반복적 VIF 제거(Iterative VIF Elimination)를 통해 제외를 검토해야 할 최소 중복 변수 목록을 가이드합니다.
    """
    empty: Dict[str, Any] = {
        "vif_df": pd.DataFrame(),
        "high_vif_cols": [],
        "warn_vif_cols": [],
        "recommended_drop_cols": [],
        "elimination_steps": [],
        "threshold": float(threshold),
        "max_vif": 1.0,
    }
    if df is None or df.empty:
        return empty

    num_cols = [
        c for c in df.columns
        if c != target_col
        and pd.api.types.is_numeric_dtype(df[c])
        and not pd.api.types.is_bool_dtype(df[c])
    ]
    if len(num_cols) < 2 or len(df) < 5:
        return empty

    work = df[num_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    work = work.fillna(work.median(numeric_only=True)).fillna(0.0)
    stds = work.std(ddof=1)
    valid_cols = [c for c in num_cols if float(stds.get(c, 0.0)) > 1e-12]
    if len(valid_cols) < 2:
        return empty

    work = work[valid_cols]
    vif_map = omt_stats.compute_vif(work)
    corr_mat = work.corr(numeric_only=True).fillna(0.0)

    thr = max(2.0, float(threshold or 10.0))
    rows = []
    high_cols: List[str] = []
    warn_cols: List[str] = []
    for c in valid_cols:
        raw_v = float(vif_map.get(c, 1.0))
        is_inf = math.isinf(raw_v) or raw_v > 999.9
        disp_v = 999.9 if is_inf else round(raw_v, 2)
        tol_v = 0.0 if is_inf else round(1.0 / max(1.0, raw_v), 3)

        # 가장 강하게 겹치는 짝 변수 탐색
        s_corr = corr_mat[c].drop(labels=[c], errors="ignore")
        if not s_corr.empty:
            partner = str(s_corr.abs().idxmax())
            partner_r = float(s_corr.loc[partner])
        else:
            partner, partner_r = "-", 0.0

        if raw_v >= thr:
            status = f"🔴 심각 (VIF ≥ {thr:g})"
            guide = "다른 변수와 중복 정보 큼 · 제외 검토"
            high_cols.append(c)
        elif raw_v >= 5.0:
            status = "🟡 주의 (5 ≤ VIF < 기준)"
            guide = "중간 중복성 · 선형모델 해석 시 주의"
            warn_cols.append(c)
        else:
            status = "🟢 양호 (VIF < 5)"
            guide = "독립성 양호 · 유지 권장"

        rows.append({
            "독립 변수": c,
            "VIF": disp_v,
            "허용도(1/VIF)": tol_v,
            "진단 상태": status,
            "가장 겹치는 짝 변수": partner,
            "짝 상관계수(r)": round(partner_r, 3),
            "엔지니어 가이드": guide,
            "_raw_vif": 1e9 if is_inf else raw_v,
        })

    vif_df = pd.DataFrame(rows).sort_values(by="_raw_vif", ascending=False).reset_index(drop=True)
    max_vif = float(vif_df["VIF"].iloc[0]) if not vif_df.empty else 1.0

    # 반복적 VIF 제거 시뮬레이션: VIF가 가장 높은 변수부터 1개씩 빼고 재계산해 불필요한 과다 제거 방지
    rec_drops: List[str] = []
    elim_steps: List[str] = []
    remaining = list(valid_cols)
    cur_map = dict(vif_map)
    step_no = 0
    while len(remaining) >= 2:
        ranked = sorted(
            [(c, 1e9 if math.isinf(float(cur_map.get(c, 1.0))) else float(cur_map.get(c, 1.0))) for c in remaining],
            key=lambda kv: kv[1],
            reverse=True,
        )
        top_c, top_v = ranked[0]
        if top_v < thr:
            break
        step_no += 1
        rec_drops.append(top_c)
        remaining.remove(top_c)
        if len(remaining) >= 2:
            cur_map = omt_stats.compute_vif(work[remaining])
            next_max = max(999.9 if math.isinf(float(cur_map.get(c, 1.0))) else float(cur_map.get(c, 1.0)) for c in remaining)
        else:
            next_max = 1.0
        v_txt = "∞" if top_v >= 1e8 else f"{top_v:.1f}"
        elim_steps.append(f"{step_no}단계: '{top_c}' (VIF {v_txt}) 제외 → 남은 최대 VIF {next_max:.1f}")
        if step_no >= len(valid_cols) - 1:
            break

    return {
        "vif_df": vif_df.drop(columns=["_raw_vif"]),
        "high_vif_cols": high_cols,
        "warn_vif_cols": warn_cols,
        "recommended_drop_cols": rec_drops,
        "elimination_steps": elim_steps,
        "threshold": thr,
        "max_vif": max_vif,
    }


# =====================================================================
# 3. 누수 없는 Fold 내부 전처리기 (TabularPreprocessor — 8종 Scaler · 6종 Encoder)
# =====================================================================
# 2-0. 0/1 문자형(·bool) 독립 변수 자동 감지 및 초반 숫자 변환 유틸리티
# =====================================================================
_BIN_ZERO_TOKENS = {"0", "0.0", "false"}
_BIN_ONE_TOKENS = {"1", "1.0", "true"}


def detect_binary_numeric_string_cols(
    df: pd.DataFrame,
    target_col: Optional[str] = None,
) -> List[str]:
    """
    독립 변수 중 범주형(object/string/category) 또는 bool 타입이면서
    실제 비결측 값이 0/1(또는 0.0/1.0, True/False) 형태인 열을 자동 감지합니다.
    """
    if df is None or df.empty:
        return []
    found: List[str] = []
    for c in df.columns:
        if target_col and c == target_col:
            continue
        s = df[c]
        if pd.api.types.is_bool_dtype(s):
            if s.dropna().nunique() >= 1:
                found.append(str(c))
            continue
        if pd.api.types.is_numeric_dtype(s):
            continue
        non_null = s.dropna()
        if non_null.empty:
            continue
        tokens = set(non_null.astype(str).str.strip().str.lower().unique().tolist())
        # 순수 0/1 숫자 문자열("0", "1", "0.0", "1.0")인 경우만 자동 감지
        if tokens and tokens.issubset({"0", "1", "0.0", "1.0"}):
            found.append(str(c))
    return found


def coerce_binary_cols_to_numeric(
    df: pd.DataFrame,
    cols: Optional[List[str]],
) -> pd.DataFrame:
    """
    지정된 0/1 문자형(·bool) 열을 전처리 초반에 수치형(float 0.0/1.0, 결측은 NaN)으로 안전 변환합니다.
    학습(Train)과 예측(외부 Test) 양쪽 파이프라인에 동일하게 적용되어 일관성을 보장합니다.
    """
    if df is None or df.empty or not cols:
        return df
    target_cols = [c for c in cols if c in df.columns]
    if not target_cols:
        return df
    out = df.copy()
    for c in target_cols:
        s = out[c]
        if pd.api.types.is_bool_dtype(s):
            out[c] = s.astype(float)
            continue
        if pd.api.types.is_numeric_dtype(s):
            out[c] = pd.to_numeric(s, errors="coerce").astype(float)
            continue
        s_norm = s.where(s.notna(), np.nan)
        mapped = pd.Series(np.nan, index=s.index, dtype=float)
        non_na = s_norm.notna()
        if non_na.any():
            tok = s_norm.loc[non_na].astype(str).str.strip().str.lower()
            is_z = tok.isin(_BIN_ZERO_TOKENS)
            is_o = tok.isin(_BIN_ONE_TOKENS)
            mapped.loc[non_na] = np.where(is_o, 1.0, np.where(is_z, 0.0, np.nan))
            other_mask = non_na.copy()
            other_mask.loc[non_na] = ~(is_z | is_o)
            if other_mask.any():
                mapped.loc[other_mask] = pd.to_numeric(s_norm.loc[other_mask], errors="coerce")
        out[c] = mapped
    return out


# =====================================================================
class TabularPreprocessor:
    """
    수치형(결측 대치 + 선택적 결측 플래그 + 8종 Scaler) 및
    범주형(6종 Encoder: 적응형 Auto / One-Hot / OOF Target / Frequency / Binary / Ordinal)을 지원하는
    누수 차단 전처리기.
    - 반드시 각 CV Fold의 학습(tr_idx) 데이터에서만 fit()/fit_transform()하여 Data Leakage를 원천 차단합니다.
    """

    def __init__(
        self,
        max_categories: int = 32,
        numeric_scaler: str = "standard",
        numeric_imputer: str = "median",
        add_missing_indicator: bool = False,
        categorical_encoder: str = "onehot",
        problem_type: str = "regression",
        n_classes: int = 1,
        target_smoothing: float = 10.0,
        random_seed: int = 42,
        binary_str_to_num_cols: Optional[List[str]] = None,
        skip_binary_scaling: bool = False,
    ):
        self.max_categories = max(4, int(max_categories or 32))
        self.numeric_scaler = str(numeric_scaler or "standard").lower().strip()
        self.numeric_imputer = "mean" if str(numeric_imputer or "median").lower().strip() == "mean" else "median"
        self.add_missing_indicator = bool(add_missing_indicator)
        self.categorical_encoder = str(categorical_encoder or "onehot").lower().strip()
        self.problem_type = str(problem_type or "regression").lower().strip()
        self.n_classes = max(1, int(n_classes or 1))
        self.target_smoothing = max(1.0, float(target_smoothing or 10.0))
        self.random_seed = int(random_seed or 42)
        self.binary_str_to_num_cols: List[str] = list(binary_str_to_num_cols or [])
        self.skip_binary_scaling: bool = bool(skip_binary_scaling)

        self.num_cols: List[str] = []
        self.cat_cols: List[str] = []
        self.missing_ind_cols: List[str] = []
        self.unscaled_binary_cols_: List[str] = []
        self._scaled_num_indices_: Optional[List[int]] = None
        self.num_fill_values: Dict[str, float] = {}
        self.num_medians: Dict[str, float] = {}
        self.num_means: Dict[str, float] = {}
        self.num_stds: Dict[str, float] = {}
        self.num_iqrs: Dict[str, float] = {}
        self.num_mins: Dict[str, float] = {}
        self.num_ranges: Dict[str, float] = {}
        self.num_maxabs: Dict[str, float] = {}
        self._num_transformer: Any = None

        self.effective_scaler_: str = self.numeric_scaler
        self.cat_strategy_: Dict[str, str] = {}
        self.cat_categories: Dict[str, List[str]] = {}
        self.cat_freq_maps_: Dict[str, Dict[str, float]] = {}
        self.cat_ord_maps_: Dict[str, Dict[str, int]] = {}
        self.cat_bin_maps_: Dict[str, Tuple[Dict[str, int], int]] = {}
        self.cat_target_maps_: Dict[str, Dict[str, Any]] = {}
        self.cat_target_prior_: Any = 0.0
        self.cat_embed_vocabs_: Dict[str, Dict[str, int]] = {}
        self.cat_embed_cards_: Dict[str, int] = {}
        self.feature_names_out_: List[str] = []
        self.output_dim: int = 0

    def __setstate__(self, state: Dict[str, Any]) -> None:
        """
        구버전(전처리 확장 이전)에 저장된 artifact.pkl 호환 복원.
        속성이 누락된 구버전 객체는 당시 동작(중앙값 대치 + 표준화 + 원-핫)을 그대로 재현하도록 기본값을 채웁니다.
        """
        self.__dict__.update(state)
        d = self.__dict__
        d.setdefault("numeric_scaler", "standard")
        d.setdefault("numeric_imputer", "median")
        d.setdefault("add_missing_indicator", False)
        d.setdefault("categorical_encoder", "onehot")
        d.setdefault("problem_type", "regression")
        d.setdefault("n_classes", 1)
        d.setdefault("target_smoothing", 10.0)
        d.setdefault("random_seed", 42)
        d.setdefault("missing_ind_cols", [])
        d.setdefault("num_fill_values", dict(d.get("num_medians", {})))
        for key in ("num_iqrs", "num_mins", "num_ranges", "num_maxabs"):
            d.setdefault(key, {})
        d.setdefault("_num_transformer", None)
        d.setdefault("effective_scaler_", "standard")
        d.setdefault("cat_strategy_", {c: "onehot" for c in d.get("cat_cols", [])})
        for key in ("cat_freq_maps_", "cat_ord_maps_", "cat_bin_maps_", "cat_target_maps_", "cat_embed_vocabs_", "cat_embed_cards_"):
            d.setdefault(key, {})
        d.setdefault("cat_target_prior_", 0.0)
        d.setdefault("feature_names_out_", [])
        d.setdefault("binary_str_to_num_cols", [])
        d.setdefault("skip_binary_scaling", False)
        d.setdefault("unscaled_binary_cols_", [])
        d.setdefault("_scaled_num_indices_", None)

    def _resolve_auto_scaler(self, df_num: pd.DataFrame) -> str:
        """Train 수치 데이터 특성으로 auto 스케일러를 자동 결정합니다."""
        if df_num.empty or df_num.shape[1] == 0:
            return "standard"
        extreme_skew, skew_or_out, sparse = 0, 0, 0
        n_cols = df_num.shape[1]
        for c in df_num.columns:
            arr = df_num[c].to_numpy(dtype=float)
            if len(arr) < 5:
                continue
            std_v = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
            sk = float(pd.Series(arr).skew()) if std_v > 1e-12 else 0.0
            if not np.isfinite(sk):
                sk = 0.0
            q1, q3 = np.percentile(arr, [25, 75])
            iqr = float(q3 - q1)
            out_pct = float(np.mean((arr < q1 - 1.5 * iqr) | (arr > q3 + 1.5 * iqr))) * 100.0 if iqr > 1e-12 else 0.0
            zero_pct = float(np.mean(arr == 0.0)) * 100.0
            if abs(sk) >= 2.0:
                extreme_skew += 1
            if abs(sk) >= 1.5 or out_pct >= 5.0:
                skew_or_out += 1
            if zero_pct >= 40.0:
                sparse += 1
        if extreme_skew >= 2 or (extreme_skew >= 1 and extreme_skew / n_cols >= 0.25):
            return "yeo_johnson"
        if skew_or_out >= 1:
            return "robust"
        if sparse >= max(2, int(n_cols * 0.4)):
            return "maxabs"
        return "standard"

    def _compute_target_encoding_map(self, s_str: np.ndarray, y_arr: np.ndarray) -> Tuple[Dict[str, Any], Any]:
        """단일 범주형 열의 Empirical Bayes 스무딩 타깃 인코딩 맵을 계산합니다."""
        m = self.target_smoothing
        if self.problem_type == "multiclass" and self.n_classes > 2:
            y_int = np.asarray(y_arr, dtype=int)
            priors = np.array([float(np.mean(y_int == k)) for k in range(self.n_classes)], dtype=float)
            tmap: Dict[str, Any] = {}
            df_tmp = pd.DataFrame({"c": s_str, "y": y_int})
            for cat_v, grp in df_tmp.groupby("c", sort=False):
                cnt = float(len(grp))
                gv = grp["y"].to_numpy(dtype=int)
                probs = [(float(np.sum(gv == k)) + m * priors[k]) / (cnt + m) for k in range(self.n_classes)]
                tmap[str(cat_v)] = probs
            return tmap, priors.tolist()

        y_f = np.asarray(y_arr, dtype=float)
        prior = float(np.mean(y_f)) if len(y_f) > 0 else 0.0
        if not np.isfinite(prior):
            prior = 0.0
        tmap = {}
        df_tmp = pd.DataFrame({"c": s_str, "y": y_f})
        for cat_v, grp in df_tmp.groupby("c", sort=False):
            cnt = float(len(grp))
            s_y = float(grp["y"].sum())
            tmap[str(cat_v)] = (s_y + m * prior) / (cnt + m)
        return tmap, prior

    def _encode_target_array(self, s_str: np.ndarray, tmap: Dict[str, Any], prior: Any) -> np.ndarray:
        """타깃 인코딩 맵을 배열에 적용합니다."""
        n = len(s_str)
        if self.problem_type == "multiclass" and self.n_classes > 2:
            mat = np.zeros((n, self.n_classes), dtype=float)
            pr = np.asarray(prior, dtype=float)
            for i, v in enumerate(s_str):
                mat[i, :] = tmap.get(str(v), pr)
            return mat
        out = np.array([float(tmap.get(str(v), prior)) for v in s_str], dtype=float)
        return out.reshape(-1, 1)

    def _fit_core(self, df: pd.DataFrame, feature_cols: List[str], y: Optional[np.ndarray] = None) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
        work = df.loc[:, ~df.columns.duplicated()]
        bin_cols_cfg = getattr(self, "binary_str_to_num_cols", []) or []
        if bin_cols_cfg:
            work = coerce_binary_cols_to_numeric(work, bin_cols_cfg)
        self.num_cols, self.cat_cols, self.missing_ind_cols = [], [], []
        self.unscaled_binary_cols_ = []
        self._scaled_num_indices_ = None
        self.num_fill_values, self.num_medians, self.num_means, self.num_stds = {}, {}, {}, {}
        self.num_iqrs, self.num_mins, self.num_ranges, self.num_maxabs = {}, {}, {}, {}
        self._num_transformer = None
        self.cat_strategy_, self.cat_categories = {}, {}
        self.cat_freq_maps_, self.cat_ord_maps_, self.cat_bin_maps_, self.cat_target_maps_ = {}, {}, {}, {}
        self.cat_embed_vocabs_, self.cat_embed_cards_ = {}, {}
        self.feature_names_out_ = []

        filled_num_dict: Dict[str, np.ndarray] = {}
        cat_str_dict: Dict[str, np.ndarray] = {}
        num_names_out: List[str] = []
        cat_names_out: List[str] = []
        y_arr = np.asarray(y) if y is not None and len(y) == len(work) else None

        for c in feature_cols:
            if c not in work.columns:
                continue
            s = work[c]
            if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
                self.num_cols.append(c)
                vals = pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan)
                if self.add_missing_indicator and vals.isna().any():
                    self.missing_ind_cols.append(c)
                med = float(vals.median()) if vals.notna().any() else 0.0
                mean_raw = float(vals.mean()) if vals.notna().any() else 0.0
                fill_v = mean_raw if self.numeric_imputer == "mean" else med
                if not np.isfinite(fill_v):
                    fill_v = 0.0
                if not np.isfinite(med):
                    med = 0.0
                filled = vals.fillna(fill_v).to_numpy(dtype=float)
                filled_num_dict[c] = filled

                mean_v = float(np.mean(filled))
                std_v = float(np.std(filled))
                q1_v, q3_v = [float(x) for x in np.percentile(filled, [25, 75])]
                iqr_v = q3_v - q1_v
                min_v, max_v = float(np.min(filled)), float(np.max(filled))
                maxabs_v = float(np.max(np.abs(filled))) if len(filled) > 0 else 1.0

                self.num_fill_values[c] = fill_v
                self.num_medians[c] = med
                self.num_means[c] = mean_v
                self.num_stds[c] = std_v if std_v > 1e-12 else 1.0
                # IQR=0(스파스/이진 열)일 때 std로 안전 폴백해 나눗셈 폭발 차단
                self.num_iqrs[c] = iqr_v if iqr_v > 1e-12 else (std_v if std_v > 1e-12 else 1.0)
                self.num_mins[c] = min_v
                self.num_ranges[c] = (max_v - min_v) if (max_v - min_v) > 1e-12 else 1.0
                self.num_maxabs[c] = maxabs_v if maxabs_v > 1e-12 else 1.0
                # 0/1 이진 수치 변수를 스케일링에서 제외하는 옵션 활성화 시 대상 기록
                if getattr(self, "skip_binary_scaling", False):
                    uniq_non_na = set(np.unique(vals.dropna().to_numpy(dtype=float)).tolist())
                    if uniq_non_na and uniq_non_na.issubset({0.0, 1.0}):
                        self.unscaled_binary_cols_.append(c)
                num_names_out.append(str(c))
            else:
                self.cat_cols.append(c)
                s_str = s.where(s.notna(), "_MISSING_").astype(str)
                s_arr = s_str.to_numpy()
                cat_str_dict[c] = s_arr
                vc = s_str.value_counts()
                n_uniq = len(vc)
                # 신경망 범주형 임베딩용 어휘 사전 (0=<UNK>/결측, 1..K=학습 범주)
                vocab_cats = [str(k) for k in vc.index.tolist() if str(k) != "_MISSING_"]
                self.cat_embed_vocabs_[c] = {k: i + 1 for i, k in enumerate(vocab_cats)}
                self.cat_embed_cards_[c] = len(vocab_cats) + 1

                # 인코딩 전략 결정
                strat = self.categorical_encoder
                if strat == "auto":
                    strat = "onehot" if n_uniq <= 15 else ("target" if y_arr is not None else "frequency")
                elif strat == "target" and y_arr is None:
                    strat = "frequency"
                self.cat_strategy_[c] = strat

                if strat == "onehot":
                    top_cats = vc.head(self.max_categories).index.tolist()
                    if "_OTHER_" not in top_cats:
                        top_cats.append("_OTHER_")
                    self.cat_categories[c] = top_cats
                    for cv in top_cats:
                        cat_names_out.append(f"{c}={cv}")
                elif strat == "target":
                    tmap, prior = self._compute_target_encoding_map(s_arr, y_arr)
                    self.cat_target_maps_[c] = tmap
                    self.cat_target_prior_ = prior
                    if self.problem_type == "multiclass" and self.n_classes > 2:
                        for k in range(self.n_classes):
                            cat_names_out.append(f"{c}_target_c{k}")
                    else:
                        cat_names_out.append(f"{c}_target")
                elif strat == "frequency":
                    tot_n = float(max(1, len(s_arr)))
                    self.cat_freq_maps_[c] = {str(k): float(v) / tot_n for k, v in vc.items()}
                    cat_names_out.append(f"{c}_freq")
                elif strat == "binary":
                    cats_ord = vc.index.tolist()
                    n_bits = max(1, int(math.ceil(math.log2(len(cats_ord) + 2))))
                    bmap = {str(k): i + 1 for i, k in enumerate(cats_ord)}
                    self.cat_bin_maps_[c] = (bmap, n_bits)
                    for b in range(n_bits):
                        cat_names_out.append(f"{c}_bit{b}")
                else:  # ordinal
                    cats_ord = vc.index.tolist()
                    self.cat_ord_maps_[c] = {str(k): i for i, k in enumerate(cats_ord)}
                    cat_names_out.append(f"{c}_ord")

        # 실제 transform() 행렬 결합 순서([수치형 전체 → 범주형 전체 → 결측 플래그])와 100% 일치시킴
        self.feature_names_out_ = num_names_out + cat_names_out + [f"{c}_is_missing" for c in self.missing_ind_cols]

        # 수치형 스케일러 확정 및 비선형 변환기(Yeo-Johnson / Quantile) 학습
        df_num_filled = pd.DataFrame(filled_num_dict) if filled_num_dict else pd.DataFrame()
        unscaled_set = set(self.unscaled_binary_cols_)
        scale_num_cols = [c for c in self.num_cols if c not in unscaled_set]
        self._scaled_num_indices_ = [j for j, c in enumerate(self.num_cols) if c not in unscaled_set]
        df_num_for_auto = df_num_filled[scale_num_cols] if scale_num_cols else df_num_filled
        eff_scaler = self._resolve_auto_scaler(df_num_for_auto) if self.numeric_scaler == "auto" else self.numeric_scaler
        self.effective_scaler_ = eff_scaler

        if not df_num_filled.empty and scale_num_cols and eff_scaler in ("yeo_johnson", "quantile"):
            X_num = df_num_filled[scale_num_cols].to_numpy(dtype=float)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    if eff_scaler == "yeo_johnson":
                        pt = PowerTransformer(method="yeo-johnson", standardize=True)
                        pt.fit(X_num)
                        self._num_transformer = pt
                    else:
                        n_q = max(5, min(200, len(X_num)))
                        qt = QuantileTransformer(n_quantiles=n_q, output_distribution="normal", random_state=self.random_seed)
                        qt.fit(X_num)
                        self._num_transformer = qt
                except Exception:
                    # 극단 분포로 멱/분위수 변환 실패 시 RobustScaler로 안전 폴백
                    self.effective_scaler_ = "robust"
                    self._num_transformer = None

        self.output_dim = max(1, len(self.feature_names_out_))
        return df_num_filled, cat_str_dict

    def fit(self, df: pd.DataFrame, feature_cols: List[str], y: Optional[np.ndarray] = None) -> "TabularPreprocessor":
        self._fit_core(df, feature_cols, y=y)
        return self

    def _transform_numeric_block(self, work: pd.DataFrame) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        n = len(work)
        if not self.num_cols:
            return None, None

        raw_mat = np.zeros((n, len(self.num_cols)), dtype=float)
        miss_blocks: List[np.ndarray] = []
        miss_set = set(self.missing_ind_cols)

        for j, c in enumerate(self.num_cols):
            fill_v = self.num_fill_values.get(c, self.num_medians.get(c, 0.0))
            if c in work.columns:
                vals = pd.to_numeric(work[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
                if c in miss_set:
                    miss_blocks.append(vals.isna().to_numpy(dtype=float).reshape(-1, 1))
                arr = vals.fillna(fill_v).to_numpy(dtype=float)
            else:
                if c in miss_set:
                    miss_blocks.append(np.ones((n, 1), dtype=float))
                arr = np.full(n, fill_v, dtype=float)
            raw_mat[:, j] = arr

        eff = self.effective_scaler_
        unscaled_set = set(getattr(self, "unscaled_binary_cols_", []) or [])
        if eff == "none":
            scaled_mat = raw_mat
        elif eff in ("yeo_johnson", "quantile") and self._num_transformer is not None:
            scale_idx = getattr(self, "_scaled_num_indices_", None)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    if scale_idx is None:
                        scaled_mat = self._num_transformer.transform(raw_mat)
                    elif len(scale_idx) > 0:
                        scaled_mat = raw_mat.copy()
                        scaled_mat[:, scale_idx] = self._num_transformer.transform(raw_mat[:, scale_idx])
                    else:
                        scaled_mat = raw_mat.copy()
                except Exception:
                    scaled_mat = raw_mat
        else:
            scaled_mat = np.zeros_like(raw_mat)
            for j, c in enumerate(self.num_cols):
                col_arr = raw_mat[:, j]
                if c in unscaled_set:
                    scaled_mat[:, j] = col_arr
                elif eff == "robust":
                    scaled_mat[:, j] = (col_arr - self.num_medians[c]) / self.num_iqrs[c]
                elif eff == "minmax":
                    scaled_mat[:, j] = (col_arr - self.num_mins[c]) / self.num_ranges[c]
                elif eff == "maxabs":
                    scaled_mat[:, j] = col_arr / self.num_maxabs[c]
                else:  # standard
                    scaled_mat[:, j] = (col_arr - self.num_means[c]) / self.num_stds[c]

        scaled_mat = np.nan_to_num(scaled_mat, nan=0.0, posinf=0.0, neginf=0.0)
        miss_mat = np.hstack(miss_blocks) if miss_blocks else None
        return scaled_mat, miss_mat

    def _transform_single_cat(self, c: str, s_str: np.ndarray, target_override: Optional[np.ndarray] = None) -> np.ndarray:
        n = len(s_str)
        strat = self.cat_strategy_.get(c, "onehot")
        if strat == "onehot":
            cats = self.cat_categories[c]
            known = set(cats) - {"_OTHER_"}
            mat = np.zeros((n, len(cats)), dtype=float)
            cat_to_idx = {cat_val: i for i, cat_val in enumerate(cats)}
            other_idx = cat_to_idx.get("_OTHER_", len(cats) - 1)
            for row_i, v in enumerate(s_str):
                mat[row_i, cat_to_idx[v] if v in known else other_idx] = 1.0
            return mat
        if strat == "target":
            if target_override is not None:
                return target_override
            return self._encode_target_array(s_str, self.cat_target_maps_[c], self.cat_target_prior_)
        if strat == "frequency":
            fmap = self.cat_freq_maps_[c]
            return np.array([fmap.get(str(v), 0.0) for v in s_str], dtype=float).reshape(-1, 1)
        if strat == "binary":
            bmap, n_bits = self.cat_bin_maps_[c]
            mat = np.zeros((n, n_bits), dtype=float)
            for row_i, v in enumerate(s_str):
                code = bmap.get(str(v), 0)
                for b in range(n_bits):
                    mat[row_i, b] = float((code >> b) & 1)
            return mat
        # ordinal
        omap = self.cat_ord_maps_[c]
        return np.array([float(omap.get(str(v), -1)) for v in s_str], dtype=float).reshape(-1, 1)

    def fit_transform(self, df: pd.DataFrame, feature_cols: List[str], y: Optional[np.ndarray] = None) -> np.ndarray:
        """
        학습 데이터 변환용 메서드.
        Target 인코딩이 활성화된 범주 열에는 내부 Out-of-Fold 스무딩을 적용해 과적합·데이터 누수를 차단합니다.
        """
        _, cat_str_dict = self._fit_core(df, feature_cols, y=y)
        work = df.loc[:, ~df.columns.duplicated()]
        bin_cols_cfg = getattr(self, "binary_str_to_num_cols", []) or []
        if bin_cols_cfg:
            work = coerce_binary_cols_to_numeric(work, bin_cols_cfg)
        n = len(work)
        blocks: List[np.ndarray] = []

        num_mat, miss_mat = self._transform_numeric_block(work)
        if num_mat is not None:
            blocks.append(num_mat)

        y_arr = np.asarray(y) if y is not None and len(y) == n else None
        # 내부 Out-of-Fold 분할 (Target 인코딩 누수 방지)
        has_target_cat = any(self.cat_strategy_.get(c) == "target" for c in self.cat_cols)
        oof_splits: List[Tuple[np.ndarray, np.ndarray]] = []
        if has_target_cat and y_arr is not None and n >= 10:
            n_sp = min(5, max(2, n // 5))
            if self.problem_type != "regression":
                _, cnts = np.unique(y_arr.astype(int), return_counts=True)
                n_sp = min(n_sp, int(np.min(cnts)))
            if n_sp >= 2:
                splitter = (
                    StratifiedKFold(n_splits=n_sp, shuffle=True, random_state=self.random_seed)
                    if self.problem_type != "regression"
                    else KFold(n_splits=n_sp, shuffle=True, random_state=self.random_seed)
                )
                oof_splits = list(splitter.split(np.zeros(n), y_arr))

        for c in self.cat_cols:
            s_arr = cat_str_dict[c]
            target_oof = None
            if self.cat_strategy_.get(c) == "target" and y_arr is not None and oof_splits:
                out_cols = self.n_classes if (self.problem_type == "multiclass" and self.n_classes > 2) else 1
                target_oof = np.zeros((n, out_cols), dtype=float)
                for tr_i, va_i in oof_splits:
                    f_map, f_prior = self._compute_target_encoding_map(s_arr[tr_i], y_arr[tr_i])
                    target_oof[va_i] = self._encode_target_array(s_arr[va_i], f_map, f_prior)
            blocks.append(self._transform_single_cat(c, s_arr, target_override=target_oof))

        if miss_mat is not None:
            blocks.append(miss_mat)

        if not blocks:
            return np.zeros((n, 1), dtype=float)
        return np.hstack(blocks)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        work = df.loc[:, ~df.columns.duplicated()]
        bin_cols_cfg = getattr(self, "binary_str_to_num_cols", []) or []
        if bin_cols_cfg:
            work = coerce_binary_cols_to_numeric(work, bin_cols_cfg)
        n = len(work)
        blocks: List[np.ndarray] = []

        num_mat, miss_mat = self._transform_numeric_block(work)
        if num_mat is not None:
            blocks.append(num_mat)

        for c in self.cat_cols:
            if c in work.columns:
                s_col = work[c]
                s_str = s_col.where(s_col.notna(), "_MISSING_").astype(str).to_numpy()
            else:
                s_str = np.full(n, "_MISSING_", dtype=object)
            blocks.append(self._transform_single_cat(c, s_str))

        if miss_mat is not None:
            blocks.append(miss_mat)

        if not blocks:
            return np.zeros((n, 1), dtype=float)
        return np.hstack(blocks)

    def _transform_nn_blocks(self, work: pd.DataFrame) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """신경망(범주형 임베딩)용 (X_num, X_cat) 분리 행렬을 반환합니다."""
        n = len(work)
        num_mat, miss_mat = self._transform_numeric_block(work)
        # 사용자가 스케일링 'none'을 고른 경우에도 신경망 발산 방지를 위해 표준화 보정 적용
        if num_mat is not None and self.effective_scaler_ == "none":
            scaled_nn = np.zeros_like(num_mat)
            for j, c in enumerate(self.num_cols):
                scaled_nn[:, j] = (num_mat[:, j] - self.num_means[c]) / self.num_stds[c]
            num_mat = np.nan_to_num(scaled_nn, nan=0.0, posinf=0.0, neginf=0.0)

        num_parts = []
        if num_mat is not None:
            num_parts.append(num_mat)
        if miss_mat is not None:
            num_parts.append(miss_mat)
        X_num = np.hstack(num_parts) if num_parts else np.zeros((n, 0), dtype=float)

        if not self.cat_cols:
            return X_num, None
        X_cat = np.zeros((n, len(self.cat_cols)), dtype=np.int64)
        for j, c in enumerate(self.cat_cols):
            vocab = self.cat_embed_vocabs_.get(c, {})
            if c in work.columns:
                s_col = work[c]
                s_str = s_col.where(s_col.notna(), "_MISSING_").astype(str).to_numpy()
            else:
                s_str = np.full(n, "_MISSING_", dtype=object)
            X_cat[:, j] = np.array([vocab.get(str(v), 0) for v in s_str], dtype=np.int64)
        return X_num, X_cat

    def fit_transform_nn(
        self,
        df: pd.DataFrame,
        feature_cols: List[str],
        y: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray], List[int]]:
        """신경망 학습용 fit + (X_num, X_cat, cat_cardinalities) 변환."""
        self._fit_core(df, feature_cols, y=y)
        work = df.loc[:, ~df.columns.duplicated()]
        bin_cols_cfg = getattr(self, "binary_str_to_num_cols", []) or []
        if bin_cols_cfg:
            work = coerce_binary_cols_to_numeric(work, bin_cols_cfg)
        X_num, X_cat = self._transform_nn_blocks(work)
        cards = [int(self.cat_embed_cards_.get(c, 2)) for c in self.cat_cols]
        return X_num, X_cat, cards

    def transform_nn(self, df: pd.DataFrame) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """신경망 추론용 (X_num, X_cat) 변환."""
        work = df.loc[:, ~df.columns.duplicated()]
        bin_cols_cfg = getattr(self, "binary_str_to_num_cols", []) or []
        if bin_cols_cfg:
            work = coerce_binary_cols_to_numeric(work, bin_cols_cfg)
        return self._transform_nn_blocks(work)

    def get_summary(self) -> Dict[str, Any]:
        """적용된 전처리 파이프라인 요약(리포트·UI·AI 자문용)을 반환합니다."""
        used_cat_strats = sorted(set(self.cat_strategy_.values()))
        cat_desc = ", ".join(used_cat_strats) if used_cat_strats else "없음(범주형 없음)"
        return {
            "numeric_scaler_requested": self.numeric_scaler,
            "numeric_scaler_resolved": self.effective_scaler_,
            "numeric_imputer": self.numeric_imputer,
            "add_missing_indicator": self.add_missing_indicator,
            "missing_indicator_count": len(self.missing_ind_cols),
            "binary_str_to_num_cols": list(getattr(self, "binary_str_to_num_cols", []) or []),
            "skip_binary_scaling": bool(getattr(self, "skip_binary_scaling", False)),
            "unscaled_binary_cols": list(getattr(self, "unscaled_binary_cols_", []) or []),
            "categorical_encoder_requested": self.categorical_encoder,
            "categorical_encoder_resolved": cat_desc,
            "categorical_strategy_by_col": dict(self.cat_strategy_),
            "max_onehot_categories": self.max_categories,
            "n_num_cols": len(self.num_cols),
            "n_cat_cols": len(self.cat_cols),
            "output_dim": int(self.output_dim),
        }


# =====================================================================
# 2-1. 전처리 전/후 Head 비교 및 회귀 사전 탐색 (LinearRegression) 분석기
# =====================================================================
def build_preprocessing_head_comparison(
    train_df: pd.DataFrame,
    feature_cols: List[str],
    y_train: Optional[np.ndarray],
    preprocess_cfg: Dict[str, Any],
    problem_type: str = "regression",
    n_classes: int = 1,
    n_rows: int = 5,
) -> Dict[str, Any]:
    """
    Train Data 상위 n_rows행에 대해 전처리 적용 전/후 DataFrame을 생성해 비교합니다.
    (0/1 문자형 숫자 변환 → 선택적 파생변수(FE) → 결측 대치·스케일링·범주 인코딩)
    """
    if train_df is None or train_df.empty or not feature_cols:
        return {"before_df": pd.DataFrame(), "after_df": pd.DataFrame(), "summary": {}}

    k = max(1, min(int(n_rows or 5), len(train_df)))
    use_cols = [c for c in feature_cols if c in train_df.columns]
    before_df = train_df[use_cols].head(k).reset_index(drop=True).copy()
    before_missing = int(train_df[use_cols].isna().sum().sum())

    bin_cols = list(preprocess_cfg.get("binary_str_to_num_cols") or [])
    fe_specs = list(preprocess_cfg.get("engineered_features") or [])

    work = coerce_binary_cols_to_numeric(train_df, bin_cols) if bin_cols else train_df
    fe_added: List[str] = []
    if fe_specs:
        fe = FeatureEngineeringTransformer(fe_specs)
        work = fe.fit_transform(work)
        fe_added = [c for c in fe.output_cols_ if c not in use_cols]
    ext_cols = use_cols + fe_added

    prep = TabularPreprocessor(
        max_categories=int(preprocess_cfg.get("max_categories", 32) or 32),
        numeric_scaler=str(preprocess_cfg.get("numeric_scaler", "auto")),
        numeric_imputer=str(preprocess_cfg.get("numeric_imputer", "median")),
        add_missing_indicator=bool(preprocess_cfg.get("add_missing_indicator", False)),
        categorical_encoder=str(preprocess_cfg.get("categorical_encoder", "auto")),
        problem_type=problem_type,
        n_classes=n_classes,
        random_seed=int(preprocess_cfg.get("random_seed", 42) or 42),
        binary_str_to_num_cols=bin_cols,
        skip_binary_scaling=bool(preprocess_cfg.get("skip_binary_scaling", False)),
    )
    X_tr = prep.fit_transform(work, ext_cols, y=y_train)
    out_names = list(prep.feature_names_out_) if len(prep.feature_names_out_) == X_tr.shape[1] else [f"f_{i}" for i in range(X_tr.shape[1])]
    after_df = pd.DataFrame(np.round(X_tr[:k], 4), columns=out_names)
    after_missing = int(np.isnan(X_tr).sum())

    return {
        "before_df": before_df,
        "after_df": after_df,
        "summary": {
            **prep.get_summary(),
            "before_cols": len(use_cols),
            "after_cols": int(X_tr.shape[1]),
            "before_missing": before_missing,
            "after_missing": after_missing,
            "added_fe_cols": fe_added,
            "n_preview_rows": k,
        },
    }


def run_pre_training_linear_regression(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_col: str,
    feature_cols: List[str],
    preprocess_cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """
    회귀 모델 본격 학습 전 sklearn LinearRegression으로 기준선 성능과
    각 독립 변수의 회귀 계수(coef), 표준화 계수(std_coef), OLS 통계적 유의성(t/p-value)을 산출합니다.
    - 반드시 Train Data에서만 전처리·파생변수·LinearRegression을 fit()하여 누수를 0%로 차단합니다.
    - One-Hot 인코딩 열은 더미 변수 함정(완전 다중공선성) 방지를 위해 참조 범주 1개를 제외하고 적합합니다.
    """
    if train_df is None or train_df.empty or target_col not in train_df.columns:
        raise ValueError("사전 회귀 분석을 수행할 학습 데이터가 부족합니다.")

    y_tr_ser = pd.to_numeric(train_df[target_col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    tr_ok = y_tr_ser.notna().to_numpy()
    tr_work = train_df.loc[tr_ok].reset_index(drop=True)
    y_tr = y_tr_ser.loc[tr_ok].to_numpy(dtype=float)
    if len(y_tr) < 5:
        raise ValueError("유효한 회귀 타깃 행이 5행 미만이어서 LinearRegression을 적합할 수 없습니다.")

    has_test = bool(test_df is not None and not test_df.empty and target_col in test_df.columns)
    if has_test:
        y_te_ser = pd.to_numeric(test_df[target_col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        te_ok = y_te_ser.notna().to_numpy()
        te_work = test_df.loc[te_ok].reset_index(drop=True)
        y_te = y_te_ser.loc[te_ok].to_numpy(dtype=float)
        has_test = len(y_te) >= 2
    else:
        te_work = pd.DataFrame()
        y_te = np.array([], dtype=float)

    use_cols = [c for c in feature_cols if c in tr_work.columns and c != target_col]
    if not use_cols:
        raise ValueError("사전 회귀 분석에 사용할 독립 변수가 없습니다.")

    bin_cols = list(preprocess_cfg.get("binary_str_to_num_cols") or [])
    fe_specs = list(preprocess_cfg.get("engineered_features") or [])

    if bin_cols:
        tr_work = coerce_binary_cols_to_numeric(tr_work, bin_cols)
        if has_test:
            te_work = coerce_binary_cols_to_numeric(te_work, bin_cols)

    fe_added: List[str] = []
    if fe_specs:
        fe = FeatureEngineeringTransformer(fe_specs)
        tr_work = fe.fit_transform(tr_work)
        if has_test:
            te_work = fe.transform(te_work)
        fe_added = [c for c in fe.output_cols_ if c not in use_cols]
    ext_cols = use_cols + fe_added

    prep = TabularPreprocessor(
        max_categories=int(preprocess_cfg.get("max_categories", 32) or 32),
        numeric_scaler=str(preprocess_cfg.get("numeric_scaler", "auto")),
        numeric_imputer=str(preprocess_cfg.get("numeric_imputer", "median")),
        add_missing_indicator=bool(preprocess_cfg.get("add_missing_indicator", False)),
        categorical_encoder=str(preprocess_cfg.get("categorical_encoder", "auto")),
        problem_type="regression",
        n_classes=1,
        random_seed=int(preprocess_cfg.get("random_seed", 42) or 42),
        binary_str_to_num_cols=bin_cols,
        skip_binary_scaling=bool(preprocess_cfg.get("skip_binary_scaling", False)),
    )
    X_tr_full = prep.fit_transform(tr_work, ext_cols, y=y_tr)
    X_te_full = prep.transform(te_work) if has_test else None
    all_names = list(prep.feature_names_out_) if len(prep.feature_names_out_) == X_tr_full.shape[1] else [f"f_{i}" for i in range(X_tr_full.shape[1])]

    # One-Hot 더미 변수 함정(Dummy Variable Trap) 방지: 각 One-Hot 그룹에서 참조 범주 1개(_OTHER_ 우선) 제외
    drop_idx_set = set()
    dropped_ref_cols: List[str] = []
    # 각 변환 열이 어느 원본 입력 열에서 유래했는지 매핑 (p>0.05 제거 추천용)
    col_origin_map: Dict[str, str] = {}
    for nc in prep.num_cols:
        col_origin_map[str(nc)] = str(nc)
    for mc in prep.missing_ind_cols:
        col_origin_map[f"{mc}_is_missing"] = str(mc)
    for cat_c, strat in prep.cat_strategy_.items():
        for nm in all_names:
            if strat == "onehot" and nm.startswith(f"{cat_c}="):
                col_origin_map[nm] = str(cat_c)
            elif strat == "target" and (nm == f"{cat_c}_target" or nm.startswith(f"{cat_c}_target_c")):
                col_origin_map[nm] = str(cat_c)
            elif strat == "frequency" and nm == f"{cat_c}_freq":
                col_origin_map[nm] = str(cat_c)
            elif strat == "binary" and nm.startswith(f"{cat_c}_bit"):
                col_origin_map[nm] = str(cat_c)
            elif strat == "ordinal" and nm == f"{cat_c}_ord":
                col_origin_map[nm] = str(cat_c)

    for cat_c, strat in prep.cat_strategy_.items():
        if strat != "onehot":
            continue
        prefix = f"{cat_c}="
        grp_indices = [idx for idx, nm in enumerate(all_names) if nm.startswith(prefix)]
        if len(grp_indices) >= 2:
            other_match = [idx for idx in grp_indices if all_names[idx] == f"{cat_c}=_OTHER_"]
            ref_idx = other_match[0] if other_match else grp_indices[-1]
            drop_idx_set.add(ref_idx)
            dropped_ref_cols.append(all_names[ref_idx])

    # 분산이 0인 상수 열도 OLS 특이행렬 방지를 위해 제외
    keep_indices = [
        i for i in range(X_tr_full.shape[1])
        if i not in drop_idx_set and float(np.std(X_tr_full[:, i])) > 1e-12
    ]
    if not keep_indices:
        raise ValueError("전처리 후 변동이 있는 독립 변수가 없어 LinearRegression을 적합할 수 없습니다.")

    X_tr = X_tr_full[:, keep_indices]
    X_te = X_te_full[:, keep_indices] if (has_test and X_te_full is not None) else None
    names = [all_names[i] for i in keep_indices]

    lr = LinearRegression()
    lr.fit(X_tr, y_tr)
    y_tr_pred = lr.predict(X_tr)

    n_tr, p_dim = X_tr.shape
    train_r2 = float(sk_metrics.r2_score(y_tr, y_tr_pred)) if float(np.std(y_tr)) > 1e-12 else 0.0
    train_adj_r2 = float(1.0 - (1.0 - train_r2) * (n_tr - 1) / max(1, n_tr - p_dim - 1)) if n_tr > p_dim + 1 else train_r2
    train_rmse = float(np.sqrt(np.mean((y_tr - y_tr_pred) ** 2)))
    train_mae = float(np.mean(np.abs(y_tr - y_tr_pred)))
    nz_tr = np.abs(y_tr) > 1e-9
    train_mape = float(np.mean(np.abs((y_tr[nz_tr] - y_tr_pred[nz_tr]) / y_tr[nz_tr])) * 100.0) if np.any(nz_tr) else 0.0

    test_r2, test_rmse, test_mae, test_mape = None, None, None, None
    y_te_pred = None
    if has_test and X_te is not None:
        y_te_pred = lr.predict(X_te)
        test_r2 = float(sk_metrics.r2_score(y_te, y_te_pred)) if float(np.std(y_te)) > 1e-12 else 0.0
        test_rmse = float(np.sqrt(np.mean((y_te - y_te_pred) ** 2)))
        test_mae = float(np.mean(np.abs(y_te - y_te_pred)))
        nz_te = np.abs(y_te) > 1e-9
        test_mape = float(np.mean(np.abs((y_te[nz_te] - y_te_pred[nz_te]) / y_te[nz_te])) * 100.0) if np.any(nz_te) else 0.0

    coefs = np.asarray(lr.coef_, dtype=float).ravel()
    intercept = float(lr.intercept_)

    # 표준화 계수(Beta) = coef * (std(X) / std(y)) — 스케일·단위 차이 없이 공정한 영향 크기 비교
    sy = float(np.std(y_tr, ddof=1)) if n_tr > 1 else 1.0
    if sy <= 1e-12:
        sy = 1.0
    sx = np.std(X_tr, axis=0, ddof=1) if n_tr > 1 else np.ones(p_dim, dtype=float)
    std_coefs = coefs * (sx / sy)

    # statsmodels.api OLS 정밀 유의성 검정 (설치 시 1순위, 미설치 시 scipy pinv OLS 폴백)
    dof = n_tr - p_dim - 1
    X_design = np.column_stack([np.ones(n_tr, dtype=float), X_tr])
    rank = int(np.linalg.matrix_rank(X_design))
    collinearity_warning = bool(rank < (p_dim + 1) or (len(coefs) > 0 and float(np.max(np.abs(coefs))) > 1e5))

    std_errs: List[Optional[float]] = [None] * p_dim
    t_stats: List[Optional[float]] = [None] * p_dim
    p_vals: List[Optional[float]] = [None] * p_dim
    ci_lows: List[Optional[float]] = [None] * p_dim
    ci_highs: List[Optional[float]] = [None] * p_dim

    sm_available = False
    sm_f_stat: Optional[float] = None
    sm_f_pvalue: Optional[float] = None
    sm_aic: Optional[float] = None
    sm_bic: Optional[float] = None
    sm_dw: Optional[float] = None
    sm_jb_stat: Optional[float] = None
    sm_jb_pvalue: Optional[float] = None
    sm_cond_no: Optional[float] = None
    sm_summary_text: str = ""

    try:
        import statsmodels.api as sm
        from statsmodels.stats.stattools import durbin_watson, jarque_bera

        X_sm_df = pd.DataFrame(X_tr, columns=names)
        X_sm_const = sm.add_constant(X_sm_df, has_constant="add")
        sm_res = sm.OLS(y_tr, X_sm_const).fit()
        sm_available = True

        # statsmodels 계수·표준오차·t·p-value·95% 신뢰구간 추출
        sm_bse = sm_res.bse
        sm_t = sm_res.tvalues
        sm_p = sm_res.pvalues
        sm_ci = sm_res.conf_int(alpha=0.05)
        for idx, nm in enumerate(names):
            se_v = float(sm_bse[nm]) if nm in sm_bse.index else np.nan
            tv = float(sm_t[nm]) if nm in sm_t.index else np.nan
            pv = float(sm_p[nm]) if nm in sm_p.index else np.nan
            lo_v = float(sm_ci.loc[nm, 0]) if nm in sm_ci.index else np.nan
            hi_v = float(sm_ci.loc[nm, 1]) if nm in sm_ci.index else np.nan
            std_errs[idx] = round(se_v, 5) if np.isfinite(se_v) else None
            t_stats[idx] = round(tv, 3) if np.isfinite(tv) else None
            p_vals[idx] = float(pv) if np.isfinite(pv) else None
            ci_lows[idx] = round(lo_v, 5) if np.isfinite(lo_v) else None
            ci_highs[idx] = round(hi_v, 5) if np.isfinite(hi_v) else None

        f_v = float(getattr(sm_res, "fvalue", np.nan))
        fp_v = float(getattr(sm_res, "f_pvalue", np.nan))
        aic_v = float(getattr(sm_res, "aic", np.nan))
        bic_v = float(getattr(sm_res, "bic", np.nan))
        cno_v = float(getattr(sm_res, "condition_number", np.nan))
        dw_v = float(durbin_watson(sm_res.resid))
        jb_res = jarque_bera(sm_res.resid)
        jb_s = float(jb_res[0])
        jb_p = float(jb_res[1])

        sm_f_stat = round(f_v, 3) if np.isfinite(f_v) else None
        sm_f_pvalue = float(fp_v) if np.isfinite(fp_v) else None
        sm_aic = round(aic_v, 2) if np.isfinite(aic_v) else None
        sm_bic = round(bic_v, 2) if np.isfinite(bic_v) else None
        sm_dw = round(dw_v, 3) if np.isfinite(dw_v) else None
        sm_jb_stat = round(jb_s, 3) if np.isfinite(jb_s) else None
        sm_jb_pvalue = float(jb_p) if np.isfinite(jb_p) else None
        sm_cond_no = round(cno_v, 2) if np.isfinite(cno_v) else None
        if sm_cond_no is not None and sm_cond_no > 1e4:
            collinearity_warning = True
        sm_summary_text = str(sm_res.summary())
    except Exception:
        # statsmodels 미설치/예외 시 scipy 기반 OLS 검정으로 안전 폴백
        if dof > 0:
            try:
                resid = y_tr - y_tr_pred
                sigma2 = float(np.sum(resid ** 2)) / float(dof)
                cov_mat = np.linalg.pinv(X_design.T @ X_design) * sigma2
                se_vec = np.sqrt(np.maximum(1e-18, np.diag(cov_mat)[1:]))
                t_vec = coefs / se_vec
                p_vec = 2.0 * stats.t.sf(np.abs(t_vec), df=dof)
                t_crit = float(stats.t.ppf(0.975, df=dof))
                std_errs = [round(float(sv), 5) if np.isfinite(sv) else None for sv in se_vec]
                t_stats = [round(float(tv), 3) if np.isfinite(tv) else None for tv in t_vec]
                p_vals = [float(pv) if np.isfinite(pv) else None for pv in p_vec]
                ci_lows = [round(float(c - t_crit * s), 5) if np.isfinite(s) else None for c, s in zip(coefs, se_vec)]
                ci_highs = [round(float(c + t_crit * s), 5) if np.isfinite(s) else None for c, s in zip(coefs, se_vec)]
            except Exception:
                pass

    # 원본 열 순서 맵 (org 정렬 지원)
    orig_order_map = {str(c): idx for idx, c in enumerate(ext_cols)}

    coef_rows: List[Dict[str, Any]] = []
    non_sig_features: List[str] = []
    origin_pvals: Dict[str, List[float]] = {}

    for idx, nm in enumerate(names):
        cv = float(coefs[idx])
        scv = float(std_coefs[idx])
        pv = p_vals[idx]
        orig_c = col_origin_map.get(nm, nm)
        is_non_sig = bool(pv is not None and pv > 0.05)
        if is_non_sig:
            non_sig_features.append(nm)
        if pv is not None:
            origin_pvals.setdefault(orig_c, []).append(pv)

        if pv is None:
            sig_lbl = "자유도 부족"
            rec_txt = "판정 불가"
        elif pv < 0.01:
            sig_lbl = "✅ 매우 유의 (p<0.01)"
            rec_txt = "유지 권장"
        elif pv < 0.05:
            sig_lbl = "✅ 유의 (p<0.05)"
            rec_txt = "유지 권장"
        else:
            sig_lbl = "⚠️ 유의하지 않음 (p>0.05)"
            rec_txt = "🗑️ 제거 추천 (p > 0.05)"

        coef_rows.append({
            "orig_idx": int(orig_order_map.get(orig_c, idx) * 1000 + idx),
            "feature": nm,
            "orig_col": orig_c,
            "coef": round(cv, 5),
            "std_coef": round(scv, 5),
            "abs_coef": abs(cv),
            "abs_std_coef": abs(scv),
            "std_err": std_errs[idx],
            "ci_low": ci_lows[idx],
            "ci_high": ci_highs[idx],
            "direction": "➕ 양(+)의 영향" if cv >= 0 else "➖ 음(-)의 영향",
            "t_stat": t_stats[idx],
            "p_value": round(pv, 5) if pv is not None else None,
            "recommend_drop": is_non_sig,
            "significance": sig_lbl,
            "recommendation": rec_txt,
        })

    # 안전한 원본 독립 변수 제거 추천 목록 (원본 열에 속한 모든 인코딩 열의 p-value가 0.05 초과일 때만 추천)
    orig_feat_set = set(use_cols)
    non_sig_drop_cols: List[str] = []
    partial_non_sig_cat_cols: List[str] = []
    for oc, plist in origin_pvals.items():
        if oc not in orig_feat_set or not plist:
            continue
        if all(p > 0.05 for p in plist):
            non_sig_drop_cols.append(oc)
        elif any(p > 0.05 for p in plist):
            partial_non_sig_cat_cols.append(oc)

    # p-value 큰 순(가장 비유의한 순)으로 정렬
    non_sig_drop_cols.sort(key=lambda c: max(origin_pvals.get(c, [0.0])), reverse=True)
    coef_rows.sort(key=lambda r: r["orig_idx"])

    # 순서 비교 그래프용 실제값/예측값 (메모리·브라우저 경량화를 위해 최대 2,000행)
    max_seq = 2000
    tr_act_list = [round(float(v), 5) for v in y_tr[:max_seq]]
    tr_prd_list = [round(float(v), 5) for v in y_tr_pred[:max_seq]]
    te_act_list = [round(float(v), 5) for v in y_te[:max_seq]] if has_test else []
    te_prd_list = [round(float(v), 5) for v in y_te_pred[:max_seq]] if (has_test and y_te_pred is not None) else []

    return {
        "target_col": target_col,
        "n_train": int(n_tr),
        "n_test": int(len(y_te)) if has_test else 0,
        "n_features": int(p_dim),
        "intercept": round(intercept, 5),
        "train_r2": round(train_r2, 4),
        "train_adj_r2": round(train_adj_r2, 4),
        "train_rmse": round(train_rmse, 4),
        "train_mae": round(train_mae, 4),
        "train_mape": round(train_mape, 2),
        "test_r2": round(test_r2, 4) if test_r2 is not None else None,
        "test_rmse": round(test_rmse, 4) if test_rmse is not None else None,
        "test_mae": round(test_mae, 4) if test_mae is not None else None,
        "test_mape": round(test_mape, 2) if test_mape is not None else None,
        "collinearity_warning": collinearity_warning,
        "dropped_ref_cols": dropped_ref_cols,
        "sm_available": sm_available,
        "sm_f_stat": sm_f_stat,
        "sm_f_pvalue": sm_f_pvalue,
        "sm_aic": sm_aic,
        "sm_bic": sm_bic,
        "sm_durbin_watson": sm_dw,
        "sm_jb_stat": sm_jb_stat,
        "sm_jb_pvalue": sm_jb_pvalue,
        "sm_cond_no": sm_cond_no,
        "sm_summary_text": sm_summary_text,
        "non_significant_features": non_sig_features,
        "non_significant_drop_cols": non_sig_drop_cols,
        "partial_non_sig_cat_cols": partial_non_sig_cat_cols,
        "train_actual": tr_act_list,
        "train_pred": tr_prd_list,
        "test_actual": te_act_list,
        "test_pred": te_prd_list,
        "preprocessing_summary": prep.get_summary(),
        "coef_rows": coef_rows,
    }


# =====================================================================
# 3. 실제 ML 알고리즘 팩토리 및 Fold 내부 Pipeline 래퍼
# =====================================================================
def _get_display_name(family: str) -> str:
    fam = family.upper()
    if fam == "GBM":
        return "LightGBM_BAG_L1" if _HAS_LGB else "HistGBM_BAG_L1"
    if fam == "XGB":
        return "XGBoost_BAG_L1" if _HAS_XGB else "HistGBM_XGBFallback_L1"
    if fam == "CAT":
        return "CatBoost_BAG_L1" if _HAS_CAT else "HistGBM_CATFallback_L1"
    mapping = {
        "LR": "LinearModel_L1",
        "RF": "RandomForest_BAG_L1",
        "XT": "ExtraTrees_BAG_L1",
        "NN_TORCH": "NeuralNetMLP_BAG_L1",
        "FASTAI": "NeuralNetMLP_BAG_L1",
        "KNN": "KNeighbors_BAG_L1",
    }
    return mapping.get(fam, f"{fam}_BAG_L1")


def _get_backend_label() -> str:
    installed: List[str] = []
    if _HAS_LGB:
        installed.append("LightGBM")
    if _HAS_XGB:
        installed.append("XGBoost")
    if _HAS_CAT:
        installed.append("CatBoost")
    installed.append("scikit-learn")
    return " + ".join(installed) + " 멀티모델 스태킹 엔진"


def _build_estimator(
    family: str,
    problem_type: str,
    n_classes: int,
    params: Optional[Dict[str, Any]],
    seed: int,
    n_jobs: int,
    use_gpu: bool = False,
    n_train_rows: int = 200,
) -> Any:
    """패밀리 코드에 해당하는 실제 ML 알고리즘(LGBM/XGB/CatBoost/sklearn) 인스턴스를 생성합니다."""
    fam = family.upper()
    p = {k: v for k, v in (params or {}).items() if not str(k).startswith("_")}
    is_reg = (problem_type == "regression")
    safe_jobs = max(1, int(n_jobs))

    if fam == "GBM":
        if _HAS_LGB:
            kw = dict(
                n_estimators=int(p.get("n_estimators", 160)),
                learning_rate=float(p.get("learning_rate", 0.05)),
                num_leaves=int(p.get("num_leaves", 31)),
                min_child_samples=max(2, min(int(p.get("min_child_samples", p.get("min_data_in_leaf", 15))), max(2, n_train_rows // 5))),
                colsample_bytree=float(p.get("colsample_bytree", p.get("feature_fraction", 0.85))),
                subsample=float(p.get("subsample", 0.85)),
                subsample_freq=1,
                random_state=seed,
                n_jobs=safe_jobs,
                verbose=-1,
                force_col_wise=True,
            )
            if is_reg:
                return lgb.LGBMRegressor(**kw)
            kw["objective"] = "binary" if problem_type == "binary" else "multiclass"
            if problem_type == "multiclass":
                kw["num_class"] = max(2, int(n_classes))
            return lgb.LGBMClassifier(**kw)
        hkw = dict(
            max_iter=int(p.get("n_estimators", 160)),
            learning_rate=float(p.get("learning_rate", 0.05)),
            max_leaf_nodes=int(p.get("num_leaves", 31)),
            min_samples_leaf=max(2, min(15, max(2, n_train_rows // 5))),
            random_state=seed,
        )
        return HistGradientBoostingRegressor(**hkw) if is_reg else HistGradientBoostingClassifier(**hkw)

    if fam == "XGB":
        if _HAS_XGB:
            kw = dict(
                n_estimators=int(p.get("n_estimators", 160)),
                learning_rate=float(p.get("learning_rate", 0.05)),
                max_depth=int(p.get("max_depth", 5)),
                min_child_weight=float(p.get("min_child_weight", 2.0)),
                subsample=float(p.get("subsample", 0.85)),
                colsample_bytree=float(p.get("colsample_bytree", 0.85)),
                reg_lambda=float(p.get("reg_lambda", 1.5)),
                tree_method="hist",
                device=("cuda" if use_gpu else "cpu"),
                random_state=seed,
                n_jobs=safe_jobs,
                verbosity=0,
            )
            if is_reg:
                return xgb.XGBRegressor(**kw)
            kw["eval_metric"] = "logloss" if problem_type == "binary" else "mlogloss"
            return xgb.XGBClassifier(**kw)
        return HistGradientBoostingRegressor(max_iter=160, random_state=seed) if is_reg else HistGradientBoostingClassifier(max_iter=160, random_state=seed)

    if fam == "CAT":
        if _HAS_CAT:
            kw = dict(
                iterations=int(p.get("iterations", 240)),
                learning_rate=float(p.get("learning_rate", 0.06)),
                depth=max(2, min(8, int(p.get("depth", 5)))),
                l2_leaf_reg=float(p.get("l2_leaf_reg", 3.0)),
                random_seed=seed,
                thread_count=safe_jobs,
                verbose=0,
                allow_writing_files=False,
            )
            if use_gpu:
                kw["task_type"] = "GPU"
            return CatBoostRegressor(**kw) if is_reg else CatBoostClassifier(**kw)
        return HistGradientBoostingRegressor(max_iter=160, random_state=seed) if is_reg else HistGradientBoostingClassifier(max_iter=160, random_state=seed)

    if fam == "RF":
        kw = dict(
            n_estimators=int(p.get("n_estimators", 140)),
            max_depth=int(p["max_depth"]) if p.get("max_depth") is not None else 14,
            min_samples_leaf=max(1, int(p.get("min_samples_leaf", 2))),
            max_features=p.get("max_features", "sqrt" if not is_reg else 0.75),
            random_state=seed,
            n_jobs=safe_jobs,
        )
        return RandomForestRegressor(**kw) if is_reg else RandomForestClassifier(**kw)

    if fam == "XT":
        kw = dict(
            n_estimators=int(p.get("n_estimators", 140)),
            max_depth=int(p["max_depth"]) if p.get("max_depth") is not None else 16,
            min_samples_leaf=max(1, int(p.get("min_samples_leaf", 2))),
            random_state=seed,
            n_jobs=safe_jobs,
        )
        return ExtraTreesRegressor(**kw) if is_reg else ExtraTreesClassifier(**kw)

    if fam in ("NN_TORCH", "FASTAI"):
        hls = p.get("hidden_layer_sizes", (128, 64))
        if isinstance(hls, int):
            hls = (hls, max(16, hls // 2))
        elif isinstance(hls, str):
            parsed = [int(x.strip()) for x in hls.split(",") if x.strip().isdigit()]
            hls = tuple(parsed) if parsed else (128, 64)
        return TabularNeuralNetwork(
            problem_type=problem_type,
            n_classes=n_classes,
            arch=str(p.get("arch", "resnet")),
            hidden_sizes=tuple(int(h) for h in hls),
            activation=str(p.get("activation", "silu")),
            norm_type=str(p.get("norm_type", "layernorm")),
            dropout=float(p.get("dropout", 0.15)),
            lr=float(p.get("learning_rate_init", p.get("learning_rate", 2e-3))),
            weight_decay=float(p.get("weight_decay", p.get("alpha", 1e-3))),
            max_epochs=int(p.get("max_epochs", p.get("max_iter", 180))),
            patience=int(p.get("patience", 24)),
            batch_size=int(p.get("batch_size", 64)),
            loss_type=str(p.get("loss_type", "huber")),
            n_ensemble=int(p.get("n_ensemble", 3)),
            grad_clip=float(p.get("grad_clip", 1.0)),
            use_cat_embeddings=bool(p.get("use_cat_embeddings", True)),
            use_gpu=use_gpu,
            random_state=seed,
        )

    if fam == "KNN":
        k_nn = max(1, min(int(p.get("n_neighbors", 7)), max(1, n_train_rows - 1)))
        kw = dict(n_neighbors=k_nn, weights="distance", n_jobs=safe_jobs)
        return KNeighborsRegressor(**kw) if is_reg else KNeighborsClassifier(**kw)

    # 기본값 LR: 회귀 Ridge / 분류 LogisticRegression (진짜 Log-Loss!)
    c_val = max(1e-3, float(p.get("C", 1.0)))
    if is_reg:
        return Ridge(alpha=1.0 / c_val, random_state=seed)
    return LogisticRegression(C=c_val, max_iter=800, random_state=seed)


def _extract_preprocess_cfg(cfg: ExperimentConfig) -> Dict[str, Any]:
    """ExperimentConfig에서 TabularPreprocessor 설정 딕셔너리를 추출합니다."""
    # 속성이 없는 구버전 cfg는 당시 동작(표준화 + 원-핫)을 기본값으로 사용해 재튜닝 시에도 전처리가 달라지지 않게 합니다.
    return {
        "numeric_scaler": getattr(cfg, "numeric_scaler", "standard"),
        "numeric_imputer": getattr(cfg, "numeric_imputer", "median"),
        "add_missing_indicator": bool(getattr(cfg, "add_missing_indicator", False)),
        "binary_str_to_num_cols": list(getattr(cfg, "binary_str_to_num_cols", []) or []),
        "skip_binary_scaling": bool(getattr(cfg, "skip_binary_scaling", False)),
        "categorical_encoder": getattr(cfg, "categorical_encoder", "onehot"),
        "max_categories": int(getattr(cfg, "max_onehot_categories", 32) or 32),
        "engineered_features": copy.deepcopy(getattr(cfg, "engineered_features", []) or []),
        "random_seed": int(getattr(cfg, "random_seed", 42) or 42),
    }


class FoldModelPipeline:
    """
    단일 CV Fold의 전처리기(TabularPreprocessor)와 실제 ML 추정기를 하나로 묶은 누수 차단 파이프라인.
    """

    def __init__(
        self,
        family: str,
        problem_type: str,
        n_classes: int = 1,
        params: Optional[Dict[str, Any]] = None,
        seed: int = 42,
        n_jobs: int = 2,
        use_gpu: bool = False,
        preprocess_cfg: Optional[Dict[str, Any]] = None,
    ):
        self.family = family.upper()
        self.problem_type = problem_type
        self.n_classes = max(1, int(n_classes))
        self.params = copy.deepcopy(params or {})
        self.seed = int(seed)
        self.n_jobs = max(1, int(n_jobs))
        self.use_gpu = bool(use_gpu)
        pcfg = preprocess_cfg or {}
        self.binary_str_to_num_cols: List[str] = list(pcfg.get("binary_str_to_num_cols") or [])
        self.feature_engineer = FeatureEngineeringTransformer(pcfg.get("engineered_features") or [])
        self.preprocessor = TabularPreprocessor(
            max_categories=int(pcfg.get("max_categories", 32)),
            numeric_scaler=str(pcfg.get("numeric_scaler", "standard")),
            numeric_imputer=str(pcfg.get("numeric_imputer", "median")),
            add_missing_indicator=bool(pcfg.get("add_missing_indicator", False)),
            categorical_encoder=str(pcfg.get("categorical_encoder", "onehot")),
            problem_type=self.problem_type,
            n_classes=self.n_classes,
            random_seed=int(pcfg.get("random_seed", self.seed)),
            binary_str_to_num_cols=self.binary_str_to_num_cols,
            skip_binary_scaling=bool(pcfg.get("skip_binary_scaling", False)),
        )
        self.estimator: Any = None
        self.seen_classes_: Optional[np.ndarray] = None
        self._uses_nn_split_input_: bool = False

    def fit(
        self,
        train_df: pd.DataFrame,
        y: np.ndarray,
        feature_cols: List[str],
        sample_weight: Optional[np.ndarray] = None,
    ) -> "FoldModelPipeline":
        y_arr = np.asarray(y)
        bin_cols = getattr(self, "binary_str_to_num_cols", []) or []
        base_train = coerce_binary_cols_to_numeric(train_df, bin_cols) if bin_cols else train_df
        fe = getattr(self, "feature_engineer", None)
        if fe is not None and fe.specs:
            aug_train = fe.fit_transform(base_train)
            ext_feature_cols = list(feature_cols) + [c for c in fe.output_cols_ if c not in feature_cols]
        else:
            aug_train = base_train
            ext_feature_cols = list(feature_cols)

        is_nn = self.family in ("NN_TORCH", "FASTAI")
        use_cat_emb = bool(self.params.get("use_cat_embeddings", True))

        if is_nn and use_cat_emb:
            X_num, X_cat, cat_cards = self.preprocessor.fit_transform_nn(aug_train, ext_feature_cols, y=y_arr)
            n_rows_fit = len(X_num)
            self._uses_nn_split_input_ = True
        else:
            X = self.preprocessor.fit_transform(aug_train, ext_feature_cols, y=y_arr)
            n_rows_fit = len(X)
            self._uses_nn_split_input_ = False

        # 소표본 분류 폴드에서 1개 클래스만 남는 극단 예외 방어
        if self.problem_type != "regression":
            uniq = np.unique(y_arr.astype(int))
            self.seen_classes_ = uniq
            if len(uniq) < 2:
                self.estimator = ("CONSTANT_CLASS", int(uniq[0]))
                return self

        est = _build_estimator(
            self.family,
            self.problem_type,
            self.n_classes,
            self.params,
            self.seed,
            self.n_jobs,
            use_gpu=self.use_gpu,
            n_train_rows=n_rows_fit,
        )

        # TabularNeuralNetwork는 sample_weight(balance_weight)와 범주형 임베딩을 직접 지원
        if isinstance(est, TabularNeuralNetwork):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    if self._uses_nn_split_input_:
                        est.fit(X_num, y_arr, X_cat=X_cat, cat_cardinalities=cat_cards, sample_weight=sample_weight)
                    else:
                        est.fit(X, y_arr, X_cat=None, cat_cardinalities=None, sample_weight=sample_weight)
                except Exception:
                    # 최후 안전망: sklearn MLP로 폴백
                    self._uses_nn_split_input_ = False
                    X_fb = self.preprocessor.fit_transform(aug_train, ext_feature_cols, y=y_arr)
                    hls = self.params.get("hidden_layer_sizes", (64, 32))
                    if isinstance(hls, int):
                        hls = (hls, max(16, hls // 2))
                    fb_kw = dict(hidden_layer_sizes=tuple(hls), max_iter=200, early_stopping=(len(X_fb) >= 40), random_state=self.seed)
                    est = MLPRegressor(**fb_kw) if self.problem_type == "regression" else MLPClassifier(**fb_kw)
                    est.fit(X_fb, y_arr)
            self.estimator = est
            return self

        fit_kwargs: Dict[str, Any] = {}
        if sample_weight is not None and self.family != "KNN":
            fit_kwargs["sample_weight"] = sample_weight

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                est.fit(X, y_arr, **fit_kwargs)
            except Exception:
                # GPU 또는 sample_weight 실패 시 CPU/무가중치로 안전 폴백
                est = _build_estimator(
                    self.family,
                    self.problem_type,
                    self.n_classes,
                    self.params,
                    self.seed,
                    self.n_jobs,
                    use_gpu=False,
                    n_train_rows=n_rows_fit,
                )
                est.fit(X, y_arr)

        # XGBoost GPU 학습 후 CPU 배열 추론 시 디바이스 불일치 경고 방지 및 GPU 없는 PC 이식성 보장
        if self.family == "XGB" and self.use_gpu and hasattr(est, "get_booster"):
            try:
                est.get_booster().set_param({"device": "cpu"})
            except Exception:
                pass

        self.estimator = est
        return self

    def predict_raw(self, df: pd.DataFrame) -> np.ndarray:
        bin_cols = getattr(self, "binary_str_to_num_cols", []) or []
        base_df = coerce_binary_cols_to_numeric(df, bin_cols) if bin_cols else df
        fe = getattr(self, "feature_engineer", None)
        work_df = fe.transform(base_df) if (fe is not None and getattr(fe, "output_cols_", None)) else base_df
        use_split_nn = bool(getattr(self, "_uses_nn_split_input_", False)) and isinstance(self.estimator, TabularNeuralNetwork)
        if use_split_nn:
            X_num, X_cat = self.preprocessor.transform_nn(work_df)
            n = len(X_num)
        else:
            X = self.preprocessor.transform(work_df)
            n = len(X)
        if isinstance(self.estimator, tuple) and self.estimator[0] == "CONSTANT_CLASS":
            cls_i = int(self.estimator[1])
            if self.problem_type == "binary":
                return np.full((n, 1), 0.99 if cls_i == 1 else 0.01, dtype=float)
            out = np.full((n, self.n_classes), 1e-4, dtype=float)
            if 0 <= cls_i < self.n_classes:
                out[:, cls_i] = 1.0
            return out / out.sum(axis=1, keepdims=True)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if self.problem_type == "regression":
                if use_split_nn:
                    pred = np.asarray(self.estimator.predict(X_num, X_cat), dtype=float).reshape(-1, 1)
                else:
                    pred = np.asarray(self.estimator.predict(X), dtype=float).reshape(-1, 1)
                return np.nan_to_num(pred, nan=0.0, posinf=0.0, neginf=0.0)

            if use_split_nn:
                proba = np.asarray(self.estimator.predict_proba(X_num, X_cat), dtype=float)
            else:
                proba = np.asarray(self.estimator.predict_proba(X), dtype=float)
            classes_attr = getattr(self.estimator, "classes_", None)

            if self.problem_type == "binary":
                if proba.ndim == 2 and proba.shape[1] >= 2:
                    if classes_attr is not None:
                        pos_idx = int(np.where(np.asarray(classes_attr) == 1)[0][0]) if 1 in np.asarray(classes_attr) else 1
                    else:
                        pos_idx = 1
                    p1 = np.clip(proba[:, pos_idx], 1e-6, 1.0 - 1e-6)
                else:
                    p1 = np.clip(proba.ravel(), 1e-6, 1.0 - 1e-6)
                return p1.reshape(-1, 1)

            # 다중 분류: (N, n_classes) 행렬로 클래스 인덱스 정확 정렬
            full_proba = np.full((n, self.n_classes), 1e-6, dtype=float)
            if classes_attr is not None and proba.ndim == 2:
                for col_i, c_val in enumerate(classes_attr):
                    ci = int(c_val)
                    if 0 <= ci < self.n_classes and col_i < proba.shape[1]:
                        full_proba[:, ci] = proba[:, col_i]
            elif proba.ndim == 2 and proba.shape[1] == self.n_classes:
                full_proba = proba
            full_proba = np.clip(full_proba, 1e-6, 1.0)
            full_proba /= np.sum(full_proba, axis=1, keepdims=True)
            return full_proba


# =====================================================================
# 4. 평가지표 및 상세 통계 지표 산출 (sklearn.metrics 기반 100% 정합성)
# =====================================================================
def normalize_eval_metric(eval_metric: str, problem_type: str) -> str:
    """문제 유형과 모순되는 지표(예: 다중분류 f1/average_precision)를 자동 보정합니다."""
    m = str(eval_metric or "").lower().strip()
    if problem_type == "regression":
        valid = {"root_mean_squared_error", "mean_absolute_error", "mean_squared_error", "median_absolute_error", "r2"}
        return m if m in valid else "root_mean_squared_error"
    if problem_type == "binary":
        valid = {"roc_auc", "average_precision", "f1", "f1_macro", "accuracy", "balanced_accuracy", "log_loss"}
        return m if m in valid else "roc_auc"
    # multiclass
    if m in ("f1", "average_precision"):
        return "f1_macro"
    valid = {"accuracy", "f1_macro", "balanced_accuracy", "roc_auc", "log_loss"}
    return m if m in valid else "accuracy"


def compute_eval_score(
    y_true: np.ndarray,
    y_pred_or_prob: np.ndarray,
    problem_type: str,
    eval_metric: str,
    threshold: float = 0.5,
) -> float:
    """
    높을수록 좋은(Higher-is-Better) 통합 스코어 규약으로 정확한 평가지표를 산출합니다.
    (오차·손실 계열 RMSE/MAE/MSE/MedAE/LogLoss는 음수(-) 부호 반환)
    """
    metric = normalize_eval_metric(eval_metric, problem_type)
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred_or_prob, dtype=float)

    if problem_type == "regression":
        yt_f = yt.astype(float).ravel()
        yp_f = yp.ravel()
        if len(yt_f) == 0:
            return 0.0
        if metric == "r2":
            return float(sk_metrics.r2_score(yt_f, yp_f)) if np.std(yt_f) > 1e-12 else 0.0
        if metric == "mean_absolute_error":
            return float(-sk_metrics.mean_absolute_error(yt_f, yp_f))
        if metric == "mean_squared_error":
            return float(-sk_metrics.mean_squared_error(yt_f, yp_f))
        if metric == "median_absolute_error":
            return float(-sk_metrics.median_absolute_error(yt_f, yp_f))
        return float(-np.sqrt(sk_metrics.mean_squared_error(yt_f, yp_f)))

    yt_i = yt.astype(int).ravel()
    if problem_type == "binary":
        prob = np.clip(yp.ravel(), 1e-6, 1.0 - 1e-6)
        pred = (prob >= float(threshold)).astype(int)
        if metric == "roc_auc":
            if len(np.unique(yt_i)) < 2:
                return 0.5
            return float(sk_metrics.roc_auc_score(yt_i, prob))
        if metric == "average_precision":
            if len(np.unique(yt_i)) < 2:
                return float(np.mean(yt_i))
            return float(sk_metrics.average_precision_score(yt_i, prob))
        if metric == "log_loss":
            return float(-sk_metrics.log_loss(yt_i, prob, labels=[0, 1]))
        if metric == "f1":
            return float(sk_metrics.f1_score(yt_i, pred, zero_division=0))
        if metric == "f1_macro":
            return float(sk_metrics.f1_score(yt_i, pred, average="macro", zero_division=0))
        if metric == "balanced_accuracy":
            return float(sk_metrics.balanced_accuracy_score(yt_i, pred))
        return float(sk_metrics.accuracy_score(yt_i, pred))

    # multiclass
    if yp.ndim == 2:
        pred_cls = np.argmax(yp, axis=1)
        prob_mat = np.clip(yp, 1e-6, 1.0)
        prob_mat = prob_mat / prob_mat.sum(axis=1, keepdims=True)
    else:
        pred_cls = yp.astype(int).ravel()
        prob_mat = None

    if metric == "log_loss" and prob_mat is not None:
        return float(-sk_metrics.log_loss(yt_i, prob_mat, labels=list(range(prob_mat.shape[1]))))
    if metric == "roc_auc" and prob_mat is not None:
        try:
            return float(sk_metrics.roc_auc_score(yt_i, prob_mat, multi_class="ovr", average="macro"))
        except Exception:
            return float(sk_metrics.accuracy_score(yt_i, pred_cls))
    if metric == "f1_macro":
        return float(sk_metrics.f1_score(yt_i, pred_cls, average="macro", zero_division=0))
    if metric == "balanced_accuracy":
        return float(sk_metrics.balanced_accuracy_score(yt_i, pred_cls))
    return float(sk_metrics.accuracy_score(yt_i, pred_cls))


def compute_detailed_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray],
    problem_type: str,
    class_labels: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """테스트셋에 대한 다중 평가지표와 95% Bootstrap 신뢰구간을 계산합니다."""
    out: Dict[str, Any] = {}
    if problem_type == "regression":
        yt = np.asarray(y_true, dtype=float).ravel()
        yp = np.asarray(y_pred, dtype=float).ravel()

        def _rmse(a, b): return float(np.sqrt(np.mean((a - b) ** 2)))
        def _mae(a, b): return float(np.mean(np.abs(a - b)))
        def _r2(a, b): return float(sk_metrics.r2_score(a, b)) if np.std(a) > 1e-12 else 0.0
        def _mape(a, b):
            mask = np.abs(a) > 1e-9
            return float(np.mean(np.abs((a[mask] - b[mask]) / a[mask])) * 100.0) if np.any(mask) else 0.0

        for name, fn in (("RMSE", _rmse), ("MAE", _mae), ("R2", _r2), ("MAPE(%)", _mape)):
            val, lo, hi = omt_stats.bootstrap_metric_ci(yt, yp, fn, n_boot=120)
            out[name] = {"value": round(val, 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4)}
        return out

    if problem_type == "binary":
        yt = np.asarray(y_true, dtype=int).ravel()
        yp = np.asarray(y_pred, dtype=int).ravel()
        prob = np.asarray(y_prob, dtype=float).ravel() if y_prob is not None else yp.astype(float)

        def _auc(a, b):
            return float(sk_metrics.roc_auc_score(a, b)) if len(np.unique(a)) >= 2 else 0.5
        def _ap(a, b):
            return float(sk_metrics.average_precision_score(a, b)) if len(np.unique(a)) >= 2 else float(np.mean(a))
        def _f1(a, b): return float(sk_metrics.f1_score(a, b, zero_division=0))
        def _acc(a, b): return float(sk_metrics.accuracy_score(a, b))

        for name, fn, arr_in in (
            ("ROC_AUC", _auc, prob),
            ("PR_AUC", _ap, prob),
            ("F1_Score", _f1, yp),
            ("Accuracy", _acc, yp),
        ):
            val, lo, hi = omt_stats.bootstrap_metric_ci(yt, arr_in, fn, n_boot=120)
            out[name] = {"value": round(val, 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4)}
        return out

    # multiclass
    yt = np.asarray(y_true, dtype=int).ravel()
    yp = np.asarray(y_pred, dtype=int).ravel()

    def _acc(a, b): return float(sk_metrics.accuracy_score(a, b))
    def _f1m(a, b): return float(sk_metrics.f1_score(a, b, average="macro", zero_division=0))

    for name, fn in (("Accuracy", _acc), ("F1_Macro", _f1m)):
        val, lo, hi = omt_stats.bootstrap_metric_ci(yt, yp, fn, n_boot=120)
        out[name] = {"value": round(val, 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4)}
    return out


# =====================================================================
# 5. 학습 완료 아티팩트 객체 (TrainedExperimentArtifact)
# =====================================================================
class TrainedExperimentArtifact:
    """저장 및 재사용(What-if, 역설계, 배치 예측, 재평가)이 가능한 학습 완료 아티팩트 객체"""

    def __init__(
        self,
        cfg: ExperimentConfig,
        preprocessor: TabularPreprocessor,
        feature_cols: List[str],
        class_labels: List[str],
        models_by_name: Dict[str, List[FoldModelPipeline]],
        ensemble_weights: Dict[str, float],
        best_model_name: str,
        decision_threshold: float,
        feature_ranges: Dict[str, Dict[str, Any]],
        backend_name: str = "",
        positive_class: Optional[str] = None,
        target_stats: Optional[Dict[str, float]] = None,
        test_row_indices: Optional[List[Any]] = None,
    ):
        self.cfg = cfg
        self.preprocessor = preprocessor
        self.feature_cols = feature_cols
        self.class_labels = class_labels
        self.models_by_name = models_by_name
        self.ensemble_weights = ensemble_weights
        self.best_model_name = best_model_name
        self.decision_threshold = float(decision_threshold)
        self.feature_ranges = feature_ranges
        self.backend_name = backend_name or _get_backend_label()
        self.positive_class = positive_class or (class_labels[1] if len(class_labels) == 2 else None)
        self.target_stats = target_stats or {}
        self.test_row_indices = test_row_indices

    def _get_fallback_model_name(self) -> str:
        if self.best_model_name in self.models_by_name:
            return self.best_model_name
        if self.models_by_name:
            return next(iter(self.models_by_name.keys()))
        raise RuntimeError("아티팩트에 사용 가능한 학습 모델이 없습니다.")

    def predict_raw_by_model(self, df: pd.DataFrame, model_name: Optional[str] = None) -> np.ndarray:
        target_m = model_name or self.best_model_name
        if target_m == "WeightedEnsemble_L2" or target_m not in self.models_by_name:
            combined = None
            w_sum = 0.0
            for m_name, w in (self.ensemble_weights or {}).items():
                if w <= 0 or m_name not in self.models_by_name:
                    continue
                fold_models = self.models_by_name[m_name]
                if not fold_models:
                    continue
                m_pred = np.mean([fm.predict_raw(df) for fm in fold_models], axis=0)
                combined = (w * m_pred) if combined is None else (combined + w * m_pred)
                w_sum += w
            if combined is not None and w_sum > 0:
                return combined / w_sum
            # 앙상블 가중치가 비어 있으면 안전 폴백
            fb = self._get_fallback_model_name()
            return np.mean([fm.predict_raw(df) for fm in self.models_by_name[fb]], axis=0)

        fold_models = self.models_by_name[target_m]
        return np.mean([fm.predict_raw(df) for fm in fold_models], axis=0)

    def predict_proba(self, df: pd.DataFrame, model_name: Optional[str] = None) -> np.ndarray:
        raw = self.predict_raw_by_model(df, model_name=model_name)
        if self.cfg.problem_type == "binary":
            return np.clip(raw.ravel(), 1e-6, 1.0 - 1e-6)
        if self.cfg.problem_type == "multiclass":
            mat = np.clip(raw, 1e-6, 1.0)
            row_sum = np.sum(mat, axis=1, keepdims=True)
            return mat / np.maximum(row_sum, 1e-12)
        return raw.ravel()

    def predict(self, df: pd.DataFrame, model_name: Optional[str] = None) -> np.ndarray:
        if self.cfg.problem_type == "regression":
            raw = self.predict_raw_by_model(df, model_name=model_name).ravel()
            if self.cfg.target_transform == "log1p":
                return np.expm1(np.clip(raw, -10.0, 20.0))
            return raw
        if self.cfg.problem_type == "binary":
            prob = self.predict_proba(df, model_name=model_name)
            idx = (prob >= self.decision_threshold).astype(int)
            if self.class_labels and len(self.class_labels) == 2:
                return np.array([self.class_labels[i] for i in idx])
            return idx
        prob_mat = self.predict_proba(df, model_name=model_name)
        idx = np.argmax(prob_mat, axis=1)
        if self.class_labels and len(self.class_labels) == prob_mat.shape[1]:
            return np.array([self.class_labels[i] for i in idx])
        return idx

    def predict_uncertainty_std(self, df: pd.DataFrame, model_name: Optional[str] = None) -> np.ndarray:
        """
        예측 불확실성(표준편차)을 산출합니다.
        - WeightedEnsemble_L2: 가중치 > 0인 구성 모델들의 가중 예측 분산
        - 단일 모델: 해당 모델의 K-Fold 배깅 예측값 간 표준편차
        """
        target_m = model_name or self.best_model_name

        def _to_scalar(raw_arr: np.ndarray) -> np.ndarray:
            if self.cfg.problem_type == "regression":
                v = raw_arr.ravel()
                return np.expm1(np.clip(v, -10.0, 20.0)) if self.cfg.target_transform == "log1p" else v
            if self.cfg.problem_type == "binary":
                return np.clip(raw_arr.ravel(), 1e-6, 1.0 - 1e-6)
            return np.max(raw_arr, axis=1)

        if target_m == "WeightedEnsemble_L2" and self.ensemble_weights:
            preds_list: List[np.ndarray] = []
            weights_list: List[float] = []
            for m_name, w in self.ensemble_weights.items():
                if w <= 0 or m_name not in self.models_by_name:
                    continue
                for fm in self.models_by_name[m_name]:
                    preds_list.append(_to_scalar(fm.predict_raw(df)))
                    weights_list.append(w / max(1, len(self.models_by_name[m_name])))
            if len(preds_list) >= 2:
                arr = np.vstack(preds_list)
                w_vec = np.asarray(weights_list, dtype=float)
                w_vec /= np.sum(w_vec)
                mean_w = np.sum(arr * w_vec[:, None], axis=0)
                var_w = np.sum(((arr - mean_w[None, :]) ** 2) * w_vec[:, None], axis=0)
                return np.sqrt(np.maximum(0.0, var_w))

        use_m = target_m if target_m in self.models_by_name else self._get_fallback_model_name()
        fold_models = self.models_by_name[use_m]
        if len(fold_models) < 2:
            return np.zeros(len(df), dtype=float)
        arr = np.vstack([_to_scalar(fm.predict_raw(df)) for fm in fold_models])
        return np.std(arr, axis=0, ddof=1)


# =====================================================================
# 6. 타깃 라벨 해석 및 CV 분할기 헬퍼
# =====================================================================
def _resolve_class_labels(
    train_target: pd.Series,
    problem_type: str,
    positive_class: Optional[str] = None,
) -> List[str]:
    """
    Train Data에서만 클래스 목록을 추출(Leakage 방지)하며,
    이진 분류에서는 도메인 불량/양성 키워드 또는 소수 클래스를 index 1(양성)로 배치합니다.
    """
    vc = train_target.dropna().astype(str).value_counts()
    uniq_sorted = sorted(vc.index.tolist())
    if problem_type != "binary" or len(uniq_sorted) != 2:
        return uniq_sorted

    c0, c1 = uniq_sorted[0], uniq_sorted[1]
    # 1순위: 사용자 명시 positive_class
    if positive_class is not None and str(positive_class) in (c0, c1):
        pos = str(positive_class)
        neg = c1 if pos == c0 else c0
        return [neg, pos]

    # 2순위: 도메인 불량/양성 키워드 우선 매칭
    def _is_pos_kw(lbl: str) -> bool:
        low = lbl.strip().lower()
        return any(kw == low or (len(kw) >= 2 and kw in low) for kw in _POSITIVE_KEYWORDS)

    kw0, kw1 = _is_pos_kw(c0), _is_pos_kw(c1)
    if kw0 and not kw1:
        return [c1, c0]
    if kw1 and not kw0:
        return [c0, c1]

    # 3순위: 소수 클래스(불량 등 희소 이벤트)를 index 1(양성)로 배치
    if int(vc.get(c0, 0)) < int(vc.get(c1, 0)):
        return [c1, c0]
    return [c0, c1]


def _normalize_target_str(v: Any, valid_labels: set) -> str:
    """CSV NaN으로 인해 정수 라벨이 float(1.0)로 변한 경우까지 안전 매핑합니다."""
    s = str(v)
    if s in valid_labels:
        return s
    try:
        fv = float(v)
        if np.isfinite(fv) and fv == int(fv):
            s_int = str(int(fv))
            if s_int in valid_labels:
                return s_int
    except Exception:
        pass
    return s


def _build_cv_splits(
    train_df: pd.DataFrame,
    y_train: np.ndarray,
    cfg: ExperimentConfig,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], str]:
    """cfg.split_method와 100% 일치하는 누수 없는 내부 K-Fold 분할을 생성합니다."""
    n_tr = len(train_df)
    k_folds = max(2, min(8, n_tr // 2, int(cfg.num_bag_folds or 5)))

    # 1) 그룹 분할 (GroupKFold / StratifiedGroupKFold)
    if cfg.split_method == "group" and cfg.group_col and cfg.group_col in train_df.columns:
        groups = train_df[cfg.group_col].fillna("_MISSING_").astype(str).to_numpy()
        n_groups = len(np.unique(groups))
        if n_groups >= 2:
            k_g = min(k_folds, n_groups)
            if cfg.problem_type != "regression" and StratifiedGroupKFold is not None:
                splitter = StratifiedGroupKFold(n_splits=k_g)
                splits = [(tr, va) for tr, va in splitter.split(train_df, y_train.astype(int), groups) if len(tr) >= 2 and len(va) >= 1]
                if splits:
                    return splits, f"StratifiedGroupKFold({len(splits)})"
            splitter = GroupKFold(n_splits=k_g)
            splits = [(tr, va) for tr, va in splitter.split(train_df, y_train, groups) if len(tr) >= 2 and len(va) >= 1]
            if splits:
                return splits, f"GroupKFold({len(splits)})"

    # 2) 시계열 분할 (TimeSeriesSplit — 시간순 정렬 유지, 미래 유출 차단)
    if cfg.split_method == "time" and cfg.time_col and cfg.time_col in train_df.columns:
        k_t = min(k_folds, max(2, n_tr // 4))
        tss = TimeSeriesSplit(n_splits=k_t)
        splits = [(tr, va) for tr, va in tss.split(train_df) if len(tr) >= 3 and len(va) >= 1]
        if splits:
            return splits, f"TimeSeriesSplit({len(splits)})"

    # 3) 분류 층화 분할 (StratifiedKFold)
    if cfg.problem_type != "regression":
        _, cls_cnts = np.unique(y_train.astype(int), return_counts=True)
        min_cls_cnt = int(cls_cnts.min()) if len(cls_cnts) > 0 else 2
        if min_cls_cnt >= 2:
            k_s = min(k_folds, min_cls_cnt)
            skf = StratifiedKFold(n_splits=k_s, shuffle=True, random_state=cfg.random_seed)
            return list(skf.split(train_df, y_train.astype(int))), f"StratifiedKFold({k_s})"

    # 4) 기본 KFold
    kf = KFold(n_splits=k_folds, shuffle=True, random_state=cfg.random_seed)
    return list(kf.split(train_df)), f"KFold({k_folds})"


# =====================================================================
# 7. 순열 변수 중요도 (10회 반복 + 비모수 p-value + BH-FDR 보정)
# =====================================================================
def compute_permutation_importance(
    artifact: TrainedExperimentArtifact,
    eval_df: pd.DataFrame,
    model_name: Optional[str] = None,
    n_repeats: int = 10,
    max_rows: int = 400,
) -> List[Dict[str, Any]]:
    """
    홀드아웃(Test) 데이터에서 10회 순열 반복, 비모수 순열 p-value 및 BH-FDR q-value를 산출합니다.
    """
    cfg = artifact.cfg
    target_col = cfg.target
    feature_cols = [c for c in artifact.feature_cols if c in eval_df.columns]
    if not feature_cols or eval_df.empty or target_col not in eval_df.columns:
        return []

    work = eval_df.dropna(subset=[target_col]).copy()
    if cfg.problem_type == "regression":
        work[target_col] = pd.to_numeric(work[target_col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        work = work.dropna(subset=[target_col])
    if len(work) < 5:
        return []

    # 분류는 계층화 표본 추출, 회귀는 무작위 추출
    if len(work) > max_rows:
        if cfg.problem_type != "regression":
            parts = []
            for _, grp in work.groupby(work[target_col].astype(str)):
                n_take = max(1, int(round(len(grp) / len(work) * max_rows)))
                parts.append(grp.sample(n=min(len(grp), n_take), random_state=cfg.random_seed))
            eval_sub = pd.concat(parts, ignore_index=True)
        else:
            eval_sub = work.sample(n=max_rows, random_state=cfg.random_seed).reset_index(drop=True)
    else:
        eval_sub = work.reset_index(drop=True)

    if cfg.problem_type == "regression":
        y_sub = eval_sub[target_col].to_numpy(dtype=float)
        base_pred = artifact.predict(eval_sub, model_name=model_name)
    else:
        valid_set = set(artifact.class_labels)
        lmap = {lbl: i for i, lbl in enumerate(artifact.class_labels)}
        y_sub = np.array([lmap.get(_normalize_target_str(v, valid_set), 0) for v in eval_sub[target_col]], dtype=int)
        base_pred = artifact.predict_proba(eval_sub, model_name=model_name)

    base_sc = compute_eval_score(y_sub, base_pred, cfg.problem_type, cfg.eval_metric, threshold=artifact.decision_threshold)
    rng_pi = np.random.default_rng(cfg.random_seed + 99)
    n_rep = max(5, int(n_repeats))

    fi_rows: List[Dict[str, Any]] = []
    raw_pvals: List[float] = []

    for col in feature_cols:
        drops: List[float] = []
        orig_vals = eval_sub[col].to_numpy().copy()
        for _ in range(n_rep):
            perm_df = eval_sub.copy()
            perm_df[col] = rng_pi.permutation(orig_vals)
            p_out = artifact.predict(perm_df, model_name=model_name) if cfg.problem_type == "regression" else artifact.predict_proba(perm_df, model_name=model_name)
            p_sc = compute_eval_score(y_sub, p_out, cfg.problem_type, cfg.eval_metric, threshold=artifact.decision_threshold)
            drops.append(float(base_sc - p_sc))

        drops_arr = np.asarray(drops, dtype=float)
        imp_mean = float(np.mean(drops_arr))
        imp_sd = float(np.std(drops_arr, ddof=1)) if len(drops_arr) > 1 else 0.0
        # 비모수 순열 p-value: 기여도(drop <= 0)가 나온 비율 기반 (imp_sd==0에서도 임의 t=5.0 왜곡 없음)
        n_nonpos = int(np.sum(drops_arr <= 0.0))
        p_perm = float((n_nonpos + 1) / (n_rep + 1))
        # 분산이 양수이면 단측 t-검정과 결합해 보수적 최댓값 사용
        if imp_sd > 1e-12 and imp_mean > 0:
            t_st = imp_mean / (imp_sd / np.sqrt(len(drops_arr)))
            p_t = float(stats.t.sf(t_st, df=len(drops_arr) - 1))
            p_v = max(p_t, p_perm * 0.5) if n_nonpos == 0 else max(p_t, p_perm)
        else:
            p_v = p_perm if imp_mean > 0 else 1.0

        raw_pvals.append(p_v)
        fi_rows.append({
            "feature": col,
            "importance": round(imp_mean, 5),
            "stddev": round(imp_sd, 5),
            "p_value": round(float(min(1.0, max(0.0, p_v))), 5),
        })

    q_vals = omt_stats.bh_fdr_correction(raw_pvals)
    for row, qv in zip(fi_rows, q_vals):
        row["q_value"] = round(float(qv), 5)
        row["is_significant"] = bool(qv < 0.05 and row["importance"] > 0)

    fi_rows.sort(key=lambda r: r["importance"], reverse=True)
    return fi_rows


# =====================================================================
# 8. 통합 AutoML 실험 실행 함수 (run_automl_experiment)
# =====================================================================
def run_automl_experiment(
    df: pd.DataFrame,
    cfg: ExperimentConfig,
    save_dir: Optional[str] = None,
    progress_callback: Optional[Callable[[float, str, List[Dict[str, Any]]], None]] = None,
) -> Tuple[TrainedExperimentArtifact, Dict[str, Any]]:
    """
    Open Minitab × AutoML 통합 멀티모델 학습·스태킹·통계검증 파이프라인을 실행합니다.
    """
    # 호출자 cfg 변이 방지용 방어 복사
    cfg = copy.deepcopy(cfg)
    cfg.eval_metric = normalize_eval_metric(cfg.eval_metric, cfg.problem_type)

    # 0. 정책 검증 강제 (config/policy.json)
    lint = lint_and_estimate_config(cfg, n_rows=len(df), n_features=max(1, df.shape[1] - 1))
    if not lint["valid"]:
        raise ValueError("설정 정책 검증 실패: " + " / ".join(lint["errors"]))

    acquired = _JOB_SEMAPHORE.acquire(timeout=30.0)
    if not acquired:
        raise RuntimeError("동시 실행 가능한 최대 AutoML 학습 작업 수를 초과했습니다. 잠시 후 다시 시도해 주세요.")

    try:
        return _run_automl_experiment_core(df, cfg, save_dir=save_dir, progress_callback=progress_callback)
    finally:
        _JOB_SEMAPHORE.release()


def _run_automl_experiment_core(
    df: pd.DataFrame,
    cfg: ExperimentConfig,
    save_dir: Optional[str] = None,
    progress_callback: Optional[Callable[[float, str, List[Dict[str, Any]]], None]] = None,
) -> Tuple[TrainedExperimentArtifact, Dict[str, Any]]:
    t0 = time.perf_counter()

    # 1. 연산 장치 검증 (GPU 불가 시 CPU 자동 안전 폴백)
    dev_status = resolve_and_verify_device(cfg.device_preference)
    use_gpu = (dev_status.effective_mode == "gpu")
    n_jobs = max(1, int(dev_status.allocated_cpus))

    # 2. 데이터 정제 (중복 컬럼 제거, 타깃 결측/비수치 제거)
    work_df = df.loc[:, ~df.columns.duplicated()].copy()
    if cfg.target not in work_df.columns:
        raise ValueError(f"타깃 열 '{cfg.target}'을 데이터에서 찾을 수 없습니다.")

    clean_df = work_df.dropna(subset=[cfg.target]).copy()
    if cfg.problem_type == "regression":
        clean_df[cfg.target] = pd.to_numeric(clean_df[cfg.target], errors="coerce").replace([np.inf, -np.inf], np.nan)
        clean_df = clean_df.dropna(subset=[cfg.target])
    clean_df = clean_df.reset_index(drop=True)

    if len(clean_df) < 10:
        raise ValueError(f"타깃 정제 후 유효 행이 {len(clean_df)}행뿐입니다 (최소 10행 이상 필요).")

    ignore_set = set(cfg.ignore_columns or [])
    ignore_set.add(cfg.target)
    if cfg.time_col:
        ignore_set.add(cfg.time_col)
    if cfg.group_col:
        ignore_set.add(cfg.group_col)

    feature_cols = [c for c in clean_df.columns if c not in ignore_set]
    if not feature_cols:
        raise ValueError("제외 열 설정 후 학습에 사용할 입력 변수(Feature)가 0개입니다. 제외 열 설정을 완화해 주세요.")

    # Hold-out 분할 (원본 행 인덱스 보존)
    train_df, test_df, split_desc = split_train_test(clean_df, cfg)
    test_row_indices = test_df.index.tolist()
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    # 타깃 인코딩 (Train Data에서만 클래스/범위 추출 — Leakage 차단)
    class_labels: List[str] = []
    positive_class: Optional[str] = None
    target_stats: Dict[str, float] = {}

    if cfg.problem_type == "regression":
        y_train_raw = train_df[cfg.target].to_numpy(dtype=float)
        y_test_raw = test_df[cfg.target].to_numpy(dtype=float)
        target_stats = {
            "min": float(np.min(y_train_raw)),
            "max": float(np.max(y_train_raw)),
            "median": float(np.median(y_train_raw)),
            "mean": float(np.mean(y_train_raw)),
            "std": float(np.std(y_train_raw, ddof=1)) if len(y_train_raw) > 1 else 1.0,
        }
        if cfg.target_transform == "log1p" and np.min(y_train_raw) >= 0:
            y_train = np.log1p(y_train_raw)
        else:
            cfg.target_transform = "none"
            y_train = y_train_raw
        n_classes = 1
    else:
        class_labels = _resolve_class_labels(train_df[cfg.target], cfg.problem_type, positive_class=cfg.positive_class)
        if len(class_labels) < 2:
            raise ValueError(f"Train Data에 타깃 클래스가 {len(class_labels)}개뿐이어서 분류 모델을 학습할 수 없습니다.")
        if cfg.problem_type == "binary":
            positive_class = class_labels[1]
            cfg.positive_class = positive_class
        valid_set = set(class_labels)
        label_to_idx = {lbl: i for i, lbl in enumerate(class_labels)}
        y_train = np.array([label_to_idx[_normalize_target_str(v, valid_set)] for v in train_df[cfg.target]], dtype=int)
        # 테스트셋에 학습에 없던 클래스가 있으면 경고성 필터링(유효 행만 평가)
        test_norm = [_normalize_target_str(v, valid_set) for v in test_df[cfg.target]]
        known_mask = np.array([v in label_to_idx for v in test_norm], dtype=bool)
        if not np.all(known_mask) and np.sum(known_mask) >= 2:
            test_df = test_df.loc[known_mask].reset_index(drop=True)
            test_norm = [v for v, m in zip(test_norm, known_mask) if m]
        y_test_raw = np.array([label_to_idx.get(v, 0) for v in test_norm], dtype=int)
        n_classes = len(class_labels)

    # 불균형 샘플 가중치
    sample_weight = None
    if cfg.problem_type != "regression" and cfg.sample_weight_strategy == "balance_weight":
        vals, cnts = np.unique(y_train, return_counts=True)
        total_n = len(y_train)
        w_map = {int(v): total_n / (len(vals) * max(1, int(c))) for v, c in zip(vals, cnts)}
        sample_weight = np.array([w_map[int(v)] for v in y_train], dtype=float)

    # What-if / 역설계용 피처 범위 기록 (Train Data 기준, 0/1 변환 반영, 결측 'nan' 제외, 정수 여부 판별)
    bin_cols_ranges = list(getattr(cfg, "binary_str_to_num_cols", []) or [])
    train_for_ranges = coerce_binary_cols_to_numeric(train_df, bin_cols_ranges) if bin_cols_ranges else train_df
    feature_ranges: Dict[str, Dict[str, Any]] = {}
    for c in feature_cols:
        s_col = train_for_ranges[c]
        if pd.api.types.is_numeric_dtype(s_col) and not pd.api.types.is_bool_dtype(s_col):
            s_num = pd.to_numeric(s_col, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
            arr_n = s_num.to_numpy(dtype=float)
            is_int = bool(
                len(arr_n) > 0
                and (pd.api.types.is_integer_dtype(s_col) or np.all(np.isclose(arr_n, np.round(arr_n))))
            )
            feature_ranges[c] = {
                "type": "numeric",
                "is_integer": is_int,
                "min": float(s_num.min()) if not s_num.empty else 0.0,
                "max": float(s_num.max()) if not s_num.empty else 1.0,
                "median": float(s_num.median()) if not s_num.empty else 0.0,
                "mean": float(s_num.mean()) if not s_num.empty else 0.0,
                "std": float(s_num.std(ddof=1)) if len(s_num) > 1 else 0.1,
            }
        else:
            cats_c = s_col.dropna().astype(str).value_counts().index.tolist()
            feature_ranges[c] = {
                "type": "categorical",
                "categories": cats_c[:25] if cats_c else ["기본값"],
                "default": cats_c[0] if cats_c else "기본값",
            }

    # 3. 내부 K-Fold 교차검증 분할 생성 (cfg.split_method와 100% 일치!)
    cv_splits, cv_desc = _build_cv_splits(train_df, y_train, cfg)
    n_tr = len(train_df)

    excl_upper = {str(x).upper() for x in (cfg.excluded_model_types or [])}
    raw_fams = [
        ("NN_TORCH" if str(m).upper() == "FASTAI" else str(m).upper())
        for m in (cfg.included_model_types or ["GBM", "CAT", "XGB", "RF", "XT", "LR"])
        if str(m).upper() not in excl_upper
    ]
    # FASTAI 중복 제거 및 순서 보존
    active_families = list(dict.fromkeys(raw_fams))
    if not active_families:
        active_families = ["GBM", "RF", "LR"]

    models_by_name: Dict[str, List[FoldModelPipeline]] = {}
    oof_preds: Dict[str, np.ndarray] = {}
    oof_mask_by_model: Dict[str, np.ndarray] = {}
    test_raw_by_model: Dict[str, np.ndarray] = {}
    meta_by_model: Dict[str, Dict[str, Any]] = {}
    live_models: List[Dict[str, Any]] = []

    total_steps = len(active_families) + 2
    for idx_m, fam in enumerate(active_families):
        disp_name = _get_display_name(fam)
        if progress_callback:
            progress_callback(
                (idx_m + 0.15) / total_steps,
                f"모델 학습 중 ({idx_m + 1}/{len(active_families)}): {disp_name} [{cv_desc}]...",
                live_models,
            )

        fam_params = copy.deepcopy(cfg.custom_hyperparameters.get(fam, {}))
        fit_t0 = time.perf_counter()

        # HPO 활성화 시 첫 번째 fold로 경량 후보 탐색 (신경망은 탐색 시 n_ensemble=1로 고속화)
        if cfg.hpo_enabled and fam in ("GBM", "XGB", "CAT", "RF", "XT", "LR", "NN_TORCH") and cv_splits:
            tr0, va0 = cv_splits[0]
            hpo_candidates = _get_hpo_candidates(fam, fam_params)
            best_hp, best_sc = fam_params, -1e18
            y_va_eval = np.expm1(np.clip(y_train[va0], -10.0, 20.0)) if (cfg.problem_type == "regression" and cfg.target_transform == "log1p") else y_train[va0]
            sw_tr0 = sample_weight[tr0] if sample_weight is not None else None
            for cand_i, cand_p in enumerate(hpo_candidates[: max(2, min(5, cfg.hpo_num_trials))]):
                try:
                    search_p = {**cand_p, "n_ensemble": 1, "max_epochs": min(110, int(cand_p.get("max_epochs", 140)))} if fam == "NN_TORCH" else cand_p
                    p_pipe = FoldModelPipeline(
                        fam,
                        cfg.problem_type,
                        n_classes,
                        params=search_p,
                        seed=cfg.random_seed + cand_i,
                        n_jobs=n_jobs,
                        use_gpu=use_gpu,
                        preprocess_cfg=_extract_preprocess_cfg(cfg),
                    )
                    p_pipe.fit(train_df.iloc[tr0], y_train[tr0], feature_cols, sample_weight=sw_tr0)
                    pred_v = p_pipe.predict_raw(train_df.iloc[va0])
                    if cfg.problem_type == "regression" and cfg.target_transform == "log1p":
                        pred_v = np.expm1(np.clip(pred_v, -10.0, 20.0))
                    sc = compute_eval_score(y_va_eval, pred_v, cfg.problem_type, cfg.eval_metric)
                    if sc > best_sc:
                        best_sc, best_hp = sc, cand_p
                except Exception:
                    continue
            fam_params = best_hp

        fold_models: List[FoldModelPipeline] = []
        oof_mat = np.zeros((n_tr, n_classes if cfg.problem_type == "multiclass" else 1), dtype=float)
        oof_seen = np.zeros(n_tr, dtype=bool)
        test_fold_preds: List[np.ndarray] = []

        prep_cfg_dict = _extract_preprocess_cfg(cfg)
        for f_i, (tr_idx, val_idx) in enumerate(cv_splits):
            sw_tr = sample_weight[tr_idx] if sample_weight is not None else None
            pipe = FoldModelPipeline(
                fam,
                cfg.problem_type,
                n_classes=n_classes,
                params=fam_params,
                seed=cfg.random_seed + f_i * 17 + idx_m * 101,
                n_jobs=n_jobs,
                use_gpu=use_gpu,
                preprocess_cfg=prep_cfg_dict,
            )
            pipe.fit(train_df.iloc[tr_idx], y_train[tr_idx], feature_cols, sample_weight=sw_tr)
            oof_mat[val_idx] = pipe.predict_raw(train_df.iloc[val_idx])
            oof_seen[val_idx] = True
            test_fold_preds.append(pipe.predict_raw(test_df))
            fold_models.append(pipe)

        fit_sec = time.perf_counter() - fit_t0

        # 추론 속도 측정 (ms / 1,000행)
        pred_t0 = time.perf_counter()
        _ = np.mean([fm.predict_raw(test_df) for fm in fold_models], axis=0)
        pred_ms_per_1k = ((time.perf_counter() - pred_t0) / max(1, len(test_df))) * 1000.0 * 1000.0

        test_mean_raw = np.mean(test_fold_preds, axis=0)
        models_by_name[disp_name] = fold_models
        oof_preds[disp_name] = oof_mat
        oof_mask_by_model[disp_name] = oof_seen
        test_raw_by_model[disp_name] = test_mean_raw
        meta_by_model[disp_name] = {
            "family": fam,
            "stack_level": 1,
            "fit_time_sec": round(fit_sec, 3),
            "pred_time_ms_per_1k": round(pred_ms_per_1k, 2),
        }

        # 진행 중 임시 점수 계산
        y_oof_eval = (
            np.expm1(np.clip(y_train[oof_seen], -10.0, 20.0))
            if (cfg.problem_type == "regression" and cfg.target_transform == "log1p")
            else y_train[oof_seen]
        )
        oof_eval_pred = (
            np.expm1(np.clip(oof_mat[oof_seen], -10.0, 20.0))
            if (cfg.problem_type == "regression" and cfg.target_transform == "log1p")
            else oof_mat[oof_seen]
        )
        tmp_val_sc = compute_eval_score(y_oof_eval, oof_eval_pred, cfg.problem_type, cfg.eval_metric)
        live_models.append({"model": disp_name, "score_val": round(tmp_val_sc, 5), "fit_time_sec": round(fit_sec, 2)})

    # 공통 OOF 유효 마스크 (TimeSeriesSplit에서 앞부분 제외 일관성 확보)
    common_oof_mask = np.ones(n_tr, dtype=bool)
    for m_mask in oof_mask_by_model.values():
        common_oof_mask &= m_mask
    if not np.any(common_oof_mask):
        common_oof_mask = np.ones(n_tr, dtype=bool)

    y_tr_eval_full = (
        np.expm1(np.clip(y_train[common_oof_mask], -10.0, 20.0))
        if (cfg.problem_type == "regression" and cfg.target_transform == "log1p")
        else y_train[common_oof_mask]
    )

    def _to_eval_scale(raw_arr: np.ndarray) -> np.ndarray:
        if cfg.problem_type == "regression" and cfg.target_transform == "log1p":
            return np.expm1(np.clip(raw_arr, -10.0, 20.0))
        return raw_arr

    # 4. Caruana Greedy WeightedEnsemble_L2 구성 (num_stack_levels >= 1 & 모델 2종 이상)
    ensemble_weights: Dict[str, float] = {}
    model_names = list(oof_preds.keys())

    if cfg.num_stack_levels >= 1 and len(model_names) >= 2:
        if progress_callback:
            progress_callback(
                (len(active_families) + 0.5) / total_steps,
                "Level-2 가중 앙상블(WeightedEnsemble_L2) 최적화 중...",
                live_models,
            )
        selected_counts = {m: 0 for m in model_names}
        current_sum = np.zeros_like(oof_preds[model_names[0]][common_oof_mask])
        for step in range(1, 21):
            best_m, best_sc = None, -1e18
            for m in model_names:
                cand = (current_sum + oof_preds[m][common_oof_mask]) / step
                sc = compute_eval_score(y_tr_eval_full, _to_eval_scale(cand), cfg.problem_type, cfg.eval_metric)
                if sc > best_sc:
                    best_sc, best_m = sc, m
            assert best_m is not None
            selected_counts[best_m] += 1
            current_sum = current_sum + oof_preds[best_m][common_oof_mask]

        total_picks = float(sum(selected_counts.values()))
        raw_w = {m: cnt / total_picks for m, cnt in selected_counts.items() if cnt > 0}
        # 합이 정확히 1.0이 되도록 정규화
        w_sum = sum(raw_w.values())
        ensemble_weights = {m: w / w_sum for m, w in raw_w.items()}

        oof_preds["WeightedEnsemble_L2"] = sum(w * oof_preds[m] for m, w in ensemble_weights.items())
        test_raw_by_model["WeightedEnsemble_L2"] = sum(w * test_raw_by_model[m] for m, w in ensemble_weights.items())
        meta_by_model["WeightedEnsemble_L2"] = {
            "family": "ENSEMBLE",
            "stack_level": 2,
            "fit_time_sec": round(sum(meta_by_model[m]["fit_time_sec"] for m in ensemble_weights) + 0.05, 3),
            "pred_time_ms_per_1k": round(sum(meta_by_model[m]["pred_time_ms_per_1k"] for m in ensemble_weights), 2),
        }

    # 5. 이진 분류 결정 임계값(Decision Threshold) OOF 최적화 ([0.05, 0.95], 리더보드에도 동일 적용!)
    prelim_scores = {
        m: compute_eval_score(y_tr_eval_full, _to_eval_scale(oof_preds[m][common_oof_mask]), cfg.problem_type, cfg.eval_metric)
        for m in oof_preds
    }
    prelim_best = max(prelim_scores, key=lambda k: prelim_scores[k])

    decision_threshold = 0.5
    if cfg.problem_type == "binary" and cfg.calibrate_decision_threshold:
        best_oof_vec = oof_preds[prelim_best][common_oof_mask].ravel()
        th_metric = cfg.eval_metric if cfg.eval_metric in ("f1", "f1_macro", "accuracy", "balanced_accuracy") else "f1"
        best_th_sc = -1e18
        for th in np.linspace(0.05, 0.95, 37):
            sc = compute_eval_score(y_tr_eval_full, best_oof_vec, "binary", th_metric, threshold=float(th))
            if sc > best_th_sc:
                best_th_sc = sc
                decision_threshold = round(float(th), 3)

    # 6. 최종 리더보드 생성 (모든 모델에 동일한 decision_threshold 적용해 불일치 제거!)
    leaderboard_rows: List[Dict[str, Any]] = []
    for m_name in oof_preds:
        val_sc = compute_eval_score(
            y_tr_eval_full,
            _to_eval_scale(oof_preds[m_name][common_oof_mask]),
            cfg.problem_type,
            cfg.eval_metric,
            threshold=decision_threshold,
        )
        test_sc = compute_eval_score(
            y_test_raw,
            _to_eval_scale(test_raw_by_model[m_name]),
            cfg.problem_type,
            cfg.eval_metric,
            threshold=decision_threshold,
        )
        meta_m = meta_by_model[m_name]
        leaderboard_rows.append({
            "model": m_name,
            "family": meta_m["family"],
            "stack_level": meta_m["stack_level"],
            "score_val": round(float(val_sc), 5),
            "score_test": round(float(test_sc), 5),
            "fit_time_sec": meta_m["fit_time_sec"],
            "pred_time_ms_per_1k": meta_m["pred_time_ms_per_1k"],
        })

    leaderboard_rows.sort(key=lambda r: r["score_val"], reverse=True)
    best_model_name = leaderboard_rows[0]["model"]

    # 대표 전처리기 (하위 호환 속성 및 실제 적용 전처리 요약 기록)
    first_models = next(iter(models_by_name.values()))
    rep_prep = first_models[0].preprocessor
    prep_summary = rep_prep.get_summary()
    cfg.resolved_numeric_scaler = str(prep_summary.get("numeric_scaler_resolved", ""))
    cfg.resolved_categorical_encoder = str(prep_summary.get("categorical_encoder_resolved", ""))

    artifact = TrainedExperimentArtifact(
        cfg=cfg,
        preprocessor=rep_prep,
        feature_cols=feature_cols,
        class_labels=class_labels,
        models_by_name=models_by_name,
        ensemble_weights=ensemble_weights,
        best_model_name=best_model_name,
        decision_threshold=decision_threshold,
        feature_ranges=feature_ranges,
        backend_name=_get_backend_label(),
        positive_class=positive_class,
        target_stats=target_stats,
        test_row_indices=test_row_indices,
    )

    # 7. 테스트셋 상세 성능 산출
    y_test_pred = artifact.predict(test_df)
    y_test_prob = artifact.predict_proba(test_df) if cfg.problem_type != "regression" else None

    if cfg.problem_type == "regression":
        y_test_for_metric = y_test_raw
        y_pred_for_metric = y_test_pred.astype(float)
    else:
        lmap = {lbl: i for i, lbl in enumerate(class_labels)}
        y_test_for_metric = y_test_raw
        y_pred_for_metric = np.array([lmap.get(str(v), 0) for v in y_test_pred], dtype=int)

    detailed_metrics = compute_detailed_metrics(
        y_test_for_metric, y_pred_for_metric, y_test_prob, cfg.problem_type, class_labels=class_labels
    )

    # 8. 앙상블 vs 단일 고속 모델 TOST 동등성 검정 (순수 상대 스케일 / 분류 McNemar)
    tost_summary: Dict[str, Any] = {}
    single_models = [r for r in leaderboard_rows if r["stack_level"] == 1]
    if single_models:
        fast_row = min(single_models, key=lambda r: r["pred_time_ms_per_1k"])
        fast_m_name = fast_row["model"]
        if fast_m_name != best_model_name:
            best_row_lb = leaderboard_rows[0]
            if cfg.problem_type == "regression":
                pred_fast = artifact.predict(test_df, model_name=fast_m_name).astype(float)
                err_best = np.abs(y_test_for_metric - y_pred_for_metric)
                err_fast = np.abs(y_test_for_metric - pred_fast)
                delta_margin = max(1e-6, float(np.std(y_test_for_metric, ddof=1)) * 0.05)
                tost_res = omt_stats.test_tost_equivalence(err_best, err_fast, delta=delta_margin, paired=True)
                mcn_res = {}
            else:
                pred_fast_lbl = artifact.predict(test_df, model_name=fast_m_name)
                lmap = {lbl: i for i, lbl in enumerate(class_labels)}
                pred_fast_i = np.array([lmap.get(str(v), 0) for v in pred_fast_lbl], dtype=int)
                err_best = (y_test_for_metric != y_pred_for_metric).astype(float)
                err_fast = (y_test_for_metric != pred_fast_i).astype(float)
                tost_res = omt_stats.test_tost_equivalence(err_best, err_fast, delta=0.02, paired=True)
                mcn_res = omt_stats.test_mcnemar(y_test_for_metric, y_pred_for_metric, pred_fast_i)

            speedup = float(best_row_lb["pred_time_ms_per_1k"]) / max(0.01, float(fast_row["pred_time_ms_per_1k"]))
            tost_summary = {
                "best_model": best_model_name,
                "fast_model": fast_m_name,
                "speedup_ratio": round(max(1.0, speedup), 2),
                **tost_res,
                **({"mcnemar_p": round(float(mcn_res["p_value"]), 5)} if mcn_res else {}),
            }

    # 9. 순열 변수 중요도 (10회 반복 + 비모수 p-value + BH-FDR)
    if progress_callback:
        progress_callback(0.92, "순열 변수 중요도 및 통계적 유의성(BH-FDR) 분석 중...", live_models)
    fi_rows = compute_permutation_importance(artifact, test_df, model_name=best_model_name, n_repeats=10)

    # 신경망(MLP · Tabular ResNet) Epoch별 학습 곡선 및 수렴 진단 집계
    nn_diagnostics: Dict[str, Any] = {}
    nn_folds = models_by_name.get("NeuralNetMLP_BAG_L1") or []
    nn_ests = [fm.estimator for fm in nn_folds if isinstance(fm.estimator, TabularNeuralNetwork) and fm.estimator.loss_history_]
    if nn_ests:
        tr_lists = [e.loss_history_.get("train_loss", []) for e in nn_ests]
        va_lists = [e.loss_history_.get("val_loss", []) for e in nn_ests]
        max_ep_len = max((len(h) for h in tr_lists), default=0)
        tr_mean = [round(float(np.mean([h[i] for h in tr_lists if i < len(h)])), 5) for i in range(max_ep_len)]
        va_mean = [round(float(np.mean([h[i] for h in va_lists if i < len(h)])), 5) for i in range(max_ep_len)]
        va_std = [round(float(np.std([h[i] for h in va_lists if i < len(h)])), 5) for i in range(max_ep_len)]
        first_nn = nn_ests[0]
        first_prep = nn_folds[0].preprocessor
        cat_emb_details = [
            {"col": c, "card": int(card), "dim": int(dim)}
            for c, (card, dim) in zip(first_prep.cat_cols, first_nn.cat_embed_dims_)
        ]
        nn_diagnostics = {
            "available": True,
            "epochs": list(range(1, max_ep_len + 1)),
            "train_loss": tr_mean,
            "val_loss": va_mean,
            "val_loss_std": va_std,
            "best_epoch": int(round(float(np.mean([e.best_epoch_ for e in nn_ests])))),
            "converged_folds": int(sum(1 for e in nn_ests if e.converged_)),
            "total_folds": int(len(nn_ests)),
            "architecture": dict(first_nn.architecture_summary_),
            "cat_embeddings": cat_emb_details,
        }

    elapsed = round(time.perf_counter() - t0, 2)
    summary_dict: Dict[str, Any] = {
        "backend": artifact.backend_name,
        "problem_type": cfg.problem_type,
        "target": cfg.target,
        "positive_class": positive_class,
        "target_stats": target_stats,
        "eval_metric": cfg.eval_metric,
        "split_description": f"{split_desc} · 내부 검증: {cv_desc}",
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "feature_columns": feature_cols,
        "class_labels": class_labels,
        "decision_threshold": decision_threshold,
        "device_status": dev_status.to_dict(),
        "best_model": best_model_name,
        "ensemble_weights": {k: round(float(v), 4) for k, v in ensemble_weights.items()},
        "leaderboard": leaderboard_rows,
        "test_metrics": detailed_metrics,
        "feature_importance": fi_rows,
        "model_equivalence_tost": tost_summary,
        "feature_ranges": feature_ranges,
        "preprocessing": prep_summary,
        "nn_diagnostics": nn_diagnostics,
        "domain_context": {
            "dataset_description": getattr(cfg, "dataset_description", ""),
            "column_descriptions": getattr(cfg, "column_descriptions", {}),
        },
        "feature_engineering": {
            "mode": getattr(cfg, "feature_engineering_mode", "off"),
            "adopted_count": len(getattr(cfg, "engineered_features", []) or []),
            "features": list(getattr(cfg, "engineered_features", []) or []),
        },
        "elapsed_sec": elapsed,
        "config": cfg.to_dict(),
        "test_predictions_sample": {
            "y_true": y_test_for_metric[:500].tolist(),
            "y_pred": y_pred_for_metric[:500].tolist(),
            "y_prob": (y_test_prob[:500].tolist() if y_test_prob is not None else None),
        },
    }
    summary_dict["post_recommendations"] = generate_post_recommendations(summary_dict)

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        with open(os.path.join(save_dir, "artifact.pkl"), "wb") as f:
            pickle.dump(artifact, f)

    if progress_callback:
        progress_callback(1.0, f"학습 및 통계 검증 완료! (최고 모델: {best_model_name})", live_models)

    return artifact, summary_dict


# =====================================================================
# 9. 위저드용 모델별 상세 평가 · 학습 곡선 · 개별 모델 튜닝 비교기
# =====================================================================
def _extract_holdout_split(df: pd.DataFrame, artifact: TrainedExperimentArtifact) -> Tuple[pd.DataFrame, pd.DataFrame, str]:
    """아티팩트에 저장된 test_row_indices로 동일 홀드아웃셋을 복원합니다 (재분할 누수 방지)."""
    cfg = artifact.cfg
    clean_df = df.dropna(subset=[cfg.target]).copy()
    if cfg.problem_type == "regression":
        clean_df[cfg.target] = pd.to_numeric(clean_df[cfg.target], errors="coerce").replace([np.inf, -np.inf], np.nan)
        clean_df = clean_df.dropna(subset=[cfg.target])
    clean_df = clean_df.reset_index(drop=True)

    saved_idx = getattr(artifact, "test_row_indices", None)
    if saved_idx and max(saved_idx) < len(clean_df) and len(saved_idx) >= 2:
        test_mask = np.zeros(len(clean_df), dtype=bool)
        test_mask[saved_idx] = True
        if test_mask.sum() >= 2 and (~test_mask).sum() >= 4:
            return clean_df.loc[~test_mask].reset_index(drop=True), clean_df.loc[test_mask].reset_index(drop=True), f"저장된 동일 Test Data ({int(test_mask.sum())}행)"
    return split_train_test(clean_df, cfg)


def evaluate_model_metrics(
    artifact: TrainedExperimentArtifact,
    df: pd.DataFrame,
    model_name: Optional[str] = None,
) -> Dict[str, Any]:
    """특정 모델의 Test Data 상세 성능(혼동행렬, 클래스 리포트, 잔차, 예측표)을 계산합니다."""
    cfg = artifact.cfg
    use_model = model_name or artifact.best_model_name
    _, test_df, split_desc = _extract_holdout_split(df, artifact)

    y_pred_out = artifact.predict(test_df, model_name=use_model)
    y_prob = artifact.predict_proba(test_df, model_name=use_model) if cfg.problem_type != "regression" else None

    pred_df = test_df[[c for c in artifact.feature_cols[:6] if c in test_df.columns]].copy()
    pred_df["실제값"] = test_df[cfg.target].values
    pred_df["AI_예측값"] = y_pred_out

    if cfg.problem_type == "regression":
        y_true_num = pd.to_numeric(test_df[cfg.target], errors="coerce").to_numpy(dtype=float)
        y_pred_num = np.asarray(y_pred_out, dtype=float).ravel()
        residuals = y_true_num - y_pred_num
        pred_df["오차(실제-예측)"] = np.round(residuals, 4)
        det = compute_detailed_metrics(y_true_num, y_pred_num, None, "regression")
        score_test = compute_eval_score(y_true_num, y_pred_num, "regression", cfg.eval_metric)
        return {
            "model_name": use_model,
            "problem_type": "regression",
            "split_description": split_desc,
            "n_test": int(len(test_df)),
            "score_test": round(float(score_test), 5),
            "detailed_metrics": det,
            "y_true": y_true_num.tolist(),
            "y_pred": y_pred_num.tolist(),
            "y_prob": None,
            "residuals": residuals.tolist(),
            "class_labels": [],
            "confusion_matrix": [],
            "class_report": [],
            "pred_df": pred_df,
        }

    labels = artifact.class_labels or sorted(test_df[cfg.target].astype(str).unique().tolist())
    valid_set = set(labels)
    lmap = {lbl: i for i, lbl in enumerate(labels)}
    y_true_int = np.array([lmap.get(_normalize_target_str(v, valid_set), 0) for v in test_df[cfg.target]], dtype=int)
    y_pred_int = np.array([lmap.get(_normalize_target_str(v, valid_set), 0) for v in y_pred_out], dtype=int)

    if cfg.problem_type == "binary" and y_prob is not None:
        pred_df["양성_확률"] = np.round(np.asarray(y_prob, dtype=float).ravel(), 4)
    elif cfg.problem_type == "multiclass" and y_prob is not None and np.asarray(y_prob).ndim == 2:
        pred_df["최대_예측확률"] = np.round(np.max(np.asarray(y_prob, dtype=float), axis=1), 4)
    pred_df["정오답"] = np.where(y_true_int == y_pred_int, "정답", "오답")

    det = compute_detailed_metrics(y_true_int, y_pred_int, y_prob, cfg.problem_type, class_labels=labels)
    score_test = compute_eval_score(
        y_true_int,
        y_prob if y_prob is not None else y_pred_int,
        cfg.problem_type,
        cfg.eval_metric,
        threshold=artifact.decision_threshold,
    )

    n_cls = len(labels)
    cm = sk_metrics.confusion_matrix(y_true_int, y_pred_int, labels=list(range(n_cls)))
    prec_arr, rec_arr, f1_arr, sup_arr = sk_metrics.precision_recall_fscore_support(
        y_true_int, y_pred_int, labels=list(range(n_cls)), zero_division=0
    )
    cls_report = [
        {
            "class": labels[c_i],
            "precision": round(float(prec_arr[c_i]), 4),
            "recall": round(float(rec_arr[c_i]), 4),
            "f1": round(float(f1_arr[c_i]), 4),
            "support": int(sup_arr[c_i]),
        }
        for c_i in range(n_cls)
    ]

    return {
        "model_name": use_model,
        "problem_type": cfg.problem_type,
        "split_description": split_desc,
        "n_test": int(len(test_df)),
        "score_test": round(float(score_test), 5),
        "detailed_metrics": det,
        "y_true": y_true_int.tolist(),
        "y_pred": y_pred_int.tolist(),
        "y_prob": (np.asarray(y_prob, dtype=float).tolist() if y_prob is not None else None),
        "residuals": [],
        "class_labels": labels,
        "confusion_matrix": cm.tolist(),
        "class_report": cls_report,
        "decision_threshold": float(artifact.decision_threshold),
        "pred_df": pred_df,
    }


def _infer_family_from_model_name(model_name: str, ensemble_weights: Optional[Dict[str, float]] = None) -> str:
    target = model_name
    if target == "WeightedEnsemble_L2" and ensemble_weights:
        target = max(ensemble_weights.items(), key=lambda kv: kv[1])[0]
    low = str(target).lower()
    if "lightgbm" in low or "histgbm" in low or "gbm" in low:
        return "GBM"
    if "xgboost" in low or "xgb" in low:
        return "XGB"
    if "catboost" in low or "cat" in low:
        return "CAT"
    if "randomforest" in low or "_rf" in low:
        return "RF"
    if "extratrees" in low or "_xt" in low:
        return "XT"
    if "kneighbors" in low or "knn" in low:
        return "KNN"
    if "neural" in low or "mlp" in low or "torch" in low:
        return "NN_TORCH"
    return "LR"


def compute_learning_curve(
    df: pd.DataFrame,
    cfg: ExperimentConfig,
    model_name: Optional[str] = None,
    ensemble_weights: Optional[Dict[str, float]] = None,
    decision_threshold: float = 0.5,
) -> Dict[str, Any]:
    """
    Train Data 내부 K-Fold 교차검증으로 학습 데이터 크기 증가에 따른
    Train vs Validation(CV) 성능 변화 곡선을 계산합니다 (Test셋 누수 없음, log1p/가중치/임계값 반영).
    """
    clean_df = df.dropna(subset=[cfg.target]).copy()
    if cfg.problem_type == "regression":
        clean_df[cfg.target] = pd.to_numeric(clean_df[cfg.target], errors="coerce").replace([np.inf, -np.inf], np.nan)
        clean_df = clean_df.dropna(subset=[cfg.target])
    clean_df = clean_df.reset_index(drop=True)
    if len(clean_df) < 20:
        return {"sizes": [], "train_scores": [], "val_scores": [], "metric_label": "점수"}

    train_df, _, _ = split_train_test(clean_df, cfg)
    train_df = train_df.reset_index(drop=True)
    if len(train_df) > 2000:
        train_df = train_df.sample(n=2000, random_state=cfg.random_seed).reset_index(drop=True)

    ignore_set = set(cfg.ignore_columns or []) | {cfg.target}
    if cfg.time_col:
        ignore_set.add(cfg.time_col)
    if cfg.group_col:
        ignore_set.add(cfg.group_col)
    feature_cols = [c for c in train_df.columns if c not in ignore_set]
    if not feature_cols:
        return {"sizes": [], "train_scores": [], "val_scores": [], "metric_label": "점수"}

    if cfg.problem_type == "regression":
        y_raw = train_df[cfg.target].to_numpy(dtype=float)
        use_log = (cfg.target_transform == "log1p" and np.min(y_raw) >= 0)
        y_all = np.log1p(y_raw) if use_log else y_raw
        n_classes = 1
        metric_use = "r2"
        metric_label = "설명력 점수 (R², 높을수록 좋음)"
    else:
        labels = _resolve_class_labels(train_df[cfg.target], cfg.problem_type, positive_class=cfg.positive_class)
        if len(labels) < 2:
            return {"sizes": [], "train_scores": [], "val_scores": [], "metric_label": "점수"}
        valid_set = set(labels)
        lmap = {lbl: i for i, lbl in enumerate(labels)}
        y_all = np.array([lmap[_normalize_target_str(v, valid_set)] for v in train_df[cfg.target]], dtype=int)
        n_classes = len(labels)
        use_log = False
        metric_use = "roc_auc" if cfg.problem_type == "binary" else "accuracy"
        metric_label = "구별력 점수 (ROC AUC)" if cfg.problem_type == "binary" else "정확도 (Accuracy)"

    # Train Data를 내부 80% 학습풀 / 20% 검증풀로 분리 (Test셋은 건드리지 않음)
    rng = np.random.default_rng(cfg.random_seed)
    n_tot = len(train_df)
    n_val = max(6, int(round(n_tot * 0.2)))
    perm = rng.permutation(n_tot)
    va_idx = perm[:n_val]
    tr_pool = perm[n_val:]
    val_df = train_df.iloc[va_idx].reset_index(drop=True)
    y_val_eval = np.expm1(np.clip(y_all[va_idx], -10.0, 20.0)) if use_log else y_all[va_idx]

    fam = _infer_family_from_model_name(model_name or "GBM", ensemble_weights)
    fam_params = copy.deepcopy(cfg.custom_hyperparameters.get(fam, {}))
    # 학습곡선 속도 최적화 (경량 estimator)
    if fam in ("GBM", "XGB"):
        fam_params["n_estimators"] = min(80, int(fam_params.get("n_estimators", 80)))
    elif fam == "CAT":
        fam_params["iterations"] = min(100, int(fam_params.get("iterations", 100)))
    elif fam in ("RF", "XT"):
        fam_params["n_estimators"] = min(60, int(fam_params.get("n_estimators", 60)))

    sizes, tr_scores, va_scores = [], [], []
    for frac in (0.2, 0.4, 0.6, 0.8, 1.0):
        m_n = max(10, int(round(len(tr_pool) * frac)))
        sub_idx = tr_pool[:m_n]
        sub_df = train_df.iloc[sub_idx].reset_index(drop=True)
        y_sub = y_all[sub_idx]
        if cfg.problem_type != "regression" and len(np.unique(y_sub)) < 2:
            continue

        sw = None
        if cfg.problem_type != "regression" and cfg.sample_weight_strategy == "balance_weight":
            uv, uc = np.unique(y_sub, return_counts=True)
            wmap = {int(v): len(y_sub) / (len(uv) * max(1, int(c))) for v, c in zip(uv, uc)}
            sw = np.array([wmap[int(v)] for v in y_sub], dtype=float)

        pipe = FoldModelPipeline(
            fam,
            cfg.problem_type,
            n_classes=n_classes,
            params=fam_params,
            seed=cfg.random_seed,
            n_jobs=2,
            preprocess_cfg=_extract_preprocess_cfg(cfg),
        )
        pipe.fit(sub_df, y_sub, feature_cols, sample_weight=sw)

        tr_p = pipe.predict_raw(sub_df)
        va_p = pipe.predict_raw(val_df)
        y_sub_eval = np.expm1(np.clip(y_sub, -10.0, 20.0)) if use_log else y_sub
        if use_log:
            tr_p = np.expm1(np.clip(tr_p, -10.0, 20.0))
            va_p = np.expm1(np.clip(va_p, -10.0, 20.0))

        tr_sc = compute_eval_score(y_sub_eval, tr_p, cfg.problem_type, metric_use, threshold=decision_threshold)
        va_sc = compute_eval_score(y_val_eval, va_p, cfg.problem_type, metric_use, threshold=decision_threshold)
        sizes.append(int(m_n))
        tr_scores.append(round(float(tr_sc), 4))
        va_scores.append(round(float(va_sc), 4))

    return {
        "sizes": sizes,
        "train_scores": tr_scores,
        "val_scores": va_scores,
        "metric_label": metric_label,
        "family": fam,
    }


def _get_hpo_candidates(fam: str, base_params: Dict[str, Any]) -> List[Dict[str, Any]]:
    """알고리즘별 실질 하이퍼파라미터 튜닝 후보 리스트를 생성합니다."""
    b = {k: v for k, v in (base_params or {}).items() if not str(k).startswith("_")}
    if fam == "GBM":
        return [
            {**b, "learning_rate": 0.03, "num_leaves": 15, "min_child_samples": 20, "n_estimators": 220},
            {**b, "learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 12, "n_estimators": 200},
            {**b, "learning_rate": 0.08, "num_leaves": 63, "min_child_samples": 8, "n_estimators": 160},
            {**b, "learning_rate": 0.03, "num_leaves": 31, "colsample_bytree": 0.7, "n_estimators": 260},
        ]
    if fam == "XGB":
        return [
            {**b, "learning_rate": 0.03, "max_depth": 3, "reg_lambda": 3.0, "n_estimators": 220},
            {**b, "learning_rate": 0.05, "max_depth": 5, "reg_lambda": 1.5, "n_estimators": 200},
            {**b, "learning_rate": 0.08, "max_depth": 7, "reg_lambda": 1.0, "n_estimators": 160},
            {**b, "learning_rate": 0.04, "max_depth": 4, "subsample": 0.75, "colsample_bytree": 0.75, "n_estimators": 240},
        ]
    if fam == "CAT":
        return [
            {**b, "learning_rate": 0.04, "depth": 4, "l2_leaf_reg": 6.0, "iterations": 280},
            {**b, "learning_rate": 0.06, "depth": 6, "l2_leaf_reg": 3.0, "iterations": 260},
            {**b, "learning_rate": 0.09, "depth": 7, "l2_leaf_reg": 1.5, "iterations": 220},
        ]
    if fam in ("RF", "XT"):
        return [
            {**b, "n_estimators": 180, "max_depth": 8, "min_samples_leaf": 4},
            {**b, "n_estimators": 220, "max_depth": 14, "min_samples_leaf": 2},
            {**b, "n_estimators": 260, "max_depth": None, "min_samples_leaf": 1},
        ]
    if fam == "LR":
        return [{**b, "C": 0.1}, {**b, "C": 1.0}, {**b, "C": 5.0}, {**b, "C": 20.0}]
    if fam == "KNN":
        return [{**b, "n_neighbors": 3}, {**b, "n_neighbors": 7}, {**b, "n_neighbors": 15}]
    if fam in ("NN_TORCH", "FASTAI"):
        return [
            {**b, "arch": "resnet", "hidden_layer_sizes": (128, 64), "activation": "silu", "dropout": 0.15, "weight_decay": 1e-3, "learning_rate_init": 2e-3},
            {**b, "arch": "resnet", "hidden_layer_sizes": (192, 128), "activation": "gelu", "dropout": 0.20, "weight_decay": 2e-3, "learning_rate_init": 1.5e-3},
            {**b, "arch": "mlp", "hidden_layer_sizes": (128, 64), "activation": "silu", "dropout": 0.15, "weight_decay": 1e-3, "learning_rate_init": 2e-3},
            {**b, "arch": "resnet", "hidden_layer_sizes": (64, 64), "activation": "relu", "dropout": 0.10, "weight_decay": 5e-4, "learning_rate_init": 3e-3},
        ]
    return [b]


def tune_model_and_compare(
    df: pd.DataFrame,
    artifact: TrainedExperimentArtifact,
    summary: Dict[str, Any],
    model_name: str,
) -> Dict[str, Any]:
    """
    선택한 모델의 실제 하이퍼파라미터를 CV로 탐색하고 조정 전/후를 비교합니다.
    - 개선 여부(improved)는 Hold-out Test가 아닌 교차검증(CV) 점수로 판정하여 Test 과적합을 차단합니다.
    - CV 점수가 개선된 경우에만 기존 모델을 갱신하고, 악화 시 기존 모델을 안전하게 보존합니다.
    """
    cfg = copy.deepcopy(artifact.cfg)
    target_key = model_name
    if target_key == "WeightedEnsemble_L2" and artifact.ensemble_weights:
        target_key = max(artifact.ensemble_weights.items(), key=lambda kv: kv[1])[0]
    if target_key not in artifact.models_by_name:
        target_key = next(iter(artifact.models_by_name.keys()))

    fam = _infer_family_from_model_name(target_key, artifact.ensemble_weights)
    before_eval = evaluate_model_metrics(artifact, df, model_name=model_name)

    before_lb_row = next((r for r in summary.get("leaderboard", []) if r.get("model") == model_name), {})
    before_val = float(before_lb_row.get("score_val", before_eval["score_test"]))
    before_te = float(before_eval["score_test"])
    before_target_row = next((r for r in summary.get("leaderboard", []) if r.get("model") == target_key), {})
    before_target_val = float(before_target_row.get("score_val", before_val))

    # 동일 홀드아웃 Train/Test 복원
    train_df, test_df, _ = _extract_holdout_split(df, artifact)
    feature_cols = artifact.feature_cols

    if cfg.problem_type == "regression":
        y_tr_raw = pd.to_numeric(train_df[cfg.target], errors="coerce").to_numpy(dtype=float)
        use_log = (cfg.target_transform == "log1p" and np.min(y_tr_raw) >= 0)
        if not use_log:
            cfg.target_transform = "none"
        y_tr = np.log1p(y_tr_raw) if use_log else y_tr_raw
        n_classes = 1
    else:
        valid_set = set(artifact.class_labels)
        lmap = {lbl: i for i, lbl in enumerate(artifact.class_labels)}
        y_tr = np.array([lmap.get(_normalize_target_str(v, valid_set), 0) for v in train_df[cfg.target]], dtype=int)
        n_classes = len(artifact.class_labels)
        use_log = False

    sw = None
    if cfg.problem_type != "regression" and cfg.sample_weight_strategy == "balance_weight":
        uv, uc = np.unique(y_tr, return_counts=True)
        wmap = {int(v): len(y_tr) / (len(uv) * max(1, int(c))) for v, c in zip(uv, uc)}
        sw = np.array([wmap[int(v)] for v in y_tr], dtype=float)

    cv_splits, _ = _build_cv_splits(train_df, y_tr, cfg)
    prev_params = copy.deepcopy(artifact.models_by_name[target_key][0].params if artifact.models_by_name[target_key] else {})
    candidates = _get_hpo_candidates(fam, prev_params)

    best_params = prev_params
    best_cv = -1e18
    best_folds: List[FoldModelPipeline] = []
    dev_tune = resolve_and_verify_device(cfg.device_preference)
    tune_use_gpu = (dev_tune.effective_mode == "gpu")
    tune_n_jobs = max(1, int(dev_tune.allocated_cpus))

    for c_idx, cand_p in enumerate(candidates):
        oof_mat = np.zeros((len(train_df), n_classes if cfg.problem_type == "multiclass" else 1), dtype=float)
        seen = np.zeros(len(train_df), dtype=bool)
        folds_list: List[FoldModelPipeline] = []
        for f_i, (tr_i, va_i) in enumerate(cv_splits):
            pipe = FoldModelPipeline(
                fam,
                cfg.problem_type,
                n_classes=n_classes,
                params=cand_p,
                seed=cfg.random_seed + f_i * 19 + c_idx * 7,
                n_jobs=tune_n_jobs,
                use_gpu=tune_use_gpu,
                preprocess_cfg=_extract_preprocess_cfg(cfg),
            )
            pipe.fit(train_df.iloc[tr_i], y_tr[tr_i], feature_cols, sample_weight=(sw[tr_i] if sw is not None else None))
            oof_mat[va_i] = pipe.predict_raw(train_df.iloc[va_i])
            seen[va_i] = True
            folds_list.append(pipe)

        y_ev = np.expm1(np.clip(y_tr[seen], -10.0, 20.0)) if use_log else y_tr[seen]
        p_ev = np.expm1(np.clip(oof_mat[seen], -10.0, 20.0)) if use_log else oof_mat[seen]
        sc_cv = compute_eval_score(y_ev, p_ev, cfg.problem_type, cfg.eval_metric, threshold=artifact.decision_threshold)
        if sc_cv > best_cv:
            best_cv = sc_cv
            best_params = cand_p
            best_folds = folds_list

    # 후보 튜닝 아티팩트 생성 및 평가
    cand_artifact = copy.deepcopy(artifact)
    cand_artifact.cfg.target_transform = cfg.target_transform
    cand_artifact.models_by_name[target_key] = best_folds
    cand_eval = evaluate_model_metrics(cand_artifact, df, model_name=model_name)
    cand_te = float(cand_eval["score_test"])

    # CV 기준 개선 판정 (Test 과적합 방지!)
    improved = bool(best_cv > before_target_val + 1e-6)

    updated_summary = copy.deepcopy(summary)
    if improved:
        updated_artifact = cand_artifact
        after_eval = cand_eval
        after_val = round(float(best_cv), 5)
        after_te = round(float(cand_te), 5)

        for r in updated_summary.get("leaderboard", []):
            if r.get("model") == target_key:
                r["score_val"] = after_val
                r["score_test"] = round(float(evaluate_model_metrics(updated_artifact, df, model_name=target_key)["score_test"]), 5)
            elif r.get("model") == model_name:
                r["score_test"] = after_te
                r["score_val"] = after_val
        updated_summary["leaderboard"] = sorted(
            updated_summary.get("leaderboard", []), key=lambda x: x.get("score_val", -1e9), reverse=True
        )
        updated_artifact.best_model_name = model_name
        updated_summary["best_model"] = model_name
        updated_summary["champion_model"] = model_name
        updated_summary["test_metrics"] = after_eval["detailed_metrics"]
        updated_summary["feature_importance"] = compute_permutation_importance(updated_artifact, test_df, model_name=model_name, n_repeats=10)
    else:
        # CV 미개선 시 기존 모델 안전 보존!
        updated_artifact = copy.deepcopy(artifact)
        after_eval = cand_eval  # 비교 차트에는 후보 결과를 표시하되, 실제 저장 모델은 기존 모델 유지
        after_val = round(float(best_cv), 5)
        after_te = round(float(cand_te), 5)

    all_keys = sorted(set(prev_params.keys()) | set(best_params.keys()))
    params_comp = [
        {
            "설정 항목": k,
            "조정 전 (Before)": str(prev_params.get(k, "기본값")),
            "조정 후보 (After)": str(best_params.get(k, "기본값")),
            "반영 여부": "✅ 적용됨" if improved else "보존(기존 유지)",
        }
        for k in all_keys
        if not str(k).startswith("_")
    ]

    return {
        "model_name": model_name,
        "tuned_target_key": target_key,
        "family": fam,
        "before_score_val": round(before_val, 5),
        "after_score_val": after_val,
        "before_score_test": round(before_te, 5),
        "after_score_test": after_te,
        "improved": improved,
        "applied_updated": improved,
        "before_eval": before_eval,
        "after_eval": after_eval,
        "params_comparison": params_comp,
        "updated_artifact": updated_artifact,
        "updated_summary": updated_summary,
    }
