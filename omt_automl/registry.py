# -*- coding: utf-8 -*-
"""
사내 멀티유저 실험 레지스트리 및 아티팩트 관리자 (omt_automl.registry)
- SQLite WAL 모드(automl_workspace/registry.sqlite3) + busy_timeout 기반 동시 접근 지원
- SHA-256 해시 기반 공용 Parquet 데이터셋 저장소로 중복 저장 방지 및 dtype 보존
- exp_id 정규식 + 경로 경계(is_relative_to) 검증으로 Path Traversal 원천 차단
- 임시 파일 + os.replace() 원자적 교체로 동시 읽기/쓰기 손상 방지
- 두 실험 간 동일 테스트셋 검증 기반 통계적 유의성/동등성(TOST, Paired, McNemar) 비교 제공
"""

import hashlib
import json
import math
import os
import pickle
import re
import shutil
import sqlite3
import tempfile
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import omt_stats
from omt_automl.schemas import ExperimentConfig
from omt_automl.stat_diagnosis import profile_and_diagnose_dataframe
from omt_automl.engine_runner import TrainedExperimentArtifact, run_automl_experiment


WORKSPACE_ROOT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "automl_workspace",
)
EXPERIMENTS_DIR = os.path.join(WORKSPACE_ROOT, "experiments")
DATASETS_DIR = os.path.join(WORKSPACE_ROOT, "datasets")
DB_PATH = os.path.join(WORKSPACE_ROOT, "registry.sqlite3")

_EXP_ID_RE = re.compile(r"^exp_\d{8}_\d{6}_[0-9a-f]{6}$")
_DB_INIT_LOCK = threading.Lock()
_DB_INITIALIZED = False

_INTERNAL_PATH_KEYS = ("summary_path", "artifact_path", "dataset_path", "diagnosis_path")


def _validate_exp_id(exp_id: Any) -> Optional[str]:
    """실험 ID 형식을 엄격 검증하여 Path Traversal을 차단합니다."""
    if not isinstance(exp_id, str):
        return None
    s = exp_id.strip()
    if not _EXP_ID_RE.match(s):
        return None
    return s


def _safe_exp_dir(exp_id: str) -> Optional[str]:
    valid_id = _validate_exp_id(exp_id)
    if not valid_id:
        return None
    base = Path(EXPERIMENTS_DIR).resolve()
    target = (base / valid_id).resolve()
    try:
        if not target.is_relative_to(base):
            return None
    except AttributeError:
        if not str(target).startswith(str(base)):
            return None
    return str(target)


def _to_rel_workspace_path(abs_path: str) -> str:
    """워크스페이스 이동/이관 호환성을 위해 WORKSPACE_ROOT 기준 상대 경로로 저장합니다."""
    try:
        return os.path.relpath(abs_path, WORKSPACE_ROOT).replace("\\", "/")
    except ValueError:
        return abs_path


def _resolve_workspace_path(stored_path: Optional[str]) -> Optional[str]:
    """DB에 저장된 상대/절대 경로를 WORKSPACE_ROOT 경계 내에서 안전하게 해석합니다."""
    if not stored_path:
        return None
    base = Path(WORKSPACE_ROOT).resolve()
    p = Path(stored_path)
    if not p.is_absolute():
        p = base / p
    resolved = p.resolve()
    try:
        if not resolved.is_relative_to(base):
            return None
    except AttributeError:
        if not str(resolved).startswith(str(base)):
            return None
    return str(resolved)


def _sanitize_json_obj(obj: Any) -> Any:
    """NaN/Inf 및 NumPy 스칼라를 표준 JSON 호환 타입으로 재귀 정제합니다."""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        fv = float(obj)
        return None if (math.isnan(fv) or math.isinf(fv)) else fv
    if isinstance(obj, str):
        return obj
    if isinstance(obj, dict):
        return {str(k): _sanitize_json_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_sanitize_json_obj(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _sanitize_json_obj(obj.tolist())
    return str(obj)


def _atomic_write_json(path: str, data: Any) -> None:
    """임시 파일 작성 후 os.replace()로 원자적 JSON 저장을 수행합니다."""
    parent = os.path.dirname(path)
    os.makedirs(parent, exist_ok=True)
    clean = _sanitize_json_obj(data)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(clean, f, ensure_ascii=False, indent=2, allow_nan=False)
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def _atomic_write_pickle(path: str, obj: Any) -> None:
    """임시 파일 작성 후 os.replace()로 원자적 바이너리 저장을 수행합니다."""
    parent = os.path.dirname(path)
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", suffix=".pkl", dir=parent)
    try:
        with os.fdopen(fd, "wb") as f:
            pickle.dump(obj, f)
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def _save_deduplicated_dataset(df: pd.DataFrame, fallback_dir: str) -> str:
    """
    데이터셋을 SHA-256 해시 기반 공용 Parquet 저장소에 중복 제거하여 저장합니다.
    pyarrow 미설치/직렬화 예외 시 실험 폴더 내 CSV로 안전 폴백합니다.
    """
    os.makedirs(DATASETS_DIR, exist_ok=True)
    try:
        # 열 이름 + dtype + 내용 해시로 동일 데이터셋 판별
        h = hashlib.sha256()
        h.update(("|".join(f"{c}:{df[c].dtype}" for c in df.columns)).encode("utf-8"))
        row_hashes = pd.util.hash_pandas_object(df, index=False).to_numpy()
        h.update(row_hashes.tobytes())
        digest = h.hexdigest()[:24]
        pq_path = os.path.join(DATASETS_DIR, f"ds_{digest}.parquet")
        if not os.path.exists(pq_path):
            fd, tmp_pq = tempfile.mkstemp(prefix=".tmp_", suffix=".parquet", dir=DATASETS_DIR)
            os.close(fd)
            try:
                df.to_parquet(tmp_pq, index=False, compression="snappy")
                os.replace(tmp_pq, pq_path)
            except Exception:
                if os.path.exists(tmp_pq):
                    os.remove(tmp_pq)
                raise
        return pq_path
    except Exception:
        csv_path = os.path.join(fallback_dir, "dataset.csv")
        df.to_csv(csv_path, index=False, encoding="utf-8-sig")
        return csv_path


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, timeout=15.0)
    conn.execute("PRAGMA busy_timeout=15000;")
    return conn


def _ensure_db() -> str:
    """SQLite WAL 데이터베이스 및 실험 테이블을 프로세스당 1회 초기화합니다."""
    global _DB_INITIALIZED
    if _DB_INITIALIZED and os.path.exists(DB_PATH):
        return DB_PATH
    with _DB_INIT_LOCK:
        if _DB_INITIALIZED and os.path.exists(DB_PATH):
            return DB_PATH
        os.makedirs(EXPERIMENTS_DIR, exist_ok=True)
        os.makedirs(DATASETS_DIR, exist_ok=True)
        conn = _connect()
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS experiments (
                    exp_id TEXT PRIMARY KEY,
                    exp_name TEXT,
                    owner TEXT,
                    status TEXT,
                    problem_type TEXT,
                    target_col TEXT,
                    eval_metric TEXT,
                    champion_model TEXT,
                    score_val REAL,
                    score_test REAL,
                    device_used TEXT,
                    device_fallback INTEGER,
                    n_rows INTEGER,
                    n_features INTEGER,
                    elapsed_sec REAL,
                    created_at TEXT,
                    config_json TEXT,
                    summary_path TEXT,
                    artifact_path TEXT,
                    dataset_path TEXT,
                    diagnosis_path TEXT
                )
                """
            )
            conn.commit()
            _DB_INITIALIZED = True
        finally:
            conn.close()
    return DB_PATH


def sanitize_experiment_meta_for_api(meta: Dict[str, Any]) -> Dict[str, Any]:
    """외부 REST API 응답에서 서버 내부 파일시스템 경로 필드를 제거합니다."""
    return {k: v for k, v in (meta or {}).items() if k not in _INTERNAL_PATH_KEYS}


def run_and_register_experiment(
    df: pd.DataFrame,
    config: ExperimentConfig,
    diagnosis: Optional[Dict[str, Any]] = None,
    progress_callback=None,
) -> Tuple[str, Dict[str, Any], TrainedExperimentArtifact]:
    """
    AutoML 실험을 수행하고 SQLite 레지스트리와 파일 아티팩트에 원자적으로 영구 등록합니다.
    """
    _ensure_db()
    exp_id = f"exp_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    exp_dir = _safe_exp_dir(exp_id)
    assert exp_dir is not None
    os.makedirs(exp_dir, exist_ok=True)

    try:
        if diagnosis is None:
            diagnosis = profile_and_diagnose_dataframe(
                df,
                target_col=config.target,
                problem_type=config.problem_type,
                lsl=config.lsl,
                usl=config.usl,
                target_val=config.target_goal_value,
            )

        # artifact.pkl 이중 저장 방지: engine_runner에는 save_dir=None 전달, registry가 원자적 저장 전담
        artifact, summary = run_automl_experiment(
            df=df,
            cfg=config,
            save_dir=None,
            progress_callback=progress_callback,
        )
        summary["exp_id"] = exp_id
        summary["exp_name"] = config.exp_name or f"{config.target}_{config.presets}"
        summary["owner"] = config.owner or "엔지니어"
        summary["champion_model"] = summary.get("best_model", "-")
        summary["created_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        summary_path = os.path.join(exp_dir, "summary.json")
        diagnosis_path = os.path.join(exp_dir, "diagnosis.json")
        artifact_path = os.path.join(exp_dir, "artifact.pkl")
        dataset_path = _save_deduplicated_dataset(df, exp_dir)

        _atomic_write_json(summary_path, summary)
        _atomic_write_json(diagnosis_path, diagnosis)
        _atomic_write_pickle(artifact_path, artifact)

        lb = summary.get("leaderboard", [])
        best_val = float(lb[0]["score_val"]) if lb else 0.0
        best_test = float(lb[0]["score_test"]) if lb else 0.0
        dev_status = summary.get("device_status", {})

        conn = _connect()
        try:
            conn.execute(
                """
                INSERT OR REPLACE INTO experiments (
                    exp_id, exp_name, owner, status, problem_type, target_col,
                    eval_metric, champion_model, score_val, score_test,
                    device_used, device_fallback, n_rows, n_features, elapsed_sec,
                    created_at, config_json, summary_path, artifact_path, dataset_path, diagnosis_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    exp_id,
                    summary["exp_name"],
                    summary["owner"],
                    "COMPLETED",
                    summary.get("problem_type", config.problem_type),
                    config.target,
                    summary.get("eval_metric", config.eval_metric),
                    summary.get("best_model", "-"),
                    best_val,
                    best_test,
                    dev_status.get("effective_mode", "cpu"),
                    1 if dev_status.get("fallback_triggered") else 0,
                    int(len(df)),
                    int(len(artifact.feature_cols)),
                    float(summary.get("elapsed_sec", 0.0)),
                    summary["created_at"],
                    json.dumps(_sanitize_json_obj(config.to_dict()), ensure_ascii=False),
                    _to_rel_workspace_path(summary_path),
                    _to_rel_workspace_path(artifact_path),
                    _to_rel_workspace_path(dataset_path),
                    _to_rel_workspace_path(diagnosis_path),
                ),
            )
            conn.commit()
        finally:
            conn.close()
    except Exception:
        # DB/저장 실패 시 고아 디렉토리 자동 롤백
        if os.path.exists(exp_dir):
            shutil.rmtree(exp_dir, ignore_errors=True)
        raise

    return exp_id, summary, artifact


def list_experiments(
    owner_filter: Optional[str] = None,
    problem_filter: Optional[str] = None,
    limit: int = 100,
) -> List[Dict[str, Any]]:
    """등록된 AutoML 실험 목록을 최신순으로 조회합니다."""
    _ensure_db()
    conn = _connect()
    conn.row_factory = sqlite3.Row
    try:
        query = "SELECT * FROM experiments WHERE 1=1"
        params: List[Any] = []
        if owner_filter and owner_filter != "ALL":
            query += " AND owner = ?"
            params.append(owner_filter)
        if problem_filter and problem_filter != "ALL":
            query += " AND problem_type = ?"
            params.append(problem_filter)
        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(max(1, min(500, int(limit))))
        rows = conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_experiment_bundle(exp_id: str) -> Optional[Dict[str, Any]]:
    """특정 실험 ID의 메타데이터, summary, diagnosis를 반환합니다."""
    valid_id = _validate_exp_id(exp_id)
    if not valid_id:
        return None
    _ensure_db()
    conn = _connect()
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute("SELECT * FROM experiments WHERE exp_id = ?", (valid_id,)).fetchone()
        if not row:
            return None
        meta = dict(row)
    finally:
        conn.close()

    # 저장된 상대/절대 경로를 안전하게 해석하여 meta에 절대경로 복원 (내부용)
    for k in _INTERNAL_PATH_KEYS:
        meta[k] = _resolve_workspace_path(meta.get(k))

    summary: Dict[str, Any] = {}
    diagnosis: Dict[str, Any] = {}
    if meta.get("summary_path") and os.path.exists(meta["summary_path"]):
        with open(meta["summary_path"], "r", encoding="utf-8") as f:
            summary = json.load(f)
    if meta.get("diagnosis_path") and os.path.exists(meta["diagnosis_path"]):
        with open(meta["diagnosis_path"], "r", encoding="utf-8") as f:
            diagnosis = json.load(f)

    return {
        "meta": meta,
        "summary": summary,
        "diagnosis": diagnosis,
    }


def load_experiment_artifact(exp_id: str) -> Optional[TrainedExperimentArtifact]:
    """저장된 실험의 모델 아티팩트 객체를 로드합니다."""
    bundle = get_experiment_bundle(exp_id)
    if not bundle:
        return None
    art_path = bundle["meta"].get("artifact_path")
    if art_path and os.path.exists(art_path):
        with open(art_path, "rb") as f:
            return pickle.load(f)
    return None


def load_experiment_dataframe(exp_id: str) -> Optional[pd.DataFrame]:
    """저장된 실험의 데이터프레임(Parquet 또는 레거시 CSV)을 로드합니다."""
    bundle = get_experiment_bundle(exp_id)
    if not bundle:
        return None
    ds_path = bundle["meta"].get("dataset_path")
    if ds_path and os.path.exists(ds_path):
        if ds_path.lower().endswith(".parquet"):
            return pd.read_parquet(ds_path)
        return pd.read_csv(ds_path)
    return None


def delete_experiment(exp_id: str) -> bool:
    """검증된 실험 ID에 한해 레코드와 아티팩트 폴더를 안전하게 삭제합니다."""
    valid_id = _validate_exp_id(exp_id)
    exp_dir = _safe_exp_dir(valid_id) if valid_id else None
    if not valid_id or not exp_dir:
        return False

    _ensure_db()
    conn = _connect()
    try:
        conn.execute("DELETE FROM experiments WHERE exp_id = ?", (valid_id,))
        conn.commit()
    finally:
        conn.close()

    if os.path.exists(exp_dir):
        shutil.rmtree(exp_dir, ignore_errors=True)
    return True


def compare_two_experiments(exp_id_a: str, exp_id_b: str) -> Dict[str, Any]:
    """
    두 실험(A vs B)의 리더보드 점수, 설정 차이, 그리고 동일 테스트셋인 경우에만
    오차 기반 통계 비교(Paired t/Wilcoxon, TOST, 분류 McNemar)를 수행합니다.
    """
    b_a = get_experiment_bundle(exp_id_a)
    b_b = get_experiment_bundle(exp_id_b)
    if not b_a or not b_b:
        return {"error": "비교할 두 실험 중 하나 이상을 찾을 수 없습니다."}

    meta_a, sum_a = b_a["meta"], b_a["summary"]
    meta_b, sum_b = b_b["meta"], b_b["summary"]

    score_diff = float(meta_b.get("score_test") or 0.0) - float(meta_a.get("score_test") or 0.0)
    lb_a = sum_a.get("leaderboard") or []
    lb_b = sum_b.get("leaderboard") or []
    speed_a = float(lb_a[0].get("pred_time_ms_per_1k", 1.0)) if lb_a else 0.0
    speed_b = float(lb_b[0].get("pred_time_ms_per_1k", 1.0)) if lb_b else 0.0

    stat_comp: Dict[str, Any] = {}
    tost_comp: Dict[str, Any] = {}
    mcnemar_comp: Dict[str, Any] = {}
    paired_skip_reason = ""

    ptype_a = str(meta_a.get("problem_type") or "")
    ptype_b = str(meta_b.get("problem_type") or "")
    target_a = str(meta_a.get("target_col") or "")
    target_b = str(meta_b.get("target_col") or "")

    ps_a = sum_a.get("test_predictions_sample", {})
    ps_b = sum_b.get("test_predictions_sample", {})
    yt_a = np.asarray(ps_a.get("y_true", []), dtype=float)
    yp_a = np.asarray(ps_a.get("y_pred", []), dtype=float)
    yt_b = np.asarray(ps_b.get("y_true", []), dtype=float)
    yp_b = np.asarray(ps_b.get("y_pred", []), dtype=float)

    same_problem = (ptype_a == ptype_b) and (target_a == target_b) and (meta_a.get("n_rows") == meta_b.get("n_rows"))
    same_holdout = (
        same_problem
        and len(yt_a) >= 10
        and len(yt_a) == len(yt_b)
        and np.allclose(yt_a, yt_b, equal_nan=True)
    )

    if same_holdout:
        if ptype_a == "regression":
            err_a = np.abs(yt_a - yp_a)
            err_b = np.abs(yt_b - yp_b)
            stat_comp = omt_stats.test_paired_comparison(err_a, err_b)
            delta = max(1e-6, float(np.std(yt_a, ddof=1)) * 0.05)
            tost_comp = omt_stats.test_tost_equivalence(err_a, err_b, delta=delta, paired=True)
        else:
            # 분류 문제는 클래스 인덱스 차가 아닌 0/1 오분류 지시자 + McNemar 검정 적용
            err_a = (yt_a != yp_a).astype(float)
            err_b = (yt_b != yp_b).astype(float)
            stat_comp = omt_stats.test_paired_comparison(err_a, err_b)
            mcnemar_comp = omt_stats.test_mcnemar(yt_a, yp_a, yp_b)
            tost_comp = omt_stats.test_tost_equivalence(err_a, err_b, delta=0.02, paired=True)
    else:
        paired_skip_reason = "두 실험의 타깃, 문제 유형 또는 홀드아웃 Test Data가 동일하지 않아 대응 통계 검정을 생략했습니다."

    return {
        "exp_a": {
            "exp_id": exp_id_a,
            "exp_name": meta_a.get("exp_name"),
            "champion_model": meta_a.get("champion_model"),
            "score_val": meta_a.get("score_val"),
            "score_test": meta_a.get("score_test"),
            "pred_ms_per_1k": speed_a,
            "device_used": meta_a.get("device_used"),
            "elapsed_sec": meta_a.get("elapsed_sec"),
        },
        "exp_b": {
            "exp_id": exp_id_b,
            "exp_name": meta_b.get("exp_name"),
            "champion_model": meta_b.get("champion_model"),
            "score_val": meta_b.get("score_val"),
            "score_test": meta_b.get("score_test"),
            "pred_ms_per_1k": speed_b,
            "device_used": meta_b.get("device_used"),
            "elapsed_sec": meta_b.get("elapsed_sec"),
        },
        "score_test_diff_b_minus_a": round(score_diff, 5),
        "paired_test": stat_comp,
        "mcnemar_test": mcnemar_comp,
        "tost_equivalence": tost_comp,
        "paired_skip_reason": paired_skip_reason,
    }


def update_experiment_selection(
    exp_id: str,
    artifact: TrainedExperimentArtifact,
    summary: Dict[str, Any],
) -> bool:
    """사용자가 선택한 모델 또는 튜닝 결과를 기존 실험 레지스트리에 원자적으로 반영합니다."""
    bundle = get_experiment_bundle(exp_id)
    if not bundle:
        return False
    meta = bundle["meta"]
    summary_path = meta.get("summary_path")
    artifact_path = meta.get("artifact_path")
    if summary_path:
        _atomic_write_json(summary_path, summary)
    if artifact_path:
        _atomic_write_pickle(artifact_path, artifact)

    lb = summary.get("leaderboard", [])
    best_name = summary.get("best_model", artifact.best_model_name)
    matched = next((r for r in lb if r.get("model") == best_name), lb[0] if lb else {})
    best_val = float(matched.get("score_val", 0.0))
    best_test = float(matched.get("score_test", 0.0))

    conn = _connect()
    try:
        conn.execute(
            """
            UPDATE experiments
               SET champion_model = ?, score_val = ?, score_test = ?, config_json = ?
             WHERE exp_id = ?
            """,
            (
                best_name,
                best_val,
                best_test,
                json.dumps(_sanitize_json_obj(artifact.cfg.to_dict()), ensure_ascii=False),
                exp_id,
            ),
        )
        conn.commit()
    finally:
        conn.close()
    return True


def register_imported_artifact(
    artifact: TrainedExperimentArtifact,
    alias: str = "",
    memo: str = "",
    owner: str = "엔지니어",
) -> str:
    """
    로컬 .pkl 파일로 불러온 모델 아티팩트를 SQLite 실험 레지스트리에 영구 보관합니다.
    (원본 학습 데이터셋이 없는 외부 모델도 평가·예측 화면에서 재선택할 수 있도록 등록)
    """
    _ensure_db()
    exp_id = f"exp_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    exp_dir = _safe_exp_dir(exp_id)
    assert exp_dir is not None
    os.makedirs(exp_dir, exist_ok=True)

    try:
        saved_meta = dict(getattr(artifact, "saved_meta", {}) or {})
        cfg = artifact.cfg
        exp_name = (alias or saved_meta.get("alias") or cfg.exp_name or f"{cfg.target}_가져온모델").strip()
        created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        saved_meta["alias"] = exp_name
        if memo:
            saved_meta["memo"] = str(memo).strip()
        saved_meta["imported_at"] = created_at
        artifact.saved_meta = saved_meta  # type: ignore[attr-defined]

        ref_metrics = saved_meta.get("reference_test_metrics") or {}
        score_val = float(saved_meta.get("reference_score_val") or 0.0)
        score_test = float(saved_meta.get("reference_score_test") or 0.0)

        summary = {
            "exp_id": exp_id,
            "exp_name": exp_name,
            "owner": owner or cfg.owner or "엔지니어",
            "created_at": created_at,
            "imported_model": True,
            "memo": saved_meta.get("memo", ""),
            "target": cfg.target,
            "problem_type": cfg.problem_type,
            "eval_metric": cfg.eval_metric,
            "best_model": artifact.best_model_name,
            "champion_model": artifact.best_model_name,
            "ensemble_weights": dict(artifact.ensemble_weights or {}),
            "feature_columns": list(artifact.feature_cols or []),
            "feature_ranges": dict(artifact.feature_ranges or {}),
            "test_metrics": ref_metrics,
            "leaderboard": saved_meta.get("reference_leaderboard") or [],
            "feature_importance": saved_meta.get("reference_feature_importance") or [],
            "domain_context": {
                "dataset_description": getattr(cfg, "dataset_description", ""),
                "column_descriptions": getattr(cfg, "column_descriptions", {}),
            },
            "feature_engineering": {
                "mode": getattr(cfg, "feature_engineering_mode", "off"),
                "adopted_count": len(getattr(cfg, "engineered_features", []) or []),
                "features": list(getattr(cfg, "engineered_features", []) or []),
            },
            "config": cfg.to_dict(),
        }
        diagnosis = {
            "target_col": cfg.target,
            "problem_type": cfg.problem_type,
            "n_rows": int(saved_meta.get("n_train", 0) or 0) + int(saved_meta.get("n_test", 0) or 0),
            "n_cols": len(artifact.feature_cols or []) + 1,
            "health_score": 100,
            "health_deductions": [],
        }

        summary_path = os.path.join(exp_dir, "summary.json")
        diagnosis_path = os.path.join(exp_dir, "diagnosis.json")
        artifact_path = os.path.join(exp_dir, "artifact.pkl")

        _atomic_write_json(summary_path, summary)
        _atomic_write_json(diagnosis_path, diagnosis)
        _atomic_write_pickle(artifact_path, artifact)

        conn = _connect()
        try:
            conn.execute(
                """
                INSERT OR REPLACE INTO experiments (
                    exp_id, exp_name, owner, status, problem_type, target_col,
                    eval_metric, champion_model, score_val, score_test,
                    device_used, device_fallback, n_rows, n_features, elapsed_sec,
                    created_at, config_json, summary_path, artifact_path, dataset_path, diagnosis_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    exp_id,
                    exp_name,
                    summary["owner"],
                    "IMPORTED",
                    cfg.problem_type,
                    cfg.target,
                    cfg.eval_metric,
                    artifact.best_model_name,
                    score_val,
                    score_test,
                    "cpu",
                    0,
                    int(diagnosis["n_rows"]),
                    int(len(artifact.feature_cols or [])),
                    0.0,
                    created_at,
                    json.dumps(_sanitize_json_obj(cfg.to_dict()), ensure_ascii=False),
                    _to_rel_workspace_path(summary_path),
                    _to_rel_workspace_path(artifact_path),
                    "",
                    _to_rel_workspace_path(diagnosis_path),
                ),
            )
            conn.commit()
        finally:
            conn.close()
    except Exception:
        if os.path.exists(exp_dir):
            shutil.rmtree(exp_dir, ignore_errors=True)
        raise

    return exp_id
