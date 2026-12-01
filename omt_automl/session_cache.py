# -*- coding: utf-8 -*-
"""
AutoML 대용량 서버 측 Parquet 세션 캐시 · 평가 LRU 캐시 · 백그라운드 학습 Job 관리자 (omt_automl/session_cache.py)

- 브라우저 dcc.Store에는 수십 MB JSON 대신 1KB 미만의 session_id 메타데이터만 저장합니다.
- 8단계 평가·학습곡선 계산 결과를 서버 메모리 LRU 캐시에 보관하여 테마 변경/탭 전환 시 재계산을 방지합니다.
- 6단계 AutoML 학습을 백그라운드 스레드 Job으로 실행해 UI 프리즈를 막고 실시간 진행률을 전달합니다.
"""

from collections import OrderedDict
from pathlib import Path
import os
import pickle
import re
import threading
import time
import uuid
from typing import Any, Dict, Optional, Tuple

import pandas as pd

from omt_automl.registry import WORKSPACE_ROOT, run_and_register_experiment
from omt_automl.schemas import ExperimentConfig


SESSIONS_DIR = os.path.join(WORKSPACE_ROOT, "sessions")
_SESSION_ID_RE = re.compile(r"^[a-z0-9_]{6,48}$")
_SESSION_LOCK = threading.Lock()

# 평가·학습곡선 LRU 캐시 (최대 20개)
_EVAL_CACHE_LOCK = threading.Lock()
_EVAL_CACHE: "OrderedDict[Tuple[str, str, int], Dict[str, Any]]" = OrderedDict()
_EVAL_CACHE_MAX = 20

# 백그라운드 학습 Job 저장소
_JOB_LOCK = threading.Lock()
_JOBS: Dict[str, Dict[str, Any]] = {}
_JOB_MAX_KEEP = 20


def _ensure_sessions_dir() -> str:
    os.makedirs(SESSIONS_DIR, exist_ok=True)
    return SESSIONS_DIR


def _safe_session_path(session_id: str, ext: str) -> Optional[Path]:
    if not isinstance(session_id, str) or not _SESSION_ID_RE.match(session_id):
        return None
    base = Path(_ensure_sessions_dir()).resolve()
    target = (base / f"{session_id}.{ext}").resolve()
    try:
        if not target.is_relative_to(base):
            return None
    except AttributeError:
        if os.path.commonpath([str(base), str(target)]) != str(base):
            return None
    return target


def cleanup_expired_sessions(max_age_hours: float = 24.0, max_files: int = 80) -> None:
    """오래되었거나 개수를 초과한 임시 세션 파일을 정리합니다."""
    try:
        base = Path(_ensure_sessions_dir())
        files = [p for p in base.iterdir() if p.is_file() and p.suffix in (".parquet", ".pkl")]
        now = time.time()
        cutoff = now - max_age_hours * 3600.0
        kept = []
        for p in files:
            try:
                mtime = p.stat().st_mtime
                if mtime < cutoff:
                    p.unlink(missing_ok=True)
                else:
                    kept.append((mtime, p))
            except OSError:
                continue
        if len(kept) > max_files:
            kept.sort(key=lambda x: x[0])
            for _, old_p in kept[: len(kept) - max_files]:
                try:
                    old_p.unlink(missing_ok=True)
                except OSError:
                    pass
    except Exception:
        pass


def save_session_df(df: pd.DataFrame, prefix: str = "raw") -> str:
    """DataFrame을 서버 측 Parquet(실패 시 pickle 폴백)으로 저장하고 session_id를 반환합니다."""
    clean_prefix = re.sub(r"[^a-z0-9]", "", str(prefix or "df").lower())[:10] or "df"
    session_id = f"{clean_prefix}_{uuid.uuid4().hex[:16]}"
    pq_path = _safe_session_path(session_id, "parquet")
    pkl_path = _safe_session_path(session_id, "pkl")
    assert pq_path is not None and pkl_path is not None

    with _SESSION_LOCK:
        saved_pq = False
        try:
            # object 컬럼 내 혼합 타입(int+str 등)으로 인한 Arrow 직렬화 실패 방지용 복사본
            df_to_save = df.copy()
            for col in df_to_save.columns:
                if df_to_save[col].dtype == object:
                    non_null = df_to_save[col].dropna()
                    if len(non_null) > 0 and len({type(v) for v in non_null.head(50)}) > 1:
                        df_to_save[col] = df_to_save[col].astype(str)
            tmp_pq = pq_path.with_suffix(".parquet.tmp")
            df_to_save.to_parquet(tmp_pq, index=False)
            os.replace(tmp_pq, pq_path)
            saved_pq = True
        except Exception:
            try:
                tmp_pq = pq_path.with_suffix(".parquet.tmp")
                if tmp_pq.exists():
                    tmp_pq.unlink()
            except OSError:
                pass

        if not saved_pq:
            tmp_pkl = pkl_path.with_suffix(".pkl.tmp")
            with open(tmp_pkl, "wb") as f:
                pickle.dump(df, f, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp_pkl, pkl_path)

        cleanup_expired_sessions()
    return session_id


def load_session_df(session_id: Optional[str]) -> Optional[pd.DataFrame]:
    """session_id로 서버 측 캐시 DataFrame을 로드합니다."""
    if not session_id:
        return None
    pq_path = _safe_session_path(session_id, "parquet")
    if pq_path is not None and pq_path.exists():
        try:
            return pd.read_parquet(pq_path)
        except Exception:
            pass
    pkl_path = _safe_session_path(session_id, "pkl")
    if pkl_path is not None and pkl_path.exists():
        try:
            with open(pkl_path, "rb") as f:
                obj = pickle.load(f)
            if isinstance(obj, pd.DataFrame):
                return obj
        except Exception:
            pass
    return None


def save_session_artifact(artifact: Any, prefix: str = "mdl") -> str:
    """업로드된 모델 아티팩트를 서버 측 세션 폴더에 임시 저장하고 session_id를 반환합니다."""
    clean_prefix = re.sub(r"[^a-z0-9]", "", str(prefix or "mdl").lower())[:10] or "mdl"
    session_id = f"{clean_prefix}_{uuid.uuid4().hex[:16]}"
    pkl_path = _safe_session_path(session_id, "pkl")
    assert pkl_path is not None

    with _SESSION_LOCK:
        tmp_pkl = pkl_path.with_suffix(".pkl.tmp")
        with open(tmp_pkl, "wb") as f:
            pickle.dump(artifact, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_pkl, pkl_path)
        cleanup_expired_sessions()
    return session_id


def load_session_artifact(session_id: Optional[str]) -> Optional[Any]:
    """session_id로 서버 측 임시 저장된 모델 아티팩트를 로드합니다."""
    if not session_id:
        return None
    pkl_path = _safe_session_path(session_id, "pkl")
    if pkl_path is None or not pkl_path.exists():
        return None
    try:
        with open(pkl_path, "rb") as f:
            return pickle.load(f)
    except Exception:
        return None


# ---------------------------------------------------------------------
# 8단계 평가·학습곡선 LRU 캐시
# ---------------------------------------------------------------------
def get_cached_eval(exp_id: str, model_name: str, rev: int) -> Optional[Dict[str, Any]]:
    key = (str(exp_id), str(model_name), int(rev))
    with _EVAL_CACHE_LOCK:
        val = _EVAL_CACHE.get(key)
        if val is not None:
            _EVAL_CACHE.move_to_end(key)
        return val


def set_cached_eval(exp_id: str, model_name: str, rev: int, payload: Dict[str, Any]) -> None:
    key = (str(exp_id), str(model_name), int(rev))
    with _EVAL_CACHE_LOCK:
        _EVAL_CACHE[key] = payload
        _EVAL_CACHE.move_to_end(key)
        while len(_EVAL_CACHE) > _EVAL_CACHE_MAX:
            _EVAL_CACHE.popitem(last=False)


def invalidate_eval_cache(exp_id: Optional[str] = None) -> None:
    with _EVAL_CACHE_LOCK:
        if exp_id is None:
            _EVAL_CACHE.clear()
        else:
            drop_keys = [k for k in _EVAL_CACHE if k[0] == str(exp_id)]
            for k in drop_keys:
                _EVAL_CACHE.pop(k, None)


# ---------------------------------------------------------------------
# 6단계 백그라운드 학습 Job 관리
# ---------------------------------------------------------------------
def _cleanup_old_jobs_locked() -> None:
    now = time.time()
    finished = [
        (j["finished_at"], jid)
        for jid, j in _JOBS.items()
        if j["status"] in ("done", "error") and j.get("finished_at") is not None
    ]
    for fin_t, jid in finished:
        if now - fin_t > 1800.0:
            _JOBS.pop(jid, None)
    if len(_JOBS) > _JOB_MAX_KEEP:
        finished.sort(key=lambda x: x[0])
        for _, jid in finished[: max(0, len(_JOBS) - _JOB_MAX_KEEP)]:
            _JOBS.pop(jid, None)


def start_training_job(
    df: pd.DataFrame,
    cfg: ExperimentConfig,
    diag: Dict[str, Any],
) -> str:
    """AutoML 학습을 백그라운드 스레드에서 실행하고 즉시 job_id를 반환합니다."""
    job_id = f"job_{uuid.uuid4().hex[:12]}"
    df_copy = df.copy()

    with _JOB_LOCK:
        _cleanup_old_jobs_locked()
        _JOBS[job_id] = {
            "job_id": job_id,
            "status": "running",
            "progress": 5,
            "message": "데이터 검증 및 학습 파이프라인 준비 중...",
            "started_at": time.time(),
            "finished_at": None,
            "exp_id": None,
            "summary": None,
            "error": None,
        }

    def _on_progress(frac: float, msg: str, live_models: Optional[Any] = None) -> None:
        pct = int(max(5, min(98, round(float(frac) * 100.0))))
        with _JOB_LOCK:
            if job_id in _JOBS and _JOBS[job_id]["status"] == "running":
                _JOBS[job_id]["progress"] = pct
                _JOBS[job_id]["message"] = str(msg)
                if live_models is not None:
                    _JOBS[job_id]["live_models"] = list(live_models)

    def _worker() -> None:
        try:
            exp_id, summary, _artifact = run_and_register_experiment(
                df_copy,
                cfg,
                diag,
                progress_callback=_on_progress,
            )
            with _JOB_LOCK:
                if job_id in _JOBS:
                    _JOBS[job_id]["status"] = "done"
                    _JOBS[job_id]["progress"] = 100
                    _JOBS[job_id]["message"] = "AI 모델 학습 및 검증이 완료되었습니다!"
                    _JOBS[job_id]["exp_id"] = exp_id
                    _JOBS[job_id]["summary"] = summary
                    _JOBS[job_id]["finished_at"] = time.time()
        except Exception as exc:
            with _JOB_LOCK:
                if job_id in _JOBS:
                    _JOBS[job_id]["status"] = "error"
                    _JOBS[job_id]["progress"] = 100
                    _JOBS[job_id]["message"] = f"학습 중 오류 발생: {exc}"
                    _JOBS[job_id]["error"] = f"{type(exc).__name__}: {exc}"
                    _JOBS[job_id]["finished_at"] = time.time()

    th = threading.Thread(target=_worker, name=f"automl-{job_id}", daemon=True)
    th.start()
    return job_id


def get_training_job(job_id: Optional[str]) -> Optional[Dict[str, Any]]:
    """진행 중이거나 완료된 백그라운드 학습 Job의 스냅샷을 반환합니다."""
    if not job_id:
        return None
    with _JOB_LOCK:
        job = _JOBS.get(str(job_id))
        if job is None:
            return None
        return dict(job)
