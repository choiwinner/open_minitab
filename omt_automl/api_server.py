# -*- coding: utf-8 -*-
"""
사내 멀티유저 서버 및 외부 AI 에이전트 연동용 REST API 모듈 (omt_automl.api_server)
- 선택적 API Key 인증(OMT_API_KEY 환경변수 설정 시 Bearer / X-API-Key 강제)
- 서버 내부 파일시스템 경로(*_path) 응답 비노출
- Thread-safe mtime 기반 모델 아티팩트 LRU 캐시 (매 요청 pickle.load 병목 제거)
- FastAPI 네이티브 OpenAPI(/docs) 엔드포인트 + Flask Blueprint 동시 지원
"""

import collections
import hmac
import math
import os
import threading
from typing import Any, Dict, Optional

from flask import Blueprint, jsonify, request

from omt_automl.device_manager import detect_device_status
from omt_automl.registry import (
    get_experiment_bundle,
    list_experiments,
    load_experiment_artifact,
    sanitize_experiment_meta_for_api,
)
from omt_automl.optimization import run_whatif_prediction


automl_flask_bp = Blueprint("automl_api", __name__, url_prefix="/api/automl")

_CACHE_LOCK = threading.Lock()
_ARTIFACT_CACHE: "collections.OrderedDict[str, tuple[float, Any]]" = collections.OrderedDict()
_ARTIFACT_CACHE_MAX = 12


def _check_api_auth_headers(auth_header: Optional[str], api_key_header: Optional[str]) -> bool:
    """환경변수 OMT_API_KEY가 설정된 경우에만 Bearer 또는 X-API-Key 헤더를 검증합니다."""
    expected = os.environ.get("OMT_API_KEY", "").strip()
    if not expected:
        return True
    token = ""
    if auth_header and auth_header.lower().startswith("bearer "):
        token = auth_header[7:].strip()
    elif api_key_header:
        token = api_key_header.strip()
    if not token:
        return False
    return hmac.compare_digest(token, expected)


def _get_cached_artifact(exp_id: str) -> Any:
    """mtime을 확인하는 thread-safe LRU 캐시로 모델 아티팩트를 반환합니다."""
    bundle = get_experiment_bundle(exp_id)
    if not bundle:
        return None
    art_path = bundle["meta"].get("artifact_path")
    if not art_path or not os.path.exists(art_path):
        return None
    try:
        mtime = os.path.getmtime(art_path)
    except OSError:
        return None

    with _CACHE_LOCK:
        cached = _ARTIFACT_CACHE.get(exp_id)
        if cached is not None and cached[0] == mtime:
            _ARTIFACT_CACHE.move_to_end(exp_id)
            return cached[1]

    artifact = load_experiment_artifact(exp_id)
    if artifact is None:
        return None
    with _CACHE_LOCK:
        _ARTIFACT_CACHE[exp_id] = (mtime, artifact)
        _ARTIFACT_CACHE.move_to_end(exp_id)
        while len(_ARTIFACT_CACHE) > _ARTIFACT_CACHE_MAX:
            _ARTIFACT_CACHE.popitem(last=False)
    return artifact


def _validate_predict_inputs(inputs: Any) -> Optional[str]:
    if not isinstance(inputs, dict):
        return "'inputs' 필드는 JSON 객체(dict)여야 합니다."
    for k, v in inputs.items():
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            return f"입력값 '{k}'에 유한하지 않은 수치(NaN/Inf)가 포함되어 있습니다."
        if isinstance(v, str) and v.strip().lower() in ("nan", "inf", "-inf", "+inf", "infinity", "-infinity"):
            return f"입력값 '{k}'에 허용되지 않는 값('{v}')이 포함되어 있습니다."
    return None


@automl_flask_bp.before_request
def _flask_auth_guard():
    if request.endpoint == "automl_api.api_health":
        return None
    if not _check_api_auth_headers(request.headers.get("Authorization"), request.headers.get("X-API-Key")):
        return jsonify({"error": "인증이 필요합니다. 유효한 Bearer 토큰 또는 X-API-Key를 제공해 주세요."}), 401
    return None


@automl_flask_bp.route("/health", methods=["GET"])
def api_health():
    # 경량 헬스체크: CUDA 텐서 할당 없이 프로세스 생존 상태만 반환
    return jsonify({
        "status": "ok",
        "service": "Open Minitab × AutoML Hybrid Server",
        "auth_enabled": bool(os.environ.get("OMT_API_KEY", "").strip()),
    })


@automl_flask_bp.route("/device", methods=["GET"])
def api_device():
    dev = detect_device_status()
    return jsonify(dev.to_dict())


@automl_flask_bp.route("/experiments", methods=["GET"])
def api_list_experiments():
    owner = request.args.get("owner")
    ptype = request.args.get("problem_type")
    try:
        limit = max(1, min(200, int(request.args.get("limit", 100))))
    except ValueError:
        return jsonify({"error": "'limit' 파라미터는 정수여야 합니다."}), 400
    exps = [sanitize_experiment_meta_for_api(r) for r in list_experiments(owner_filter=owner, problem_filter=ptype, limit=limit)]
    return jsonify({"count": len(exps), "experiments": exps})


@automl_flask_bp.route("/experiments/<exp_id>", methods=["GET"])
def api_get_experiment(exp_id: str):
    bundle = get_experiment_bundle(exp_id)
    if not bundle:
        return jsonify({"error": f"실험 ID '{exp_id}'를 찾을 수 없습니다."}), 404
    return jsonify({
        "meta": sanitize_experiment_meta_for_api(bundle["meta"]),
        "summary": bundle["summary"],
        "diagnosis": bundle["diagnosis"],
    })


@automl_flask_bp.route("/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(force=True, silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "요청 본문은 JSON 객체(dict)여야 합니다."}), 400
    exp_id = str(payload.get("exp_id") or "").strip()
    inputs = payload.get("inputs", {})
    if not exp_id:
        return jsonify({"error": "'exp_id' 필드가 필요합니다."}), 400
    err = _validate_predict_inputs(inputs)
    if err:
        return jsonify({"error": err}), 400

    artifact = _get_cached_artifact(exp_id)
    if artifact is None:
        return jsonify({"error": f"실험 '{exp_id}'의 아티팩트를 찾을 수 없습니다."}), 404
    try:
        pred_res = run_whatif_prediction(artifact, inputs)
        return jsonify({"exp_id": exp_id, "result": pred_res})
    except Exception as e:
        return jsonify({"error": f"예측 처리 중 오류가 발생했습니다 ({type(e).__name__})."}), 500


def register_flask_api_routes(flask_server: Any) -> None:
    """Dash의 내부 Flask 서버에 /api/automl/* 엔드포인트를 등록합니다."""
    if "automl_api" not in flask_server.blueprints:
        flask_server.register_blueprint(automl_flask_bp)


def create_fastapi_gateway(dash_app: Any) -> Any:
    """
    FastAPI 및 Uvicorn 환경에서 폐쇄망 호환 로컬 Swagger UI(/docs) 기반 /api/automl/* 엔드포인트와
    Dash WSGIMiddleware를 함께 구성합니다. (외부 CDN 참조 0건)
    """
    from fastapi import FastAPI, Header, HTTPException
    from fastapi.openapi.docs import get_swagger_ui_html
    from fastapi.staticfiles import StaticFiles
    try:
        from a2wsgi import WSGIMiddleware
    except ImportError:
        from fastapi.middleware.wsgi import WSGIMiddleware
    from pydantic import BaseModel, Field

    class PredictRequest(BaseModel):
        exp_id: str = Field(..., min_length=1, description="등록된 AutoML 실험 ID")
        inputs: Dict[str, Any] = Field(default_factory=dict, description="예측 입력 인자 딕셔너리")

    # 폐쇄망 호환: 기본 CDN 기반 /docs · /redoc 비활성화 후 로컬 정적 자산으로 /docs 제공
    fastapi_app = FastAPI(
        title="Open Minitab × AutoML Enterprise Server",
        description="사내 멀티유저 통계 분석 및 AutoML 통합 API 서버",
        version="2.1.0",
        docs_url=None,
        redoc_url=None,
    )

    swagger_static_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "offline",
        "static",
        "swagger-ui",
    )
    if os.path.isdir(swagger_static_dir):
        fastapi_app.mount(
            "/static/swagger-ui",
            StaticFiles(directory=swagger_static_dir),
            name="swagger-ui-static",
        )

        @fastapi_app.get("/docs", include_in_schema=False)
        def custom_swagger_ui_html():
            return get_swagger_ui_html(
                openapi_url=fastapi_app.openapi_url or "/openapi.json",
                title=f"{fastapi_app.title} - Swagger UI",
                swagger_js_url="/static/swagger-ui/swagger-ui-bundle.js",
                swagger_css_url="/static/swagger-ui/swagger-ui.css",
                swagger_favicon_url="/_favicon.ico",
            )

    def _require_auth(authorization: Optional[str], x_api_key: Optional[str]) -> None:
        if not _check_api_auth_headers(authorization, x_api_key):
            raise HTTPException(status_code=401, detail="인증이 필요합니다. 유효한 Bearer 토큰 또는 X-API-Key를 제공해 주세요.")

    @fastapi_app.get("/api/automl/health")
    def fa_health():
        return {
            "status": "ok",
            "service": "Open Minitab × AutoML Hybrid Server",
            "auth_enabled": bool(os.environ.get("OMT_API_KEY", "").strip()),
        }

    @fastapi_app.get("/api/automl/device")
    def fa_device(authorization: Optional[str] = Header(default=None), x_api_key: Optional[str] = Header(default=None)):
        _require_auth(authorization, x_api_key)
        return detect_device_status().to_dict()

    @fastapi_app.get("/api/automl/experiments")
    def fa_list_experiments(
        owner: Optional[str] = None,
        problem_type: Optional[str] = None,
        limit: int = 100,
        authorization: Optional[str] = Header(default=None),
        x_api_key: Optional[str] = Header(default=None),
    ):
        _require_auth(authorization, x_api_key)
        safe_limit = max(1, min(200, int(limit)))
        exps = [sanitize_experiment_meta_for_api(r) for r in list_experiments(owner_filter=owner, problem_filter=problem_type, limit=safe_limit)]
        return {"count": len(exps), "experiments": exps}

    @fastapi_app.get("/api/automl/experiments/{exp_id}")
    def fa_get_experiment(
        exp_id: str,
        authorization: Optional[str] = Header(default=None),
        x_api_key: Optional[str] = Header(default=None),
    ):
        _require_auth(authorization, x_api_key)
        bundle = get_experiment_bundle(exp_id)
        if not bundle:
            raise HTTPException(status_code=404, detail=f"실험 ID '{exp_id}'를 찾을 수 없습니다.")
        return {
            "meta": sanitize_experiment_meta_for_api(bundle["meta"]),
            "summary": bundle["summary"],
            "diagnosis": bundle["diagnosis"],
        }

    @fastapi_app.post("/api/automl/predict")
    def fa_predict(
        req: PredictRequest,
        authorization: Optional[str] = Header(default=None),
        x_api_key: Optional[str] = Header(default=None),
    ):
        _require_auth(authorization, x_api_key)
        err = _validate_predict_inputs(req.inputs)
        if err:
            raise HTTPException(status_code=400, detail=err)
        artifact = _get_cached_artifact(req.exp_id)
        if artifact is None:
            raise HTTPException(status_code=404, detail=f"실험 '{req.exp_id}'의 아티팩트를 찾을 수 없습니다.")
        try:
            return {"exp_id": req.exp_id, "result": run_whatif_prediction(artifact, req.inputs)}
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"예측 처리 중 오류가 발생했습니다 ({type(e).__name__}).")

    # Flask 테스트 클라이언트 및 단독 실행 호환을 위해 Blueprint도 등록 후 루트 마운트
    register_flask_api_routes(dash_app.server)
    fastapi_app.mount("/", WSGIMiddleware(dash_app.server))
    return fastapi_app
