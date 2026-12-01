# -*- coding: utf-8 -*-
"""
Open Minitab × AutoML 연산 장치(CPU / NVIDIA CUDA GPU) 제어 및 안전 폴백 모듈 (omt_automl.device_manager)
- 정책 캐싱 + 장치 상태 TTL(60초) 캐싱으로 반복 CUDA 텐서 할당/경합 방지
- 다중 백엔드 CUDA 감지:
  1) PyTorch CUDA (선행 numpy 로드로 Windows c10.dll 로드 순서 문제 예방 + VRAM 검사 + 프리플라이트)
  2) nvidia-smi 보조 감지 (PyTorch가 +cpu 빌드여도 NVIDIA GPU가 있으면 XGBoost/CatBoost GPU 가속 독립 활성화)
- 멀티 GPU 환경에서 여유 VRAM이 가장 큰 장치 자동 선택
- GPU 요청 시 사용 불가하면 중단 없이 CPU 모드로 자동 전환(Fallback) 보장
"""
import copy
import json
import os
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class DeviceStatus:
    cuda_available: bool
    device_count: int
    device_name: str
    free_vram_gb: float
    total_vram_gb: float
    cpu_count: int
    allocated_cpus: int
    recommended_mode: str          # "gpu" | "cpu"
    effective_mode: str            # "gpu" | "cpu"
    num_gpus_for_fit: int          # 0 또는 1
    status_badge_text: str         # UI 표시용 한국어 배지 문구
    gpu_device_index: int = 0
    fallback_triggered: bool = False
    fallback_reason: Optional[str] = None
    torch_cuda_available: bool = False
    gpu_backends: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


_POLICY_CACHE: Optional[Dict[str, Any]] = None
_DEVICE_CACHE_LOCK = threading.Lock()
_DEVICE_CACHE_TS: float = 0.0
_DEVICE_CACHE_VAL: Optional[DeviceStatus] = None
_DEVICE_CACHE_TTL_SEC = 60.0


def _load_resource_policy() -> Dict[str, Any]:
    global _POLICY_CACHE
    if _POLICY_CACHE is not None:
        return _POLICY_CACHE
    policy_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "config", "policy.json")
    try:
        with open(policy_path, "r", encoding="utf-8") as f:
            _POLICY_CACHE = json.load(f).get("multi_user_resources", {})
    except Exception:
        _POLICY_CACHE = {}
    return _POLICY_CACHE


def get_safe_cpu_allocation() -> Tuple[int, int]:
    """멀티유저 서버에서 다른 사용자의 웹 UI 응답성을 보장하기 위해 학습 Job당 CPU 코어 수를 제한합니다."""
    pol = _load_resource_policy()
    total_cpus = os.cpu_count() or 4
    reserved = int(pol.get("min_reserved_cpus_for_ui", 2))
    frac = float(pol.get("cpu_fraction_per_job", 0.7))
    alloc = max(1, min(total_cpus - reserved, int(round(total_cpus * frac))))
    if total_cpus <= 2:
        alloc = 1
    return total_cpus, alloc


def _probe_nvidia_smi() -> Optional[Dict[str, Any]]:
    """nvidia-smi를 호출해 실제 설치된 NVIDIA GPU 목록과 여유/총 VRAM(GB)을 조회합니다."""
    try:
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=4,
            check=False,
            creationflags=creationflags,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None

        gpus: List[Dict[str, Any]] = []
        for raw_ln in proc.stdout.strip().splitlines():
            parts = [p.strip() for p in raw_ln.split(",")]
            if len(parts) < 4:
                continue
            try:
                idx = int(parts[0])
                name = parts[1]
                free_gb = round(float(parts[2]) / 1024.0, 2)
                total_gb = round(float(parts[3]) / 1024.0, 2)
                gpus.append({"index": idx, "name": name, "free_gb": free_gb, "total_gb": total_gb})
            except ValueError:
                continue
        if not gpus:
            return None
        best = max(gpus, key=lambda g: g["free_gb"])
        return {
            "count": len(gpus),
            "best_idx": best["index"],
            "name": best["name"],
            "free_gb": best["free_gb"],
            "total_gb": best["total_gb"],
        }
    except Exception:
        return None


def _detect_ml_gpu_libraries() -> List[str]:
    """CUDA 가속을 지원하는 트리 라이브러리(XGBoost/CatBoost) 설치 여부를 확인합니다."""
    libs: List[str] = []
    try:
        import xgboost  # noqa: F401
        libs.append("XGBoost")
    except Exception:
        pass
    try:
        import catboost  # noqa: F401
        libs.append("CatBoost")
    except Exception:
        pass
    return libs


def detect_device_status(simulate_gpu_failure: bool = False, force_refresh: bool = False) -> DeviceStatus:
    """
    현재 서버의 GPU(CUDA) 및 CPU 상태를 안전하게 진단합니다 (기본 60초 TTL 캐싱).
    """
    global _DEVICE_CACHE_TS, _DEVICE_CACHE_VAL
    pol = _load_resource_policy()
    min_vram = float(pol.get("min_free_vram_gb_for_gpu", 1.5))
    total_cpus, alloc_cpus = get_safe_cpu_allocation()

    if simulate_gpu_failure:
        return DeviceStatus(
            cuda_available=False,
            device_count=0,
            device_name=f"CPU 멀티코어 ({alloc_cpus}/{total_cpus} 코어 할당)",
            free_vram_gb=0.0,
            total_vram_gb=0.0,
            cpu_count=total_cpus,
            allocated_cpus=alloc_cpus,
            recommended_mode="cpu",
            effective_mode="cpu",
            num_gpus_for_fit=0,
            status_badge_text=f"⚪ GPU 미감지 — CPU 안전 모드 ({alloc_cpus}코어 사용)",
            fallback_triggered=False,
            fallback_reason="GPU 시뮬레이션 비활성화 모드",
            torch_cuda_available=False,
            gpu_backends=[],
        )

    now = time.monotonic()
    with _DEVICE_CACHE_LOCK:
        if not force_refresh and _DEVICE_CACHE_VAL is not None and (now - _DEVICE_CACHE_TS) < _DEVICE_CACHE_TTL_SEC:
            return copy.deepcopy(_DEVICE_CACHE_VAL)

    status = _probe_device_uncached(min_vram, total_cpus, alloc_cpus)
    with _DEVICE_CACHE_LOCK:
        _DEVICE_CACHE_VAL = copy.deepcopy(status)
        _DEVICE_CACHE_TS = time.monotonic()
    return status


def _probe_device_uncached(min_vram: float, total_cpus: int, alloc_cpus: int) -> DeviceStatus:
    ml_gpu_libs = _detect_ml_gpu_libraries()
    torch_note = ""

    # 1단계: PyTorch CUDA 감지 (Windows c10.dll OpenMP/MSVC 로드 순서 오류 예방을 위해 sklearn 선행 로드)
    try:
        import numpy  # noqa: F401
        import sklearn  # noqa: F401
        import torch

        if torch.cuda.is_available() and torch.cuda.device_count() >= 1:
            dev_cnt = int(torch.cuda.device_count())
            best_idx = 0
            best_free = -1.0
            best_total = 0.0
            for idx in range(dev_cnt):
                try:
                    free_b, total_b = torch.cuda.mem_get_info(idx)
                    f_gb = round(free_b / (1024 ** 3), 2)
                    t_gb = round(total_b / (1024 ** 3), 2)
                except Exception:
                    props = torch.cuda.get_device_properties(idx)
                    t_gb = round(getattr(props, "total_memory", 0) / (1024 ** 3), 2)
                    f_gb = t_gb
                if f_gb > best_free:
                    best_free = f_gb
                    best_total = t_gb
                    best_idx = idx

            dev_name = str(torch.cuda.get_device_name(best_idx))

            # VRAM 검사를 텐서 할당보다 먼저 실행해 OOM 방지
            if best_free < min_vram and best_total > 0:
                return DeviceStatus(
                    cuda_available=False,
                    device_count=dev_cnt,
                    device_name=dev_name,
                    free_vram_gb=best_free,
                    total_vram_gb=best_total,
                    cpu_count=total_cpus,
                    allocated_cpus=alloc_cpus,
                    recommended_mode="cpu",
                    effective_mode="cpu",
                    num_gpus_for_fit=0,
                    gpu_device_index=best_idx,
                    status_badge_text=f"⚠️ GPU({dev_name}) 여유 VRAM 부족({best_free}GB) — CPU 모드 권장",
                    fallback_triggered=False,
                    fallback_reason=f"GPU 여유 메모리({best_free}GB)가 최소 요구량({min_vram}GB)보다 적습니다.",
                    torch_cuda_available=False,
                    gpu_backends=[],
                )

            # 소규모 CUDA 프리플라이트 점검 후 즉시 캐시 해제
            test_a = torch.ones((32, 32), device=f"cuda:{best_idx}")
            test_b = torch.ones((32, 32), device=f"cuda:{best_idx}")
            _ = (test_a @ test_b).cpu()
            del test_a, test_b
            torch.cuda.empty_cache()

            backends = ["PyTorch(CUDA)"] + [f"{lb}(GPU)" for lb in ml_gpu_libs]
            cuda_ver = getattr(torch.version, "cuda", None) or "CUDA"
            return DeviceStatus(
                cuda_available=True,
                device_count=dev_cnt,
                device_name=dev_name,
                free_vram_gb=best_free,
                total_vram_gb=best_total,
                cpu_count=total_cpus,
                allocated_cpus=alloc_cpus,
                recommended_mode="gpu",
                effective_mode="gpu",
                num_gpus_for_fit=1,
                gpu_device_index=best_idx,
                status_badge_text=(
                    f"🟢 NVIDIA GPU(CUDA {cuda_ver}) 활성: {dev_name} "
                    f"(여유 VRAM {best_free}GB / {best_total}GB · {'·'.join(backends)})"
                ),
                fallback_triggered=False,
                fallback_reason=None,
                torch_cuda_available=True,
                gpu_backends=backends,
            )

        # PyTorch는 로드되었으나 CUDA 미지원 (+cpu 빌드 등)
        t_ver = str(getattr(torch, "__version__", ""))
        if getattr(torch.version, "cuda", None) is None:
            torch_note = f"PyTorch {t_ver}가 CPU 전용 빌드임"
        else:
            torch_note = f"PyTorch {t_ver}에서 CUDA 장치 미감지"
    except Exception as exc:
        err_msg = str(exc).splitlines()[0] if str(exc) else exc.__class__.__name__
        torch_note = f"PyTorch 초기화 실패({err_msg[:60]})"

    # 2단계: nvidia-smi 보조 감지 — PyTorch가 +cpu여도 NVIDIA GPU + XGBoost/CatBoost가 있으면 부분 GPU 가속 활성화
    smi = _probe_nvidia_smi()
    if smi is not None:
        dev_name = smi["name"]
        best_free = smi["free_gb"]
        best_total = smi["total_gb"]
        best_idx = smi["best_idx"]
        dev_cnt = smi["count"]

        if best_free < min_vram and best_total > 0:
            return DeviceStatus(
                cuda_available=False,
                device_count=dev_cnt,
                device_name=dev_name,
                free_vram_gb=best_free,
                total_vram_gb=best_total,
                cpu_count=total_cpus,
                allocated_cpus=alloc_cpus,
                recommended_mode="cpu",
                effective_mode="cpu",
                num_gpus_for_fit=0,
                gpu_device_index=best_idx,
                status_badge_text=f"⚠️ GPU({dev_name}) 여유 VRAM 부족({best_free}GB) — CPU 모드 권장",
                fallback_triggered=False,
                fallback_reason=f"GPU 여유 메모리({best_free}GB)가 최소 요구량({min_vram}GB)보다 적습니다.",
                torch_cuda_available=False,
                gpu_backends=[],
            )

        if ml_gpu_libs:
            backends = [f"{lb}(GPU)" for lb in ml_gpu_libs]
            return DeviceStatus(
                cuda_available=True,
                device_count=dev_cnt,
                device_name=dev_name,
                free_vram_gb=best_free,
                total_vram_gb=best_total,
                cpu_count=total_cpus,
                allocated_cpus=alloc_cpus,
                recommended_mode="gpu",
                effective_mode="gpu",
                num_gpus_for_fit=1,
                gpu_device_index=best_idx,
                status_badge_text=(
                    f"🟡 NVIDIA GPU 부분 가속: {dev_name} (여유 VRAM {best_free}GB / {best_total}GB · "
                    f"{'·'.join(backends)} 활성 / 신경망 CPU: {torch_note})"
                ),
                fallback_triggered=False,
                fallback_reason=None,
                torch_cuda_available=False,
                gpu_backends=backends,
            )

    # 최종: GPU 미감지 → CPU 멀티코어 안전 모드
    return DeviceStatus(
        cuda_available=False,
        device_count=0,
        device_name=f"CPU 멀티코어 ({alloc_cpus}/{total_cpus} 코어 할당)",
        free_vram_gb=0.0,
        total_vram_gb=0.0,
        cpu_count=total_cpus,
        allocated_cpus=alloc_cpus,
        recommended_mode="cpu",
        effective_mode="cpu",
        num_gpus_for_fit=0,
        status_badge_text=f"⚪ CUDA GPU 미감지 — CPU 멀티코어 모드 ({alloc_cpus}/{total_cpus} 코어)",
        fallback_triggered=False,
        fallback_reason=torch_note or "CUDA 지원 NVIDIA GPU가 감지되지 않았습니다.",
        torch_cuda_available=False,
        gpu_backends=[],
    )


def resolve_and_verify_device(requested_mode: str = "auto", simulate_gpu_failure: bool = False) -> DeviceStatus:
    """
    사용자가 선택한 연산 장치 모드('auto' | 'gpu' | 'cpu')를 검증하고,
    'gpu'를 선택했더라도 실제 사용이 불가능하면 안전하게 'cpu'로 자동 전환(Fallback)합니다.
    """
    req = (requested_mode or "auto").lower().strip()
    status = detect_device_status(simulate_gpu_failure=simulate_gpu_failure)

    if req == "cpu":
        status.effective_mode = "cpu"
        status.num_gpus_for_fit = 0
        status.fallback_triggered = False
        status.status_badge_text = f"💻 사용자 선택: CPU 모드 ({status.allocated_cpus}/{status.cpu_count} 코어 사용)"
        return status

    if req == "gpu":
        if status.cuda_available:
            status.effective_mode = "gpu"
            status.num_gpus_for_fit = 1
            status.fallback_triggered = False
            b_txt = f" ({'·'.join(status.gpu_backends)})" if status.gpu_backends else ""
            status.status_badge_text = f"🚀 GPU(CUDA) 가속 활성화됨: {status.device_name}{b_txt}"
            return status
        status.effective_mode = "cpu"
        status.num_gpus_for_fit = 0
        status.fallback_triggered = True
        reason = status.fallback_reason or "사용 가능한 NVIDIA CUDA GPU가 없습니다."
        status.fallback_reason = f"요청하신 GPU(CUDA)를 사용할 수 없어({reason}) 안전하게 CPU 모드({status.allocated_cpus}코어)로 자동 전환되었습니다."
        status.status_badge_text = f"⚠️ GPU 사용 불가 → CPU 자동 전환됨 ({status.allocated_cpus}/{status.cpu_count} 코어)"
        return status

    # req == "auto" 또는 기타 미인식 문자열
    if status.cuda_available:
        status.effective_mode = "gpu"
        status.num_gpus_for_fit = 1
    else:
        status.effective_mode = "cpu"
        status.num_gpus_for_fit = 0
    return status
