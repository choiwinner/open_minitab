# -*- coding: utf-8 -*-
"""
정형 데이터 전용 심층 신경망 모듈 (omt_automl.neural_mlp)
- 확장안 아키텍처:
  1) 범주형 임베딩(Categorical Embeddings): 고카디널리티 범주 열(예: TOWN 92개)을 저차원 밀집 벡터로 학습
  2) Tabular ResNet 블록(Gorishniy et al., NeurIPS 2021) 및 표준 MLP(Dense) 구조 선택 지원
  3) LayerNorm / BatchNorm1d, SiLU / GELU / ReLU 활성화, Dropout, Global Gradient Clipping
  4) AdamW(Decoupled Weight Decay) + Warmup Cosine Annealing 학습률 스케줄러
  5) 회귀 타깃(y) 자동 표준화 + Huber / MSE 손실, 분류 BCE / Cross-Entropy + sample_weight(balance_weight) 지원
  6) 내부 검증 분할(분류는 stratify) 기반 Early Stopping + Best Weight 복원 + 다중 시드 앙상블
  7) Epoch별 Train/Val Loss 곡선(loss_history_) 및 수렴 진단 정보 기록
- 이중 백엔드 안전성:
  * 1순위: PyTorch (CUDA GPU / CPU 자동 감지)
  * 2순위: PyTorch 미설치 또는 Windows DLL 초기화 오류 시 동일 수식·동일 기능의 순수 NumPy BLAS 백엔드 자동 실행
"""

import copy
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.model_selection import train_test_split

# PyTorch 안전 탐색 (DLL 오류 포함 모든 예외를 포착해 앱 크래시 차단)
_HAS_TORCH = False
_TORCH_ERROR = ""
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    _HAS_TORCH = True
except Exception as _torch_exc:
    torch = None  # type: ignore
    nn = None  # type: ignore
    F = None  # type: ignore
    _HAS_TORCH = False
    _TORCH_ERROR = f"{type(_torch_exc).__name__}: {_torch_exc}"


def get_neural_backend_status() -> Dict[str, Any]:
    """현재 환경에서 신경망 백엔드(PyTorch CUDA/CPU vs NumPy ResNet) 가용 상태를 반환합니다."""
    if _HAS_TORCH and torch is not None:
        cuda_ok = False
        gpu_name = ""
        try:
            cuda_ok = bool(torch.cuda.is_available())
            if cuda_ok:
                gpu_name = str(torch.cuda.get_device_name(0))
        except Exception:
            cuda_ok = False
        cuda_tag = getattr(torch.version, "cuda", None) or ""
        dev_label = f"CUDA {cuda_tag} · {gpu_name}" if cuda_ok else "CPU"
        return {
            "torch_available": True,
            "cuda_available": cuda_ok,
            "torch_version": str(getattr(torch, "__version__", "")),
            "cuda_version": str(cuda_tag),
            "gpu_name": gpu_name,
            "backend": "pytorch_cuda" if cuda_ok else "pytorch_cpu",
            "message": f"PyTorch {getattr(torch, '__version__', '')} ({dev_label}) 활성",
        }
    return {
        "torch_available": False,
        "cuda_available": False,
        "torch_version": "",
        "backend": "numpy_resnet",
        "message": f"NumPy TabularResNet 엔진 활성 (PyTorch 로드 불가: {_TORCH_ERROR[:120]})",
    }


def compute_embedding_dim(cardinality: int, n_rows: int = 500) -> int:
    """정형 데이터 범주 카디널리티와 표본 크기에 맞춘 안전한 임베딩 차원을 계산합니다."""
    k = max(2, int(cardinality))
    max_cap = 24 if n_rows >= 1500 else (16 if n_rows >= 400 else 10)
    raw = int(round(1.5 * (k ** 0.5)))
    return max(3, min(max_cap, raw, k))


def _cosine_lr(epoch: int, max_epochs: int, base_lr: float) -> float:
    """선형 Warmup(처음 10%) + Cosine Annealing 학습률 스케줄러."""
    warmup = max(2, int(max_epochs * 0.10))
    if epoch < warmup:
        return base_lr * float(epoch + 1) / float(warmup)
    prog = float(epoch - warmup) / float(max(1, max_epochs - warmup))
    prog = min(1.0, max(0.0, prog))
    min_lr = base_lr * 0.03
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def _split_internal_val(
    n: int,
    y: np.ndarray,
    problem_type: str,
    seed: int,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """조기 종료용 내부 Train/Val 인덱스를 안전하게 분할합니다 (분류는 stratify 유지)."""
    if n < 40:
        return np.arange(n), None
    val_n = max(12, min(int(round(n * 0.16)), max(12, n // 4)))
    idx_all = np.arange(n)
    if problem_type != "regression":
        y_int = np.asarray(y, dtype=int)
        uniq, cnts = np.unique(y_int, return_counts=True)
        if len(uniq) >= 2 and int(np.min(cnts)) >= 2 and val_n >= len(uniq):
            try:
                tr_i, va_i = train_test_split(idx_all, test_size=val_n, stratify=y_int, random_state=seed)
                return tr_i, va_i
            except ValueError:
                pass
    tr_i, va_i = train_test_split(idx_all, test_size=val_n, random_state=seed, shuffle=True)
    return tr_i, va_i


# =====================================================================
# 1. PyTorch 백엔드 (Tabular ResNet / Dense MLP + Categorical Embeddings)
# =====================================================================
if _HAS_TORCH:
    class _TorchResBlock(nn.Module):
        """정형 데이터용 Pre-Norm Residual 블록 (Norm → Linear → Act → Drop → Linear → Drop + Skip)."""

        def __init__(self, width: int, activation: str, norm_type: str, dropout: float):
            super().__init__()
            self.norm = self._make_norm(width, norm_type)
            self.fc1 = nn.Linear(width, width)
            self.fc2 = nn.Linear(width, width)
            self.drop1 = nn.Dropout(dropout)
            self.drop2 = nn.Dropout(dropout)
            self.act = self._make_act(activation)

        @staticmethod
        def _make_norm(width: int, norm_type: str) -> nn.Module:
            if norm_type == "batchnorm":
                return nn.BatchNorm1d(width)
            if norm_type == "layernorm":
                return nn.LayerNorm(width)
            return nn.Identity()

        @staticmethod
        def _make_act(activation: str) -> nn.Module:
            if activation == "gelu":
                return nn.GELU()
            if activation == "relu":
                return nn.ReLU()
            return nn.SiLU()

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            h = self.norm(x)
            h = self.drop1(self.act(self.fc1(h)))
            h = self.drop2(self.fc2(h))
            return x + h


    class _TorchTabularNet(nn.Module):
        """범주형 임베딩 + Tabular ResNet 또는 표준 MLP PyTorch 네트워크."""

        def __init__(
            self,
            num_dim: int,
            cat_embed_dims: List[Tuple[int, int]],
            out_dim: int,
            arch: str = "resnet",
            hidden_sizes: Tuple[int, ...] = (128, 64),
            activation: str = "silu",
            norm_type: str = "layernorm",
            dropout: float = 0.15,
        ):
            super().__init__()
            self.embeddings = nn.ModuleList([nn.Embedding(card, dim) for card, dim in cat_embed_dims])
            for emb in self.embeddings:
                nn.init.normal_(emb.weight, mean=0.0, std=0.05)
            self.emb_drop = nn.Dropout(min(0.20, dropout)) if cat_embed_dims else nn.Identity()

            in_dim = num_dim + sum(dim for _, dim in cat_embed_dims)
            self.arch = arch
            if arch == "resnet":
                width = int(hidden_sizes[0]) if hidden_sizes else 128
                n_blocks = max(1, len(hidden_sizes))
                self.in_proj = nn.Linear(in_dim, width)
                self.blocks = nn.ModuleList(
                    [_TorchResBlock(width, activation, norm_type, dropout) for _ in range(n_blocks)]
                )
                self.head_norm = _TorchResBlock._make_norm(width, norm_type)
                self.head_act = _TorchResBlock._make_act(activation)
                self.head = nn.Linear(width, out_dim)
            else:
                layers: List[nn.Module] = []
                prev = in_dim
                for w in (hidden_sizes or (128, 64)):
                    layers.append(nn.Linear(prev, int(w)))
                    layers.append(_TorchResBlock._make_norm(int(w), norm_type))
                    layers.append(_TorchResBlock._make_act(activation))
                    if dropout > 0:
                        layers.append(nn.Dropout(dropout))
                    prev = int(w)
                layers.append(nn.Linear(prev, out_dim))
                self.mlp = nn.Sequential(*layers)

        def forward(self, x_num: "torch.Tensor", x_cat: Optional["torch.Tensor"] = None) -> "torch.Tensor":
            parts = []
            if x_num.shape[1] > 0:
                parts.append(x_num)
            if self.embeddings and x_cat is not None and x_cat.shape[1] > 0:
                embs = [emb(x_cat[:, j]) for j, emb in enumerate(self.embeddings)]
                parts.append(self.emb_drop(torch.cat(embs, dim=1)))
            h = torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]
            if self.arch == "resnet":
                h = self.in_proj(h)
                for blk in self.blocks:
                    h = blk(h)
                return self.head(self.head_act(self.head_norm(h)))
            return self.mlp(h)


# =====================================================================
# 2. 순수 NumPy BLAS 백엔드 (PyTorch 미설치/DLL 오류 시 동일 아키텍처 완벽 구현)
# =====================================================================
def _np_act_forward(x: np.ndarray, act: str) -> Tuple[np.ndarray, Any]:
    if act == "relu":
        mask = (x > 0.0).astype(float)
        return x * mask, mask
    if act == "gelu":
        c = math.sqrt(2.0 / math.pi)
        u = c * (x + 0.044715 * (x ** 3))
        th = np.tanh(np.clip(u, -20.0, 20.0))
        return 0.5 * x * (1.0 + th), (x, th, c)
    # 기본 silu (swish)
    sig = 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))
    return x * sig, (x, sig)


def _np_act_backward(dy: np.ndarray, cache: Any, act: str) -> np.ndarray:
    if act == "relu":
        return dy * cache
    if act == "gelu":
        x, th, c = cache
        sech2 = 1.0 - th * th
        du_dx = c * (1.0 + 3.0 * 0.044715 * (x * x))
        return dy * (0.5 * (1.0 + th) + 0.5 * x * sech2 * du_dx)
    # silu
    x, sig = cache
    return dy * (sig * (1.0 + x * (1.0 - sig)))


def _np_norm_forward(
    x: np.ndarray,
    gamma: np.ndarray,
    beta: np.ndarray,
    norm_type: str,
    training: bool,
    run_mean: Optional[np.ndarray] = None,
    run_var: Optional[np.ndarray] = None,
    momentum: float = 0.1,
) -> Tuple[np.ndarray, Any]:
    eps = 1e-5
    if norm_type == "none":
        return x, None
    if norm_type == "layernorm":
        mu = np.mean(x, axis=1, keepdims=True)
        var = np.var(x, axis=1, keepdims=True)
        inv_std = 1.0 / np.sqrt(var + eps)
        x_hat = (x - mu) * inv_std
        return x_hat * gamma + beta, (x_hat, inv_std, gamma)
    # batchnorm
    if training and x.shape[0] > 1:
        mu = np.mean(x, axis=0, keepdims=True)
        var = np.var(x, axis=0, keepdims=True)
        if run_mean is not None and run_var is not None:
            run_mean[:] = (1.0 - momentum) * run_mean + momentum * mu.ravel()
            run_var[:] = (1.0 - momentum) * run_var + momentum * var.ravel()
        inv_std = 1.0 / np.sqrt(var + eps)
        x_hat = (x - mu) * inv_std
        return x_hat * gamma + beta, (x_hat, inv_std, gamma)
    mu_e = run_mean.reshape(1, -1) if run_mean is not None else np.zeros((1, x.shape[1]))
    var_e = run_var.reshape(1, -1) if run_var is not None else np.ones((1, x.shape[1]))
    inv_std = 1.0 / np.sqrt(var_e + eps)
    x_hat = (x - mu_e) * inv_std
    return x_hat * gamma + beta, (x_hat, inv_std, gamma)


def _np_norm_backward(dy: np.ndarray, cache: Any, norm_type: str) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    if norm_type == "none" or cache is None:
        return dy, None, None
    x_hat, inv_std, gamma = cache
    dgamma = np.sum(dy * x_hat, axis=0)
    dbeta = np.sum(dy, axis=0)
    dx_hat = dy * gamma
    if norm_type == "layernorm":
        d = float(dy.shape[1])
        sum1 = np.sum(dx_hat, axis=1, keepdims=True)
        sum2 = np.sum(dx_hat * x_hat, axis=1, keepdims=True)
        dx = (inv_std / d) * (d * dx_hat - sum1 - x_hat * sum2)
        return dx, dgamma, dbeta
    # batchnorm
    n = float(max(1, dy.shape[0]))
    sum1 = np.sum(dx_hat, axis=0, keepdims=True)
    sum2 = np.sum(dx_hat * x_hat, axis=0, keepdims=True)
    dx = (inv_std / n) * (n * dx_hat - sum1 - x_hat * sum2)
    return dx, dgamma, dbeta


class _NumpyTabularNet:
    """
    PyTorch와 100% 동일한 구조(범주형 임베딩 · Tabular ResNet/MLP · LayerNorm/BatchNorm ·
    SiLU/GELU/ReLU · Dropout · AdamW · GradClip)를 순수 NumPy로 구현한 단일 신경망.
    """

    def __init__(
        self,
        num_dim: int,
        cat_embed_dims: List[Tuple[int, int]],
        out_dim: int,
        arch: str = "resnet",
        hidden_sizes: Tuple[int, ...] = (128, 64),
        activation: str = "silu",
        norm_type: str = "layernorm",
        dropout: float = 0.15,
        seed: int = 42,
    ):
        self.num_dim = int(num_dim)
        self.cat_embed_dims = list(cat_embed_dims)
        self.out_dim = int(out_dim)
        self.arch = arch
        self.hidden_sizes = tuple(int(h) for h in (hidden_sizes or (128, 64)))
        self.activation = activation
        self.norm_type = norm_type
        self.dropout = float(dropout)
        self.emb_dropout = min(0.20, self.dropout)

        rng = np.random.default_rng(seed)
        self.params: Dict[str, np.ndarray] = {}
        self.bn_stats: Dict[str, np.ndarray] = {}
        self.decay_keys: set = set()

        # 범주형 임베딩 파라미터
        for j, (card, dim) in enumerate(self.cat_embed_dims):
            key = f"emb_{j}"
            self.params[key] = rng.normal(0.0, 0.05, size=(card, dim)).astype(np.float64)
            self.decay_keys.add(key)

        in_dim = self.num_dim + sum(dim for _, dim in self.cat_embed_dims)

        def _init_linear(prefix: str, d_in: int, d_out: int, gain: float = 1.414) -> None:
            std = gain / math.sqrt(max(1, d_in))
            self.params[f"{prefix}_W"] = rng.normal(0.0, std, size=(d_in, d_out)).astype(np.float64)
            self.params[f"{prefix}_b"] = np.zeros(d_out, dtype=np.float64)
            self.decay_keys.add(f"{prefix}_W")

        def _init_norm(prefix: str, dim: int) -> None:
            if self.norm_type != "none":
                self.params[f"{prefix}_g"] = np.ones(dim, dtype=np.float64)
                self.params[f"{prefix}_b"] = np.zeros(dim, dtype=np.float64)
                if self.norm_type == "batchnorm":
                    self.bn_stats[f"{prefix}_rm"] = np.zeros(dim, dtype=np.float64)
                    self.bn_stats[f"{prefix}_rv"] = np.ones(dim, dtype=np.float64)

        if self.arch == "resnet":
            self.width = self.hidden_sizes[0]
            self.n_blocks = max(1, len(self.hidden_sizes))
            _init_linear("in_proj", in_dim, self.width, gain=1.0)
            for b in range(self.n_blocks):
                _init_norm(f"blk{b}_norm", self.width)
                _init_linear(f"blk{b}_fc1", self.width, self.width, gain=1.414)
                # 잔차 출력층은 작은 스케일로 초기화해 초기 단계가 항등 사상에 가깝게 안정 수렴
                _init_linear(f"blk{b}_fc2", self.width, self.width, gain=0.5)
            _init_norm("head_norm", self.width)
            _init_linear("head", self.width, self.out_dim, gain=1.0)
        else:
            prev = in_dim
            for l_i, w in enumerate(self.hidden_sizes):
                _init_linear(f"mlp{l_i}", prev, w, gain=1.414)
                _init_norm(f"mlp{l_i}_norm", w)
                prev = w
            _init_linear("mlp_head", prev, self.out_dim, gain=1.0)

    def _norm_fwd(self, x: np.ndarray, prefix: str, training: bool) -> Tuple[np.ndarray, Any]:
        if self.norm_type == "none":
            return x, None
        return _np_norm_forward(
            x,
            self.params[f"{prefix}_g"],
            self.params[f"{prefix}_b"],
            self.norm_type,
            training,
            run_mean=self.bn_stats.get(f"{prefix}_rm"),
            run_var=self.bn_stats.get(f"{prefix}_rv"),
        )

    def forward(
        self,
        x_num: np.ndarray,
        x_cat: Optional[np.ndarray],
        training: bool = False,
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        cache: Dict[str, Any] = {"has_num": x_num.shape[1] > 0, "num_dim": x_num.shape[1]}
        parts: List[np.ndarray] = []
        if x_num.shape[1] > 0:
            parts.append(x_num)

        if self.cat_embed_dims and x_cat is not None and x_cat.shape[1] > 0:
            emb_list = [self.params[f"emb_{j}"][x_cat[:, j]] for j in range(len(self.cat_embed_dims))]
            emb_cat = np.hstack(emb_list)
            if training and self.emb_dropout > 0 and rng is not None:
                keep = 1.0 - self.emb_dropout
                emask = (rng.random(emb_cat.shape) < keep).astype(np.float64) / keep
                emb_cat = emb_cat * emask
                cache["emb_mask"] = emask
            else:
                cache["emb_mask"] = None
            cache["x_cat"] = x_cat
            parts.append(emb_cat)
        else:
            cache["x_cat"] = None

        h0 = np.hstack(parts) if len(parts) > 1 else parts[0]
        cache["h0"] = h0

        if self.arch == "resnet":
            h = h0 @ self.params["in_proj_W"] + self.params["in_proj_b"]
            blk_caches: List[Dict[str, Any]] = []
            for b in range(self.n_blocks):
                bc: Dict[str, Any] = {}
                u, bc["norm"] = self._norm_fwd(h, f"blk{b}_norm", training)
                bc["u_norm"] = u
                z1 = u @ self.params[f"blk{b}_fc1_W"] + self.params[f"blk{b}_fc1_b"]
                a1, bc["act"] = _np_act_forward(z1, self.activation)
                if training and self.dropout > 0 and rng is not None:
                    keep = 1.0 - self.dropout
                    m1 = (rng.random(a1.shape) < keep).astype(np.float64) / keep
                    a1 = a1 * m1
                    bc["m1"] = m1
                else:
                    bc["m1"] = None
                bc["a1"] = a1
                z2 = a1 @ self.params[f"blk{b}_fc2_W"] + self.params[f"blk{b}_fc2_b"]
                if training and self.dropout > 0 and rng is not None:
                    keep = 1.0 - self.dropout
                    m2 = (rng.random(z2.shape) < keep).astype(np.float64) / keep
                    z2 = z2 * m2
                    bc["m2"] = m2
                else:
                    bc["m2"] = None
                h = h + z2
                blk_caches.append(bc)
            cache["blks"] = blk_caches
            hn, cache["head_norm"] = self._norm_fwd(h, "head_norm", training)
            ha, cache["head_act"] = _np_act_forward(hn, self.activation)
            cache["ha"] = ha
            out = ha @ self.params["head_W"] + self.params["head_b"]
            return out, cache

        # 표준 MLP
        mlp_caches: List[Dict[str, Any]] = []
        h = h0
        for l_i in range(len(self.hidden_sizes)):
            lc: Dict[str, Any] = {"in": h}
            z = h @ self.params[f"mlp{l_i}_W"] + self.params[f"mlp{l_i}_b"]
            zn, lc["norm"] = self._norm_fwd(z, f"mlp{l_i}_norm", training)
            a, lc["act"] = _np_act_forward(zn, self.activation)
            if training and self.dropout > 0 and rng is not None:
                keep = 1.0 - self.dropout
                dm = (rng.random(a.shape) < keep).astype(np.float64) / keep
                a = a * dm
                lc["dm"] = dm
            else:
                lc["dm"] = None
            h = a
            mlp_caches.append(lc)
        cache["mlp_layers"] = mlp_caches
        cache["mlp_last"] = h
        out = h @ self.params["mlp_head_W"] + self.params["mlp_head_b"]
        return out, cache

    def backward(self, dout: np.ndarray, cache: Dict[str, Any]) -> Dict[str, np.ndarray]:
        grads: Dict[str, np.ndarray] = {}
        if self.arch == "resnet":
            grads["head_W"] = cache["ha"].T @ dout
            grads["head_b"] = np.sum(dout, axis=0)
            dha = dout @ self.params["head_W"].T
            dhn = _np_act_backward(dha, cache["head_act"], self.activation)
            dh, dg, db = _np_norm_backward(dhn, cache["head_norm"], self.norm_type)
            if dg is not None:
                grads["head_norm_g"] = dg
                grads["head_norm_b"] = db

            for b in range(self.n_blocks - 1, -1, -1):
                bc = cache["blks"][b]
                dz2 = dh if bc["m2"] is None else (dh * bc["m2"])
                grads[f"blk{b}_fc2_W"] = bc["a1"].T @ dz2
                grads[f"blk{b}_fc2_b"] = np.sum(dz2, axis=0)
                da1 = dz2 @ self.params[f"blk{b}_fc2_W"].T
                if bc["m1"] is not None:
                    da1 = da1 * bc["m1"]
                dz1 = _np_act_backward(da1, bc["act"], self.activation)
                grads[f"blk{b}_fc1_W"] = bc["u_norm"].T @ dz1
                grads[f"blk{b}_fc1_b"] = np.sum(dz1, axis=0)
                du_norm = dz1 @ self.params[f"blk{b}_fc1_W"].T
                du, dg_b, db_b = _np_norm_backward(du_norm, bc["norm"], self.norm_type)
                if dg_b is not None:
                    grads[f"blk{b}_norm_g"] = dg_b
                    grads[f"blk{b}_norm_b"] = db_b
                dh = dh + du

            grads["in_proj_W"] = cache["h0"].T @ dh
            grads["in_proj_b"] = np.sum(dh, axis=0)
            dh0 = dh @ self.params["in_proj_W"].T
        else:
            grads["mlp_head_W"] = cache["mlp_last"].T @ dout
            grads["mlp_head_b"] = np.sum(dout, axis=0)
            dh = dout @ self.params["mlp_head_W"].T
            for l_i in range(len(self.hidden_sizes) - 1, -1, -1):
                lc = cache["mlp_layers"][l_i]
                da = dh if lc["dm"] is None else (dh * lc["dm"])
                dzn = _np_act_backward(da, lc["act"], self.activation)
                dz, dg_l, db_l = _np_norm_backward(dzn, lc["norm"], self.norm_type)
                if dg_l is not None:
                    grads[f"mlp{l_i}_norm_g"] = dg_l
                    grads[f"mlp{l_i}_norm_b"] = db_l
                grads[f"mlp{l_i}_W"] = lc["in"].T @ dz
                grads[f"mlp{l_i}_b"] = np.sum(dz, axis=0)
                dh = dz @ self.params[f"mlp{l_i}_W"].T
            dh0 = dh

        # 범주형 임베딩 역전파
        if self.cat_embed_dims and cache.get("x_cat") is not None:
            x_cat = cache["x_cat"]
            d_emb = dh0[:, cache["num_dim"] :]
            if cache.get("emb_mask") is not None:
                d_emb = d_emb * cache["emb_mask"]
            offset = 0
            for j, (card, dim) in enumerate(self.cat_embed_dims):
                d_slice = d_emb[:, offset : offset + dim]
                dE = np.zeros((card, dim), dtype=np.float64)
                np.add.at(dE, x_cat[:, j], d_slice)
                grads[f"emb_{j}"] = dE
                offset += dim

        return grads

    def clone_weights(self) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        return (
            {k: v.copy() for k, v in self.params.items()},
            {k: v.copy() for k, v in self.bn_stats.items()},
        )

    def load_weights(self, state: Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]) -> None:
        p, b = state
        self.params = {k: v.copy() for k, v in p.items()}
        self.bn_stats = {k: v.copy() for k, v in b.items()}


def _np_loss_and_grad(
    out: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    problem_type: str,
    loss_type: str,
) -> Tuple[float, np.ndarray]:
    """손실값(스칼라)과 출력층 기울기(dout)를 계산합니다 (sample_weight 완벽 반영)."""
    w_norm = w / max(1e-12, float(np.sum(w)))
    if problem_type == "regression":
        r = out.ravel() - y.ravel()
        if loss_type == "huber":
            delta = 1.35
            abs_r = np.abs(r)
            quad = abs_r <= delta
            per = np.where(quad, 0.5 * r * r, delta * (abs_r - 0.5 * delta))
            dr = np.clip(r, -delta, delta)
        else:
            per = 0.5 * r * r
            dr = r
        return float(np.sum(w_norm * per)), (w_norm * dr).reshape(-1, 1)

    if problem_type == "binary":
        z = out.ravel()
        yt = y.ravel().astype(np.float64)
        # 수치 안정 BCEWithLogits: max(z,0) - z*y + log(1 + exp(-|z|))
        per = np.maximum(z, 0.0) - z * yt + np.log1p(np.exp(-np.abs(z)))
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
        dz = w_norm * (p - yt)
        return float(np.sum(w_norm * per)), dz.reshape(-1, 1)

    # multiclass: 수치 안정 Softmax Cross-Entropy
    z_shift = out - np.max(out, axis=1, keepdims=True)
    exp_z = np.exp(np.clip(z_shift, -40.0, 40.0))
    probs = exp_z / np.maximum(np.sum(exp_z, axis=1, keepdims=True), 1e-12)
    y_int = y.astype(int)
    idx = np.arange(len(y_int))
    per = -np.log(np.clip(probs[idx, y_int], 1e-12, 1.0))
    dz = probs.copy()
    dz[idx, y_int] -= 1.0
    dz *= w_norm.reshape(-1, 1)
    return float(np.sum(w_norm * per)), dz


# =====================================================================
# 3. 통합 사용자 클래스 (TabularNeuralNetwork — PyTorch + NumPy 이중 백엔드)
# =====================================================================
class TabularNeuralNetwork:
    """
    정형 데이터 전용 확장 신경망 모델.
    - PyTorch 사용 가능 시 PyTorch(CUDA/CPU)로 학습, 불가 시 동일 아키텍처의 NumPy ResNet/MLP로 자동 실행.
    - 시드 앙상블, 회귀 타깃 표준화, 범주형 임베딩, sample_weight, 조기 종료, 학습 곡선 이력을 모두 내장합니다.
    """

    def __init__(
        self,
        problem_type: str = "regression",
        n_classes: int = 1,
        arch: str = "resnet",
        hidden_sizes: Tuple[int, ...] = (128, 64),
        activation: str = "silu",
        norm_type: str = "layernorm",
        dropout: float = 0.15,
        lr: float = 2e-3,
        weight_decay: float = 1e-3,
        max_epochs: int = 180,
        patience: int = 24,
        batch_size: int = 64,
        loss_type: str = "huber",
        n_ensemble: int = 3,
        grad_clip: float = 1.0,
        use_cat_embeddings: bool = True,
        use_gpu: bool = False,
        random_state: int = 42,
    ):
        self.problem_type = str(problem_type or "regression").lower().strip()
        self.n_classes = max(1, int(n_classes or 1))
        self.arch = "mlp" if str(arch or "resnet").lower().strip() == "mlp" else "resnet"
        if isinstance(hidden_sizes, int):
            self.hidden_sizes: Tuple[int, ...] = (int(hidden_sizes), max(16, int(hidden_sizes) // 2))
        else:
            self.hidden_sizes = tuple(max(8, int(h)) for h in (hidden_sizes or (128, 64)))
        self.activation = str(activation or "silu").lower().strip()
        if self.activation not in ("silu", "gelu", "relu"):
            self.activation = "silu"
        self.norm_type = str(norm_type or "layernorm").lower().strip()
        if self.norm_type not in ("layernorm", "batchnorm", "none"):
            self.norm_type = "layernorm"
        self.dropout = max(0.0, min(0.5, float(dropout)))
        self.lr = max(1e-5, min(0.1, float(lr)))
        self.weight_decay = max(0.0, min(0.5, float(weight_decay)))
        self.max_epochs = max(20, min(600, int(max_epochs)))
        self.patience = max(6, min(80, int(patience)))
        self.batch_size = max(16, min(512, int(batch_size)))
        self.loss_type = "mse" if str(loss_type or "huber").lower().strip() == "mse" else "huber"
        self.n_ensemble = max(1, min(7, int(n_ensemble)))
        self.grad_clip = max(0.1, float(grad_clip))
        self.use_cat_embeddings = bool(use_cat_embeddings)
        self.use_gpu = bool(use_gpu)
        self.random_state = int(random_state)

        # 학습 후 채워지는 상태
        self.backend_: str = "numpy_resnet"
        self.num_dim_: int = 0
        self.cat_embed_dims_: List[Tuple[int, int]] = []
        self.out_dim_: int = 1
        self.y_mean_: float = 0.0
        self.y_std_: float = 1.0
        self.classes_: Optional[np.ndarray] = None
        self.members_: List[Any] = []
        self.loss_history_: Dict[str, Any] = {}
        self.converged_: bool = False
        self.best_epoch_: int = 0
        self.architecture_summary_: Dict[str, Any] = {}

    def _fit_one_torch(
        self,
        X_num: np.ndarray,
        X_cat: Optional[np.ndarray],
        y_target: np.ndarray,
        sw: np.ndarray,
        seed: int,
        device_str: str,
    ) -> Tuple[Any, List[float], List[float], int, bool]:
        torch.manual_seed(seed)
        if device_str == "cuda":
            torch.cuda.manual_seed_all(seed)
        device = torch.device(device_str)

        n = len(X_num)
        tr_idx, va_idx = _split_internal_val(n, y_target, self.problem_type, seed)
        net = _TorchTabularNet(
            num_dim=self.num_dim_,
            cat_embed_dims=self.cat_embed_dims_,
            out_dim=self.out_dim_,
            arch=self.arch,
            hidden_sizes=self.hidden_sizes,
            activation=self.activation,
            norm_type=self.norm_type,
            dropout=self.dropout,
        ).to(device)

        decay_p, no_decay_p = [], []
        for pname, param in net.named_parameters():
            if not param.requires_grad:
                continue
            if param.ndim < 2 or "norm" in pname or "bias" in pname:
                no_decay_p.append(param)
            else:
                decay_p.append(param)
        opt = torch.optim.AdamW(
            [
                {"params": decay_p, "weight_decay": self.weight_decay},
                {"params": no_decay_p, "weight_decay": 0.0},
            ],
            lr=self.lr,
        )

        x_num_t = torch.tensor(X_num, dtype=torch.float32, device=device)
        x_cat_t = torch.tensor(X_cat, dtype=torch.long, device=device) if (X_cat is not None and X_cat.shape[1] > 0) else None
        sw_t = torch.tensor(sw, dtype=torch.float32, device=device)
        if self.problem_type == "multiclass":
            y_t = torch.tensor(y_target.astype(np.int64), dtype=torch.long, device=device)
        else:
            y_t = torch.tensor(y_target.astype(np.float32), dtype=torch.float32, device=device)

        def _batch_loss(out_t: "torch.Tensor", yb: "torch.Tensor", wb: "torch.Tensor") -> "torch.Tensor":
            w_n = wb / torch.clamp(wb.sum(), min=1e-12)
            if self.problem_type == "regression":
                if self.loss_type == "huber":
                    per = F.huber_loss(out_t.squeeze(-1), yb, delta=1.35, reduction="none")
                else:
                    per = 0.5 * (out_t.squeeze(-1) - yb) ** 2
                return (w_n * per).sum()
            if self.problem_type == "binary":
                per = F.binary_cross_entropy_with_logits(out_t.squeeze(-1), yb, reduction="none")
                return (w_n * per).sum()
            per = F.cross_entropy(out_t, yb, reduction="none")
            return (w_n * per).sum()

        rng = np.random.default_rng(seed)
        bs = min(self.batch_size, max(16, len(tr_idx)))
        max_ep = self.max_epochs if va_idx is not None else min(80, self.max_epochs)
        tr_hist, va_hist = [], []
        best_val = float("inf")
        best_ep = 1
        best_state = None
        no_imp = 0
        converged = False

        for ep in range(max_ep):
            cur_lr = _cosine_lr(ep, max_ep, self.lr)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            net.train()
            perm = rng.permutation(tr_idx)
            ep_losses = []
            for start in range(0, len(perm), bs):
                b_idx = perm[start : start + bs]
                if self.norm_type == "batchnorm" and len(b_idx) < 2:
                    continue
                opt.zero_grad()
                xb_n = x_num_t[b_idx]
                xb_c = x_cat_t[b_idx] if x_cat_t is not None else None
                out = net(xb_n, xb_c)
                loss = _batch_loss(out, y_t[b_idx], sw_t[b_idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), self.grad_clip)
                opt.step()
                ep_losses.append(float(loss.item()))

            tr_l = float(np.mean(ep_losses)) if ep_losses else 0.0
            tr_hist.append(tr_l)

            if va_idx is not None:
                net.eval()
                with torch.no_grad():
                    v_out = net(x_num_t[va_idx], x_cat_t[va_idx] if x_cat_t is not None else None)
                    va_l = float(_batch_loss(v_out, y_t[va_idx], sw_t[va_idx]).item())
                va_hist.append(va_l)
                if va_l < best_val - 1e-5:
                    best_val = va_l
                    best_ep = ep + 1
                    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                    no_imp = 0
                else:
                    no_imp += 1
                    if no_imp >= self.patience:
                        converged = True
                        break
            else:
                va_hist.append(tr_l)
                best_ep = ep + 1

        net.to("cpu")
        if best_state is not None:
            net.load_state_dict(best_state)
        net.eval()
        if device_str == "cuda":
            try:
                del x_num_t, x_cat_t, y_t, sw_t
                torch.cuda.empty_cache()
            except Exception:
                pass
        return net, tr_hist, va_hist, best_ep, converged

    def _fit_one_numpy(
        self,
        X_num: np.ndarray,
        X_cat: Optional[np.ndarray],
        y_target: np.ndarray,
        sw: np.ndarray,
        seed: int,
    ) -> Tuple[_NumpyTabularNet, List[float], List[float], int, bool]:
        n = len(X_num)
        tr_idx, va_idx = _split_internal_val(n, y_target, self.problem_type, seed)
        net = _NumpyTabularNet(
            num_dim=self.num_dim_,
            cat_embed_dims=self.cat_embed_dims_,
            out_dim=self.out_dim_,
            arch=self.arch,
            hidden_sizes=self.hidden_sizes,
            activation=self.activation,
            norm_type=self.norm_type,
            dropout=self.dropout,
            seed=seed,
        )

        # AdamW 모멘트 버퍼 초기화
        m_buf = {k: np.zeros_like(v) for k, v in net.params.items()}
        v_buf = {k: np.zeros_like(v) for k, v in net.params.items()}
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step_t = 0

        rng = np.random.default_rng(seed + 13)
        bs = min(self.batch_size, max(16, len(tr_idx)))
        max_ep = self.max_epochs if va_idx is not None else min(80, self.max_epochs)
        tr_hist, va_hist = [], []
        best_val = float("inf")
        best_ep = 1
        best_state = None
        no_imp = 0
        converged = False

        for ep in range(max_ep):
            cur_lr = _cosine_lr(ep, max_ep, self.lr)
            perm = rng.permutation(tr_idx)
            ep_losses = []
            for start in range(0, len(perm), bs):
                b_idx = perm[start : start + bs]
                if self.norm_type == "batchnorm" and len(b_idx) < 2:
                    continue
                xb_n = X_num[b_idx]
                xb_c = X_cat[b_idx] if (X_cat is not None and X_cat.shape[1] > 0) else None
                out, cache = net.forward(xb_n, xb_c, training=True, rng=rng)
                loss, dout = _np_loss_and_grad(out, y_target[b_idx], sw[b_idx], self.problem_type, self.loss_type)
                grads = net.backward(dout, cache)

                # Global L2 Gradient Clipping
                g_sq = sum(float(np.sum(g * g)) for g in grads.values())
                g_norm = math.sqrt(max(0.0, g_sq))
                clip_scale = (self.grad_clip / g_norm) if g_norm > self.grad_clip else 1.0

                step_t += 1
                bc1 = 1.0 - (beta1 ** step_t)
                bc2 = 1.0 - (beta2 ** step_t)
                for k, p_arr in net.params.items():
                    if k not in grads:
                        continue
                    g = grads[k] * clip_scale
                    # Decoupled Weight Decay (가중치/임베딩에만 적용, Norm/bias 제외)
                    if k in net.decay_keys and self.weight_decay > 0:
                        p_arr *= (1.0 - cur_lr * self.weight_decay)
                    m_buf[k] = beta1 * m_buf[k] + (1.0 - beta1) * g
                    v_buf[k] = beta2 * v_buf[k] + (1.0 - beta2) * (g * g)
                    m_hat = m_buf[k] / bc1
                    v_hat = v_buf[k] / bc2
                    p_arr -= cur_lr * m_hat / (np.sqrt(v_hat) + eps)

                ep_losses.append(loss)

            tr_l = float(np.mean(ep_losses)) if ep_losses else 0.0
            tr_hist.append(tr_l)

            if va_idx is not None:
                v_out, _ = net.forward(
                    X_num[va_idx],
                    X_cat[va_idx] if (X_cat is not None and X_cat.shape[1] > 0) else None,
                    training=False,
                )
                va_l, _ = _np_loss_and_grad(v_out, y_target[va_idx], sw[va_idx], self.problem_type, self.loss_type)
                va_hist.append(va_l)
                if va_l < best_val - 1e-5:
                    best_val = va_l
                    best_ep = ep + 1
                    best_state = net.clone_weights()
                    no_imp = 0
                else:
                    no_imp += 1
                    if no_imp >= self.patience:
                        converged = True
                        break
            else:
                va_hist.append(tr_l)
                best_ep = ep + 1

        if best_state is not None:
            net.load_weights(best_state)
        return net, tr_hist, va_hist, best_ep, converged

    def fit(
        self,
        X_num: np.ndarray,
        y: np.ndarray,
        X_cat: Optional[np.ndarray] = None,
        cat_cardinalities: Optional[List[int]] = None,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "TabularNeuralNetwork":
        Xn = np.asarray(X_num, dtype=np.float64)
        if Xn.ndim == 1:
            Xn = Xn.reshape(-1, 1)
        Xn = np.nan_to_num(Xn, nan=0.0, posinf=0.0, neginf=0.0)
        n = len(Xn)

        Xc: Optional[np.ndarray] = None
        embed_dims: List[Tuple[int, int]] = []
        if self.use_cat_embeddings and X_cat is not None and cat_cardinalities:
            Xc = np.asarray(X_cat, dtype=np.int64)
            if Xc.ndim == 1:
                Xc = Xc.reshape(-1, 1)
            for j, card in enumerate(cat_cardinalities):
                c_safe = max(2, int(card))
                Xc[:, j] = np.clip(Xc[:, j], 0, c_safe - 1)
                embed_dims.append((c_safe, compute_embedding_dim(c_safe, n_rows=n)))

        self.num_dim_ = int(Xn.shape[1])
        self.cat_embed_dims_ = embed_dims
        if self.num_dim_ == 0 and not embed_dims:
            Xn = np.zeros((n, 1), dtype=np.float64)
            self.num_dim_ = 1

        y_arr = np.asarray(y)
        if self.problem_type == "regression":
            yf = y_arr.astype(np.float64).ravel()
            self.y_mean_ = float(np.mean(yf))
            y_s = float(np.std(yf))
            self.y_std_ = y_s if y_s > 1e-12 else 1.0
            y_target = (yf - self.y_mean_) / self.y_std_
            self.out_dim_ = 1
            self.classes_ = None
        elif self.problem_type == "binary":
            y_target = y_arr.astype(np.float64).ravel()
            self.out_dim_ = 1
            self.classes_ = np.array([0, 1], dtype=int)
        else:
            y_target = y_arr.astype(np.int64).ravel()
            self.out_dim_ = max(2, int(self.n_classes))
            self.classes_ = np.arange(self.out_dim_, dtype=int)

        if sample_weight is not None and len(sample_weight) == n:
            sw = np.clip(np.asarray(sample_weight, dtype=np.float64).ravel(), 1e-6, 1e6)
        else:
            sw = np.ones(n, dtype=np.float64)

        # 백엔드 자동 선택 (PyTorch CUDA → PyTorch CPU → NumPy ResNet)
        use_torch = False
        device_str = "cpu"
        if _HAS_TORCH and torch is not None:
            use_torch = True
            if self.use_gpu:
                try:
                    if torch.cuda.is_available():
                        device_str = "cuda"
                except Exception:
                    device_str = "cpu"
            self.backend_ = "pytorch_cuda" if device_str == "cuda" else "pytorch_cpu"
        else:
            self.backend_ = "numpy_resnet"

        self.members_ = []
        all_tr_hists: List[List[float]] = []
        all_va_hists: List[List[float]] = []
        best_epochs: List[int] = []
        conv_flags: List[bool] = []

        for m_i in range(self.n_ensemble):
            m_seed = self.random_state + m_i * 97
            if use_torch:
                try:
                    net, tr_h, va_h, b_ep, conv = self._fit_one_torch(Xn, Xc, y_target, sw, m_seed, device_str)
                except Exception:
                    # CUDA OOM 등 PyTorch 예외 시 동일 아키텍처 NumPy 백엔드로 안전 폴백
                    use_torch = False
                    self.backend_ = "numpy_resnet"
                    net, tr_h, va_h, b_ep, conv = self._fit_one_numpy(Xn, Xc, y_target, sw, m_seed)
            else:
                net, tr_h, va_h, b_ep, conv = self._fit_one_numpy(Xn, Xc, y_target, sw, m_seed)
            self.members_.append(net)
            all_tr_hists.append(tr_h)
            all_va_hists.append(va_h)
            best_epochs.append(b_ep)
            conv_flags.append(conv)

        # 시드 앙상블 평균 학습 곡선 집계 (각 에포크까지 도달한 멤버들의 평균)
        max_len = max((len(h) for h in all_tr_hists), default=0)
        mean_tr = [
            round(float(np.mean([h[e] for h in all_tr_hists if e < len(h)])), 5)
            for e in range(max_len)
        ]
        mean_va = [
            round(float(np.mean([h[e] for h in all_va_hists if e < len(h)])), 5)
            for e in range(max_len)
        ]
        self.best_epoch_ = int(round(float(np.mean(best_epochs)))) if best_epochs else 0
        self.converged_ = any(conv_flags)
        self.loss_history_ = {
            "epochs": list(range(1, max_len + 1)),
            "train_loss": mean_tr,
            "val_loss": mean_va,
            "best_epoch": self.best_epoch_,
            "converged": self.converged_,
            "max_epochs": self.max_epochs,
        }
        self.architecture_summary_ = {
            "backend": self.backend_,
            "arch": self.arch,
            "hidden_sizes": list(self.hidden_sizes),
            "activation": self.activation,
            "norm_type": self.norm_type,
            "dropout": self.dropout,
            "loss_type": self.loss_type if self.problem_type == "regression" else ("bce" if self.problem_type == "binary" else "cross_entropy"),
            "target_standardized": (self.problem_type == "regression"),
            "n_ensemble": self.n_ensemble,
            "cat_embed_count": len(self.cat_embed_dims_),
            "cat_embed_total_dim": sum(d for _, d in self.cat_embed_dims_),
            "best_epoch": self.best_epoch_,
            "converged": self.converged_,
        }
        return self

    def _raw_member_outputs(self, X_num: np.ndarray, X_cat: Optional[np.ndarray]) -> List[np.ndarray]:
        Xn = np.asarray(X_num, dtype=np.float64)
        if Xn.ndim == 1:
            Xn = Xn.reshape(-1, 1)
        Xn = np.nan_to_num(Xn, nan=0.0, posinf=0.0, neginf=0.0)
        if Xn.shape[1] == 0 and not self.cat_embed_dims_:
            Xn = np.zeros((len(Xn), 1), dtype=np.float64)

        Xc: Optional[np.ndarray] = None
        if self.cat_embed_dims_ and X_cat is not None:
            Xc = np.asarray(X_cat, dtype=np.int64)
            if Xc.ndim == 1:
                Xc = Xc.reshape(-1, 1)
            for j, (card, _) in enumerate(self.cat_embed_dims_):
                Xc[:, j] = np.clip(Xc[:, j], 0, card - 1)

        outs: List[np.ndarray] = []
        for net in self.members_:
            if isinstance(net, _NumpyTabularNet):
                o, _ = net.forward(Xn, Xc, training=False)
                outs.append(o)
            elif _HAS_TORCH and torch is not None:
                net.eval()
                with torch.no_grad():
                    xt_n = torch.tensor(Xn, dtype=torch.float32)
                    xt_c = torch.tensor(Xc, dtype=torch.long) if (Xc is not None and Xc.shape[1] > 0) else None
                    o = net(xt_n, xt_c).detach().cpu().numpy().astype(np.float64)
                outs.append(o)
        return outs

    def predict(self, X_num: np.ndarray, X_cat: Optional[np.ndarray] = None) -> np.ndarray:
        outs = self._raw_member_outputs(X_num, X_cat)
        if self.problem_type == "regression":
            preds = [o.ravel() * self.y_std_ + self.y_mean_ for o in outs]
            return np.mean(preds, axis=0)
        probs = self.predict_proba(X_num, X_cat)
        return np.argmax(probs, axis=1)

    def predict_proba(self, X_num: np.ndarray, X_cat: Optional[np.ndarray] = None) -> np.ndarray:
        outs = self._raw_member_outputs(X_num, X_cat)
        if self.problem_type == "binary":
            p1_list = [1.0 / (1.0 + np.exp(-np.clip(o.ravel(), -30.0, 30.0))) for o in outs]
            p1 = np.clip(np.mean(p1_list, axis=0), 1e-6, 1.0 - 1e-6)
            return np.column_stack([1.0 - p1, p1])
        prob_list = []
        for o in outs:
            z = o - np.max(o, axis=1, keepdims=True)
            ez = np.exp(np.clip(z, -40.0, 40.0))
            prob_list.append(ez / np.maximum(np.sum(ez, axis=1, keepdims=True), 1e-12))
        probs = np.clip(np.mean(prob_list, axis=0), 1e-6, 1.0)
        probs /= np.sum(probs, axis=1, keepdims=True)
        return probs

    def __getstate__(self) -> Dict[str, Any]:
        """PyTorch 멤버는 CPU state_dict로 변환해 GPU 없는 PC에서도 안전하게 로드되도록 직렬화합니다."""
        state = copy.copy(self.__dict__)
        ser_members = []
        for net in self.members_:
            if isinstance(net, _NumpyTabularNet):
                ser_members.append(("numpy", net))
            elif _HAS_TORCH and torch is not None:
                ser_members.append(("torch", {k: v.detach().cpu() for k, v in net.state_dict().items()}))
        state["members_"] = ser_members
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)
        restored = []
        for item in state.get("members_", []):
            if isinstance(item, tuple) and len(item) == 2:
                kind, payload = item
                if kind == "numpy":
                    restored.append(payload)
                elif kind == "torch" and _HAS_TORCH and torch is not None:
                    net = _TorchTabularNet(
                        num_dim=self.num_dim_,
                        cat_embed_dims=self.cat_embed_dims_,
                        out_dim=self.out_dim_,
                        arch=self.arch,
                        hidden_sizes=self.hidden_sizes,
                        activation=self.activation,
                        norm_type=self.norm_type,
                        dropout=self.dropout,
                    )
                    net.load_state_dict(payload)
                    net.eval()
                    restored.append(net)
            else:
                restored.append(item)
        self.members_ = restored
