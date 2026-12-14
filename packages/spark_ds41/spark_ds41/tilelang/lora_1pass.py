# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pure TileLang kernels for DeepSeek-V4.1 zero-loop 1-pass multi-adapter LoRA.

Every kernel uses a fixed, batch-size-independent reduction tree (``BLOCK_M = 16``
and static ``SPLIT_K`` derived solely from ``(k, r_total)``), matches rows by
integer adapter slot (``row_adapter_ids[row] == adapter_id``, where ``0`` is
stock/padding and ``1..K`` are configured 1-pass adapters), early-exits 16-row
tiles with zero matching rows, sanitizes non-matching/out-of-bounds/non-finite
rows to ``0.0`` before ``T.gemm`` so no adjacent row can leak ``NaN`` across a
Tensor Core tile, and writes outputs strictly on rows with
``row_adapter_ids[row] == adapter_id``.
"""

# No `from __future__ import annotations`: TileLang inspects prim_func
# annotations eagerly to resolve symbolic shapes.
from typing import Any, Optional, Set, Tuple

import torch

try:
    import tilelang
    import tilelang.language as T

    _HAS_TILELANG = True
    _PASS = {
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_OUT_OF_BOUND_WARNING: True,
    }
except Exception:  # pragma: no cover - CPU-only environments without tilelang
    tilelang = None  # type: ignore[assignment]
    T = None  # type: ignore[assignment]
    _HAS_TILELANG = False
    _PASS = {}

BLOCK_M = 16
RANK_ALIGNMENT = 16
_BF16_MAX = 3.3895313892515355e38

_KERNELS: dict[tuple[int, tuple[Any, ...]], Any] = {}
_LORA_1PASS_PART_BUFFERS: dict[torch.device, torch.Tensor] = {}


def _jit_decorator(fn: Any) -> Any:
    if _HAS_TILELANG:
        return tilelang.jit(pass_configs=_PASS)(fn)
    return fn


def _kernel(factory: Any, *key: Any) -> Any:
    k = _KERNELS.get((id(factory), key))
    if k is None:
        k = _KERNELS[(id(factory), key)] = factory(*key)
    return k


def _pick_block_k(k_per_split: int, *, mxfp8: bool = False) -> int:
    candidates = (64, 32) if mxfp8 else (64, 32, 16)
    for bk in candidates:
        if k_per_split % bk == 0:
            return bk
    raise ValueError(
        f"k_per_split={k_per_split} must be divisible by {candidates[-1]}"
    )


def _pick_block_col(cols: int) -> int:
    for bc in (64, 32, 16):
        if cols % bc == 0:
            return bc
    raise ValueError(f"column dimension {cols} must be a multiple of 16")


def _pick_threads(block_a: int, block_b: int) -> int:
    if block_a >= 32 and block_b >= 32:
        return 128
    return 32


def select_split_k(k: int, r_total: int = 32, *, mxfp8: bool = False) -> int:
    """Fixed batch-invariant ``SPLIT_K`` derived solely from static ``(k, r_total)``."""
    del r_total
    min_bk = 32 if mxfp8 else 16
    if k % min_bk != 0:
        raise ValueError(f"LoRA K={k} must be divisible by {min_bk}")
    pref_bk = 64 if k % 64 == 0 else (32 if k % 32 == 0 else 16)
    target = 8 if k >= 4096 else (4 if k >= 1280 else 1)
    for sk in (8, 4, 2, 1):
        if sk <= target and (k % (sk * pref_bk) == 0):
            return sk
    for sk in (8, 4, 2, 1):
        if sk <= target and (k % (sk * min_bk) == 0):
            return sk
    return 1


def _pack_1d_in(t: torch.Tensor) -> torch.Tensor:
    n = int(t.shape[0])
    if n == 0 or t.stride(0) == 1:
        return t
    if n == 1:
        return t.as_strided((1,), (1,), t.storage_offset())
    tc = t.contiguous()
    return tc if tc.stride(0) == 1 else tc.as_strided((n,), (1,), tc.storage_offset())


def _pack_2d_in(t: torch.Tensor) -> torch.Tensor:
    m, n = int(t.shape[0]), int(t.shape[1])
    if m == 0 or (t.stride(1) == 1 and t.stride(0) == n):
        return t
    if m == 1 and t.stride(1) == 1:
        return t.as_strided((1, n), (n, 1), t.storage_offset())
    tc = t.contiguous()
    return (
        tc
        if (tc.stride(1) == 1 and tc.stride(0) == n)
        else tc.as_strided((m, n), (n, 1), tc.storage_offset())
    )


def _pack_2d_inout(t: torch.Tensor) -> tuple[torch.Tensor, bool]:
    m, n = int(t.shape[0]), int(t.shape[1])
    if m == 0 or (t.stride(1) == 1 and t.stride(0) == n):
        return t, False
    if m == 1 and t.stride(1) == 1:
        return t.as_strided((1, n), (n, 1), t.storage_offset()), False
    tc = t.contiguous()
    if tc.stride(1) != 1 or tc.stride(0) != n:
        tc = tc.as_strided((m, n), (n, 1), tc.storage_offset())
    return tc, True


def _pack_3d(t: torch.Tensor) -> torch.Tensor:
    d0, d1, d2 = int(t.shape[0]), int(t.shape[1]), int(t.shape[2])
    s0, s1 = d1 * d2, d2
    if d0 == 0 or (t.stride(2) == 1 and t.stride(1) == s1 and t.stride(0) == s0):
        return t
    if d0 == 1 and t.stride(2) == 1 and (d1 <= 1 or t.stride(1) == s1):
        return t.as_strided((d0, d1, d2), (s0, s1, 1), t.storage_offset())
    tc = t.contiguous()
    if tc.stride(2) != 1 or tc.stride(1) != s1 or tc.stride(0) != s0:
        tc = tc.as_strided((d0, d1, d2), (s0, s1, 1), tc.storage_offset())
    return tc


def _normalize_cuda_device(
    device: Optional[torch.device | str] = None,
) -> Optional[torch.device]:
    if device is not None:
        dev = torch.device(device)
        if dev.type != "cuda":
            return dev
        idx = torch.cuda.current_device() if dev.index is None else dev.index
        return torch.device("cuda", idx)
    try:
        from vllm.v1.worker.workspace import (
            current_workspace_manager,
            is_workspace_manager_initialized,
        )

        if is_workspace_manager_initialized():
            mgr_dev = torch.device(current_workspace_manager()._device)
            if mgr_dev.type == "cuda":
                idx = (
                    torch.cuda.current_device()
                    if mgr_dev.index is None
                    else mgr_dev.index
                )
                return torch.device("cuda", idx)
    except Exception:
        pass
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return None


def required_workspace_bytes(
    max_num_tokens: int,
    max_r: int = 64,
    max_split_k: int = 8,
) -> int:
    """Bytes required in dedicated per-device ``_LORA_1PASS_PART_BUFFERS`` for ``Part``."""
    return int(max_num_tokens) * int(max_split_k) * int(max_r) * 4


def _acquire_part_buffer(
    rows: int,
    split_k: int,
    r_total: int,
    device: torch.device,
    workspace: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    needed_elems = rows * split_k * r_total
    needed_bytes = needed_elems * 4
    if workspace is not None:
        buf = getattr(workspace, "buffer", None)
        if isinstance(workspace, torch.Tensor):
            raw_u8 = workspace.view(torch.uint8).reshape(-1)
            if raw_u8.device == device and raw_u8.numel() >= needed_bytes:
                return _pack_3d(
                    raw_u8[:needed_bytes]
                    .view(torch.float32)
                    .view(rows, split_k, r_total)
                )
        elif hasattr(workspace, "get_tensors"):
            views = workspace.get_tensors([((rows, split_k, r_total), torch.float32)])
            return _pack_3d(views[0])
        elif isinstance(buf, torch.Tensor):
            raw_u8 = buf.view(torch.uint8).reshape(-1)
            if raw_u8.device == device and raw_u8.numel() >= needed_bytes:
                return _pack_3d(
                    raw_u8[:needed_bytes]
                    .view(torch.float32)
                    .view(rows, split_k, r_total)
                )
    if device.type == "cuda":
        dev = _normalize_cuda_device(device)
        assert dev is not None
        cur = _LORA_1PASS_PART_BUFFERS.get(dev)
        if cur is None or cur.numel() < needed_bytes:
            cur = torch.empty((needed_bytes,), dtype=torch.uint8, device=dev)
            _LORA_1PASS_PART_BUFFERS[dev] = cur
        return _pack_3d(
            cur[:needed_bytes].view(torch.float32).view(rows, split_k, r_total)
        )
    return _pack_3d(
        torch.empty((rows, split_k, r_total), dtype=torch.float32, device=device)
    )


def reserve_lora_1pass_workspace(
    max_num_tokens: int,
    max_r: int = 64,
    max_split_k: int = 8,
    *,
    device: Optional[torch.device | str] = None,
) -> int:
    """Pre-allocate dedicated disjoint per-device ``Part`` scratch before KV/memory
    profiling so ``lora_mxfp8_add_inplace`` never aliases live ``(xq, sf)`` views
    inside ``current_preallocated_workspace()``."""
    req_bytes = required_workspace_bytes(
        max_num_tokens, max_r=max_r, max_split_k=max_split_k
    )
    if req_bytes <= 0:
        return 0
    dev = _normalize_cuda_device(device)
    if dev is not None and dev.type == "cuda":
        cur = _LORA_1PASS_PART_BUFFERS.get(dev)
        if cur is None or cur.numel() < req_bytes:
            _LORA_1PASS_PART_BUFFERS[dev] = torch.empty(
                (req_bytes,), dtype=torch.uint8, device=dev
            )
    return req_bytes


_MXFP8_HEADER = r"""
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math.h>

__device__ __forceinline__ float ds41_mxfp8_to_f32_clean(
    unsigned char raw,
    unsigned char scale_u8) {
  if (scale_u8 == 0xFFu || (raw & 0x7Fu) == 0x7Fu) {
    return 0.0f;
  }
  __nv_fp8_e4m3 v;
  *reinterpret_cast<unsigned char*>(&v) = raw;
  unsigned int s_bits = (scale_u8 == 0u)
      ? 0x00400000u
      : (static_cast<unsigned int>(scale_u8) << 23);
  float prod = static_cast<float>(v) * __uint_as_float(s_bits);
  if (!isfinite(prod)) {
    return 0.0f;
  }
  const float kBf16Max = 3.3895313892515355e38f;
  if (prod > kBf16Max) prod = kBf16Max;
  if (prod < -kBf16Max) prod = -kBf16Max;
  return prod;
}
"""


@_jit_decorator
def lora_1pass_down_bf16_kernel(k: int, r_total: int, split_k: int):
    if not _HAS_TILELANG:
        raise RuntimeError("TileLang is required to compile CUDA LoRA kernels")
    if k % split_k != 0:
        raise ValueError(f"k={k} must be divisible by split_k={split_k}")
    k_per_split = k // split_k
    block_K = _pick_block_k(k_per_split, mxfp8=False)
    block_R = _pick_block_col(r_total)
    threads = _pick_threads(block_K, block_R)
    k_blocks = k_per_split // block_K
    r_tiles = r_total // block_R
    M = T.dynamic("M")

    @T.prim_func
    def lora_down_bf16(
        X: T.Tensor((M, k), T.bfloat16),
        A: T.Tensor((k, r_total), T.bfloat16),
        row_adapter_ids: T.Tensor((M,), T.int32),
        adapter_id: T.int32,
        Part: T.Tensor((M, split_k, r_total), T.float32),
    ):
        with T.Kernel(
            r_tiles, split_k, T.ceildiv(M, BLOCK_M), threads=threads
        ) as (pid_r, pid_sk, pid_m):
            tx = T.get_thread_binding()
            m0 = pid_m * BLOCK_M
            any_active = T.alloc_var(T.int32, init=0)
            for i in T.unroll(BLOCK_M):
                if m0 + i < M:
                    if row_adapter_ids[m0 + i] == adapter_id:
                        any_active = 1
            if any_active == 0:
                T.thread_return()

            r0 = pid_r * block_R
            k_base = pid_sk * k_per_split
            X_shared = T.alloc_shared((BLOCK_M, block_K), T.bfloat16)
            A_shared = T.alloc_shared((block_K, block_R), T.bfloat16)
            Out_shared = T.alloc_shared((BLOCK_M, block_R), T.float32)
            acc = T.alloc_fragment((BLOCK_M, block_R), T.float32)
            T.clear(acc)

            for ko in T.serial(k_blocks):
                k0 = k_base + ko * block_K
                for idx in T.serial((BLOCK_M * block_K) // threads):
                    flat = idx * threads + tx
                    ri = flat // block_K
                    ci = flat % block_K
                    row = m0 + ri
                    if row < M:
                        if row_adapter_ids[row] == adapter_id:
                            val = X[row, k0 + ci]
                            vf = T.Cast(T.float32, val)
                            X_shared[ri, ci] = T.if_then_else(
                                T.isfinite(vf), val, T.bfloat16(0)
                            )
                        else:
                            X_shared[ri, ci] = T.bfloat16(0)
                    else:
                        X_shared[ri, ci] = T.bfloat16(0)
                for idx in T.serial((block_K * block_R) // threads):
                    flat = idx * threads + tx
                    ri = flat // block_R
                    ci = flat % block_R
                    a_val = A[k0 + ri, r0 + ci]
                    af = T.Cast(T.float32, a_val)
                    A_shared[ri, ci] = T.if_then_else(
                        T.isfinite(af), a_val, T.bfloat16(0)
                    )
                T.sync_threads()
                T.gemm(X_shared, A_shared, acc)
                T.sync_threads()

            T.copy(acc, Out_shared)
            T.sync_threads()
            for idx in T.serial((BLOCK_M * block_R) // threads):
                flat = idx * threads + tx
                ri = flat // block_R
                ci = flat % block_R
                row = m0 + ri
                if row < M:
                    Part[row, pid_sk, r0 + ci] = Out_shared[ri, ci]

    return lora_down_bf16


@_jit_decorator
def lora_1pass_down_mxfp8_kernel(k: int, r_total: int, split_k: int):
    if not _HAS_TILELANG:
        raise RuntimeError("TileLang is required to compile CUDA LoRA kernels")
    if k % 32 != 0 or k % split_k != 0:
        raise ValueError(f"MXFP8 k={k} must be divisible by 32 and split_k={split_k}")
    k_per_split = k // split_k
    block_K = _pick_block_k(k_per_split, mxfp8=True)
    block_R = _pick_block_col(r_total)
    threads = _pick_threads(block_K, block_R)
    k_blocks = k_per_split // block_K
    r_tiles = r_total // block_R
    n_scale_blocks = k // 32
    M = T.dynamic("M")
    scale_stride = T.dynamic("scale_stride", "int64")

    @T.prim_func
    def lora_down_mxfp8(
        Xq: T.Tensor((M, k), T.uint8),
        Xs: T.StridedTensor((M, n_scale_blocks), (scale_stride, 1), T.uint8),
        A: T.Tensor((k, r_total), T.bfloat16),
        row_adapter_ids: T.Tensor((M,), T.int32),
        adapter_id: T.int32,
        Part: T.Tensor((M, split_k, r_total), T.float32),
    ):
        with T.Kernel(
            r_tiles, split_k, T.ceildiv(M, BLOCK_M), threads=threads
        ) as (pid_r, pid_sk, pid_m):
            T.import_source(_MXFP8_HEADER)
            tx = T.get_thread_binding()
            m0 = pid_m * BLOCK_M
            any_active = T.alloc_var(T.int32, init=0)
            for i in T.unroll(BLOCK_M):
                if m0 + i < M:
                    if row_adapter_ids[m0 + i] == adapter_id:
                        any_active = 1
            if any_active == 0:
                T.thread_return()

            r0 = pid_r * block_R
            k_base = pid_sk * k_per_split
            X_shared = T.alloc_shared((BLOCK_M, block_K), T.bfloat16)
            A_shared = T.alloc_shared((block_K, block_R), T.bfloat16)
            Out_shared = T.alloc_shared((BLOCK_M, block_R), T.float32)
            acc = T.alloc_fragment((BLOCK_M, block_R), T.float32)
            T.clear(acc)

            for ko in T.serial(k_blocks):
                k0 = k_base + ko * block_K
                for idx in T.serial((BLOCK_M * block_K) // threads):
                    flat = idx * threads + tx
                    ri = flat // block_K
                    ci = flat % block_K
                    row = m0 + ri
                    col = k0 + ci
                    if row < M:
                        if row_adapter_ids[row] == adapter_id:
                            X_shared[ri, ci] = T.Cast(
                                T.bfloat16,
                                T.call_extern(
                                    "float32",
                                    "ds41_mxfp8_to_f32_clean",
                                    Xq[row, col],
                                    Xs[row, col // 32],
                                ),
                            )
                        else:
                            X_shared[ri, ci] = T.bfloat16(0)
                    else:
                        X_shared[ri, ci] = T.bfloat16(0)
                for idx in T.serial((block_K * block_R) // threads):
                    flat = idx * threads + tx
                    ri = flat // block_R
                    ci = flat % block_R
                    a_val = A[k0 + ri, r0 + ci]
                    af = T.Cast(T.float32, a_val)
                    A_shared[ri, ci] = T.if_then_else(
                        T.isfinite(af), a_val, T.bfloat16(0)
                    )
                T.sync_threads()
                T.gemm(X_shared, A_shared, acc)
                T.sync_threads()

            T.copy(acc, Out_shared)
            T.sync_threads()
            for idx in T.serial((BLOCK_M * block_R) // threads):
                flat = idx * threads + tx
                ri = flat // block_R
                ci = flat % block_R
                row = m0 + ri
                if row < M:
                    Part[row, pid_sk, r0 + ci] = Out_shared[ri, ci]

    return lora_down_mxfp8


@_jit_decorator
def lora_1pass_up_add_kernel(r_total: int, n: int, split_k: int):
    if not _HAS_TILELANG:
        raise RuntimeError("TileLang is required to compile CUDA LoRA kernels")
    block_R = _pick_block_col(r_total)
    block_N = _pick_block_col(n)
    threads = _pick_threads(block_R, block_N)
    r_steps = r_total // block_R
    n_tiles = n // block_N
    M = T.dynamic("M")

    @T.prim_func
    def lora_up_add(
        Part: T.Tensor((M, split_k, r_total), T.float32),
        B: T.Tensor((r_total, n), T.bfloat16),
        row_adapter_ids: T.Tensor((M,), T.int32),
        adapter_id: T.int32,
        Out: T.Tensor((M, n), T.bfloat16),
    ):
        with T.Kernel(
            n_tiles, T.ceildiv(M, BLOCK_M), threads=threads
        ) as (pid_n, pid_m):
            tx = T.get_thread_binding()
            m0 = pid_m * BLOCK_M
            any_active = T.alloc_var(T.int32, init=0)
            for i in T.unroll(BLOCK_M):
                if m0 + i < M:
                    if row_adapter_ids[m0 + i] == adapter_id:
                        any_active = 1
            if any_active == 0:
                T.thread_return()

            n0 = pid_n * block_N
            A_red_shared = T.alloc_shared((BLOCK_M, block_R), T.bfloat16)
            B_shared = T.alloc_shared((block_R, block_N), T.bfloat16)
            Out_shared = T.alloc_shared((BLOCK_M, block_N), T.float32)
            out_acc = T.alloc_fragment((BLOCK_M, block_N), T.float32)
            T.clear(out_acc)

            for ro in T.serial(r_steps):
                r0 = ro * block_R
                for idx in T.serial((BLOCK_M * block_R) // threads):
                    flat = idx * threads + tx
                    ri = flat // block_R
                    ci = flat % block_R
                    row = m0 + ri
                    if row < M:
                        if row_adapter_ids[row] == adapter_id:
                            s_acc = T.alloc_var(T.float32, init=0.0)
                            for sk in T.serial(split_k):
                                p_val = Part[row, sk, r0 + ci]
                                s_acc = s_acc + T.if_then_else(
                                    T.isfinite(p_val), p_val, T.float32(0.0)
                                )
                            s_clamped = T.max(
                                T.min(s_acc, T.float32(_BF16_MAX)),
                                T.float32(-_BF16_MAX),
                            )
                            A_red_shared[ri, ci] = T.Cast(T.bfloat16, s_clamped)
                        else:
                            A_red_shared[ri, ci] = T.bfloat16(0)
                    else:
                        A_red_shared[ri, ci] = T.bfloat16(0)
                for idx in T.serial((block_R * block_N) // threads):
                    flat = idx * threads + tx
                    ri = flat // block_N
                    ci = flat % block_N
                    b_val = B[r0 + ri, n0 + ci]
                    bf = T.Cast(T.float32, b_val)
                    B_shared[ri, ci] = T.if_then_else(
                        T.isfinite(bf), b_val, T.bfloat16(0)
                    )
                T.sync_threads()
                T.gemm(A_red_shared, B_shared, out_acc)
                T.sync_threads()

            T.copy(out_acc, Out_shared)
            T.sync_threads()
            for idx in T.serial((BLOCK_M * block_N) // threads):
                flat = idx * threads + tx
                ri = flat // block_N
                ci = flat % block_N
                row = m0 + ri
                if row < M:
                    if row_adapter_ids[row] == adapter_id:
                        cur = T.Cast(T.float32, Out[row, n0 + ci])
                        dl = Out_shared[ri, ci]
                        dl_clean = T.if_then_else(T.isfinite(dl), dl, T.float32(0.0))
                        Out[row, n0 + ci] = T.Cast(T.bfloat16, cur + dl_clean)

    return lora_up_add


# ---------------------------------------------------------------------------
# Exact fixed-order CPU tile emulator (for non-GPU unit tests on CPU;
# identical BLOCK_M=16 & SPLIT_K reduction tree and BF16 intermediate rounding).
# ---------------------------------------------------------------------------


def _cpu_decode_mxfp8_to_bf16(
    xq_u8: torch.Tensor, xs_u8: torch.Tensor
) -> torch.Tensor:
    _, k = xq_u8.shape
    n_blk = k // 32
    raw = xq_u8.to(torch.int32)
    sc = xs_u8[:, :n_blk].to(torch.int32).repeat_interleave(32, dim=1)
    bad = (sc == 0xFF) | ((raw & 0x7F) == 0x7F)

    sign = torch.where((raw & 0x80) != 0, -1.0, 1.0)
    exp = (raw >> 3) & 0x0F
    mant = (raw & 0x07).to(torch.float32)
    val = torch.where(
        exp == 0,
        sign * (mant * (2.0**-9)),
        sign * (1.0 + mant * 0.125) * torch.pow(2.0, (exp - 7).to(torch.float32)),
    )
    sc_clamped = torch.clamp(sc, 0, 254)
    s_f32 = torch.where(
        sc_clamped == 0,
        torch.full_like(val, 2.0**-127),
        torch.pow(2.0, (sc_clamped - 127).to(torch.float32)),
    )
    prod = torch.where(bad, torch.zeros_like(val), val * s_f32)
    prod = torch.where(torch.isfinite(prod), prod, torch.zeros_like(prod))
    prod = torch.clamp(prod, -_BF16_MAX, _BF16_MAX)
    return prod.to(torch.bfloat16)


def encode_mxfp8_cpu(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic block-32 MXFP8 (E4M3fn + UE8M0) encoder for CPU unit tests."""
    if x.ndim != 2 or x.shape[1] % 32 != 0:
        raise ValueError(
            f"MXFP8 requires 2D [M, K] with K % 32 == 0, got {tuple(x.shape)}"
        )
    m, k = x.shape
    xf = x.to(torch.float32).view(m, k // 32, 32)
    xf = torch.where(torch.isfinite(xf), xf, torch.zeros_like(xf))
    amax = xf.abs().amax(dim=-1)
    # E4M3fn max normal value is 448.0 = 1.75 * 2^8.
    raw_exp = torch.where(
        amax > 0.0,
        torch.ceil(torch.log2(amax / 448.0)) + 127.0,
        torch.zeros_like(amax),
    )
    scale_u8 = torch.clamp(raw_exp, 0.0, 254.0).to(torch.uint8)
    sc_i32 = scale_u8.to(torch.int32)
    scale_f32 = torch.where(
        sc_i32 == 0,
        torch.full_like(amax, 2.0**-127),
        torch.pow(2.0, (sc_i32 - 127).to(torch.float32)),
    )
    scaled = torch.clamp(xf / scale_f32.unsqueeze(-1), -448.0, 448.0)
    fp8 = scaled.to(torch.float8_e4m3fn).view(torch.uint8).reshape(m, k)
    return fp8.contiguous(), scale_u8.contiguous()


def _cpu_lora_down(
    x_bf16: torch.Tensor,
    a_bf16: torch.Tensor,
    row_adapter_ids: torch.Tensor,
    adapter_id: int,
    part_f32: torch.Tensor,
    split_k: int,
    block_k: int,
) -> None:
    m, k = x_bf16.shape
    k_per_split = k // split_k
    k_blocks = k_per_split // block_k
    a_f = a_bf16.to(torch.float32)
    a_clean = torch.where(torch.isfinite(a_f), a_f, torch.zeros_like(a_f))
    for m0 in range(0, m, BLOCK_M):
        m1 = min(m0 + BLOCK_M, m)
        tile_ids = row_adapter_ids[m0:m1]
        matched = tile_ids == adapter_id
        if not bool(matched.any().item()):
            continue
        row_mask = matched.unsqueeze(1)
        x_tile = x_bf16[m0:m1].to(torch.float32)
        x_tile = torch.where(
            row_mask & torch.isfinite(x_tile), x_tile, torch.zeros_like(x_tile)
        )
        for sk in range(split_k):
            k_base = sk * k_per_split
            acc = torch.zeros((m1 - m0, a_bf16.shape[1]), dtype=torch.float32)
            for ko in range(k_blocks):
                k0 = k_base + ko * block_k
                k1 = k0 + block_k
                acc = acc + (
                    x_tile[:, k0:k1, None] * a_clean[None, k0:k1, :]
                ).sum(dim=1)
            part_f32[m0:m1, sk, :] = acc


def _cpu_lora_up_reduce(
    part_f32: torch.Tensor,
    b_bf16: torch.Tensor,
    row_adapter_ids: torch.Tensor,
    adapter_id: int,
) -> tuple[torch.Tensor, list[tuple[int, int]]]:
    m, split_k, r_total = part_f32.shape
    block_r = _pick_block_col(r_total)
    r_steps = r_total // block_r
    b_f = b_bf16.to(torch.float32)
    b_clean = torch.where(torch.isfinite(b_f), b_f, torch.zeros_like(b_f))
    delta = torch.zeros((m, b_bf16.shape[1]), dtype=torch.float32)
    active_tiles: list[tuple[int, int]] = []
    for m0 in range(0, m, BLOCK_M):
        m1 = min(m0 + BLOCK_M, m)
        tile_ids = row_adapter_ids[m0:m1]
        matched = tile_ids == adapter_id
        if not bool(matched.any().item()):
            continue
        active_tiles.append((m0, m1))
        row_mask = matched.unsqueeze(1)
        s_acc = torch.zeros((m1 - m0, r_total), dtype=torch.float32)
        for sk in range(split_k):
            pv = part_f32[m0:m1, sk, :]
            pv = torch.where(
                row_mask & torch.isfinite(pv), pv, torch.zeros_like(pv)
            )
            s_acc = s_acc + pv
        s_clamped = torch.clamp(s_acc, -_BF16_MAX, _BF16_MAX)
        a_red = torch.where(
            row_mask,
            s_clamped.to(torch.bfloat16),
            torch.zeros_like(s_clamped, dtype=torch.bfloat16),
        ).to(torch.float32)
        out_acc = torch.zeros((m1 - m0, b_bf16.shape[1]), dtype=torch.float32)
        for ro in range(r_steps):
            r0 = ro * block_r
            r1 = r0 + block_r
            out_acc = out_acc + (
                a_red[:, r0:r1, None] * b_clean[None, r0:r1, :]
            ).sum(dim=1)
        delta[m0:m1] = out_acc
    return delta, active_tiles


# ---------------------------------------------------------------------------
# Public dispatch & pre-declaration helpers
# ---------------------------------------------------------------------------


def lora_bf16_add_inplace(
    x: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    row_adapter_ids: torch.Tensor,
    adapter_id: int,
    out: torch.Tensor,
    *,
    split_k: Optional[int] = None,
    workspace: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """In-place ``out[r] += bf16(x[r] @ a) @ b`` on ``row_adapter_ids[r] == adapter_id`` rows."""
    aid = int(adapter_id)
    if aid <= 0:
        raise ValueError(f"adapter_id must be >= 1, got {aid}")
    m, k = x.shape
    if m == 0:
        return out
    r_total, n = b.shape
    if a.shape != (k, r_total) or out.shape != (m, n):
        raise ValueError(
            f"LoRA BF16 shape mismatch: x={tuple(x.shape)} a={tuple(a.shape)} "
            f"b={tuple(b.shape)} out={tuple(out.shape)}"
        )
    if row_adapter_ids.shape[0] < m:
        raise ValueError(
            f"row_adapter_ids length {row_adapter_ids.shape[0]} < M={m}"
        )
    rows_m = _pack_1d_in(row_adapter_ids[:m])
    sk = select_split_k(k, r_total, mxfp8=False) if split_k is None else int(split_k)
    x_c = _pack_2d_in(x)
    a_c = _pack_2d_in(a)
    b_c = _pack_2d_in(b)
    part = _acquire_part_buffer(m, sk, r_total, x.device, workspace)
    if x.is_cuda:
        out_c, out_copied = _pack_2d_inout(out)
        _kernel(lora_1pass_down_bf16_kernel, k, r_total, sk)(
            x_c, a_c, rows_m, aid, part
        )
        _kernel(lora_1pass_up_add_kernel, r_total, n, sk)(
            part, b_c, rows_m, aid, out_c
        )
        if out_copied:
            out.copy_(out_c)
        return out

    bk = _pick_block_k(k // sk, mxfp8=False)
    _cpu_lora_down(x_c, a_c, rows_m, aid, part, sk, bk)
    delta, active_tiles = _cpu_lora_up_reduce(part, b_c, rows_m, aid)
    for m0, m1 in active_tiles:
        for r in range(m0, m1):
            if int(rows_m[r].item()) == aid:
                dl = delta[r]
                dl = torch.where(torch.isfinite(dl), dl, torch.zeros_like(dl))
                out[r] = (out[r].to(torch.float32) + dl).to(out.dtype)
    return out


def lora_mxfp8_add_inplace(
    values: torch.Tensor,
    scales: torch.Tensor,
    rows: int,
    a: torch.Tensor,
    b: torch.Tensor,
    row_adapter_ids: torch.Tensor,
    adapter_id: int,
    out: torch.Tensor,
    *,
    split_k: Optional[int] = None,
    workspace: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """In-place ``out[r] += bf16(dequant(values[r], scales[r]) @ a) @ b`` on ``row_adapter_ids[r] == adapter_id`` rows."""
    aid = int(adapter_id)
    if aid <= 0:
        raise ValueError(f"adapter_id must be >= 1, got {aid}")
    m = int(rows)
    if m == 0:
        return out
    k = int(values.shape[1])
    r_total, n = b.shape
    if a.shape != (k, r_total) or out.shape != (m, n):
        raise ValueError(
            f"LoRA MXFP8 shape mismatch: values={tuple(values.shape)} rows={m} "
            f"a={tuple(a.shape)} b={tuple(b.shape)} out={tuple(out.shape)}"
        )
    if row_adapter_ids.shape[0] < m:
        raise ValueError(
            f"row_adapter_ids length {row_adapter_ids.shape[0]} < rows={m}"
        )
    rows_m = _pack_1d_in(row_adapter_ids[:m])
    sk = select_split_k(k, r_total, mxfp8=True) if split_k is None else int(split_k)
    xq_u8 = _pack_2d_in(values.view(torch.uint8)[:m])
    xs_u8 = scales.view(torch.uint8)[:m, : k // 32]
    if xs_u8.stride(-1) != 1:
        xs_u8 = _pack_2d_in(xs_u8)
    a_c = _pack_2d_in(a)
    b_c = _pack_2d_in(b)
    part = _acquire_part_buffer(m, sk, r_total, values.device, workspace)
    if values.is_cuda:
        out_c, out_copied = _pack_2d_inout(out)
        _kernel(lora_1pass_down_mxfp8_kernel, k, r_total, sk)(
            xq_u8, xs_u8, a_c, rows_m, aid, part
        )
        _kernel(lora_1pass_up_add_kernel, r_total, n, sk)(
            part, b_c, rows_m, aid, out_c
        )
        if out_copied:
            out.copy_(out_c)
        return out

    x_bf16 = _cpu_decode_mxfp8_to_bf16(xq_u8, xs_u8.contiguous())
    bk = _pick_block_k(k // sk, mxfp8=True)
    _cpu_lora_down(x_bf16, a_c, rows_m, aid, part, sk, bk)
    delta, active_tiles = _cpu_lora_up_reduce(part, b_c, rows_m, aid)
    for m0, m1 in active_tiles:
        for r in range(m0, m1):
            if int(rows_m[r].item()) == aid:
                dl = delta[r]
                dl = torch.where(torch.isfinite(dl), dl, torch.zeros_like(dl))
                out[r] = (out[r].to(torch.float32) + dl).to(out.dtype)
    return out


def build_lora_1pass_kernel_calls(
    *,
    bf16_lora_shapes: Set[Tuple[int, int, int]],
    mxfp8_lora_shapes: Set[Tuple[int, int, int]],
) -> list[Any]:
    """Build all ``prepare.TileLangCall``s needed by the 1-pass LoRA runtime on this rank."""
    from spark_ds41.tilelang import prepare

    calls: list[prepare.TileLangCall] = []
    up_shapes: set[tuple[int, int, int]] = set()

    for k, r_total, n in sorted(bf16_lora_shapes):
        sk = select_split_k(k, r_total, mxfp8=False)
        calls.append(prepare.call(lora_1pass_down_bf16_kernel, k, r_total, sk))
        up_shapes.add((r_total, n, sk))

    for k, r_total, n in sorted(mxfp8_lora_shapes):
        sk = select_split_k(k, r_total, mxfp8=True)
        calls.append(prepare.call(lora_1pass_down_mxfp8_kernel, k, r_total, sk))
        up_shapes.add((r_total, n, sk))

    for r_total, n, sk in sorted(up_shapes):
        calls.append(prepare.call(lora_1pass_up_add_kernel, r_total, n, sk))

    return calls


def declare_lora_1pass_kernels(
    *,
    bf16_lora_shapes: Set[Tuple[int, int, int]],
    mxfp8_lora_shapes: Set[Tuple[int, int, int]],
) -> None:
    """Register every static 1-pass LoRA TileLang kernel key with ``prepare.declare``."""
    from spark_ds41.tilelang import prepare

    call_list = build_lora_1pass_kernel_calls(
        bf16_lora_shapes=bf16_lora_shapes,
        mxfp8_lora_shapes=mxfp8_lora_shapes,
    )
    if not call_list:
        return

    def bind() -> None:
        for fn, args, _ in call_list:
            _kernel(fn, *args)

    prepare.declare(lambda: call_list, bind=bind)


__all__ = [
    "BLOCK_M",
    "RANK_ALIGNMENT",
    "build_lora_1pass_kernel_calls",
    "declare_lora_1pass_kernels",
    "encode_mxfp8_cpu",
    "lora_1pass_down_bf16_kernel",
    "lora_1pass_down_mxfp8_kernel",
    "lora_1pass_up_add_kernel",
    "lora_bf16_add_inplace",
    "lora_mxfp8_add_inplace",
    "required_workspace_bytes",
    "reserve_lora_1pass_workspace",
    "select_split_k",
]
