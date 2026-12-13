# SPDX-License-Identifier: Apache-2.0
"""Optional AscendC fused SwiGLU+DynamicQuant operators for Qwen4Exp W4A8 MoE.

Supports both Qwen3.8-Flash-Next (N_HALF=640) and Qwen4-35B-A3B (N_HALF=512),
including a zero-D2H OOD-safe group_list-trimmed prefill variant. All operators
register via ``direct_register_custom_op`` (PrivateUse1 + fake impl) with a
clean pure-PyTorch/CANN fallback if the shared library is absent or disabled
via ``VLLM_ASCEND_DISABLE_QWEN4_ASCENDC=1``.
"""
from __future__ import annotations

import ctypes
import os
import subprocess
from pathlib import Path

import torch
import torch_npu
from vllm.logger import logger
from vllm.utils.torch_utils import direct_register_custom_op

_DIR = Path(__file__).resolve().parent
_LIB_AIV: ctypes.CDLL | None = None
_LIB_AIV_LOADED = False


def _get_aiv_lib() -> ctypes.CDLL | None:
    global _LIB_AIV, _LIB_AIV_LOADED
    if _LIB_AIV_LOADED:
        return _LIB_AIV
    _LIB_AIV_LOADED = True
    so_path = _DIR / "libqwen4_ascendc.so"
    if not so_path.exists():
        build_sh = _DIR / "build.sh"
        if build_sh.exists():
            try:
                subprocess.run(["bash", str(build_sh)], check=True)
            except Exception as exc:
                logger.warning_once("Failed to auto-build libqwen4_ascendc.so: %s", exc)
    if not so_path.exists():
        return None
    try:
        lib = ctypes.CDLL(str(so_path))
        for fn_name in (
            "launch_fused_swiglu_dynamic_quant_bf16",
            "launch_fused_swiglu_dynamic_quant_bf16_512",
        ):
            fn = getattr(lib, fn_name, None)
            if fn is not None:
                fn.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_int32,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_int32,
                ]
                fn.restype = None
        for fn_name in (
            "launch_fused_swiglu_dynamic_quant_gl_bf16",
            "launch_fused_swiglu_dynamic_quant_gl_bf16_512",
        ):
            fn = getattr(lib, fn_name, None)
            if fn is not None:
                fn.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_int32,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_int32,
                    ctypes.c_int32,
                ]
                fn.restype = None
        _LIB_AIV = lib
    except Exception as exc:
        logger.warning_once("Failed to load libqwen4_ascendc.so: %s", exc)
        _LIB_AIV = None
    return _LIB_AIV


def is_qwen4_ascendc_available() -> bool:
    if os.environ.get("VLLM_ASCEND_DISABLE_QWEN4_ASCENDC", "0") == "1":
        return False
    return _get_aiv_lib() is not None


def _swiglu_dynamic_quant_impl(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if not x.is_contiguous():
        x = x.contiguous()
    m, n_full = x.shape[0], x.shape[1]
    n_half = n_full // 2
    y = torch.empty((m, n_half), dtype=torch.int8, device=x.device)
    scale = torch.empty((m,), dtype=torch.float32, device=x.device)
    if m == 0:
        return y, scale
    lib = _get_aiv_lib()
    launcher = None
    if lib is not None and x.dtype == torch.bfloat16:
        if n_full == 1280:
            launcher = getattr(lib, "launch_fused_swiglu_dynamic_quant_bf16", None)
        elif n_full == 1024:
            launcher = getattr(lib, "launch_fused_swiglu_dynamic_quant_bf16_512", None)
    if launcher is None:
        act = torch_npu.npu_swiglu(x, dim=-1)
        return torch_npu.npu_dynamic_quant(act, dst_type=torch.int8)
    stream_ptr = int(torch.npu.current_stream(x.device).npu_stream)
    block_dim = min(m, 48)
    launcher(stream_ptr, block_dim, x.data_ptr(), y.data_ptr(), scale.data_ptr(), m)
    return y, scale


def _swiglu_dynamic_quant_fake(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m = x.shape[0]
    return (
        torch.empty((m, x.shape[1] // 2), dtype=torch.int8, device=x.device),
        torch.empty((m,), dtype=torch.float32, device=x.device),
    )


direct_register_custom_op(
    op_name="qwen4_swiglu_dynamic_quant",
    op_func=_swiglu_dynamic_quant_impl,
    fake_impl=_swiglu_dynamic_quant_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)


def _swiglu_dynamic_quant_gl_impl(
    x: torch.Tensor, group_list: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    if not x.is_contiguous():
        x = x.contiguous()
    if not group_list.is_contiguous():
        group_list = group_list.contiguous()
    m, n_full = x.shape[0], x.shape[1]
    n_half = n_full // 2
    y = torch.empty((m, n_half), dtype=torch.int8, device=x.device)
    scale = torch.empty((m,), dtype=torch.float32, device=x.device)
    if m == 0:
        return y, scale
    lib = _get_aiv_lib()
    launcher = None
    if lib is not None and x.dtype == torch.bfloat16 and group_list.dtype == torch.int64:
        if n_full == 1280:
            launcher = getattr(lib, "launch_fused_swiglu_dynamic_quant_gl_bf16", None)
        elif n_full == 1024:
            launcher = getattr(lib, "launch_fused_swiglu_dynamic_quant_gl_bf16_512", None)
    if launcher is None:
        return _swiglu_dynamic_quant_impl(x)
    stream_ptr = int(torch.npu.current_stream(x.device).npu_stream)
    block_dim = min(m, 48)
    launcher(
        stream_ptr,
        block_dim,
        x.data_ptr(),
        y.data_ptr(),
        scale.data_ptr(),
        group_list.data_ptr(),
        m,
        int(group_list.numel()),
    )
    return y, scale


def _swiglu_dynamic_quant_gl_fake(
    x: torch.Tensor, group_list: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    del group_list
    m = x.shape[0]
    return (
        torch.empty((m, x.shape[1] // 2), dtype=torch.int8, device=x.device),
        torch.empty((m,), dtype=torch.float32, device=x.device),
    )


direct_register_custom_op(
    op_name="qwen4_swiglu_dynamic_quant_gl",
    op_func=_swiglu_dynamic_quant_gl_impl,
    fake_impl=_swiglu_dynamic_quant_gl_fake,
    mutates_args=[],
    dispatch_key="PrivateUse1",
)
