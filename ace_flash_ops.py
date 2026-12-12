"""Python wrapper & JIT compiler for ACE-Music-V1-Flash Wave32 HIP megakernels (gfx1030).

Compiles `ace_flash_kernels.hip` -> `ace_flash_kernels_gfx1030.hsaco` via PyTorch's
bundled `libhiprtc.so`, builds `libace_flash_kernels.so` via `g++`, and binds both
the new ACE Flash megakernels and our existing `libv620_kernels.so` kernels.
"""
from __future__ import annotations

import ctypes
import os
import subprocess
from pathlib import Path

import torch

_DIR = Path(__file__).resolve().parent
_ARCH = os.environ.get("GPU_ARCH", "gfx1030")
_HIP_SRC = _DIR / "ace_flash_kernels.hip"
_HSACO = _DIR / f"ace_flash_kernels_{_ARCH}.hsaco"
_CPP_SRC = _DIR / "ace_flash_launcher.cpp"
_SO = _DIR / "libace_flash_kernels.so"
_V620_SO = _DIR / "libv620_kernels.so"

_ace_lib = None
_v620_lib = None


def _torch_lib_dir() -> Path:
    return Path(torch.__file__).resolve().parent / "lib"


def _compile_hsaco():
    if _HSACO.exists() and _HSACO.stat().st_mtime >= _HIP_SRC.stat().st_mtime:
        return
    hiprtc_path = _torch_lib_dir() / "libhiprtc.so"
    lib = ctypes.CDLL(str(hiprtc_path))
    src = _HIP_SRC.read_bytes()
    prog = ctypes.c_void_p()
    rc = lib.hiprtcCreateProgram(ctypes.byref(prog), src, b"ace_flash_kernels.hip", 0, None, None)
    if rc != 0:
        raise RuntimeError(f"hiprtcCreateProgram failed: {rc}")
    opts = (ctypes.c_char_p * 3)(f"--offload-arch={_ARCH}".encode(), b"-O3", b"-ffast-math")
    # Note: we avoid -ffast-math? Wait: exact_sqrt and exact_softplus are fine, let's keep IEEE math (-O3 only)
    opts = (ctypes.c_char_p * 2)(f"--offload-arch={_ARCH}".encode(), b"-O3")
    rc = lib.hiprtcCompileProgram(prog, 2, opts)
    if rc != 0:
        sz = ctypes.c_size_t()
        lib.hiprtcGetProgramLogSize(prog, ctypes.byref(sz))
        buf = ctypes.create_string_buffer(sz.value)
        lib.hiprtcGetProgramLog(prog, buf)
        raise RuntimeError(f"hiprtcCompileProgram failed ({rc}):\n{buf.value.decode(errors='replace')}")
    code_sz = ctypes.c_size_t()
    assert lib.hiprtcGetCodeSize(prog, ctypes.byref(code_sz)) == 0
    code = ctypes.create_string_buffer(code_sz.value)
    assert lib.hiprtcGetCode(prog, code) == 0
    lib.hiprtcDestroyProgram(ctypes.byref(prog))
    tmp = _HSACO.with_suffix(".hsaco.tmp")
    tmp.write_bytes(code.raw)
    tmp.replace(_HSACO)


def _compile_launcher():
    if _SO.exists() and _SO.stat().st_mtime >= _CPP_SRC.stat().st_mtime:
        return
    tmp = _SO.with_suffix(".so.tmp")
    subprocess.run(
        ["g++", "-O3", "-shared", "-fPIC", str(_CPP_SRC), "-ldl", "-o", str(tmp)],
        check=True,
    )
    tmp.replace(_SO)


def load_libs():
    global _ace_lib, _v620_lib
    if _ace_lib is not None:
        return _ace_lib, _v620_lib

    # Ensure HIP context is initialized by PyTorch before hipModuleLoad
    _ = torch.empty(1, device="cuda")

    _compile_hsaco()
    _compile_launcher()

    lib = ctypes.CDLL(str(_SO))
    lib.ace_flash_init.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    lib.ace_flash_init.restype = ctypes.c_int

    libhip_path = str(_torch_lib_dir() / "libamdhip64.so")
    rc = lib.ace_flash_init(libhip_path.encode(), str(_HSACO).encode())
    if rc != 0:
        raise RuntimeError(f"ace_flash_init failed: {rc}")

    vp = ctypes.c_void_p
    ci = ctypes.c_int
    cf = ctypes.c_float

    lib.launch_gdn_conv1d_update.argtypes = [vp, vp, vp, vp, ci, vp]
    lib.launch_gdn_delta_decode.argtypes = [vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, vp]
    lib.launch_gdn_conv_delta_seq.argtypes = [vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, vp]
    lib.launch_gemv_w4a16_gated_rmsnorm_resid.argtypes = [vp, vp, vp, vp, vp, vp, ci, ci, cf, vp]
    lib.launch_gated_rmsnorm_batched.argtypes = [vp, vp, vp, vp, ci, cf, vp]
    lib.launch_qwen35_decode_qkv_prep.argtypes = [vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, cf, vp]
    lib.launch_qwen35_batched_qkv_prep.argtypes = [vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, cf, vp]
    lib.launch_flash_decode_gqa4_d256_s1.argtypes = [vp, vp, vp, vp, vp, vp, vp, ci, ci, cf, vp]
    lib.launch_gemv_w4a16_gated_o_splits.argtypes = [vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, vp]
    lib.launch_loop_proj_scale.argtypes = [vp, vp, vp, vp, ci, vp]
    lib.launch_loop_orthoinj.argtypes = [vp, vp, vp, vp, vp, ci, cf, vp]
    lib.launch_snake_beta_1d.argtypes = [vp, vp, vp, vp, ci, ci, ci, vp]
    lib.launch_snake_beta_2d.argtypes = [vp, vp, vp, vp, ci, ci, vp]
    lib.launch_window_rep_penalty.argtypes = [vp, vp, ci, ci, ci, cf, vp]
    lib.ace_hip_graph_begin_capture.argtypes = [vp]
    lib.ace_hip_graph_begin_capture.restype = ci
    lib.ace_hip_graph_end_capture.argtypes = [vp]
    lib.ace_hip_graph_end_capture.restype = vp
    lib.ace_hip_graph_launch.argtypes = [vp, vp]
    lib.ace_hip_graph_launch.restype = ci

    vlib = ctypes.CDLL(str(_V620_SO))
    vlib.launch_embed_lookup_fp16.argtypes = [vp, vp, vp, ci, vp]
    vlib.launch_rmsnorm_fp16.argtypes = [vp, vp, vp, ci, ci, cf, vp]
    vlib.launch_gemv_fp16.argtypes = [vp, vp, vp, ci, ci, ci, vp]
    vlib.launch_gemv_w8a16.argtypes = [vp, vp, vp, vp, ci, ci, ci, vp]
    vlib.launch_gemv_w4a16.argtypes = [vp, vp, vp, vp, ci, ci, ci, vp]
    vlib.launch_gemv_w4a16_swiglu.argtypes = [vp, vp, vp, vp, vp, vp, ci, ci, vp]
    vlib.launch_swiglu_batched_fp16.argtypes = [vp, vp, ci, ci, vp]
    vlib.launch_inc_pos.argtypes = [vp, vp]
    vlib.launch_online_softmax_hip.argtypes = [vp, vp, vp, vp, ci, ci, ci, ci, ci, cf, ci, vp]
    vlib.launch_acc_update_hip.argtypes = [vp, vp, vp, ci, ci, vp]
    vlib.launch_acc_finalize_transpose_hip.argtypes = [vp, vp, vp, ci, ci, ci, vp]

    _ace_lib = lib
    _v620_lib = vlib
    return _ace_lib, _v620_lib


def _stream() -> int:
    return torch.cuda.current_stream().cuda_stream


def quantize_w4a16(w: torch.Tensor, group_size: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric W4A16 (group_size=128) matching v620_kernels.hip packing."""
    w_f = w.float()
    N, K = w_f.shape
    assert K % group_size == 0
    num_groups = K // group_size
    w_g = w_f.view(N, num_groups, group_size)
    max_abs = w_g.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scales = (max_abs / 7.0).squeeze(-1).to(torch.float16).contiguous()
    q = torch.round(w_g / scales.float().unsqueeze(-1)).clamp(-8, 7).to(torch.int32) + 8
    q = q.view(N, K // 8, 8)
    packed = torch.zeros((N, K // 8), dtype=torch.int32, device=w.device)
    for i in range(8):
        packed |= (q[:, :, i] & 0xF) << (4 * i)
    return packed.contiguous(), scales.contiguous()


def quantize_w8a16(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row symmetric W8A16 matching v620_kernels.hip."""
    w_f = w.float()
    max_abs = w_f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scales = (max_abs / 127.0).squeeze(-1).to(torch.float16).contiguous()
    q = torch.round(w_f / scales.float().unsqueeze(-1)).clamp(-127, 127).to(torch.int8).contiguous()
    return q, scales


def gdn_conv1d_update(raw_qkv, conv_state, conv_w, mixed_out):
    lib, _ = load_libs()
    lib.launch_gdn_conv1d_update(
        raw_qkv.data_ptr(), conv_state.data_ptr(), conv_w.data_ptr(), mixed_out.data_ptr(),
        raw_qkv.numel(), _stream(),
    )


def gdn_delta_decode(mixed, raw_beta, raw_a, rec_state, A_log, dt_bias, y_out):
    lib, _ = load_libs()
    H, KD, VD = rec_state.shape[-3], rec_state.shape[-2], rec_state.shape[-1]
    lib.launch_gdn_delta_decode(
        mixed.data_ptr(), raw_beta.data_ptr(), raw_a.data_ptr(), rec_state.data_ptr(),
        A_log.data_ptr(), dt_bias.data_ptr(), y_out.data_ptr(),
        H, KD, VD, _stream(),
    )


def gdn_conv_delta_seq(
    raw_qkv, raw_beta, raw_a, conv_w, A_log, dt_bias, y_out,
    *, q_refiner_out=None, final_conv_state=None, final_rec_state=None, rev: bool = False,
):
    lib, _ = load_libs()
    S = raw_qkv.shape[0]
    H = A_log.numel()
    KD = 128
    VD = 128
    lib.launch_gdn_conv_delta_seq(
        raw_qkv.data_ptr(), raw_beta.data_ptr(), raw_a.data_ptr(), conv_w.data_ptr(),
        A_log.data_ptr(), dt_bias.data_ptr(), y_out.data_ptr(),
        q_refiner_out.data_ptr() if q_refiner_out is not None else 0,
        final_conv_state.data_ptr() if final_conv_state is not None else 0,
        final_rec_state.data_ptr() if final_rec_state is not None else 0,
        S, H, KD, VD, 1 if rev else 0, _stream(),
    )


def gemv_w4a16_gated_rmsnorm_resid(W_q, scales, y_in, z_in, norm_w, residual, eps=1e-6):
    lib, _ = load_libs()
    N = W_q.shape[0]
    K = W_q.shape[1] * 8
    lib.launch_gemv_w4a16_gated_rmsnorm_resid(
        W_q.data_ptr(), scales.data_ptr(), y_in.data_ptr(), z_in.data_ptr(),
        norm_w.data_ptr(), residual.data_ptr(), N, K, float(eps), _stream(),
    )


def gated_rmsnorm_batched(y_in, z_in, norm_w, out, eps=1e-6):
    lib, _ = load_libs()
    total_heads = y_in.numel() // 128
    lib.launch_gated_rmsnorm_batched(
        y_in.data_ptr(), z_in.data_ptr(), norm_w.data_ptr(), out.data_ptr(),
        total_heads, float(eps), _stream(),
    )


def qwen35_decode_qkv_prep(
    qkv, q_norm_w, k_norm_w, cos_table, sin_table, pos_ptr,
    q_out, gate_out, k_cache, v_cache,
    num_q_heads=8, num_kv_heads=2, head_dim=256, half_rot=32, max_seq=16384, eps=1e-6,
):
    lib, _ = load_libs()
    lib.launch_qwen35_decode_qkv_prep(
        qkv.data_ptr(), q_norm_w.data_ptr(), k_norm_w.data_ptr(),
        cos_table.data_ptr(), sin_table.data_ptr(), pos_ptr.data_ptr(),
        q_out.data_ptr(), gate_out.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(),
        num_q_heads, num_kv_heads, head_dim, half_rot, max_seq, float(eps), _stream(),
    )


def qwen35_batched_qkv_prep(
    q_gate, k_in, v_in, q_norm_w, k_norm_w, cos_table, sin_table,
    q_out, k_out, v_out, gate_out,
    num_q_heads=8, num_kv_heads=2, head_dim=256, half_rot=32, eps=1e-6,
):
    lib, _ = load_libs()
    S = q_gate.shape[0]
    lib.launch_qwen35_batched_qkv_prep(
        q_gate.data_ptr(), k_in.data_ptr(), v_in.data_ptr(),
        q_norm_w.data_ptr(), k_norm_w.data_ptr(),
        cos_table.data_ptr(), sin_table.data_ptr(),
        q_out.data_ptr(), k_out.data_ptr(), v_out.data_ptr(), gate_out.data_ptr(),
        S, num_q_heads, num_kv_heads, head_dim, half_rot, float(eps), _stream(),
    )


def flash_decode_gqa4_d256_s1(Q, K_cache, V_cache, partial_O, partial_L, partial_M, pos_ptr, max_seq, num_splits, scale):
    lib, _ = load_libs()
    lib.launch_flash_decode_gqa4_d256_s1(
        Q.data_ptr(), K_cache.data_ptr(), V_cache.data_ptr(),
        partial_O.data_ptr(), partial_L.data_ptr(), partial_M.data_ptr(),
        pos_ptr.data_ptr(), max_seq, num_splits, float(scale), _stream(),
    )


def gemv_w4a16_gated_o_splits(W_q, scales, partial_O, partial_L, partial_M, gate_sig, residual, num_splits):
    lib, _ = load_libs()
    N = W_q.shape[0]
    K = W_q.shape[1] * 8
    lib.launch_gemv_w4a16_gated_o_splits(
        W_q.data_ptr(), scales.data_ptr(),
        partial_O.data_ptr(), partial_L.data_ptr(), partial_M.data_ptr(),
        gate_sig.data_ptr(), residual.data_ptr(), N, K, num_splits, _stream(),
    )


def loop_proj_scale(W, x, scale, write_out):
    lib, _ = load_libs()
    lib.launch_loop_proj_scale(W.data_ptr(), x.data_ptr(), scale.data_ptr(), write_out.data_ptr(), x.numel(), _stream())


def loop_orthoinj(state_base, decay, write, out, pos_ptr=None, eps=1e-6):
    lib, _ = load_libs()
    lib.launch_loop_orthoinj(
        state_base.data_ptr(), decay.data_ptr(), write.data_ptr(), out.data_ptr(),
        pos_ptr.data_ptr() if pos_ptr is not None else 0,
        write.numel(), float(eps), _stream(),
    )


def snake_beta_1d_fp16(x, alpha, inv_beta, out=None):
    lib, _ = load_libs()
    if out is None:
        out = torch.empty_like(x)
    _, C, T = x.shape
    lib.launch_snake_beta_1d(x.data_ptr(), alpha.data_ptr(), inv_beta.data_ptr(), out.data_ptr(), C, T, x.numel(), _stream())
    return out


def snake_beta_2d_fp16(x, alpha, inv_beta, out=None):
    lib, _ = load_libs()
    if out is None:
        out = torch.empty_like(x)
    F_bins = x.shape[-1]
    lib.launch_snake_beta_2d(x.data_ptr(), alpha.data_ptr(), inv_beta.data_ptr(), out.data_ptr(), F_bins, x.numel(), _stream())
    return out


def window_rep_penalty_fp32(logits, hist, win_len, vocab_offset, vocab_size, penalty):
    lib, _ = load_libs()
    lib.launch_window_rep_penalty(
        logits.data_ptr(), hist.data_ptr(), win_len, vocab_offset, vocab_size, float(penalty), _stream(),
    )


def tiled_flash_attention_fp16(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, causal: bool = False, bn: int = 512) -> torch.Tensor:
    """Infinity-Cache tiled FlashAttention using rocBLAS + libv620_kernels online-softmax.

    Args:
        q: [Hq, S, D] FP16
        k: [Hkv, S, D] FP16
        v: [Hkv, S, D] FP16
    Returns:
        out: [S, Hq * D] FP16
    """
    _, vlib = load_libs()
    Hq, S, D = q.shape
    Hkv = k.shape[0]
    gqa = Hq // Hkv
    scale = D ** -0.5

    # Expand KV via view (zero-copy stride=0!) if GQA > 1? rocBLAS bmm needs contiguous or stride,
    # for Hkv=2, S=1024, D=256, k is only 1 MB so repeat_interleave is 2 microseconds!
    if gqa > 1:
        k_exp = k.repeat_interleave(gqa, dim=0)
        v_exp = v.repeat_interleave(gqa, dim=0)
    else:
        k_exp, v_exp = k, v

    k_t = k_exp.transpose(1, 2)  # [Hq, D, S]
    acc = torch.zeros((Hq, S, D), dtype=torch.float32, device=q.device)
    m = torch.full((Hq, S), -1e30, dtype=torch.float32, device=q.device)
    l = torch.zeros((Hq, S), dtype=torch.float32, device=q.device)
    alpha_buf = torch.empty((Hq, S), dtype=torch.float32, device=q.device)
    stream = _stream()

    for j0 in range(0, S, bn):
        j1 = min(S, j0 + bn)
        n = j1 - j0
        scores = torch.bmm(q, k_t[:, :, j0:j1])  # [Hq, S, n] FP16 via rocBLAS!
        vlib.launch_online_softmax_hip(
            scores.data_ptr(), m.data_ptr(), l.data_ptr(), alpha_buf.data_ptr(),
            Hq * S, n, S, n, j0, float(scale), 1 if causal else 0, stream,
        )
        pv = torch.bmm(scores, v_exp[:, j0:j1, :])  # [Hq, S, D] FP16
        vlib.launch_acc_update_hip(acc.data_ptr(), pv.data_ptr(), alpha_buf.data_ptr(), Hq * S, D, stream)

    out = torch.empty((S, Hq * D), dtype=torch.float16, device=q.device)
    vlib.launch_acc_finalize_transpose_hip(acc.data_ptr(), l.data_ptr(), out.data_ptr(), Hq, S, D, stream)
    return out
