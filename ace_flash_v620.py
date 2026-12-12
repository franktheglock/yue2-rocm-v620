"""Accelerated ACE-Music-V1-Flash Engine for AMD Radeon PRO V620 (gfx1030 / RDNA2).

Runs the entire ACE-Music-V1-Flash pipeline (Looped Qwen3.5 2B LM + 2B Bidirectional
Hybrid DiT + Causal Text Encoders + EAR-VAE2 Spectral Audio Decoder) in native FP16
and W4A16/W8A16 using custom Wave32 HIP megakernels (`ace_flash_kernels.hip` +
`libv620_kernels.so`) with full HIP Graph capture for LM decode.

Zero dependency on transformers 5.x: loads directly from safetensors + tokenizers.
"""
from __future__ import annotations

import json
import math
import os
import re
import time
from collections import OrderedDict
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from safetensors import safe_open
from safetensors.torch import load_file
from tokenizers import Tokenizer

import ace_flash_ops as ops

SAMPLE_RATE = 48_000
FRAME_RATE = 25
SAMPLES_PER_FRAME = SAMPLE_RATE // FRAME_RATE  # 1920
CODEC_TAIL = 480
CONTEXT_FRAMES = 256
HOP_FRAMES = 512
WINDOW_FRAMES = CONTEXT_FRAMES + HOP_FRAMES  # 768

SYSTEM_PROMPT = "# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n"
CAPTION_PROMPT = "# Instruction\n{}\n\n# Caption\n{}\n\n# Metas\n{}<|endoftext|>\n"
LYRIC_PROMPT = "# Languages\n{}\n\n# Lyric\n{}<|endoftext|>\n"
MUSIC_TOKEN_TASK_INSTRUCTION = "Generate audio semantic tokens based on the given conditions:"

SAMPLING_DEFAULTS = {
    "plan": {"temperature": 1.0, "top_k": 30, "top_p": 0.9, "penalty": 1.0, "window": 0},
    "abc": {"temperature": 0.7, "top_k": 30, "top_p": 0.9, "penalty": 1.005, "window": 100},
    "music": {"temperature": 1.0, "top_k": 100, "top_p": 0.95, "penalty": 1.2, "window": 50},
}


# ===========================================================================
# Helpers: W4A16 dequant for prefill, RoPE table, prompt/metadata formatting
# ===========================================================================
def dequant_w4a16(w_q: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Dequantize [N, K//8] int32 + [N, K//128] fp16 -> [N, K] fp16 for prefill GEMM."""
    N, K8 = w_q.shape
    K = K8 * 8
    shifts = torch.arange(0, 32, 4, device=w_q.device, dtype=torch.int32)
    unpacked = ((w_q.unsqueeze(-1) >> shifts) & 0xF) - 8  # [N, K//8, 8]
    unpacked = unpacked.view(N, K // 128, 128).to(torch.float16)
    return (unpacked * scales.unsqueeze(-1)).view(N, K)


def build_rope_tables(max_seq: int, rotary_dim: int, theta: float, device: torch.device):
    inv_freq = 1.0 / (theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32, device=device) / rotary_dim))
    positions = torch.arange(max_seq, dtype=torch.float32, device=device)
    angles = positions[:, None] * inv_freq[None, :]
    return angles.cos().half().contiguous(), angles.sin().half().contiguous()


def is_instrumental_lyric(value: str) -> bool:
    text = str(value or "")
    if not text.strip():
        return True
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if re.fullmatch(r"\[\s*\*\s*\]", s):
            continue
        if re.fullmatch(r"(?:\[\d{1,2}:\d{2}\]\s*)*(?:\[[^]]+\]\s*)+", s):
            continue
        return False
    return True


def prepare_user_prompt(caption: str, lyrics: str) -> str:
    caption = caption.strip()
    norm_lyrics = lyrics.replace("\r\n", "\n").replace("\r", "\n")
    norm_lyrics = "\n".join(line.strip() for line in norm_lyrics.splitlines())
    if is_instrumental_lyric(norm_lyrics):
        norm_lyrics = "[Instrumental]"
    return f"# Caption\n{caption}\n\n# Lyric\n{norm_lyrics}\n"[:4096]


def build_chat_prompt(user_prompt: str) -> str:
    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT.rstrip()}<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def parse_cot_metadata(cot_text: str) -> dict:
    body = cot_text.replace("<think>", "").replace("</think>", "").strip()
    parsed = yaml.safe_load(body)
    if not isinstance(parsed, dict):
        return {}
    out = {}
    for k in ("caption", "bpm", "keyscale", "timesignature", "duration", "language"):
        v = parsed.get(k)
        if v in (None, "", "N/A", "none", "null"):
            continue
        if k == "timesignature":
            v = str(v)
        out[k] = v
    return out


def _meta_text(v) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "N/A"
    s = str(v).strip()
    return "N/A" if s in {"", "-1", "None", "none", "null", "N/A"} else s


def format_dit_condition(caption: str, lyrics: str, duration_seconds: float, meta: dict) -> tuple[str, str]:
    ts = _meta_text(meta.get("timesignature"))
    if ts != "N/A":
        ts = ts.replace("time signature", "").strip() or "N/A"
    metadata = (
        f"- bpm: {_meta_text(meta.get('bpm'))}\n"
        f"- timesignature: {ts}\n"
        f"- keyscale: {_meta_text(meta.get('keyscale'))}\n"
        f"- duration: {math.ceil(duration_seconds)} seconds\n"
    )
    prompt_text = CAPTION_PROMPT.format(MUSIC_TOKEN_TASK_INSTRUCTION, caption, metadata)
    words = re.sub(r"\[[^\]]*\]", " ", lyrics or "").strip()
    if not words:
        lang = "zxx"
    else:
        first = str(meta.get("language") or "").split(",")[0].strip()
        lang = first if first and first not in ("unknown", "und", "zxx", "None", "none", "null", "N/A") else "en"
    lyric_text = LYRIC_PROMPT.format(lang, lyrics)
    return prompt_text, lyric_text


def _sample_from_logits(
    logits_f32: torch.Tensor,
    *,
    temperature: float,
    top_k: int,
    top_p: float,
    generator: torch.Generator,
) -> int:
    if temperature <= 0.0:
        return int(torch.argmax(logits_f32).item())
    logits = logits_f32 / temperature
    if top_k > 0 and top_k < logits.numel():
        vals, idx = torch.topk(logits, top_k)
        if top_p < 1.0:
            probs = F.softmax(vals, dim=-1)
            cdf = torch.cumsum(probs, dim=-1)
            keep = cdf <= top_p
            keep[0] = True
            vals = vals.masked_fill(~keep, -float("inf"))
        probs = F.softmax(vals, dim=-1)
        pick = torch.multinomial(probs, 1, generator=generator)
        return int(idx[pick].item())
    probs = F.softmax(logits, dim=-1)
    if top_p < 1.0:
        sorted_p, sorted_idx = torch.sort(probs, descending=True)
        cdf = torch.cumsum(sorted_p, dim=-1)
        keep = cdf <= top_p
        keep[0] = True
        sorted_p = sorted_p.masked_fill(~keep, 0.0)
        sorted_p = sorted_p / sorted_p.sum()
        pick = torch.multinomial(sorted_p, 1, generator=generator)
        return int(sorted_idx[pick].item())
    return int(torch.multinomial(probs, 1, generator=generator).item())


# ===========================================================================
# 1. Looped Qwen3.5 2B LM (W4A16 + HIP Graph Captured Decode)
# ===========================================================================
class AceFlashLM:
    def __init__(self, lm_dir: Path, device: torch.device, max_seq: int = 16384):
        self.device = device
        self.max_seq = max_seq
        self.ace_lib, self.v620_lib = ops.load_libs()

        cfg_raw = json.loads((lm_dir / "config.json").read_text())
        cfg = cfg_raw["text_config"]
        self.hidden = cfg["hidden_size"]           # 2048
        self.inter = cfg["intermediate_size"]      # 6144
        self.num_layers = cfg["num_hidden_layers"] # 24
        self.layer_types = cfg["layer_types"]
        self.num_q_heads = cfg["num_attention_heads"]      # 8
        self.num_kv_heads = cfg["num_key_value_heads"]     # 2
        self.head_dim = cfg["head_dim"]                    # 256
        self.rotary_dim = int(self.head_dim * cfg.get("partial_rotary_factor", 0.25))  # 64
        self.eps = float(cfg.get("rms_norm_eps", 1e-6))
        self.vocab_size = cfg["vocab_size"]        # 280845
        self.eos_id = int(cfg["eos_token_id"])     # 248044

        self.tokenizer = Tokenizer.from_file(str(lm_dir / "tokenizer.json"))
        self.first_music_id = self.tokenizer.token_to_id("<|00000|>")
        self.last_music_id = self.tokenizer.token_to_id("<|32767|>")
        self.think_end_id = self.tokenizer.token_to_id("</think>")
        self.im_end_id = self.tokenizer.token_to_id("<|im_end|>")
        self.stop_ids = {self.eos_id}
        if self.im_end_id is not None:
            self.stop_ids.add(int(self.im_end_id))

        # Loop config (depth=2 -> 32 logical visits: 0..7, 8..15, 8..15, 16..23)
        loop_dir = lm_dir / "loop"
        loop_cfg = json.loads((loop_dir / "config.json").read_text())
        self.depth = int(loop_cfg.get("depth", 2))
        self.ortho_eps = float(loop_cfg.get("ortho_eps", 1e-6))
        self.layout = (*range(8), *(tuple(range(8, 16)) * self.depth), *range(16, 24))
        self.boundary_visits = {8 + v * 8 for v in range(self.depth)}

        kv_slots, gdn_slots, kv_cnt, gdn_cnt = [], [], 0, 0
        for phys in self.layout:
            if self.layer_types[phys] == "full_attention":
                kv_slots.append(kv_cnt); gdn_slots.append(-1); kv_cnt += 1
            else:
                kv_slots.append(-1); gdn_slots.append(gdn_cnt); gdn_cnt += 1
        self.kv_slots = tuple(kv_slots)
        self.gdn_slots = tuple(gdn_slots)
        self.kv_count = kv_cnt     # 8
        self.gdn_count = gdn_cnt   # 24

        # Load loop weights
        loop_w = load_file(str(loop_dir / "weights.safetensors"))
        self.loop_proj = loop_w["projection.weight"].to(device=device, dtype=torch.float16).contiguous()
        step = F.softplus(loop_w["dt_bias"].float())
        self.loop_scale = step.to(device=device, dtype=torch.float16).contiguous()
        self.loop_decay = torch.exp(-step * loop_w["log_a"].float().exp()).to(device=device, dtype=torch.float16).contiguous()
        gen = torch.Generator(device="cpu").manual_seed(42)
        init_st = (torch.randn(max_seq, self.hidden, generator=gen) / math.sqrt(self.hidden)).half().to(device).contiguous()
        self.loop_init_state = init_st

        # Load LM safetensors & quantize linear layers to W4A16 (g=128)
        prefix = "model.language_model."
        raw = {}
        for shard in sorted(lm_dir.glob("*.safetensors")):
            with safe_open(str(shard), framework="pt", device="cpu") as f:
                for k in f.keys():
                    if k.startswith(prefix):
                        raw[k[len(prefix):]] = f.get_tensor(k)

        self.embed = raw.pop("embed_tokens.weight").to(device=device, dtype=torch.float16).contiguous()
        self.final_norm_w = (raw.pop("norm.weight").float() + 1.0).half().to(device).contiguous()

        # Sliced music-stage lm_head (32768 music tokens + stop tokens) quantized to W8A16 for ultra-fast decode!
        music_ids = list(range(self.first_music_id, self.last_music_id + 1)) + sorted(self.stop_ids)
        self.music_vocab_ids = music_ids
        music_head_fp16 = self.embed[music_ids].contiguous()
        self.music_head_q, self.music_head_s = ops.quantize_w8a16(music_head_fp16)
        del music_head_fp16

        # Quantize full lm_head to W8A16 as well for fast plan/abc decode (280845*2048 = 575 MB vs 1.15 GB)
        self.full_head_q, self.full_head_s = ops.quantize_w8a16(self.embed)

        self.layers = []
        for i in range(self.num_layers):
            p = f"layers.{i}."
            ld = {
                "type": self.layer_types[i],
                "in_ln": (raw.pop(p + "input_layernorm.weight").float() + 1.0).half().to(device).contiguous(),
                "post_ln": (raw.pop(p + "post_attention_layernorm.weight").float() + 1.0).half().to(device).contiguous(),
            }
            # MLP W4A16
            ld["gate_q"], ld["gate_s"] = ops.quantize_w4a16(raw.pop(p + "mlp.gate_proj.weight").to(device))
            ld["up_q"], ld["up_s"] = ops.quantize_w4a16(raw.pop(p + "mlp.up_proj.weight").to(device))
            ld["down_q"], ld["down_s"] = ops.quantize_w4a16(raw.pop(p + "mlp.down_proj.weight").to(device))

            if ld["type"] == "linear_attention":
                w_qkv = raw.pop(p + "linear_attn.in_proj_qkv.weight").to(device)
                w_z = raw.pop(p + "linear_attn.in_proj_z.weight").to(device)
                w_qkvz = torch.cat([w_qkv, w_z], dim=0)
                ld["in_qkvz_q"], ld["in_qkvz_s"] = ops.quantize_w4a16(w_qkvz)
                w_b = raw.pop(p + "linear_attn.in_proj_b.weight").to(device=device, dtype=torch.float16)
                w_a = raw.pop(p + "linear_attn.in_proj_a.weight").to(device=device, dtype=torch.float16)
                ld["in_ba_w"] = torch.cat([w_b, w_a], dim=0).contiguous()  # [32, 2048] FP16!
                ld["conv_w"] = raw.pop(p + "linear_attn.conv1d.weight").squeeze(1).to(device=device, dtype=torch.float16).contiguous()
                ld["A_log"] = raw.pop(p + "linear_attn.A_log").to(device=device, dtype=torch.float32).contiguous()
                ld["dt_bias"] = raw.pop(p + "linear_attn.dt_bias").to(device=device, dtype=torch.float32).contiguous()
                ld["norm_w"] = raw.pop(p + "linear_attn.norm.weight").to(device=device, dtype=torch.float16).contiguous()
                ld["out_q"], ld["out_s"] = ops.quantize_w4a16(raw.pop(p + "linear_attn.out_proj.weight").to(device))
            else:
                w_q = raw.pop(p + "self_attn.q_proj.weight").to(device)
                w_k = raw.pop(p + "self_attn.k_proj.weight").to(device)
                w_v = raw.pop(p + "self_attn.v_proj.weight").to(device)
                ld["qkv_q"], ld["qkv_s"] = ops.quantize_w4a16(torch.cat([w_q, w_k, w_v], dim=0))
                ld["q_norm_w"] = (raw.pop(p + "self_attn.q_norm.weight").float() + 1.0).half().to(device).contiguous()
                ld["k_norm_w"] = (raw.pop(p + "self_attn.k_norm.weight").float() + 1.0).half().to(device).contiguous()
                ld["o_q"], ld["o_s"] = ops.quantize_w4a16(raw.pop(p + "self_attn.o_proj.weight").to(device))
            self.layers.append(ld)
        del raw

        # RoPE tables
        theta = float(cfg.get("rope_parameters", {}).get("rope_theta", 10_000_000.0))
        self.cos_table, self.sin_table = build_rope_tables(max_seq + 8, self.rotary_dim, theta, device)

        # Static caches & scratch buffers for HIP Graph capture
        self.num_splits = 32
        self.k_caches = [torch.zeros(self.num_kv_heads, max_seq, self.head_dim, dtype=torch.float16, device=device) for _ in range(self.kv_count)]
        self.v_caches = [torch.zeros(self.num_kv_heads, max_seq, self.head_dim, dtype=torch.float16, device=device) for _ in range(self.kv_count)]
        self.conv_states = [torch.zeros(6144, 3, dtype=torch.float16, device=device) for _ in range(self.gdn_count)]
        self.rec_states = [torch.zeros(16, 128, 128, dtype=torch.float32, device=device) for _ in range(self.gdn_count)]

        self.tok_buf = torch.zeros(1, dtype=torch.int64, device=device)
        self.pos_buf = torch.zeros(1, dtype=torch.int32, device=device)
        self.hidden_buf = torch.empty(self.hidden, dtype=torch.float16, device=device)
        self.norm_buf = torch.empty(self.hidden, dtype=torch.float16, device=device)
        self.loop_write_buf = torch.empty(self.hidden, dtype=torch.float16, device=device)
        self.loop_out_buf = torch.empty(self.hidden, dtype=torch.float16, device=device)
        self.qkvz_buf = torch.empty(8192, dtype=torch.float16, device=device)
        self.ba_buf = torch.empty(32, dtype=torch.float16, device=device)
        self.mixed_buf = torch.empty(6144, dtype=torch.float16, device=device)
        self.gdn_y_buf = torch.empty(16, 128, dtype=torch.float16, device=device)
        self.qkv_full_buf = torch.empty(5120, dtype=torch.float16, device=device)
        self.q_dec_buf = torch.empty(8, 256, dtype=torch.float16, device=device)
        self.gate_dec_buf = torch.empty(8, 256, dtype=torch.float16, device=device)
        self.pO_buf = torch.empty(8, self.num_splits, 256, dtype=torch.float32, device=device)
        self.pL_buf = torch.empty(8, self.num_splits, dtype=torch.float32, device=device)
        self.pM_buf = torch.empty(8, self.num_splits, dtype=torch.float32, device=device)
        self.mlp_buf = torch.empty(self.inter, dtype=torch.float16, device=device)
        self.final_norm_buf = torch.empty(self.hidden, dtype=torch.float16, device=device)
        self.music_logits_buf = torch.empty(len(self.music_vocab_ids), dtype=torch.float16, device=device)
        self.full_logits_buf = torch.empty(self.vocab_size, dtype=torch.float16, device=device)
        self.hist_buf = torch.zeros(128, dtype=torch.int32, device=device)

        self._graph_full = None
        self._graph_music = None
        self._graph_stream = torch.cuda.Stream()

    def _run_decode_body(self, *, music_head: bool):
        vlib = self.v620_lib
        stream = torch.cuda.current_stream().cuda_stream
        H = self.hidden

        vlib.launch_embed_lookup_fp16(self.embed.data_ptr(), self.tok_buf.data_ptr(), self.hidden_buf.data_ptr(), H, stream)

        first_entry = True
        for visit, phys in enumerate(self.layout):
            if visit in self.boundary_visits:
                if first_entry:
                    ops.loop_proj_scale(self.loop_proj, self.hidden_buf, self.loop_scale, self.loop_write_buf)
                    ops.loop_orthoinj(self.loop_init_state, self.loop_decay, self.loop_write_buf, self.hidden_buf, pos_ptr=self.pos_buf, eps=self.ortho_eps)
                    first_entry = False
                else:
                    ops.loop_orthoinj(self.hidden_buf, self.loop_decay, self.loop_write_buf, self.hidden_buf, pos_ptr=None, eps=self.ortho_eps)

            ld = self.layers[phys]
            if ld["type"] == "linear_attention":
                slot = self.gdn_slots[visit]
                vlib.launch_rmsnorm_fp16(self.hidden_buf.data_ptr(), ld["in_ln"].data_ptr(), self.norm_buf.data_ptr(), 1, H, self.eps, stream)
                vlib.launch_gemv_w4a16(ld["in_qkvz_q"].data_ptr(), ld["in_qkvz_s"].data_ptr(), self.norm_buf.data_ptr(), self.qkvz_buf.data_ptr(), 8192, H, 0, stream)
                vlib.launch_gemv_fp16(ld["in_ba_w"].data_ptr(), self.norm_buf.data_ptr(), self.ba_buf.data_ptr(), 32, H, 0, stream)
                ops.gdn_conv1d_update(self.qkvz_buf[:6144], self.conv_states[slot], ld["conv_w"], self.mixed_buf)
                ops.gdn_delta_decode(self.mixed_buf, self.ba_buf[:16], self.ba_buf[16:32], self.rec_states[slot], ld["A_log"], ld["dt_bias"], self.gdn_y_buf)
                ops.gemv_w4a16_gated_rmsnorm_resid(ld["out_q"], ld["out_s"], self.gdn_y_buf, self.qkvz_buf[6144:8192].view(16, 128), ld["norm_w"], self.hidden_buf, self.eps)
            else:
                slot = self.kv_slots[visit]
                vlib.launch_rmsnorm_fp16(self.hidden_buf.data_ptr(), ld["in_ln"].data_ptr(), self.norm_buf.data_ptr(), 1, H, self.eps, stream)
                vlib.launch_gemv_w4a16(ld["qkv_q"].data_ptr(), ld["qkv_s"].data_ptr(), self.norm_buf.data_ptr(), self.qkv_full_buf.data_ptr(), 5120, H, 0, stream)
                ops.qwen35_decode_qkv_prep(
                    self.qkv_full_buf, ld["q_norm_w"], ld["k_norm_w"],
                    self.cos_table, self.sin_table, self.pos_buf,
                    self.q_dec_buf, self.gate_dec_buf, self.k_caches[slot], self.v_caches[slot],
                    max_seq=self.max_seq, eps=self.eps,
                )
                ops.flash_decode_gqa4_d256_s1(
                    self.q_dec_buf, self.k_caches[slot], self.v_caches[slot],
                    self.pO_buf, self.pL_buf, self.pM_buf, self.pos_buf,
                    self.max_seq, self.num_splits, self.head_dim ** -0.5,
                )
                ops.gemv_w4a16_gated_o_splits(
                    ld["o_q"], ld["o_s"], self.pO_buf, self.pL_buf, self.pM_buf,
                    self.gate_dec_buf, self.hidden_buf, self.num_splits,
                )

            # MLP: post_ln + fused gate/up/SwiGLU -> down_proj + residual
            vlib.launch_rmsnorm_fp16(self.hidden_buf.data_ptr(), ld["post_ln"].data_ptr(), self.norm_buf.data_ptr(), 1, H, self.eps, stream)
            vlib.launch_gemv_w4a16_swiglu(
                ld["gate_q"].data_ptr(), ld["gate_s"].data_ptr(),
                ld["up_q"].data_ptr(), ld["up_s"].data_ptr(),
                self.norm_buf.data_ptr(), self.mlp_buf.data_ptr(),
                self.inter, H, stream,
            )
            vlib.launch_gemv_w4a16(
                ld["down_q"].data_ptr(), ld["down_s"].data_ptr(),
                self.mlp_buf.data_ptr(), self.hidden_buf.data_ptr(),
                H, self.inter, 1, stream,
            )

        vlib.launch_rmsnorm_fp16(self.hidden_buf.data_ptr(), self.final_norm_w.data_ptr(), self.final_norm_buf.data_ptr(), 1, H, self.eps, stream)
        if music_head:
            vlib.launch_gemv_w8a16(self.music_head_q.data_ptr(), self.music_head_s.data_ptr(), self.final_norm_buf.data_ptr(), self.music_logits_buf.data_ptr(), len(self.music_vocab_ids), H, 0, stream)
        else:
            vlib.launch_gemv_w8a16(self.full_head_q.data_ptr(), self.full_head_s.data_ptr(), self.final_norm_buf.data_ptr(), self.full_logits_buf.data_ptr(), self.vocab_size, H, 0, stream)
        vlib.launch_inc_pos(self.pos_buf.data_ptr(), stream)

    def _ensure_graphs(self):
        if self._graph_music is not None:
            return
        # Capture native HIP graphs (zero PyTorch CUDAGraph allocator involvement!)
        saved_pos = self.pos_buf.clone()
        saved_cs = [c.clone() for c in self.conv_states]
        saved_rs = [r.clone() for r in self.rec_states]

        self.tok_buf.fill_(1)
        self.pos_buf.fill_(1)
        s = self._graph_stream
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            self._run_decode_body(music_head=True)
            self._run_decode_body(music_head=False)
            s.synchronize()
            st_ptr = s.cuda_stream

            assert self.ace_lib.ace_hip_graph_begin_capture(st_ptr) == 0
            self._run_decode_body(music_head=True)
            self._graph_music = self.ace_lib.ace_hip_graph_end_capture(st_ptr)
            assert self._graph_music, "Failed to capture music HIP graph"

            assert self.ace_lib.ace_hip_graph_begin_capture(st_ptr) == 0
            self._run_decode_body(music_head=False)
            self._graph_full = self.ace_lib.ace_hip_graph_end_capture(st_ptr)
            assert self._graph_full, "Failed to capture full HIP graph"
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()

        self.pos_buf.copy_(saved_pos)
        for c, sc in zip(self.conv_states, saved_cs):
            c.copy_(sc)
        for r, sr in zip(self.rec_states, saved_rs):
            r.copy_(sr)

    @torch.inference_mode()
    def prefill(self, token_ids: list[int], *, music_head: bool = False) -> torch.Tensor:
        """Prefill full prompt and populate all 8 KV caches and 24 GDN states."""
        S = len(token_ids)
        vlib = self.v620_lib
        stream = torch.cuda.current_stream().cuda_stream
        H = self.hidden

        ids_t = torch.tensor(token_ids, dtype=torch.long, device=self.device)
        hidden = self.embed[ids_t].contiguous()  # [S, H] FP16
        cos_s = self.cos_table[:S]
        sin_s = self.sin_table[:S]

        first_entry = True
        write = None
        for visit, phys in enumerate(self.layout):
            if visit in self.boundary_visits:
                if first_entry:
                    write = (F.linear(hidden, self.loop_proj) * self.loop_scale).contiguous()
                    state = self.loop_init_state[:S]
                    first_entry = False
                else:
                    state = hidden
                retained = (state.float() * self.loop_decay.float())
                wf = write.float()
                coeff = (retained * wf).sum(dim=-1, keepdim=True) / (wf.square().sum(dim=-1, keepdim=True) + self.ortho_eps)
                hidden = ((retained - coeff * wf) + wf).half().contiguous()

            ld = self.layers[phys]
            normed = torch.empty_like(hidden)
            vlib.launch_rmsnorm_fp16(hidden.data_ptr(), ld["in_ln"].data_ptr(), normed.data_ptr(), S, H, self.eps, stream)

            if ld["type"] == "linear_attention":
                slot = self.gdn_slots[visit]
                w_qkvz = dequant_w4a16(ld["in_qkvz_q"], ld["in_qkvz_s"])
                qkvz = F.linear(normed, w_qkvz)
                ba = F.linear(normed, ld["in_ba_w"])
                raw_qkv = qkvz[:, :6144].contiguous()
                raw_z = qkvz[:, 6144:].contiguous()
                raw_b = ba[:, :16].contiguous()
                raw_a = ba[:, 16:].contiguous()
                y_gdn = torch.empty((S, 16, 128), dtype=torch.float16, device=self.device)
                ops.gdn_conv_delta_seq(
                    raw_qkv, raw_b, raw_a, ld["conv_w"], ld["A_log"], ld["dt_bias"], y_gdn,
                    final_conv_state=self.conv_states[slot], final_rec_state=self.rec_states[slot], rev=False,
                )
                y_normed = torch.empty_like(y_gdn)
                ops.gated_rmsnorm_batched(y_gdn, raw_z.view(S, 16, 128), ld["norm_w"], y_normed, self.eps)
                w_out = dequant_w4a16(ld["out_q"], ld["out_s"])
                hidden = hidden + F.linear(y_normed.view(S, H), w_out)
            else:
                slot = self.kv_slots[visit]
                w_qkv = dequant_w4a16(ld["qkv_q"], ld["qkv_s"])
                qkv = F.linear(normed, w_qkv)
                q_gate = qkv[:, :4096].contiguous()
                k_in = qkv[:, 4096:4608].contiguous()
                v_in = qkv[:, 4608:5120].contiguous()
                q_t = torch.empty((8, S, 256), dtype=torch.float16, device=self.device)
                k_t = torch.empty((2, S, 256), dtype=torch.float16, device=self.device)
                v_t = torch.empty((2, S, 256), dtype=torch.float16, device=self.device)
                gate_sig = torch.empty((S, 2048), dtype=torch.float16, device=self.device)
                ops.qwen35_batched_qkv_prep(
                    q_gate, k_in, v_in, ld["q_norm_w"], ld["k_norm_w"], cos_s, sin_s,
                    q_t, k_t, v_t, gate_sig, eps=self.eps,
                )
                self.k_caches[slot][:, :S, :].copy_(k_t)
                self.v_caches[slot][:, :S, :].copy_(v_t)
                attn_out = ops.tiled_flash_attention_fp16(q_t, k_t, v_t, causal=True)
                attn_out.mul_(gate_sig)
                w_o = dequant_w4a16(ld["o_q"], ld["o_s"])
                hidden = hidden + F.linear(attn_out, w_o)

            # MLP
            vlib.launch_rmsnorm_fp16(hidden.data_ptr(), ld["post_ln"].data_ptr(), normed.data_ptr(), S, H, self.eps, stream)
            w_gate = dequant_w4a16(ld["gate_q"], ld["gate_s"])
            w_up = dequant_w4a16(ld["up_q"], ld["up_s"])
            gu_out = F.linear(normed, torch.cat([w_gate, w_up], dim=0))
            mlp_mid = torch.empty((S, self.inter), dtype=torch.float16, device=self.device)
            vlib.launch_swiglu_batched_fp16(gu_out.data_ptr(), mlp_mid.data_ptr(), S, self.inter, stream)
            w_down = dequant_w4a16(ld["down_q"], ld["down_s"])
            hidden = hidden + F.linear(mlp_mid, w_down)

        self.pos_buf.fill_(S)
        last_h = hidden[-1].contiguous()
        vlib.launch_rmsnorm_fp16(last_h.data_ptr(), self.final_norm_w.data_ptr(), self.final_norm_buf.data_ptr(), 1, H, self.eps, stream)
        if music_head:
            vlib.launch_gemv_w8a16(self.music_head_q.data_ptr(), self.music_head_s.data_ptr(), self.final_norm_buf.data_ptr(), self.music_logits_buf.data_ptr(), len(self.music_vocab_ids), H, 0, stream)
            return self.music_logits_buf.float()
        vlib.launch_gemv_w8a16(self.full_head_q.data_ptr(), self.full_head_s.data_ptr(), self.final_norm_buf.data_ptr(), self.full_logits_buf.data_ptr(), self.vocab_size, H, 0, stream)
        return self.full_logits_buf.float()

    @torch.inference_mode()
    def sample_stage(
        self,
        prefix_ids: list[int],
        *,
        stage: str,
        max_tokens: int,
        seed: int,
        stop_strings: Optional[list[str]] = None,
        on_progress: Optional[Callable[[int, float], None]] = None,
        on_token: Optional[Callable[[list[int]], None]] = None,
    ) -> tuple[list[int], float]:
        music_mode = (stage == "music")
        cfg = SAMPLING_DEFAULTS[stage]
        temp = cfg["temperature"]
        top_k = cfg["top_k"]
        top_p = cfg["top_p"]
        penalty = cfg["penalty"]
        window = cfg["window"]

        gen = torch.Generator(device=self.device).manual_seed(seed)
        t0 = time.perf_counter()
        logits = self.prefill(prefix_ids, music_head=music_mode)
        out_ids: list[int] = []
        recent: list[int] = []
        last_report = t0

        logits_buf = self.music_logits_buf if music_mode else self.full_logits_buf
        vocab_offset = self.first_music_id if music_mode else 0
        vocab_n = len(self.music_vocab_ids) if music_mode else self.vocab_size

        for step in range(max_tokens):
            if window > 0 and penalty > 1.0 and recent:
                win = recent[-window:]
                self.hist_buf[:len(win)].copy_(torch.tensor(win, dtype=torch.int32, device=self.device))
                ops.window_rep_penalty_fp32(logits, self.hist_buf, len(win), vocab_offset, vocab_n, penalty)

            pick = _sample_from_logits(logits, temperature=temp, top_k=top_k, top_p=top_p, generator=gen)
            tok = self.music_vocab_ids[pick] if music_mode else pick
            if tok in self.stop_ids:
                break
            out_ids.append(tok)
            recent.append(tok)

            if on_token is not None:
                on_token(out_ids)

            if stage == "plan" and tok == self.think_end_id:
                break
            if stop_strings and step % 4 == 3:
                txt = self.tokenizer.decode(out_ids, skip_special_tokens=False)
                if any(s in txt for s in stop_strings):
                    break

            if on_progress is not None:
                now = time.perf_counter()
                if now - last_report >= 0.4:
                    on_progress(len(out_ids), now - t0)
                    last_report = now

            if step + 1 >= max_tokens:
                break
            self.tok_buf.fill_(tok)
            self._run_decode_body(music_head=music_mode)
            logits = logits_buf.float()

        torch.cuda.synchronize()
        return out_ids, time.perf_counter() - t0


# ===========================================================================
# 2. Custom FP16 Qwen3.5 Tower for DiT + Text Encoders (Zero transformers 5.x!)
# ===========================================================================
class FastQwen35Tower:
    """Runs the 24-layer Qwen3.5 hybrid GDN + Full-Attn tower in FP16 with our megakernels."""

    def __init__(
        self,
        spec: dict,
        state: dict,
        final_norm_w: torch.Tensor,
        device: torch.device,
        *,
        bidirectional: bool,
        safe_bf16: bool = False,
    ):
        self.device = device
        self.bidirectional = bidirectional
        self.safe_bf16 = safe_bf16
        w_dtype = torch.bfloat16 if safe_bf16 else torch.float16
        self.hidden = spec["hidden_size"]
        self.inter = spec["intermediate_size"]
        self.num_layers = spec["num_hidden_layers"]
        self.num_q_heads = spec["num_attention_heads"]
        self.num_kv_heads = spec["num_key_value_heads"]
        self.head_dim = spec["head_dim"]
        self.eps = float(spec.get("rms_norm_eps", 1e-6))
        self.layer_types = spec.get("layer_types") or [
            "full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(self.num_layers)
        ]
        rope_cfg = spec.get("rope_parameters", {})
        self.rotary_dim = int(self.head_dim * rope_cfg.get("partial_rotary_factor", 0.25))
        theta = float(rope_cfg.get("rope_theta", 10_000_000.0))
        self.cos_table, self.sin_table = build_rope_tables(16384, self.rotary_dim, theta, device)
        self.final_norm_w = (final_norm_w.float() + 1.0).to(device=device, dtype=w_dtype).contiguous()
        self.has_refiner = f"layers.18.refiner_key" in state
        self.ace_lib, self.v620_lib = ops.load_libs()

        self.layers = []
        for i in range(self.num_layers):
            p = f"layers.{i}."
            ld = {
                "type": self.layer_types[i],
                "in_ln": (state.pop(p + "input_layernorm.weight").float() + 1.0).to(device=device, dtype=w_dtype).contiguous(),
                "post_ln": (state.pop(p + "post_attention_layernorm.weight").float() + 1.0).to(device=device, dtype=w_dtype).contiguous(),
                "gate_up_w": torch.cat([
                    state.pop(p + "mlp.gate_proj.weight").to(device=device, dtype=w_dtype),
                    state.pop(p + "mlp.up_proj.weight").to(device=device, dtype=w_dtype),
                ], dim=0).contiguous(),
                "down_w": state.pop(p + "mlp.down_proj.weight").to(device=device, dtype=w_dtype).contiguous(),
            }
            if ld["type"] == "linear_attention":
                w_qkv = state.pop(p + "linear_attn.in_proj_qkv.weight").to(device=device, dtype=w_dtype)
                w_z = state.pop(p + "linear_attn.in_proj_z.weight").to(device=device, dtype=w_dtype)
                w_b = state.pop(p + "linear_attn.in_proj_b.weight").to(device=device, dtype=w_dtype)
                w_a = state.pop(p + "linear_attn.in_proj_a.weight").to(device=device, dtype=w_dtype)
                ld["in_all_w"] = torch.cat([w_qkv, w_z, w_b, w_a], dim=0).contiguous()
                ld["conv_w"] = state.pop(p + "linear_attn.conv1d.weight").squeeze(1).to(device=device, dtype=torch.float16).contiguous()
                ld["A_log"] = state.pop(p + "linear_attn.A_log").to(device=device, dtype=torch.float32).contiguous()
                ld["dt_bias"] = state.pop(p + "linear_attn.dt_bias").to(device=device, dtype=torch.float32).contiguous()
                ld["norm_w"] = state.pop(p + "linear_attn.norm.weight").to(device=device, dtype=torch.float16).contiguous()
                ld["out_w"] = state.pop(p + "linear_attn.out_proj.weight").to(device=device, dtype=w_dtype).contiguous()
            else:
                w_q = state.pop(p + "self_attn.q_proj.weight").to(device=device, dtype=w_dtype)
                w_k = state.pop(p + "self_attn.k_proj.weight").to(device=device, dtype=w_dtype)
                w_v = state.pop(p + "self_attn.v_proj.weight").to(device=device, dtype=w_dtype)
                ld["qkv_w"] = torch.cat([w_q, w_k, w_v], dim=0).contiguous()
                ld["q_norm_w"] = (state.pop(p + "self_attn.q_norm.weight").float() + 1.0).half().to(device).contiguous()
                ld["k_norm_w"] = (state.pop(p + "self_attn.k_norm.weight").float() + 1.0).half().to(device).contiguous()
                ld["o_w"] = state.pop(p + "self_attn.o_proj.weight").to(device=device, dtype=w_dtype).contiguous()
            if self.has_refiner and i >= 18:
                ld["refiner_key"] = state.pop(p + "refiner_key").to(device=device, dtype=torch.float16).contiguous()
                ld["refiner_value"] = state.pop(p + "refiner_value").to(device=device, dtype=torch.float16).contiguous()
                ld["refiner_scale"] = float(state.pop(p + "refiner_scale").item())
            self.layers.append(ld)

    @torch.inference_mode()
    def forward(self, hidden: torch.Tensor, audio_start: Optional[int] = None) -> torch.Tensor:
        """hidden: [S, H] -> returns [S, H] FP16."""
        if self.safe_bf16:
            return self._forward_bf16(hidden.to(torch.bfloat16))
        S, H = hidden.shape
        vlib = self.v620_lib
        stream = torch.cuda.current_stream().cuda_stream
        cos_s = self.cos_table[:S]
        sin_s = self.sin_table[:S]

        normed = torch.empty_like(hidden)
        y_gdn = torch.empty((S, 16, 128), dtype=torch.float16, device=self.device)
        y_normed = torch.empty_like(y_gdn)
        q_ref = torch.empty((S, 16, 128), dtype=torch.float16, device=self.device) if self.has_refiner else None
        q_t = torch.empty((self.num_q_heads, S, self.head_dim), dtype=torch.float16, device=self.device)
        k_t = torch.empty((self.num_kv_heads, S, self.head_dim), dtype=torch.float16, device=self.device)
        v_t = torch.empty((self.num_kv_heads, S, self.head_dim), dtype=torch.float16, device=self.device)
        gate_sig = torch.empty((S, self.num_q_heads * self.head_dim), dtype=torch.float16, device=self.device)

        for i, ld in enumerate(self.layers):
            vlib.launch_rmsnorm_fp16(hidden.data_ptr(), ld["in_ln"].data_ptr(), normed.data_ptr(), S, H, self.eps, stream)
            is_refiner = self.has_refiner and i >= 18

            if ld["type"] == "linear_attention":
                rev = self.bidirectional and (i % 2 == 1)
                proj = F.linear(normed, ld["in_all_w"])
                raw_qkv = proj[:, :6144].contiguous()
                raw_z = proj[:, 6144:8192].contiguous()
                raw_b = proj[:, 8192:8208].contiguous()
                raw_a = proj[:, 8208:8224].contiguous()
                ops.gdn_conv_delta_seq(
                    raw_qkv, raw_b, raw_a, ld["conv_w"], ld["A_log"], ld["dt_bias"], y_gdn,
                    q_refiner_out=(q_ref if is_refiner else None), rev=rev,
                )
                ops.gated_rmsnorm_batched(y_gdn, raw_z.view(S, 16, 128), ld["norm_w"], y_normed, self.eps)
                mixed = F.linear(y_normed.view(S, 2048), ld["out_w"])

                if is_refiner:
                    # Refiner cross-attention on audio rows: query [16, S_aud, 128], K/V [16, 16, 128]
                    aq = q_ref[audio_start:].transpose(0, 1).contiguous()  # [16, S_aud, 128]
                    rk = ld["refiner_key"].view(16, 16, 128).transpose(0, 1).contiguous()    # [16, 16, 128]
                    rv = ld["refiner_value"].view(16, 16, 128).transpose(0, 1).contiguous()  # [16, 16, 128]
                    upd = F.scaled_dot_product_attention(aq.unsqueeze(0), rk.unsqueeze(0), rv.unsqueeze(0))[0]
                    upd = upd.transpose(0, 1).reshape(-1, 2048)
                    mixed[audio_start:].add_(upd, alpha=ld["refiner_scale"])
            else:
                qkv = F.linear(normed, ld["qkv_w"])
                q_gate_cols = self.num_q_heads * 2 * self.head_dim
                kv_cols = self.num_kv_heads * self.head_dim
                q_gate = qkv[:, :q_gate_cols].contiguous()
                k_in = qkv[:, q_gate_cols : q_gate_cols + kv_cols].contiguous()
                v_in = qkv[:, q_gate_cols + kv_cols :].contiguous()
                ops.qwen35_batched_qkv_prep(
                    q_gate, k_in, v_in, ld["q_norm_w"], ld["k_norm_w"], cos_s, sin_s,
                    q_t, k_t, v_t, gate_sig,
                    num_q_heads=self.num_q_heads, num_kv_heads=self.num_kv_heads,
                    head_dim=self.head_dim, half_rot=self.rotary_dim // 2, eps=self.eps,
                )
                attn_out = ops.tiled_flash_attention_fp16(q_t, k_t, v_t, causal=(not self.bidirectional))
                attn_out.mul_(gate_sig)
                mixed = F.linear(attn_out, ld["o_w"])

                if is_refiner:
                    # Refiner cross-attention on audio rows: query [8, S_aud, 256], K/V [8, 16, 256]
                    aq = q_t[:, audio_start:, :].contiguous()
                    rk = ld["refiner_key"].view(16, 8, 256).transpose(0, 1).contiguous()
                    rv = ld["refiner_value"].view(16, 8, 256).transpose(0, 1).contiguous()
                    upd = F.scaled_dot_product_attention(aq.unsqueeze(0), rk.unsqueeze(0), rv.unsqueeze(0))[0]
                    upd = upd.transpose(0, 1).reshape(-1, 2048)
                    mixed[audio_start:].add_(upd, alpha=ld["refiner_scale"])

            hidden.add_(mixed)

            # MLP: merged gate_up GEMM + fused Wave32 SwiGLU + down_proj
            vlib.launch_rmsnorm_fp16(hidden.data_ptr(), ld["post_ln"].data_ptr(), normed.data_ptr(), S, H, self.eps, stream)
            gu_out = F.linear(normed, ld["gate_up_w"])
            mlp_mid = torch.empty((S, self.inter), dtype=torch.float16, device=self.device)
            vlib.launch_swiglu_batched_fp16(gu_out.data_ptr(), mlp_mid.data_ptr(), S, self.inter, stream)
            hidden.add_(F.linear(mlp_mid, ld["down_w"]))

        out = torch.empty_like(hidden)
        vlib.launch_rmsnorm_fp16(hidden.data_ptr(), self.final_norm_w.data_ptr(), out.data_ptr(), S, H, self.eps, stream)
        return out

    @torch.inference_mode()
    def _forward_bf16(self, hidden: torch.Tensor) -> torch.Tensor:
        """Overflow-safe BF16 path for the two 1024-dim text encoders (runs once per song)."""
        S, H = hidden.shape
        cos_s = self.cos_table[:S]
        sin_s = self.sin_table[:S]
        y_gdn = torch.empty((S, 16, 128), dtype=torch.float16, device=self.device)
        y_normed = torch.empty_like(y_gdn)
        q_t = torch.empty((self.num_q_heads, S, self.head_dim), dtype=torch.float16, device=self.device)
        k_t = torch.empty((self.num_kv_heads, S, self.head_dim), dtype=torch.float16, device=self.device)
        v_t = torch.empty((self.num_kv_heads, S, self.head_dim), dtype=torch.float16, device=self.device)
        gate_sig = torch.empty((S, self.num_q_heads * self.head_dim), dtype=torch.float16, device=self.device)

        for ld in self.layers:
            normed = F.rms_norm(hidden, (H,), ld["in_ln"], self.eps)
            if ld["type"] == "linear_attention":
                proj = F.linear(normed, ld["in_all_w"]).half()
                raw_qkv = proj[:, :6144].contiguous()
                raw_z = proj[:, 6144:8192].contiguous()
                raw_b = proj[:, 8192:8208].contiguous()
                raw_a = proj[:, 8208:8224].contiguous()
                ops.gdn_conv_delta_seq(
                    raw_qkv, raw_b, raw_a, ld["conv_w"], ld["A_log"], ld["dt_bias"], y_gdn, rev=False,
                )
                ops.gated_rmsnorm_batched(y_gdn, raw_z.view(S, 16, 128), ld["norm_w"], y_normed, self.eps)
                mixed = F.linear(y_normed.view(S, 2048).to(torch.bfloat16), ld["out_w"])
            else:
                qkv = F.linear(normed, ld["qkv_w"]).half()
                q_gate_cols = self.num_q_heads * 2 * self.head_dim
                kv_cols = self.num_kv_heads * self.head_dim
                ops.qwen35_batched_qkv_prep(
                    qkv[:, :q_gate_cols].contiguous(),
                    qkv[:, q_gate_cols : q_gate_cols + kv_cols].contiguous(),
                    qkv[:, q_gate_cols + kv_cols :].contiguous(),
                    ld["q_norm_w"], ld["k_norm_w"], cos_s, sin_s,
                    q_t, k_t, v_t, gate_sig,
                    num_q_heads=self.num_q_heads, num_kv_heads=self.num_kv_heads,
                    head_dim=self.head_dim, half_rot=self.rotary_dim // 2, eps=self.eps,
                )
                attn_out = ops.tiled_flash_attention_fp16(q_t, k_t, v_t, causal=True)
                attn_out.mul_(gate_sig)
                mixed = F.linear(attn_out.to(torch.bfloat16), ld["o_w"])
            hidden = hidden + mixed
            normed = F.rms_norm(hidden, (H,), ld["post_ln"], self.eps)
            gu = F.linear(normed, ld["gate_up_w"])
            g, u = gu.chunk(2, dim=-1)
            hidden = hidden + F.linear(F.silu(g) * u, ld["down_w"])
        return F.rms_norm(hidden, (H,), self.final_norm_w, self.eps).half()


class AceFlashDiT:
    """2B Bidirectional Hybrid DiT + Causal Text Encoders in native FP16."""

    def __init__(self, dit_dir: Path, device: torch.device):
        self.device = device
        cfg = json.loads((dit_dir / "config.json").read_text())
        self.shift = float(cfg["sampler"]["shift"])
        self.tokenizer = Tokenizer.from_file(str(dit_dir / "tokenizer" / "tokenizer.json"))
        self.text_cache = {"prompt": OrderedDict(), "lyric": OrderedDict()}

        with safe_open(str(dit_dir / "weights.safetensors"), framework="pt", device="cpu") as f:
            tensors = {k: f.get_tensor(k) for k in f.keys()}

        def take_prefix(pfx: str) -> dict:
            return {k[len(pfx):]: tensors.pop(k) for k in list(tensors) if k.startswith(pfx)}

        # Text encoders (embeddings stay on CPU; 24-layer overflow-safe BF16 towers on GPU)
        self.encoders = {}
        for name, pfx in (("prompt", "prompt_encoder"), ("lyric", "lyrics_encoder")):
            emb = tensors.pop(f"{pfx}.embed_tokens.weight").to(torch.bfloat16).contiguous()
            norm_w = tensors.pop(f"{pfx}.norm.weight")
            st = take_prefix(f"{pfx}.transformer.")
            tower = FastQwen35Tower(cfg["text_tower"], st, norm_w, device, bidirectional=False, safe_bf16=True)
            self.encoders[name] = (emb, tower)

        # DiT backbone
        norm_w = tensors.pop("model.final_norm.weight")
        st = take_prefix("model.transformer.")
        self.backbone = FastQwen35Tower(cfg["tower"], st, norm_w, device, bidirectional=True)

        tensors.pop("prompt_null_emb", None)
        tensors.pop("lyrics_null_emb", None)
        self.silence = tensors.pop("silence_latents")[0].to(device=device, dtype=torch.float32).contiguous()

        # Flow projections
        def get_fp16(k):
            return tensors.pop("model." + k).to(device=device, dtype=torch.float16).contiguous()

        self.target_proj_w, self.target_proj_b = get_fp16("target_proj.weight"), get_fp16("target_proj.bias")
        self.src_proj_w, self.src_proj_b = get_fp16("src_proj.weight"), get_fp16("src_proj.bias")
        self.proj_in_w = get_fp16("proj_in.weight")[:, :, 0].contiguous()
        self.proj_in_b = get_fp16("proj_in.bias")
        self.proj_out_w = get_fp16("proj_out.weight")[:, :, 0].T.contiguous()
        self.proj_out_b = get_fp16("proj_out.bias")
        self.prompt_proj_w, self.prompt_proj_b = get_fp16("prompt_proj.weight"), get_fp16("prompt_proj.bias")
        self.lyric_proj_w, self.lyric_proj_b = get_fp16("lyric_proj.weight"), get_fp16("lyric_proj.bias")
        self.flow_head_w, self.flow_head_b = get_fp16("flow_head.weight"), get_fp16("flow_head.bias")
        self.t_mlp0_w, self.t_mlp0_b = get_fp16("t_embed.mlp.0.weight"), get_fp16("t_embed.mlp.0.bias")
        self.t_mlp2_w, self.t_mlp2_b = get_fp16("t_embed.mlp.2.weight"), get_fp16("t_embed.mlp.2.bias")
        self.mask_embed = get_fp16("embeddings.mask_embed.weight")
        self.time_embed = get_fp16("embeddings.time_embed.weight")
        self.music_embed = get_fp16("embeddings.ace_music_token_embed.weight")
        self.music_proj_w = get_fp16("embeddings.ace_music_token_proj.weight")
        self.vocal_null = get_fp16("vocal_ref_encoder.null_token").view(1, -1).contiguous()
        self.t_freqs = torch.exp(-math.log(10000.0) * torch.arange(0, 128, dtype=torch.float32, device=device) / 128.0)

    def _encode_text(self, name: str, text: str, max_len: int) -> torch.Tensor:
        cache = self.text_cache[name]
        if text in cache:
            cache.move_to_end(text)
            return cache[text]
        emb, tower = self.encoders[name]
        ids = self.tokenizer.encode(text, add_special_tokens=False).ids[:max_len]
        if not ids:
            ids = [0]
        x = emb[ids].to(self.device, non_blocking=True)
        out = tower.forward(x)
        cache[text] = out
        if len(cache) > 8:
            cache.popitem(last=False)
        return out

    def _timestep_embed(self, t_val: float) -> torch.Tensor:
        args = t_val * self.t_freqs
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1).half()
        h = F.silu(F.linear(emb, self.t_mlp0_w, self.t_mlp0_b))
        return F.linear(h, self.t_mlp2_w, self.t_mlp2_b).unsqueeze(0)

    @torch.inference_mode()
    def denoise_window(
        self,
        music_tokens: list[int],
        prompt_text: str,
        lyric_text: str,
        reference: np.ndarray,
        *,
        seed: int,
        redo: int = 16,
        steps: int = 15,
        sampler: str = "ab3",
    ) -> np.ndarray:
        frames = len(music_tokens)
        prompt_h = F.linear(self._encode_text("prompt", prompt_text, 512), self.prompt_proj_w, self.prompt_proj_b)
        lyric_h = F.linear(self._encode_text("lyric", lyric_text, 2048), self.lyric_proj_w, self.lyric_proj_b)
        prefix_h = torch.cat([prompt_h, lyric_h, self.vocal_null], dim=0)  # [P+L+1, 2048]
        audio_start = prefix_h.shape[0] + 1  # +1 for timestep token

        source = self.silence.repeat(math.ceil(frames / len(self.silence)), 1)[:frames]
        codes = torch.tensor(music_tokens, dtype=torch.long, device=self.device)
        pos = torch.arange(frames, device=self.device)
        marks = torch.where(pos % 5 == 0, (pos // 5 + 1).clamp_max(self.time_embed.shape[0] - 1), 0)

        # Precompute time-invariant audio embeddings ONCE per window (saves 16x redundant work!)
        src_emb = F.linear(source.half(), self.src_proj_w, self.src_proj_b)
        mask_emb = self.mask_embed[torch.ones(frames, dtype=torch.long, device=self.device)]
        time_emb = self.time_embed[marks]
        music_h = F.linear(self.music_embed[codes], self.music_proj_w)
        # Split proj_in_w [2048, 8192] into [target(2048) | static(6144)]!
        w_in_target = self.proj_in_w[:, :2048].contiguous()
        w_in_static = self.proj_in_w[:, 2048:].contiguous()
        static_audio = F.linear(torch.cat([src_emb, mask_emb, time_emb], dim=-1), w_in_static, self.proj_in_b) + music_h

        ref_t = torch.as_tensor(reference, dtype=torch.float32, device=self.device)
        locked = len(reference) - redo
        gen = torch.Generator(device="cpu").manual_seed(seed)
        noise = torch.randn((WINDOW_FRAMES, 128), generator=gen, dtype=torch.float32)[:frames].to(self.device)

        def predict(x0, eps, raw_t: float) -> torch.Tensor:
            state = (1.0 - raw_t) * x0 + raw_t * eps
            if locked > 0:
                state[:locked] = (1.0 - raw_t) * ref_t[:locked] + raw_t * noise[:locked]
            target_emb = F.linear(state.half(), self.target_proj_w, self.target_proj_b)
            audio_h = F.linear(target_emb, w_in_target) + static_audio
            time_h = self._timestep_embed(raw_t)
            packed = torch.cat([prefix_h, time_h, audio_h], dim=0).contiguous()
            hidden = self.backbone.forward(packed, audio_start=audio_start)
            audio_out = hidden[audio_start:]
            depatched = F.linear(audio_out, self.proj_out_w, self.proj_out_b)
            return F.linear(depatched, self.flow_head_w, self.flow_head_b).float()

        nfe = steps + int(sampler == "ab3")
        u = torch.linspace(1.0, 0.0, (nfe if sampler == "euler" else nfe - 1) + 1)
        times = (self.shift * u / (1.0 + (self.shift - 1.0) * u)).tolist()

        x0 = torch.zeros_like(noise)
        eps = noise
        if sampler == "euler":
            for i in range(len(times) - 1):
                t = times[i]
                v = predict(x0, eps, t)
                st = (1.0 - t) * x0 + t * eps
                x0 = st - t * v
                eps = st + (1.0 - t) * v
        else:
            history: list[tuple[float, torch.Tensor]] = []
            for i in range(len(times) - 1):
                t = times[i]
                dt = t - times[i + 1]
                st = (1.0 - t) * x0 + t * eps
                v = predict(x0, eps, t)
                history = [(t, v), *history[:2]]
                if i == 0:
                    half_x0 = st - t * v
                    half_eps = st + (1.0 - t) * v
                    inc = predict(half_x0, half_eps, t - dt / 2.0)
                else:
                    nodes = [n for n, _ in history]
                    mid, half = (t + (t - dt)) / 2.0, dt / 2.0
                    pts = (mid - half / math.sqrt(3.0), mid + half / math.sqrt(3.0))
                    weights = []
                    for j in range(len(nodes)):
                        s_val = 0.0
                        for x_pt in pts:
                            b = 1.0
                            for o, nd in enumerate(nodes):
                                if o != j:
                                    b *= (x_pt - nd) / (nodes[j] - nd)
                            s_val += b
                        weights.append(s_val / 2.0)
                    inc = sum(w * val for w, (_, val) in zip(weights, history))
                x0 = st - t * inc
                eps = st + (1.0 - t) * inc

        if locked > 0:
            x0[:locked] = ref_t[:locked]
        if redo > 0 and len(reference) > locked:
            blend = torch.linspace(0.0, 1.0, redo, device=self.device)[:, None]
            x0[locked : len(reference)] = torch.lerp(ref_t[locked:], x0[locked : len(reference)], blend)
        return x0.cpu().numpy()


# ===========================================================================
# 3. EAR-VAE2 Spectral Audio Decoder (FP16 + Fused Wave32 SnakeBeta Kernels)
# ===========================================================================
class _FusedSnake1d(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.register_buffer("alpha", torch.empty(c))
        self.register_buffer("inverse_beta", torch.empty(c))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ops.snake_beta_1d_fp16(x.contiguous(), self.alpha, self.inverse_beta)


class _FusedSnake2d(nn.Module):
    def __init__(self, f_bins: int):
        super().__init__()
        self.register_buffer("alpha", torch.empty(f_bins))
        self.register_buffer("inverse_beta", torch.empty(f_bins))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ops.snake_beta_2d_fp16(x.contiguous(), self.alpha, self.inverse_beta)


class _DecoderBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: tuple[int, int], f_bins: int):
        super().__init__()
        self.act = _FusedSnake2d(f_bins)
        self.conv1 = nn.Conv2d(in_c, out_c, kernel_size=3, padding=1)
        st_t, st_f = stride
        kt, pt = max(3, 2 * st_t), (max(3, 2 * st_t) - st_t) // 2
        kf, pf = max(3, 2 * st_f), (max(3, 2 * st_f) - st_f) // 2
        self.transposed_conv = nn.ConvTranspose2d(out_c, out_c, kernel_size=(kt, kf), padding=(pt, pf), stride=stride)
        self.has_shortcut = (in_c != out_c) or (st_t != 1) or (st_f != 1)
        self.stride = stride
        if self.has_shortcut:
            self.projection = nn.Conv2d(in_c, out_c, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sc = self.projection(x) if self.has_shortcut else x
        if self.stride != (1, 1):
            sc = F.interpolate(sc, scale_factor=self.stride, mode="nearest")
        x = self.conv1(self.act(x))
        x = self.transposed_conv(self.act(x))
        if x.shape[2] != sc.shape[2] or x.shape[3] != sc.shape[3]:
            s_t = (x.shape[2] - sc.shape[2]) // 2
            s_f = (x.shape[3] - sc.shape[3]) // 2
            x = x[:, :, s_t : s_t + sc.shape[2], s_f : s_f + sc.shape[3]]
        return x + sc


class _Bottleneck1D(nn.Module):
    def __init__(self, in_c: int, out_c: int):
        super().__init__()
        mid = max(in_c, out_c)
        self.act = _FusedSnake1d(in_c)
        self.conv1 = nn.Conv1d(in_c, mid, kernel_size=1)
        self.act2 = _FusedSnake1d(mid)
        self.conv2 = nn.Conv1d(mid, out_c, kernel_size=1)
        self.shortcut = nn.Conv1d(in_c, out_c, kernel_size=1) if in_c != out_c else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv2(self.act2(self.conv1(self.act(x)))) + self.shortcut(x)


class _SpecDecoder(nn.Module):
    def __init__(self, C0: int = 128, D: int = 128, n_fft: int = 4096):
        super().__init__()
        self.C0 = C0
        rb = n_fft // 2
        self.bottleneck_block = _Bottleneck1D(D, 64 * C0)
        self.pre_split_block = _DecoderBlock(8 * C0, 16 * C0, (1, 1), rb // 256)
        specs = [(8, 8, (2, 2), 256), (8, 4, (2, 2), 128), (4, 4, (1, 2), 64),
                 (4, 4, (1, 2), 32), (4, 2, (1, 4), 16), (2, 2, (1, 2), 4), (2, 1, (1, 2), 2)]
        self.decoder_stream = nn.ModuleList([_DecoderBlock(im * C0, om * C0, st, rb // fd) for im, om, st, fd in specs])
        self.output_conv = nn.Conv2d(C0, 2, kernel_size=(7, 7), padding=3)

    def forward(self, emb: torch.Tensor):
        z = self.bottleneck_block(emb)
        B, _, T = z.shape
        z = z.reshape(B, 8 * self.C0, 8, T).permute(0, 1, 3, 2).contiguous()
        z = self.pre_split_block(z)
        zl, zr = torch.chunk(z, 2, dim=1)
        for blk in self.decoder_stream:
            zl = blk(zl)
        zl = self.output_conv(zl)
        for blk in self.decoder_stream:
            zr = blk(zr)
        zr = self.output_conv(zr)
        return zl, zr


class AceFlashAudioDecoder:
    def __init__(self, dec_dir: Path, device: torch.device):
        self.device = device
        cfg = json.loads((dec_dir / "config.json").read_text())
        self.chunk = int(cfg.get("chunk_frames", 128))
        self.overlap = int(cfg.get("chunk_overlap", 32))
        self.spl = int(cfg.get("samples_per_latent", 1920))
        self.fft_size = int(cfg.get("fft_size", 4096))
        self.hop_size = int(cfg.get("hop_size", 480))

        self.model = _SpecDecoder(C0=int(cfg["width"]), D=int(cfg["latent_channels"]), n_fft=self.fft_size)
        with safe_open(str(dec_dir / "weights.safetensors"), framework="pt", device="cpu") as f:
            state = {k: f.get_tensor(k) for k in f.keys()}
        for name, mod in self.model.named_modules():
            if isinstance(mod, (nn.Conv1d, nn.Conv2d, nn.ConvTranspose2d)):
                key = name + ".weight"
                v = state[key]
                if v.ndim == 2:
                    v = v.reshape(mod.weight.shape)
                elif isinstance(mod, nn.ConvTranspose2d):
                    v = v.permute(3, 0, 1, 2)
                else:
                    v = v.permute(0, 3, 1, 2)
                state[key] = v.contiguous()
        self.model.load_state_dict(state, assign=True)
        self.model.eval().requires_grad_(False).half().to(device)
        self.window = torch.hann_window(self.fft_size, device=device, dtype=torch.float32)

    @torch.inference_mode()
    def decode(self, latent_np: np.ndarray, *, start_sample: int = 0) -> np.ndarray:
        latent = torch.as_tensor(latent_np, device=self.device, dtype=torch.float32)
        total = len(latent)
        if start_sample >= total * self.spl:
            return np.zeros((0, 2), dtype=np.float32)
        last = max(0, total - self.chunk)
        starts = list(range(0, last, self.chunk - self.overlap)) + [last]
        pieces = []
        pos = max(0, int(start_sample))
        # Disable MIOpen for 1D conv safety on gfx1030; Conv2d uses fast GEMM/MIOpen
        for start in starts:
            end = min(total, start + self.chunk)
            stable_end = end if start == last else end - self.overlap // 2
            if stable_end * self.spl <= pos:
                continue
            sub = latent[start:end]
            feats = sub.T.unsqueeze(0).half().contiguous()
            with torch.backends.cudnn.flags(enabled=False):
                left, right = self.model(feats)
            orig_len = len(sub) * self.spl
            wavs = []
            for ch in (left, right):
                ch_f = ch.float()
                spec = torch.complex(ch_f[:, 0], ch_f[:, 1]).transpose(1, 2)
                spec = F.pad(spec, (0, 0, 0, 1))
                w = torch.istft(
                    spec, n_fft=self.fft_size, hop_length=self.hop_size, win_length=self.fft_size,
                    window=self.window, center=True, length=orig_len + self.hop_size // 2, onesided=True,
                )[0, :orig_len]
                wavs.append(w)
            audio = torch.stack(wavs, dim=1)
            pieces.append(audio[pos - start * self.spl : (stable_end - start) * self.spl].cpu().numpy())
            pos = stable_end * self.spl
        return np.concatenate(pieces, axis=0) if pieces else np.zeros((0, 2), dtype=np.float32)


# ===========================================================================
# 4. Unified ACE-Music-V1-Flash Engine (matches YuE2V620Engine.generate_song!)
# ===========================================================================
class AceFlashV620Engine:
    def __init__(self, model_dir: str | Path = "/home/claym/YUE2/ACE-Music-V1-Flash"):
        t0 = time.perf_counter()
        self.model_dir = Path(model_dir)
        self.device = torch.device("cuda")
        self.has_inst_lora = True  # ACE-Music-V1-Flash supports instrumental natively!
        print(f"[ace-flash] Loading ACE-Music-V1-Flash from {self.model_dir}...", flush=True)
        self.lm = AceFlashLM(self.model_dir / "lm", self.device)
        self.dit = AceFlashDiT(self.model_dir / "dit", self.device)
        self.decoder = AceFlashAudioDecoder(self.model_dir / "decoder", self.device)
        self.load_seconds = time.perf_counter() - t0
        vram_gb = torch.cuda.memory_allocated() / 1e9
        print(f"[ace-flash] Ready in {self.load_seconds:.2f}s (VRAM: {vram_gb:.2f} GB)", flush=True)

    @torch.inference_mode()
    def generate_song(
        self,
        *,
        style: str,
        lyrics: str = "",
        cot: str = "full",
        seed: int = 42,
        abc: Optional[str] = None,
        max_semantic_tokens: int = 3000,
        ode_steps: int = 15,
        ode_method: str = "ab3",
        output_path: Optional[str | Path] = None,
        on_stage: Optional[Callable[[str, int, str], None]] = None,
        on_audio_chunk: Optional[Callable[[int, np.ndarray, float, bool], None]] = None,
        instrumental: bool = False,
        **kwargs,
    ) -> dict:
        t_e2e = time.perf_counter()
        use_abc = (cot != "off")
        eff_lyrics = "[Instrumental]" if instrumental else lyrics
        user_prompt = prepare_user_prompt(style, eff_lyrics)
        chat = build_chat_prompt(user_prompt + f"\n\n# Reference\nnone\nuse_abc: {str(use_abc).lower()}")
        chat_ids = self.lm.tokenizer.encode(chat, add_special_tokens=False).ids

        # Stage 1: Plan (<think>...</think>)
        if on_stage:
            on_stage("plan", 8, "Planning arrangement (ACE Flash LM)...")
        plan_ids, plan_s = self.lm.sample_stage(
            chat_ids, stage="plan", max_tokens=512, seed=seed, stop_strings=["</think>"],
        )
        plan_text = self.lm.tokenizer.decode(plan_ids, skip_special_tokens=False)
        if "</think>" in plan_text:
            plan_text = plan_text.split("</think>", 1)[0] + "</think>"
        else:
            plan_text = plan_text + "\n</think>"
        meta = parse_cot_metadata(plan_text)
        planned_dur = float(meta.get("duration") or (max_semantic_tokens / FRAME_RATE))
        max_dur = max_semantic_tokens / FRAME_RATE
        duration = max(15.0, min(planned_dur, max_dur))
        music_limit = int(round(duration * FRAME_RATE))

        # Stage 2: Optional ABC score
        abc_s = 0.0
        abc_text = ""
        if abc and abc.strip():
            abc_text = abc.strip()
            music_prefix_str = chat + plan_text + "\n<abc>\n" + abc_text + "\n</abc>\n\n"
        elif use_abc:
            if on_stage:
                on_stage("abc", 18, "Composing ABC score...")
            abc_prefix_ids = self.lm.tokenizer.encode(chat + plan_text + "\n<abc>\n", add_special_tokens=False).ids
            abc_ids, abc_s = self.lm.sample_stage(
                abc_prefix_ids, stage="abc", max_tokens=4096, seed=seed, stop_strings=["</abc>"],
                on_progress=(lambda n, s: on_stage("abc", min(32, 18 + int(14 * n / 1500)), f"ABC score: {n} tok ({n/max(s,0.01):.0f} tok/s)")) if on_stage else None,
            )
            abc_raw = self.lm.tokenizer.decode(abc_ids, skip_special_tokens=False)
            if "</abc>" in abc_raw:
                abc_raw = abc_raw.split("</abc>", 1)[0]
            abc_text = abc_raw.strip()
            music_prefix_str = chat + plan_text + "\n<abc>\n" + abc_text + "\n</abc>\n\n"
        else:
            music_prefix_str = chat + plan_text + "\n\n"

        # Stage 3 + 4 + 5: Music tokens with optional interleaved streaming DiT + EAR-VAE2!
        if on_stage:
            on_stage("semantic", 34, "Generating music tokens (Wave32 W4A16)...")
        music_prefix_ids = self.lm.tokenizer.encode(music_prefix_str, add_special_tokens=False).ids
        caption_for_dit = meta.get("caption") or style
        prompt_text, lyric_text = format_dit_condition(caption_for_dit, eff_lyrics, duration, meta)
        sampler = "euler" if ode_method == "euler" else "ab3"

        full_latent = np.empty((0, 128), dtype=np.float32)
        emitted_chunks: list[np.ndarray] = []
        pending_pcm = np.empty((0, 2), dtype=np.float32)
        committed_samples = 0
        win_idx = 0
        dit_s = 0.0
        vae_s = 0.0
        stream_redo = 16
        stream_tail_frames = 16

        def _render_and_stream_window(all_tokens: list[int], *, final: bool):
            nonlocal full_latent, pending_pcm, committed_samples, win_idx, dit_s, vae_s
            avail = len(all_tokens)
            prev = len(full_latent)
            if avail <= prev:
                if final and len(pending_pcm) > 0:
                    tail = pending_pcm[:-CODEC_TAIL] if len(pending_pcm) > CODEC_TAIL else pending_pcm
                    if len(tail) > 0:
                        emitted_chunks.append(tail)
                        committed_samples += len(tail)
                        if on_audio_chunk is not None:
                            on_audio_chunk(len(emitted_chunks) - 1, tail, committed_samples / SAMPLE_RATE, True)
                    pending_pcm = np.empty((0, 2), dtype=np.float32)
                return

            overlap = min(prev, CONTEXT_FRAMES)
            start = prev - overlap
            if final:
                end = avail
            else:
                end = CONTEXT_FRAMES if prev == 0 else min(avail, prev + HOP_FRAMES)
            redo = min(overlap, stream_redo) if overlap > 0 else 0
            ref = full_latent[start : start + overlap].copy() if overlap > 0 else np.empty((0, 128), dtype=np.float32)

            if on_stage:
                pct = min(92, 34 + int(56 * end / max(music_limit, end)))
                on_stage("nar", pct, f"Streaming window {win_idx + 1}: {end / FRAME_RATE:.1f}s audio...")

            t0 = time.perf_counter()
            lat = self.dit.denoise_window(
                all_tokens[start:end], prompt_text, lyric_text, ref,
                seed=seed + win_idx, redo=redo, steps=ode_steps, sampler=sampler,
            )
            dit_s += time.perf_counter() - t0
            full_latent = np.concatenate([full_latent[:start], lat], axis=0)
            win_idx += 1

            # Decode only from committed_samples onward!
            local_start = max(0, committed_samples - start * SAMPLES_PER_FRAME)
            t1 = time.perf_counter()
            win_pcm = self.decoder.decode(lat, start_sample=local_start)
            vae_s += time.perf_counter() - t1

            if final and len(win_pcm) > CODEC_TAIL:
                win_pcm = win_pcm[:-CODEC_TAIL]

            # Crossfade pending tail with the start of the new window for click-free seams
            cont = win_pcm.astype(np.float32, copy=True)
            fade = min(len(pending_pcm), len(cont))
            if fade > 0:
                w = np.linspace(0.0, 1.0, fade, dtype=np.float32)[:, None]
                cont[:fade] = (1.0 - w) * pending_pcm[:fade] + w * cont[:fade]

            if final:
                emit_pcm = cont
                pending_pcm = np.empty((0, 2), dtype=np.float32)
            else:
                stable_end_samples = max(0, (end - stream_tail_frames) * SAMPLES_PER_FRAME)
                emit_count = max(0, min(len(cont), stable_end_samples - committed_samples))
                emit_pcm = cont[:emit_count]
                pending_pcm = cont[emit_count:]

            if len(emit_pcm) > 0:
                emitted_chunks.append(emit_pcm)
                committed_samples += len(emit_pcm)
                if on_audio_chunk is not None:
                    on_audio_chunk(len(emitted_chunks) - 1, emit_pcm, committed_samples / SAMPLE_RATE, final)

        def _on_music_token(raw_ids: list[int]):
            if on_audio_chunk is None:
                return
            toks = [
                tid - self.lm.first_music_id
                for tid in raw_ids
                if self.lm.first_music_id <= tid <= self.lm.last_music_id
            ]
            prev = len(full_latent)
            next_target = CONTEXT_FRAMES if prev == 0 else (prev + HOP_FRAMES)
            if len(toks) >= next_target and len(toks) < music_limit:
                _render_and_stream_window(toks, final=False)

        music_ids, sem_wall_s = self.lm.sample_stage(
            music_prefix_ids, stage="music", max_tokens=music_limit, seed=seed + 1,
            on_progress=(lambda n, s: on_stage("semantic", min(88, 34 + int(50 * n / max(music_limit, 1))), f"Music tokens: {n}/{music_limit} ({n/max(s - dit_s - vae_s, 0.01):.0f} tok/s)")) if on_stage else None,
            on_token=_on_music_token if on_audio_chunk is not None else None,
        )
        music_tokens = [
            tid - self.lm.first_music_id
            for tid in music_ids
            if self.lm.first_music_id <= tid <= self.lm.last_music_id
        ]
        if not music_tokens:
            raise RuntimeError("ACE-Music-V1-Flash LM produced no music tokens")
        sem_s = max(0.01, sem_wall_s - dit_s - vae_s)
        sem_tps = len(music_tokens) / sem_s

        if on_audio_chunk is not None:
            # Flush remaining streaming tail windows
            while len(full_latent) < len(music_tokens):
                prev = len(full_latent)
                is_last = (len(music_tokens) - prev) <= HOP_FRAMES
                _render_and_stream_window(music_tokens, final=is_last)
            if len(pending_pcm) > 0:
                _render_and_stream_window(music_tokens, final=True)
            pcm = np.concatenate(emitted_chunks, axis=0) if emitted_chunks else np.zeros((0, 2), dtype=np.float32)
        else:
            # Non-streaming batch path
            if on_stage:
                on_stage("nar", 70, f"Rendering audio latents ({len(music_tokens)/FRAME_RATE:.1f}s)...")
            t_dit0 = time.perf_counter()
            total_frames = len(music_tokens)
            while len(full_latent) < total_frames:
                prev = len(full_latent)
                overlap = min(prev, CONTEXT_FRAMES)
                start = prev - overlap
                end = min(total_frames, prev + HOP_FRAMES) if prev > 0 else min(total_frames, WINDOW_FRAMES)
                redo = min(overlap, 16) if overlap > 0 else 0
                ref = full_latent[start : start + overlap].copy() if overlap > 0 else np.empty((0, 128), dtype=np.float32)
                lat = self.dit.denoise_window(
                    music_tokens[start:end], prompt_text, lyric_text, ref,
                    seed=seed + win_idx, redo=redo, steps=ode_steps, sampler=sampler,
                )
                full_latent = np.concatenate([full_latent[:start], lat], axis=0)
                win_idx += 1
                if on_stage:
                    pct = 70 + int(22 * len(full_latent) / total_frames)
                    on_stage("nar", min(92, pct), f"DiT window {win_idx}: {len(full_latent)}/{total_frames} frames")
            dit_s = time.perf_counter() - t_dit0

            if on_stage:
                on_stage("vae", 94, "Decoding 48 kHz stereo audio...")
            t_vae0 = time.perf_counter()
            pcm = self.decoder.decode(full_latent)
            if len(pcm) > CODEC_TAIL:
                pcm = pcm[:-CODEC_TAIL]
            vae_s = time.perf_counter() - t_vae0

        if output_path is not None:
            out_p = Path(output_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            pcm_clean = np.ascontiguousarray(np.clip(np.nan_to_num(pcm, nan=0.0, posinf=1.0, neginf=-1.0), -1.0, 1.0), dtype=np.float32)
            sf.write(str(out_p), pcm_clean, SAMPLE_RATE, subtype="PCM_16")

        e2e_s = time.perf_counter() - t_e2e
        audio_s = len(pcm) / SAMPLE_RATE
        return {
            "audio_seconds": audio_s,
            "abc": abc_text,
            "inst_lora_used": bool(instrumental),
            "model": "ace-flash",
            "metadata": meta,
            "timing": {
                "e2e_seconds": e2e_s,
                "plan": {"seconds": plan_s, "tokens": len(plan_ids)},
                "abc": {"seconds": abc_s},
                "semantic": {"seconds": sem_s, "tokens": len(music_tokens), "decode_tps": sem_tps},
                "nar": {"seconds": dit_s, "windows": win_idx},
                "vae": {"seconds": vae_s},
            },
        }
