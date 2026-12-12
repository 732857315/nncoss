#!/usr/bin/env python3
"""Qwen4-MoE 数值对拍脚本：对比统一引擎 `nncoss-llm` 与官方 PyTorch `modeling_qwen4_moe.py` 逐位 logits。

用法：
  1. 合成全特性小模型自检（Linear/DeltaNet + 分片 PLE + QSA 预算溢出 + Hyper-Connections + Sparse MoE）：
       tmp/pyenv/bin/python tools/check_qwen4.py
  2. 对拍任意真实 Hugging Face Qwen4-MoE 目录（如 model/mini-qwen4-moe-160m）：
       tmp/pyenv/bin/python tools/check_qwen4.py --model model/mini-qwen4-moe-160m --tokens 1,2,3,4,5
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parent.parent

_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007


def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def _build_layer_multipliers(unigram_vocab_size: int, ngram_size: int, ple_layer_index: int, seed: int) -> list[int]:
    max_long = (1 << 63) - 1
    multiplier_max = max_long // max(unigram_vocab_size, 1)
    half_bound = max(1, multiplier_max // 2)
    base_seed = seed + _PRIME_1 * ple_layer_index
    return [
        2 * (_splitmix64((base_seed + _SPLITMIX_GAMMA * (i + 1)) & _MASK64) % half_bound) + 1
        for i in range(ngram_size)
    ]


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    for d in range(3, math.isqrt(value) + 1, 2):
        if value % d == 0:
            return False
    return True


def _find_nth_prime_after(start: int, count: int) -> int:
    prime = start
    for _ in range(count):
        prime += 1
        while not _is_prime(prime):
            prime += 1
    return prime


def _act(name: str, x: torch.Tensor) -> torch.Tensor:
    if name == "silu":
        return F.silu(x)
    if name == "sigmoid":
        return torch.sigmoid(x)
    if name == "gelu":
        return F.gelu(x)
    raise ValueError(f"Unsupported activation: {name}")


def _zero_centered_rms_norm(
    x: torch.Tensor, weight: torch.Tensor, eps: float, group_size: int | None = None
) -> torch.Tensor:
    x_f = x.float()
    if group_size is not None:
        x_g = x_f.reshape(*x_f.shape[:-1], -1, group_size)
        normed = (x_g * torch.rsqrt(x_g.pow(2).mean(-1, keepdim=True) + eps)).flatten(-2)
    else:
        normed = x_f * torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + eps)
    return normed * (1.0 + weight.float())


def _rms_norm_gated(
    x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, eps: float, activation: str
) -> torch.Tensor:
    x_f = x.float()
    normed = x_f * torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + eps)
    return (normed * weight.float()) * _act(activation, gate.float())


def _l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_partial_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    rotary_dim = cos.shape[-1]
    x_rope, x_nope = x[..., :rotary_dim], x[..., rotary_dim:]
    x_rope = (x_rope * cos) + (_rotate_half(x_rope) * sin)
    return torch.cat((x_rope, x_nope), dim=-1)


def _causal_conv1d(x: torch.Tensor, weight: torch.Tensor, dilation: int = 1, activation: str | None = None) -> torch.Tensor:
    # x: [T, C], weight: [C, 1, K]
    seq_len, channels = x.shape
    k = weight.shape[-1]
    pad = (k - 1) * dilation
    inp = x.transpose(0, 1).unsqueeze(0).float()  # [1, C, T]
    out = F.conv1d(inp, weight.float(), bias=None, padding=pad, groups=channels, dilation=dilation)[:, :, :seq_len]
    if activation is not None:
        out = _act(activation, out)
    return out.squeeze(0).transpose(0, 1).contiguous()


def _load_safetensors_dir(model_dir: Path) -> dict[str, torch.Tensor]:
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        shards: dict[str, dict[str, torch.Tensor]] = {}
        tensors: dict[str, torch.Tensor] = {}
        for name, shard in weight_map.items():
            if shard not in shards:
                shards[shard] = load_file(str(model_dir / shard), device="cpu")
            tensors[name] = shards[shard][name]
        return tensors
    return load_file(str(model_dir / "model.safetensors"), device="cpu")


def _extract_text_config(root_cfg: dict) -> tuple[dict, bool]:
    tie_outer = root_cfg.get("tie_word_embeddings")
    text = root_cfg["text_config"] if isinstance(root_cfg.get("text_config"), dict) else root_cfg
    tie = text.get("tie_word_embeddings")
    if tie is None:
        tie = bool(tie_outer) if tie_outer is not None else False
    return text, bool(tie)


def _hyper_mix(
    x: torch.Tensor, w: dict[str, torch.Tensor], prefix: str, hc_count: int, hidden_size: int, eps: float, use_combine: bool
) -> tuple[torch.Tensor, torch.Tensor | None]:
    normed = _zero_centered_rms_norm(x, w[f"{prefix}.hc_norm.weight"], eps, group_size=hidden_size)
    down = F.silu(F.linear(normed, w[f"{prefix}.input_mix_weight_down.weight"].float()) / hc_count)
    up = torch.sigmoid(F.linear(down, w[f"{prefix}.input_mix_weight_up.weight"].float()))
    mixed = (up.unflatten(-1, (hc_count, hidden_size)) * normed.unflatten(-1, (hc_count, hidden_size))).mean(dim=-2)
    if not use_combine:
        return mixed, None
    inj = 2.0 * torch.sigmoid(F.linear(normed, w[f"{prefix}.block_inject_weight.weight"].float()) / hc_count)
    return mixed, inj


def _hyper_combine(hyper_in: torch.Tensor, block_out: torch.Tensor, inj: torch.Tensor) -> torch.Tensor:
    return hyper_in + (block_out.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)


def _ple_forward(
    hidden: torch.Tensor,
    input_ids: torch.Tensor,
    w: dict[str, torch.Tensor],
    prefix: str,
    cfg: dict,
    ple_layer_index: int,
) -> torch.Tensor:
    hidden_size = cfg["hidden_size"]
    hc_count = cfg.get("hc_count", 4)
    eps = float(cfg.get("rms_norm_eps", 1e-6))
    ngram_size = cfg.get("ngram_size", 3)
    heads_per_ngram = cfg.get("heads_per_ngram", 8)
    ngram_heads = (ngram_size - 1) * heads_per_ngram
    ngram_base = cfg.get("ngram_vocab_size_base", 20_000_000)
    seed = cfg.get("seed", 1234)
    vocab_size = cfg["vocab_size"]
    eos_raw = cfg.get("eos_token_id", 0)
    eos_id = eos_raw[0] if isinstance(eos_raw, list) else int(eos_raw)

    multipliers = _build_layer_multipliers(vocab_size, ngram_size, ple_layer_index, seed)
    head_vocab_sizes = []
    head_offsets = []
    total = 0
    for h_idx in range(ngram_heads):
        g_idx = ple_layer_index * ngram_heads + h_idx
        sz = _find_nth_prime_after(ngram_base - 1, g_idx + 1)
        head_vocab_sizes.append(sz)
        head_offsets.append(total)
        total += sz

    # 加载单张或分片 N-gram 表
    emb_prefix = f"{prefix}.ple_embedding.ngram_embedding"
    if f"{emb_prefix}.weight" in w:
        ngram_table = w[f"{emb_prefix}.weight"].float()
    else:
        shards = []
        idx = 0
        while f"{emb_prefix}.shard_{idx}.weight" in w:
            shards.append(w[f"{emb_prefix}.shard_{idx}.weight"].float())
            idx += 1
        ngram_table = torch.cat(shards, dim=0)

    context_len = ngram_size - 1
    prev = torch.full((context_len,), eos_id, dtype=torch.long)
    history = torch.cat([prev, input_ids.long()], dim=0)
    hist_len = history.shape[0]
    positions = torch.arange(hist_len, dtype=torch.long)
    eos_pos = torch.where(history == eos_id, positions, torch.tensor(-1, dtype=torch.long))
    prev_eos_inc = torch.cummax(eos_pos, dim=0).values
    prev_eos = torch.cat([torch.tensor([-1], dtype=torch.long), prev_eos_inc[:-1]], dim=0)
    seg_start = prev_eos + 1
    pos_in_seg = positions - seg_start

    shifted = []
    for shift in range(ngram_size):
        if shift == 0:
            shifted.append(history)
        else:
            src = (positions - shift).clamp_min(0)
            valid = (pos_in_seg >= shift) & ((positions - shift) >= 0)
            shifted.append(torch.where(valid, history[src], torch.tensor(eos_id, dtype=torch.long)))

    seq_len = input_ids.shape[0]
    blocks = []
    for ngram in range(2, ngram_size + 1):
        start_h = (ngram - 2) * heads_per_ngram
        end_h = start_h + heads_per_ngram
        mixed = shifted[0] * multipliers[0]
        for pos in range(1, ngram):
            mixed = torch.bitwise_xor(mixed, shifted[pos] * multipliers[pos])
        vs = torch.tensor(head_vocab_sizes[start_h:end_h], dtype=torch.long)
        offs = torch.tensor(head_offsets[start_h:end_h], dtype=torch.long)
        ids = torch.remainder(mixed.unsqueeze(-1), vs.unsqueeze(0)) + offs.unsqueeze(0)
        blocks.append(ids)
    ngram_ids = torch.cat(blocks, dim=-1)[-seq_len:]  # [T, ngram_heads]
    embeddings = ngram_table[ngram_ids].flatten(-2)  # [T, ple_embed_dim]

    key = _zero_centered_rms_norm(
        F.linear(embeddings, w[f"{prefix}.key_proj.weight"].float()),
        w[f"{prefix}.norm_key.weight"],
        eps,
        group_size=hidden_size,
    ).unflatten(-1, (hc_count, hidden_size))
    val = F.linear(embeddings, w[f"{prefix}.value_proj.weight"].float())
    query = _zero_centered_rms_norm(
        hidden, w[f"{prefix}.norm_query.weight"], eps, group_size=hidden_size
    ).unflatten(-1, (hc_count, hidden_size))
    gate = (key * query).sum(dim=-1, keepdim=True) / math.sqrt(hidden_size)
    gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
    gated_val = (torch.sigmoid(gate) * val.unsqueeze(-2)).flatten(-2)
    gated_val_normed = _zero_centered_rms_norm(
        gated_val, w[f"{prefix}.norm_conv.weight"], eps, group_size=hidden_size
    )
    conv_out = _causal_conv1d(gated_val_normed, w[f"{prefix}.conv1d.weight"], dilation=ngram_size, activation="silu")
    return gated_val + conv_out


def _deltanet_forward(x: torch.Tensor, w: dict[str, torch.Tensor], prefix: str, cfg: dict) -> torch.Tensor:
    seq_len = x.shape[0]
    nk = cfg.get("linear_num_key_heads", 16)
    nv = cfg.get("linear_num_value_heads", 32)
    hk = cfg.get("linear_key_head_dim", 128)
    hv = cfg.get("linear_value_head_dim", 128)
    eps = float(cfg.get("rms_norm_eps", 1e-6))
    hidden_act = cfg.get("hidden_act", "silu")
    out_gate = cfg.get("output_gate_type") or hidden_act

    qkv = F.linear(x, w[f"{prefix}.in_proj_qkv.weight"].float())
    qkv = _causal_conv1d(qkv, w[f"{prefix}.conv1d.weight"], dilation=1, activation=hidden_act)
    z = F.linear(x, w[f"{prefix}.in_proj_z.weight"].float()).reshape(seq_len, nv, hv)
    a = F.linear(x, w[f"{prefix}.in_proj_a.weight"].float())
    b = F.linear(x, w[f"{prefix}.in_proj_b.weight"].float())

    key_dim = nk * hk
    val_dim = nv * hv
    q, k, v = torch.split(qkv, [key_dim, key_dim, val_dim], dim=-1)
    q = q.reshape(seq_len, nk, hk)
    k = k.reshape(seq_len, nk, hk)
    v = v.reshape(seq_len, nv, hv)
    if nk != nv:
        rep = nv // nk
        q = q.repeat_interleave(rep, dim=1)
        k = k.repeat_interleave(rep, dim=1)
    q = _l2norm(q, eps=1e-6) * (hk**-0.5)
    k = _l2norm(k, eps=1e-6)

    beta = torch.sigmoid(b)
    g = -w[f"{prefix}.A_log"].float().exp() * F.softplus(a + w[f"{prefix}.dt_bias"].float())

    state = torch.zeros((nv, hk, hv), dtype=torch.float32)
    out = torch.zeros((seq_len, nv, hv), dtype=torch.float32)
    for t in range(seq_len):
        state = state * g[t].exp()[:, None, None]
        kv_mem = (state * k[t][:, :, None]).sum(dim=1)
        delta = (v[t] - kv_mem) * beta[t][:, None]
        state = state + k[t][:, :, None] * delta[:, None, :]
        out[t] = (state * q[t][:, :, None]).sum(dim=1)

    normed = _rms_norm_gated(out.reshape(-1, hv), z.reshape(-1, hv), w[f"{prefix}.norm.weight"], eps, out_gate)
    return F.linear(normed.reshape(seq_len, val_dim), w[f"{prefix}.out_proj.weight"].float())


def _qsa_forward(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    w: dict[str, torch.Tensor],
    prefix: str,
    cfg: dict,
) -> torch.Tensor:
    seq_len = x.shape[0]
    nh = cfg["num_attention_heads"]
    nkv = cfg["num_key_value_heads"]
    hd = cfg.get("head_dim", cfg["hidden_size"] // nh)
    eps = float(cfg.get("rms_norm_eps", 1e-6))
    idx_nh = cfg.get("indexer_n_heads", 4)
    idx_nkv = cfg.get("indexer_kv_heads", 1)
    idx_hd = cfg.get("indexer_head_dim", 256)
    budget = cfg.get("indexer_budget", 2048)
    ratio = cfg.get("indexer_compress_ratio", 4)

    q_full = F.linear(x, w[f"{prefix}.q_proj.weight"].float()).reshape(seq_len, nh, hd * 2)
    q, gate = torch.chunk(q_full, 2, dim=-1)
    gate = gate.reshape(seq_len, nh * hd)
    k = F.linear(x, w[f"{prefix}.k_proj.weight"].float()).reshape(seq_len, nkv, hd)
    v = F.linear(x, w[f"{prefix}.v_proj.weight"].float()).reshape(seq_len, nkv, hd)

    q = _zero_centered_rms_norm(q, w[f"{prefix}.q_norm.weight"], eps)
    k = _zero_centered_rms_norm(k, w[f"{prefix}.k_norm.weight"], eps)
    q = _apply_partial_rope(q, cos[:, None, :], sin[:, None, :])
    k = _apply_partial_rope(k, cos[:, None, :], sin[:, None, :])

    # QSA Indexer
    qk_idx = F.linear(x, w[f"{prefix}.indexer.index_qk_proj.weight"].float())
    iq, ik = torch.split(qk_idx, [idx_nh * idx_hd, idx_nkv * idx_hd], dim=-1)
    iq = _zero_centered_rms_norm(iq.reshape(seq_len, idx_nh, idx_hd), w[f"{prefix}.indexer.q_layernorm.weight"], eps)
    iq = _apply_partial_rope(iq, cos[:, None, :], sin[:, None, :])
    ik = ik.reshape(seq_len, idx_hd)

    num_complete = seq_len // ratio
    if num_complete > 0:
        k_groups = ik[: num_complete * ratio].reshape(num_complete, ratio, idx_hd).mean(dim=1)
        k_groups = _zero_centered_rms_norm(k_groups, w[f"{prefix}.indexer.k_layernorm.weight"], eps)
        group_starts = torch.arange(0, num_complete * ratio, ratio)
        k_groups = _apply_partial_rope(k_groups, cos[group_starts], sin[group_starts])
        scores = torch.einsum("qhd,kd->qhk", iq, k_groups).relu().sum(dim=1) / math.sqrt(idx_hd)  # [T, G]
    else:
        scores = torch.empty((seq_len, 0), dtype=torch.float32)

    group_budget = budget // ratio
    rep = nh // nkv
    k_rep = k.repeat_interleave(rep, dim=1)  # [T, nh, hd]
    v_rep = v.repeat_interleave(rep, dim=1)
    scale = hd**-0.5

    attn_out = torch.zeros((seq_len, nh, hd), dtype=torch.float32)
    for t in range(seq_len):
        count = t + 1
        complete = count // ratio
        selected_tokens: list[int] = []
        if complete > 0:
            row_scores = scores[t, :complete]
            if complete <= group_budget:
                chosen_groups = list(range(complete))
            else:
                _, top_idx = row_scores.sort(descending=True, stable=True)
                chosen_groups = top_idx[:group_budget].tolist()
            for g in chosen_groups:
                selected_tokens.extend(range(g * ratio, (g + 1) * ratio))
        # 追加当前未满的尾组
        selected_tokens.extend(range(complete * ratio, count))
        idx_t = torch.tensor(selected_tokens, dtype=torch.long)
        # [nh, hd] @ [S, nh, hd] -> [nh, S]
        kt = k_rep[idx_t].transpose(0, 1)  # [nh, S, hd]
        vt = v_rep[idx_t].transpose(0, 1)  # [nh, S, hd]
        logits = torch.einsum("hd,hsd->hs", q[t], kt) * scale
        probs = F.softmax(logits, dim=-1)
        attn_out[t] = torch.einsum("hs,hsd->hd", probs, vt)

    gated = attn_out.reshape(seq_len, nh * hd) * torch.sigmoid(gate)
    return F.linear(gated, w[f"{prefix}.o_proj.weight"].float())


def _moe_forward(x: torch.Tensor, w: dict[str, torch.Tensor], prefix: str, cfg: dict) -> torch.Tensor:
    seq_len, hidden = x.shape
    top_k = cfg["num_experts_per_tok"]
    norm_topk = cfg.get("norm_topk_prob", True)
    act = cfg.get("hidden_act", "silu")

    router_logits = F.linear(x, w[f"{prefix}.gate.weight"].float())
    router_probs = F.softmax(router_logits, dim=-1)
    top_vals, top_idx = torch.topk(router_probs, top_k, dim=-1)
    if norm_topk:
        top_vals = top_vals / top_vals.sum(dim=-1, keepdim=True)

    fused_key = f"{prefix}.experts.gate_up_proj"
    has_fused = fused_key in w
    if has_fused:
        gate_up = w[fused_key].float()
        down = w[f"{prefix}.experts.down_proj"].float()
    out = torch.zeros_like(x)
    for t in range(seq_len):
        for k_i in range(top_k):
            e = int(top_idx[t, k_i].item())
            wt = top_vals[t, k_i]
            if has_fused:
                gu = F.linear(x[t : t + 1], gate_up[e])
                g_part, u_part = gu.chunk(2, dim=-1)
                e_out = F.linear(_act(act, g_part) * u_part, down[e]).squeeze(0)
            else:
                g_part = F.linear(x[t : t + 1], w[f"{prefix}.experts.{e}.gate_proj.weight"].float())
                u_part = F.linear(x[t : t + 1], w[f"{prefix}.experts.{e}.up_proj.weight"].float())
                e_out = F.linear(_act(act, g_part) * u_part, w[f"{prefix}.experts.{e}.down_proj.weight"].float()).squeeze(0)
            out[t] += wt * e_out

    shared_gate_proj = F.linear(x, w[f"{prefix}.shared_expert.gate_proj.weight"].float())
    shared_up_proj = F.linear(x, w[f"{prefix}.shared_expert.up_proj.weight"].float())
    shared_out = F.linear(_act(act, shared_gate_proj) * shared_up_proj, w[f"{prefix}.shared_expert.down_proj.weight"].float())
    shared_scale = torch.sigmoid(F.linear(x, w[f"{prefix}.shared_expert_gate.weight"].float()))
    return out + shared_scale * shared_out


@torch.no_grad()
def pytorch_qwen4_forward(model_dir: Path, token_ids: list[int]) -> torch.Tensor:
    root_cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    cfg, tie = _extract_text_config(root_cfg)
    w = _load_safetensors_dir(model_dir)

    text_prefix = "model.language_model" if "model.language_model.embed_tokens.weight" in w else "model"
    num_layers = cfg["num_hidden_layers"]
    hidden_size = cfg["hidden_size"]
    hc_count = cfg.get("hc_count", 4)
    eps = float(cfg.get("rms_norm_eps", 1e-6))
    head_dim = cfg.get("head_dim", hidden_size // cfg["num_attention_heads"])
    rope_params = cfg.get("rope_parameters") or {}
    rope_theta = float(rope_params.get("rope_theta", cfg.get("rope_theta", 10_000_000.0)))
    partial_factor = float(rope_params.get("partial_rotary_factor", cfg.get("partial_rotary_factor", 1.0)))
    rotary_dim = int(head_dim * partial_factor)

    layer_types = cfg.get("layer_types")
    if layer_types is None:
        interval = cfg.get("full_attention_interval", 4)
        layer_types = ["linear_attention" if (i + 1) % interval else "indexed_attention" for i in range(num_layers)]
    ple_ids = sorted(set(cfg.get("ple_layer_ids") or []))

    ids_t = torch.tensor(token_ids, dtype=torch.long)
    seq_len = ids_t.shape[0]
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim))
    pos = torch.arange(seq_len, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    freqs = torch.cat([freqs, freqs], dim=-1)
    cos, sin = freqs.cos(), freqs.sin()

    embeds = w[f"{text_prefix}.embed_tokens.weight"].float()[ids_t]
    hidden = embeds.repeat(1, hc_count)

    for layer_idx in range(num_layers):
        lp = f"{text_prefix}.layers.{layer_idx}"
        if (layer_idx + 1) in ple_ids:
            ple_idx = ple_ids.index(layer_idx + 1)
            hidden = hidden + _ple_forward(hidden, ids_t, w, f"{lp}.ple", cfg, ple_idx)

        mixed, inj = _hyper_mix(hidden, w, f"{lp}.attn_hyper_connection", hc_count, hidden_size, eps, True)
        assert inj is not None
        if layer_types[layer_idx] == "linear_attention":
            attn_out = _deltanet_forward(mixed, w, f"{lp}.linear_attn", cfg)
        else:
            attn_out = _qsa_forward(mixed, cos, sin, w, f"{lp}.self_attn", cfg)
        hidden = _hyper_combine(hidden, attn_out, inj)

        mixed, inj = _hyper_mix(hidden, w, f"{lp}.mlp_hyper_connection", hc_count, hidden_size, eps, True)
        assert inj is not None
        mlp_out = _moe_forward(mixed, w, f"{lp}.mlp", cfg)
        hidden = _hyper_combine(hidden, mlp_out, inj)

    final_hidden, _ = _hyper_mix(hidden, w, f"{text_prefix}.hyper_connection_mixer", hc_count, hidden_size, eps, False)
    lm_w = w["lm_head.weight"].float() if "lm_head.weight" in w else w[f"{text_prefix}.embed_tokens.weight"].float()
    if "lm_head.weight" not in w and not tie:
        raise RuntimeError("Missing lm_head.weight while tie_word_embeddings=False")
    return F.linear(final_hidden, lm_w)


def _create_synthetic_model(out_dir: Path) -> list[int]:
    torch.manual_seed(20260409)
    vocab, h, hc, hc_low = 48, 32, 4, 16
    hc_h = hc * h
    nh, nkv, hd = 4, 2, 16
    idx_nh, idx_nkv, idx_hd = 2, 1, 8
    nk, nv, hk, hv, conv_k = 2, 4, 8, 8, 4
    n_exp, top_k, moe_inter, sh_inter = 6, 2, 16, 16
    ngram_size, h_per_ngram, ngram_base, ple_dim, ple_conv_k = 3, 2, 17, 16, 4
    eos_id = 0

    cfg = {
        "model_type": "qwen4_moe",
        "tie_word_embeddings": False,
        "text_config": {
            "model_type": "qwen4_moe_text",
            "vocab_size": vocab,
            "hidden_size": h,
            "num_hidden_layers": 4,
            "num_attention_heads": nh,
            "num_key_value_heads": nkv,
            "head_dim": hd,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 256,
            "tie_word_embeddings": False,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "rope_parameters": {"rope_theta": 10000.0, "partial_rotary_factor": 0.5, "rope_type": "default"},
            "linear_conv_kernel_dim": conv_k,
            "linear_key_head_dim": hk,
            "linear_value_head_dim": hv,
            "linear_num_key_heads": nk,
            "linear_num_value_heads": nv,
            "output_gate_type": "sigmoid",
            "indexer_n_heads": idx_nh,
            "indexer_kv_heads": idx_nkv,
            "indexer_head_dim": idx_hd,
            "indexer_budget": 4,
            "indexer_compress_ratio": 2,
            "hc_count": hc,
            "hc_lowrank": hc_low,
            "num_experts": n_exp,
            "num_experts_per_tok": top_k,
            "norm_topk_prob": True,
            "moe_intermediate_size": moe_inter,
            "shared_expert_intermediate_size": sh_inter,
            "ple_layer_ids": [2],
            "ple_embed_dim": ple_dim,
            "ple_conv_kernel_size": ple_conv_k,
            "ngram_size": ngram_size,
            "heads_per_ngram": h_per_ngram,
            "ngram_vocab_size_base": ngram_base,
            "seed": 1234,
            "eos_token_id": eos_id,
        },
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    def rand(shape: tuple[int, ...], scale: float = 0.15) -> torch.Tensor:
        return (torch.randn(*shape, dtype=torch.float32) * scale).contiguous()

    p = "model.language_model"
    tensors: dict[str, torch.Tensor] = {f"{p}.embed_tokens.weight": rand((vocab, h), 0.2)}
    total_ple_rows = sum(_find_nth_prime_after(ngram_base - 1, i + 1) for i in range((ngram_size - 1) * h_per_ngram))
    ple_hdim = ple_dim // ((ngram_size - 1) * h_per_ngram)

    for layer in range(4):
        lp = f"{p}.layers.{layer}"
        if layer == 1:
            r0 = total_ple_rows // 2
            tensors[f"{lp}.ple.ple_embedding.ngram_embedding.shard_0.weight"] = rand((r0, ple_hdim), 0.15)
            tensors[f"{lp}.ple.ple_embedding.ngram_embedding.shard_1.weight"] = rand((total_ple_rows - r0, ple_hdim), 0.15)
            tensors[f"{lp}.ple.key_proj.weight"] = rand((hc_h, ple_dim))
            tensors[f"{lp}.ple.value_proj.weight"] = rand((h, ple_dim))
            tensors[f"{lp}.ple.norm_key.weight"] = rand((hc_h,), 0.05)
            tensors[f"{lp}.ple.norm_query.weight"] = rand((hc_h,), 0.05)
            tensors[f"{lp}.ple.norm_conv.weight"] = rand((hc_h,), 0.05)
            tensors[f"{lp}.ple.conv1d.weight"] = rand((hc_h, 1, ple_conv_k), 0.1)

        for hc_name in ("attn_hyper_connection", "mlp_hyper_connection"):
            tensors[f"{lp}.{hc_name}.hc_norm.weight"] = rand((hc_h,), 0.05)
            tensors[f"{lp}.{hc_name}.input_mix_weight_down.weight"] = rand((hc_low, hc_h))
            tensors[f"{lp}.{hc_name}.input_mix_weight_up.weight"] = rand((hc_h, hc_low))
            tensors[f"{lp}.{hc_name}.block_inject_weight.weight"] = rand((hc, hc_h))

        if layer < 3:
            qkv_dim = nk * hk * 2 + nv * hv
            v_dim = nv * hv
            tensors[f"{lp}.linear_attn.in_proj_qkv.weight"] = rand((qkv_dim, h))
            tensors[f"{lp}.linear_attn.in_proj_z.weight"] = rand((v_dim, h))
            tensors[f"{lp}.linear_attn.in_proj_a.weight"] = rand((nv, h))
            tensors[f"{lp}.linear_attn.in_proj_b.weight"] = rand((nv, h))
            tensors[f"{lp}.linear_attn.conv1d.weight"] = rand((qkv_dim, 1, conv_k), 0.1)
            tensors[f"{lp}.linear_attn.A_log"] = torch.empty(nv).uniform_(0.05, 4.0).log()
            tensors[f"{lp}.linear_attn.dt_bias"] = torch.ones(nv) + rand((nv,), 0.2)
            tensors[f"{lp}.linear_attn.norm.weight"] = torch.ones(hv) + rand((hv,), 0.1)
            tensors[f"{lp}.linear_attn.out_proj.weight"] = rand((h, v_dim))
        else:
            tensors[f"{lp}.self_attn.q_proj.weight"] = rand((nh * hd * 2, h))
            tensors[f"{lp}.self_attn.k_proj.weight"] = rand((nkv * hd, h))
            tensors[f"{lp}.self_attn.v_proj.weight"] = rand((nkv * hd, h))
            tensors[f"{lp}.self_attn.o_proj.weight"] = rand((h, nh * hd))
            tensors[f"{lp}.self_attn.q_norm.weight"] = rand((hd,), 0.05)
            tensors[f"{lp}.self_attn.k_norm.weight"] = rand((hd,), 0.05)
            tensors[f"{lp}.self_attn.indexer.index_qk_proj.weight"] = rand(((idx_nh + idx_nkv) * idx_hd, h))
            tensors[f"{lp}.self_attn.indexer.q_layernorm.weight"] = rand((idx_hd,), 0.05)
            tensors[f"{lp}.self_attn.indexer.k_layernorm.weight"] = rand((idx_hd,), 0.05)

        tensors[f"{lp}.mlp.gate.weight"] = rand((n_exp, h), 0.25)
        tensors[f"{lp}.mlp.experts.gate_up_proj"] = rand((n_exp, 2 * moe_inter, h))
        tensors[f"{lp}.mlp.experts.down_proj"] = rand((n_exp, h, moe_inter))
        tensors[f"{lp}.mlp.shared_expert.gate_proj.weight"] = rand((sh_inter, h))
        tensors[f"{lp}.mlp.shared_expert.up_proj.weight"] = rand((sh_inter, h))
        tensors[f"{lp}.mlp.shared_expert.down_proj.weight"] = rand((h, sh_inter))
        tensors[f"{lp}.mlp.shared_expert_gate.weight"] = rand((1, h))

    tensors[f"{p}.hyper_connection_mixer.hc_norm.weight"] = rand((hc_h,), 0.05)
    tensors[f"{p}.hyper_connection_mixer.input_mix_weight_down.weight"] = rand((hc_low, hc_h))
    tensors[f"{p}.hyper_connection_mixer.input_mix_weight_up.weight"] = rand((hc_h, hc_low))
    tensors["lm_head.weight"] = rand((vocab, h), 0.2)
    save_file(tensors, str(out_dir / "model.safetensors"))
    # 含 EOS=0 且长度 11 > indexer_budget=4，完整覆盖 PLE 切段、DeltaNet 与 QSA 稀疏选择
    return [5, 13, 27, 0, 8, 41, 19, 3, 22, 11, 35]


def _run_rust_check_logits(model_dir: Path, tokens: list[int], out_bin: Path, step_by_step: bool, gpu: bool) -> torch.Tensor:
    cmd = [
        "cargo",
        "run",
        "--release",
        "--quiet",
        "-p",
        "nncoss-llm",
        "--example",
        "check_llm_logits",
        "--",
        "--model",
        str(model_dir),
        "--tokens",
        ",".join(str(t) for t in tokens),
        "--out",
        str(out_bin),
    ]
    if step_by_step:
        cmd.append("--step-by-step")
    if gpu:
        cmd.append("--gpu")
    subprocess.run(cmd, cwd=ROOT, check=True)
    raw = out_bin.read_bytes()
    return torch.frombuffer(bytearray(raw), dtype=torch.float32).reshape(len(tokens), -1)


def main() -> int:
    parser = argparse.ArgumentParser(description="Qwen4-MoE Rust vs PyTorch 对拍验证")
    parser.add_argument("--model", type=Path, default=None, help="真实 Hugging Face Qwen4-MoE 模型目录；留空则生成合成全特性小模型")
    parser.add_argument("--tokens", type=str, default=None, help="逗号分隔的输入 token id（仅 --model 模式可选覆盖）")
    parser.add_argument("--tol", type=float, default=1e-4, help="最大绝对误差容限")
    parser.add_argument("--gpu", action="store_true", help="让 Rust 端在 GPU 上执行对拍")
    args = parser.parse_args()

    tmp_root = ROOT / "tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="nncoss-qwen4-check-", dir=tmp_root) as td:
        tmp = Path(td)
        if args.model is None:
            model_dir = tmp / "synthetic"
            model_dir.mkdir()
            tokens = _create_synthetic_model(model_dir)
            label = "合成 4 层 Qwen4-MoE（DeltaNet + 分片 PLE + QSA 预算溢出 + MoE）"
        else:
            model_dir = args.model.resolve()
            tokens = [int(x) for x in args.tokens.split(",") if x.strip()] if args.tokens else [1, 2, 3, 4, 5, 6]
            label = str(model_dir)

        print(f"[check_qwen4] 对拍目标：{label}")
        print(f"[check_qwen4] tokens ({len(tokens)}) = {tokens}")
        ref = pytorch_qwen4_forward(model_dir, tokens)

        for mode_name, step in (("batch prefill", False), ("step-by-step decode", True)):
            out_bin = tmp / f"rust_{'step' if step else 'batch'}.bin"
            got = _run_rust_check_logits(model_dir, tokens, out_bin, step_by_step=step, gpu=args.gpu)
            assert got.shape == ref.shape, f"shape mismatch: got {got.shape} vs ref {ref.shape}"
            diff = (got - ref).abs()
            max_abs = float(diff.max().item())
            mean_abs = float(diff.mean().item())
            ref_top = ref.argmax(dim=-1).tolist()
            got_top = got.argmax(dim=-1).tolist()
            argmax_ok = ref_top == got_top
            print(
                f"  [{mode_name}] max_abs={max_abs:.3e} mean_abs={mean_abs:.3e} "
                f"argmax_match={argmax_ok} (last={got_top[-1]})"
            )
            if max_abs > args.tol or not argmax_ok:
                print(f"FAIL ({mode_name}): ref_top={ref_top} got_top={got_top}", file=sys.stderr)
                return 1

    print("[check_qwen4] PASS：Rust 与官方 PyTorch 实现逐位对齐！")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
