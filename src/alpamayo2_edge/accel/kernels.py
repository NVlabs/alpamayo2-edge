# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Attention kernels used inside the accelerated graphs, and their selection.

Decode and expert steps attend a static flash-layout KV cache through
``flash_attn_with_kvcache`` from FlashAttention 2. The prompt prefill uses PyTorch
SDPA or, on Hopper with FlashAttention 3 installed, FA3. The kernels are custom
ops, so ``torch.compile`` keeps each as one opaque kernel. CPU tensors use a
PyTorch reference implementation, which keeps the control flow testable without
a GPU; it is not used for CUDA tensors.
"""

import functools
import importlib

import torch
import torch.nn.functional as F

PARTS = ("prefill", "decode", "expert")
ATTENTION_CHOICES = ("auto", "fa3", "sdpa")


@functools.cache
def _flash_function(module_name: str, function_name: str):
    return getattr(importlib.import_module(module_name), function_name)


def _kvcache_attention_reference(
    q, k_cache, v_cache, k, v, cache_seqlens, softmax_scale, causal, cache_leftpad
):
    out = torch.empty_like(q)
    new_tokens = k.shape[1]
    starts = [0] * q.shape[0] if cache_leftpad is None else cache_leftpad.tolist()
    for row, (first, length) in enumerate(zip(starts, cache_seqlens.tolist(), strict=True)):
        end = length + new_tokens
        k_cache[row, length:end] = k[row]
        v_cache[row, length:end] = v[row]
        mask = None
        if causal:
            # FlashAttention aligns the causal mask to the last cache column.
            mask = torch.ones(q.shape[1], end - first, dtype=torch.bool, device=q.device)
            mask = mask.tril(end - first - q.shape[1])
        out[row] = F.scaled_dot_product_attention(
            q[row].transpose(0, 1),
            k_cache[row, first:end].transpose(0, 1),
            v_cache[row, first:end].transpose(0, 1),
            attn_mask=mask,
            scale=softmax_scale,
            enable_gqa=True,
        ).transpose(0, 1)
    return out


@torch.library.custom_op("alpamayo2_edge::kvcache_attention", mutates_args=("k_cache", "v_cache"))
def kvcache_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cache_seqlens: torch.Tensor,
    softmax_scale: float,
    causal: bool,
    cache_leftpad: torch.Tensor | None = None,
) -> torch.Tensor:
    """Write ``k``/``v`` at ``cache_seqlens`` in place and attend each row's valid window.

    Layouts follow FlashAttention: ``q`` is ``[B, Tq, Hq, D]``, the caches are
    ``[B, max_len, Hkv, D]``, ``k``/``v`` are ``[B, Tk, Hkv, D]`` and
    ``cache_seqlens`` is int32 ``[B]``. Row ``b`` attends cache columns
    ``[cache_leftpad[b], cache_seqlens[b] + Tk)``. The int32 ``cache_leftpad`` (0 when
    None) skips the padding that a left-padded prompt keeps in the cache. ``causal`` aligns
    the mask to the last column.
    """
    if not q.is_cuda:
        return _kvcache_attention_reference(
            q, k_cache, v_cache, k, v, cache_seqlens, softmax_scale, causal, cache_leftpad
        )
    out = _flash_function("flash_attn", "flash_attn_with_kvcache")(
        q,
        k_cache,
        v_cache,
        k=k,
        v=v,
        cache_seqlens=cache_seqlens,
        cache_leftpad=cache_leftpad,
        softmax_scale=softmax_scale,
        causal=causal,
    )
    return out.contiguous()


@kvcache_attention.register_fake
def _kvcache_attention_fake(
    q, k_cache, v_cache, k, v, cache_seqlens, softmax_scale, causal, cache_leftpad=None
):
    del k_cache, v_cache, k, v, cache_seqlens, softmax_scale, causal, cache_leftpad
    return torch.empty_like(q, memory_format=torch.contiguous_format)


@torch.library.custom_op("alpamayo2_edge::prefix_attention", mutates_args=())
def prefix_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cache_leftpad: torch.Tensor,
    cache_batch_idx: torch.Tensor,
    softmax_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Attend each row's cached window non-causally, without writing to the cache.

    Query row ``b`` reads cache row ``cache_batch_idx[b]``, columns
    ``[cache_leftpad[b], cache_seqlens[b])``. Several rows (the trajectories denoised
    behind one CoT) can therefore share one cache row. ``q`` is ``[B, Tq, Hq, D]``, the
    caches are ``[R, max_len, Hkv, D]`` and the index tensors are int32 ``[B]``.

    Returns the ``[B, Tq, Hq, D]`` output and its FP32 ``[B, Hq, Tq]`` log-sum-exp.
    """
    if q.is_cuda:
        out, lse = _flash_function("flash_attn", "flash_attn_with_kvcache")(
            q,
            k_cache,
            v_cache,
            cache_seqlens=cache_seqlens,
            cache_batch_idx=cache_batch_idx,
            cache_leftpad=cache_leftpad,
            softmax_scale=softmax_scale,
            causal=False,
            return_softmax_lse=True,
        )
        return out.contiguous(), lse
    outs, lses = [], []
    windows = zip(cache_batch_idx.tolist(), cache_leftpad.tolist(), cache_seqlens.tolist())
    # FP32 as in FlashAttention; the caller's autocast would run the products in BF16.
    with torch.autocast(q.device.type, enabled=False):
        for row, (index, first, end) in enumerate(windows):
            keys = k_cache[index, first:end].transpose(0, 1).float()
            values = v_cache[index, first:end].transpose(0, 1).float()
            queries = q[row].transpose(0, 1).float()
            groups = queries.shape[0] // keys.shape[0]
            scores = queries @ keys.repeat_interleave(groups, 0).transpose(-1, -2) * softmax_scale
            lses.append(torch.logsumexp(scores, dim=-1))
            out = scores.softmax(dim=-1) @ values.repeat_interleave(groups, 0)
            outs.append(out.transpose(0, 1).to(q.dtype))
    return torch.stack(outs), torch.stack(lses)


@prefix_attention.register_fake
def _prefix_attention_fake(
    q, k_cache, v_cache, cache_seqlens, cache_leftpad, cache_batch_idx, softmax_scale
):
    del k_cache, v_cache, cache_seqlens, cache_leftpad, cache_batch_idx, softmax_scale
    lse = q.new_empty((q.shape[0], q.shape[2], q.shape[1]), dtype=torch.float32)
    return torch.empty_like(q, memory_format=torch.contiguous_format), lse


def prefix_and_self_attention(
    q, k, v, k_cache, v_cache, cache_seqlens, cache_leftpad, cache_batch_idx, softmax_scale
):
    """Non-causal attention over each row's cached window and the queries' own keys.

    The log-sum-exp of the two softmax parts joins them. The result equals one softmax
    over the concatenated keys up to rounding. ``k``/``v`` are ``[B, Tq, Hkv, D]``; the
    other arguments are those of ``prefix_attention``. The logits of the own keys and the
    merge are FP32, as in FlashAttention, also under the caller's autocast.

    Returns ``[B, Tq, Hq, D]`` in the dtype of ``q``.
    """
    prefix_out, prefix_lse = prefix_attention(
        q, k_cache, v_cache, cache_seqlens, cache_leftpad, cache_batch_idx, softmax_scale
    )
    groups = q.shape[2] // k.shape[2]
    # Autocast would run the products in BF16 and round the logits before the softmax.
    with torch.autocast(q.device.type, enabled=False):
        keys = k.repeat_interleave(groups, dim=2).float()
        scores = torch.einsum("bqhd,bkhd->bhqk", q.float(), keys) * softmax_scale
        own_lse = torch.logsumexp(scores, dim=-1)
        own_out = torch.einsum(
            "bhqk,bkhd->bqhd", scores.softmax(dim=-1), v.repeat_interleave(groups, dim=2).float()
        )
        lse = torch.logaddexp(prefix_lse, own_lse)
        prefix_weight = torch.exp(prefix_lse - lse).transpose(1, 2).unsqueeze(-1)
        own_weight = torch.exp(own_lse - lse).transpose(1, 2).unsqueeze(-1)
        return (prefix_out.float() * prefix_weight + own_out * own_weight).to(q.dtype)


@torch.library.custom_op("alpamayo2_edge::fa3_attention", mutates_args=())
def fa3_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, softmax_scale: float, causal: bool
) -> torch.Tensor:
    """FlashAttention 3 ``flash_attn_func`` on ``[B, S, H, D]`` tensors (GQA by head count)."""
    if not q.is_cuda:
        return F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            is_causal=causal,
            scale=softmax_scale,
            enable_gqa=True,
        ).transpose(1, 2)
    out = _flash_function("flash_attn_interface", "flash_attn_func")(
        q, k, v, softmax_scale=softmax_scale, causal=causal
    )
    out = out[0] if isinstance(out, tuple) else out
    return out.contiguous()


@fa3_attention.register_fake
def _fa3_attention_fake(q, k, v, softmax_scale, causal):
    del k, v, softmax_scale, causal
    return torch.empty_like(q, memory_format=torch.contiguous_format)


def _importable(module_name: str) -> bool:
    try:
        importlib.import_module(module_name)
    except Exception:  # noqa: BLE001 - a broken CUDA extension is as unusable as a missing one
        return False
    return True


def resolve_kernels(attention: str, device: torch.device | str) -> dict[str, str | None]:
    """Choose the attention kernel of each accelerated part.

    ``prefill`` uses ``"fa3"`` or ``"sdpa"``. ``"auto"`` picks FA3 only on
    Hopper (compute capability 9.0) with ``flash_attn_interface`` importable.
    ``decode`` and ``expert`` use ``"fa2"`` when ``flash_attn`` is importable, otherwise
    ``None`` (those parts stay eager). FA2 is kept for one-token decode on Hopper too,
    where it is faster than FA3. CPU devices use the PyTorch ``"reference"`` kernels.
    """
    if attention not in ATTENTION_CHOICES:
        raise ValueError(f"attention must be one of {ATTENTION_CHOICES}, got {attention!r}")
    device = torch.device(device)
    if device.type != "cuda":
        if attention == "fa3":
            raise ValueError("FlashAttention 3 requires a CUDA device")
        return {"prefill": "sdpa", "decode": "reference", "expert": "reference"}
    hopper = torch.cuda.get_device_capability(device) == (9, 0)
    fa3 = hopper and _importable("flash_attn_interface")
    if attention == "fa3" and not fa3:
        raise ValueError(
            "attention='fa3' requires a Hopper (sm_90) GPU and an importable flash_attn_interface"
        )
    dense = "fa3" if attention == "fa3" or (attention == "auto" and fa3) else "sdpa"
    kvcache = "fa2" if _importable("flash_attn") else None
    return {"prefill": dense, "decode": kvcache, "expert": kvcache}
