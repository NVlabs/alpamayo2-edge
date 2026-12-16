# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The flow-matching denoiser as CUDA graphs: one per sampling call, or one per step.

``ExpertAccelerator`` replaces two methods of one ``Alpamayo2Edge`` instance. Both read
the decode cache's flash buffers in place.

- ``_sample_actions`` (``sample_trajectories_from_data``): for one CoT in a one-row
  cache, the Euler loop is one graph replay. Each Euler step runs the eager
  ``action_in_proj``, the compiled expert transformer over the cache and its own 64
  action tokens (non-causal), the eager ``action_out_proj`` and ``x + dt * v``. The
  initial noise is drawn eagerly from the call's generator, exactly as
  ``FlowMatching._euler`` draws it. Every other call runs the original method, whose
  velocity is the graphed ``_velocity`` below. The choice depends on shapes only, so a
  warm-up covers it.
- ``_velocity`` (``rollout.sample_rollout``, and the calls above): one graph replay per
  velocity call (``DenoiseStep``). Every trajectory reads the cache window of its CoT
  through ``cache_batch_idx``, so nothing is copied, whatever sampler calls it.

Eager attention instead re-concatenates the prompt cache on every step (in FP32,
because the expert's residual stream is FP32 under BF16 autocast) and expands the KV
heads for SDPA.
"""

from typing import Any

import torch

from alpamayo2_edge.accel.decode import (
    FlashKVCache,
    cache_attention,
    decoder_block,
    window_attention,
)
from alpamayo2_edge.accel.graphs import AccelStats, GraphedCall, autocast_state, maybe_compile
from alpamayo2_edge.diffusion.base import StepFn
from alpamayo2_edge.diffusion.flow_matching import FlowMatching

_LOOP_KWARGS = frozenset({"inference_step", "generator", "temperature", "int_method"})


class ExpertStep(torch.nn.Module):
    """All expert layers over the cached prompt ``[leftpad, seqlens)`` and the action tokens."""

    def __init__(self, expert_text: torch.nn.Module) -> None:
        super().__init__()
        self.text = expert_text

    def forward(self, hidden, cos, sin, seqlens, leftpad, k_caches, v_caches):
        for index, layer in enumerate(self.text.layers):
            attention = cache_attention(k_caches[index], v_caches[index], seqlens, False, leftpad)
            hidden = decoder_block(layer, hidden, cos, sin, attention)
        return self.text.norm(hidden)


class DenoiseStep(torch.nn.Module):
    """The velocity of ``Alpamayo2Edge._velocity``'s step function, over cache windows.

    Row ``b`` attends cache row ``batch_idx[b]``, columns ``[leftpad[b], seqlens[b])``,
    and its own action tokens (non-causal). The cache is read, never written.
    """

    def __init__(self, expert: torch.nn.Module) -> None:
        super().__init__()
        self.expert = expert
        self.action_dims = tuple(expert.action_space.get_action_space_dims())

    def forward(self, x, t, positions, seqlens, leftpad, batch_idx, k_caches, v_caches):
        expert, text = self.expert, self.expert.expert
        hidden = expert.action_in_proj(x, t).reshape(x.shape[0], self.action_dims[0], -1)
        cos, sin = text.rotary_emb(hidden, positions)
        for index, layer in enumerate(text.layers):
            attention = window_attention(
                k_caches[index], v_caches[index], seqlens, leftpad, batch_idx
            )
            hidden = decoder_block(layer, hidden, cos, sin, attention)
        return expert.action_out_proj(text.norm(hidden)).reshape(-1, *self.action_dims)


class ExpertAccelerator:
    """Graphed denoising for one ``Alpamayo2Edge`` instance."""

    def __init__(
        self,
        model: torch.nn.Module,
        *,
        stats: AccelStats,
        compile: bool,
        cuda_graphs: bool,
        warmup: int,
        mode: str,
    ) -> None:
        self.model, self.expert, self.stats = model, model.expert, stats
        self.cuda_graphs, self.warmup = cuda_graphs, warmup
        self.text = model.expert.expert
        self.n_tokens = self.expert.action_space.get_action_space_dims()[0]
        self.compiled_step = maybe_compile(ExpertStep(self.text), compile, mode)
        self.compiled_denoise = maybe_compile(DenoiseStep(self.expert), compile, mode)
        self.graphs: dict[tuple, GraphedCall] = {}
        self.step_graphs: dict[tuple, GraphedCall] = {}
        self.embed_dtypes: dict[tuple, torch.dtype] = {}
        self.original_sample_actions = model._sample_actions
        self.original_velocity = model._velocity
        model._sample_actions = self.sample_actions
        model._velocity = self.velocity

    def remove(self) -> None:
        installed = vars(self.model)
        if (
            installed.get("_sample_actions") != self.sample_actions
            or installed.get("_velocity") != self.velocity
        ):
            raise RuntimeError("Remove wrappers installed after the expert accelerator first")
        del self.model._sample_actions
        del self.model._velocity

    def _positions(self, cot: Any) -> torch.Tensor:
        """``[3, rows * samples_per_cot, n_tokens]`` rotary positions of the action tokens."""
        tokens = torch.arange(self.n_tokens, device=cot.offsets.device)
        positions = tokens + cot.rope_deltas + cot.offsets[:, None]
        positions = positions.repeat_interleave(cot.samples_per_cot, dim=0)
        return positions[None].expand(3, -1, -1)

    def _loop_covers(self, cot: Any, kwargs: dict[str, Any]) -> bool:
        """Whether the loop graph runs this call: Euler, one CoT, a one-row flash cache."""
        diffusion = self.expert.diffusion
        return (
            isinstance(cot.cache, FlashKVCache)
            and cot.cache.rows == 1
            and type(diffusion) is FlowMatching
            and not set(kwargs) - _LOOP_KWARGS
            and (kwargs.get("int_method") or diffusion.int_method) == "euler"
            and not diffusion.use_classifier_free_guidance
        )

    def sample_actions(self, cot: Any, diffusion_kwargs: dict[str, Any] | None) -> torch.Tensor:
        """``Alpamayo2Edge._sample_actions`` with the whole Euler loop graphed for one CoT."""
        kwargs = diffusion_kwargs or {}
        if not self._loop_covers(cot, kwargs):
            # The original method calls ``velocity``: the per-step graph, or a counted fallback.
            return self.original_sample_actions(cot, diffusion_kwargs)
        device = cot.offsets.device
        dims = tuple(self.expert.diffusion.x_dims)
        noise = torch.randn(cot.rows, *dims, device=device, generator=kwargs.get("generator"))
        noise = noise * kwargs.get("temperature", 1.0)
        graph, cos, sin = self._graph(cot, kwargs, noise)
        noise_in, cos_in, sin_in, seqlens = graph.args[:4]
        noise_in.copy_(noise)
        cos_in.copy_(cos)
        sin_in.copy_(sin)
        seqlens.fill_(cot.length)
        return graph().clone()

    def velocity(self, cot: Any) -> StepFn:
        """``Alpamayo2Edge._velocity`` with one graph replay per call."""
        cache = cot.cache
        if not isinstance(cache, FlashKVCache):
            self.stats.fallback("expert_without_flash_cache")
            return self.original_velocity(cot)
        repeats = cot.samples_per_cot
        positions = self._positions(cot)
        seqlens = cot.offsets.to(torch.int32).repeat_interleave(repeats)
        leftpad = cache.leftpad[: cot.rows].repeat_interleave(repeats)
        batch_idx = torch.arange(
            cot.rows, dtype=torch.int32, device=seqlens.device
        ).repeat_interleave(repeats)
        rows = cache.rows * repeats

        def step_fn(*, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            return self._step(cache, rows, x, t, positions, seqlens, leftpad, batch_idx)

        return step_fn

    def _step(self, cache, rows, x, t, positions, seqlens, leftpad, batch_idx) -> torch.Tensor:
        """The velocity at ``x`` and ``t`` from one replay of the per-step graph.

        The graph runs ``rows`` rows (cache rows x trajectories per CoT), so one graph
        serves every call on the cache. Rows past ``x.shape[0]`` idle on one cache column.
        """
        active, device = x.shape[0], cache.k[0].device
        key = (
            id(cache.k[0]),
            rows,
            tuple(x.shape[1:]),
            x.dtype,
            tuple(t.shape[1:]),
            t.dtype,
            autocast_state(device.type),
        )
        graph = self.step_graphs.get(key)
        if graph is None:
            static = (
                x.new_zeros((rows, *x.shape[1:])),
                t.new_zeros((rows, *t.shape[1:])),
                positions.new_zeros((3, rows, self.n_tokens)),
                torch.ones(rows, dtype=torch.int32, device=device),
                torch.zeros(rows, dtype=torch.int32, device=device),
                torch.zeros(rows, dtype=torch.int32, device=device),
                cache.k,
                cache.v,
            )
            graph = GraphedCall(
                "expert_step",
                (rows, cache.max_len),
                self.compiled_denoise,
                static,
                stats=self.stats,
                warmup=self.warmup if self.cuda_graphs else 0,
                cuda_graph=self.cuda_graphs,
                device=device,
            )
            self.step_graphs[key] = graph
        x_in, t_in, positions_in, seqlens_in, leftpad_in, batch_idx_in = graph.args[:6]
        x_in[:active].copy_(x)
        t_in[:active].copy_(t)
        positions_in[:, :active].copy_(positions)
        seqlens_in[:active].copy_(seqlens)
        leftpad_in[:active].copy_(leftpad)
        batch_idx_in[:active].copy_(batch_idx)
        if active < rows:
            # Idle rows attend one column, not the windows that an earlier call left them.
            seqlens_in[active:] = 1
            leftpad_in[active:] = 0
            batch_idx_in[active:] = 0
        # A sampler can keep every velocity of its path; the next replay overwrites the output.
        return graph()[:active].clone()

    def _graph(self, cot, kwargs, noise):
        """The loop graph for this call's shapes (built on first use) and its rotary tables."""
        diffusion = self.expert.diffusion
        dims = tuple(diffusion.x_dims)
        steps = kwargs.get("inference_step") or diffusion.num_inference_steps
        device = noise.device
        autocast = autocast_state(device.type)
        if autocast not in self.embed_dtypes:
            probe_t = torch.zeros(1, *[1] * len(dims), device=device)
            self.embed_dtypes[autocast] = self.expert.action_in_proj(noise[:1], probe_t).dtype
        probe = torch.empty(0, dtype=self.embed_dtypes[autocast], device=device)
        cos, sin = self.text.rotary_emb(probe, self._positions(cot))
        cache = cot.cache
        key = (cot.rows, dims, cache.max_len, id(cache.k[0]), steps, autocast)
        graph = self.graphs.get(key)
        if graph is None:
            graph = self._build(key, noise, cos, sin, cache, cot.length, steps)
            self.graphs[key] = graph
        return graph, cos, sin

    def _build(self, key, noise, cos, sin, cache, prefix_length, steps) -> GraphedCall:
        rows, dims = key[0], key[1]
        n_dims = len(dims)
        timesteps = torch.linspace(0.0, 1.0, steps + 1, device=noise.device)
        expert, compiled_step = self.expert, self.compiled_step

        def loop(x, cos, sin, seqlens, leftpad, k_caches, v_caches):
            # FlowMatching._euler with Alpamayo2Edge._velocity's step function.
            for index in range(steps):
                dt = (timesteps[index + 1] - timesteps[index]).view(1, *[1] * n_dims)
                t = timesteps[index].view(1, *[1] * n_dims).expand(rows, *[1] * n_dims)
                embeddings = expert.action_in_proj(x, t).reshape(rows, dims[0], -1)
                hidden = compiled_step(embeddings, cos, sin, seqlens, leftpad, k_caches, v_caches)
                velocity = expert.action_out_proj(hidden).reshape(-1, *dims)
                x = x + dt.expand(rows, *[1] * n_dims) * velocity
            return x

        static = (
            noise.clone(),
            cos.clone(),
            sin.clone(),
            torch.full((rows,), prefix_length, dtype=torch.int32, device=noise.device),
            # The prompt's left padding: the cache's own buffer, read in place like k and v.
            cache.leftpad[:rows],
            cache.k,
            cache.v,
        )
        return GraphedCall(
            "expert",
            (rows, cache.max_len, f"steps={steps}"),
            loop,
            static,
            stats=self.stats,
            warmup=self.warmup if self.cuda_graphs else 0,
            cuda_graph=self.cuda_graphs,
            device=noise.device,
        )
