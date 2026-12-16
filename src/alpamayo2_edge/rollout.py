# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rollouts for reinforcement learning: one CoT per input row, several trajectories behind it.

``sample_rollout`` samples one CoT per row of a collated batch, then lets the caller's
``sampler`` denoise ``num_samples`` trajectories behind each CoT. The sampler receives the
expert's velocity and the shape of the actions to sample, and returns the actions. A
trainer that scores the sampled paths keeps them in its sampler.

Two rules apply to the sampler:

1. Call the velocity with exactly ``N`` states, the first entry of ``shape``.
2. Do not keep the velocity after the sampler returns. It reads the model's KV cache, and
   under acceleration the next call on the model overwrites that cache.

Calls on one model run one at a time; a sampler does not start another call on its model.

A server packs each request with ``pack`` as it arrives (CPU only) and collates the
waiting requests with ``collate`` when the model is free.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from alpamayo2_edge.diffusion.base import StepFn
from alpamayo2_edge.helper import normalize_pixel_values, pack_driving_sample
from alpamayo2_edge.models.expert_utils import MissingAnchorError
from alpamayo2_edge.models.token_utils import extract_text_tokens

Sampler = Callable[[StepFn, tuple[int, ...]], torch.Tensor]
"""``sampler(velocity, shape) -> actions``: denoise ``shape[0]`` actions of ``shape[1:]``.

``velocity(x=x, t=t)`` takes ``x`` of ``shape`` and ``t`` ``[N, 1, 1]`` and returns the
velocity, like ``x``. Rows are ordered by input row, then sample.
"""


@dataclass
class Rollout:
    """The trajectories of a batch of ``B`` rows, ``K`` behind each row's CoT."""

    xyz: torch.Tensor  # [B, K, waypoints, 3]
    rot: torch.Tensor  # [B, K, waypoints, 3, 3]
    cot_ids: torch.Tensor  # [B, L]: each CoT up to and including the anchor, then -1
    cot_text: list[str]  # [B]


def pack(
    sample: dict[str, Any], model_config: Any, processor: Any, *, with_cot: bool = True
) -> dict[str, Any]:
    """Tokenize one raw sample and resize its images; ``pixel_values`` stay uint8.

    ``processor`` comes from ``helper.get_processor``. With ``with_cot=False`` the prompt
    asks for the trajectory alone and ends with the anchor ``<|traj_future_start|>``, so
    ``sample_rollout`` generates no CoT. Either way, the prompt followed by ``cot_ids``
    is the context that the expert attends.
    """
    packed = pack_driving_sample(sample, model_config, processor, with_cot=with_cot)
    if not with_cot:
        tokenized = packed["tokenized_data"]
        anchor = model_config.traj_ids["future_start"]
        for key, value in (("input_ids", anchor), ("attention_mask", 1), ("mm_token_type_ids", 0)):
            tokens = tokenized[key]
            tokenized[key] = torch.cat([tokens, tokens.new_full((1, 1), value)], dim=1)
    return packed


def collate(
    packed: Sequence[dict[str, Any]], pad_token_id: int, image_processor: Any
) -> dict[str, Any]:
    """Join packed samples into one batch on their device and normalize their images.

    Prompts are left-padded with ``pad_token_id``, so that every prompt ends at the last
    column. Image patches are concatenated in row order.
    """
    tokenized = [sample["tokenized_data"] for sample in packed]
    width = max(row["input_ids"].shape[1] for row in tokenized)
    fill = {"input_ids": pad_token_id, "attention_mask": 0, "mm_token_type_ids": 0}
    batch = {}
    for key in tokenized[0]:
        rows = [row[key] for row in tokenized]
        if key in fill:
            # Token fields are [1, length]; the other fields list patches or images.
            rows = [F.pad(row, (width - row.shape[1], 0), value=fill[key]) for row in rows]
        batch[key] = torch.cat(rows, dim=0)
    return {
        "tokenized_data": normalize_pixel_values(batch, image_processor),
        **{
            key: torch.cat([sample[key] for sample in packed], dim=0)
            for key in ("ego_history_xyz", "ego_history_rot")
        },
    }


@torch.inference_mode()
def sample_rollout(
    model: Any,
    batch: dict[str, Any],
    *,
    num_samples: int,
    sampler: Sampler,
    top_p: float,
    top_k: int | None,
    temperature: float,
    max_generation_length: int | None = None,
) -> Rollout:
    """Sample one CoT per row of ``batch`` and ``num_samples`` trajectories behind it.

    Args:
        model: An ``Alpamayo2Edge`` with an expert.
        batch: Rows from ``pack``, joined by ``collate``.
        num_samples: Trajectories per CoT (``K``).
        sampler: Denoises the actions; see the module docstring for its two rules. For
            example, the model's own Euler sampler:
            ``lambda velocity, shape: model.expert.diffusion.sample(shape[0], velocity,
            device=device)``.
        top_p: Nucleus sampling threshold of the CoT.
        top_k: Top-k sampling limit of the CoT.
        temperature: Sampling temperature of the CoT.
        max_generation_length: Maximum number of generated CoT tokens.

    Raises:
        MissingAnchorError: A CoT reached ``max_generation_length`` before the anchor.
    """
    tokenized = model._fuse_history(batch)
    rows = tokenized["input_ids"].shape[0]
    if bool((tokenized["input_ids"][:, -1] == model.config.traj_ids["future_start"]).all()):
        # A prompt without CoT ends with the anchor: one decode step caches it.
        max_generation_length = 1
    cot = model._generate_cot(
        tokenized,
        cots_per_prompt=1,
        samples_per_cot=num_samples,
        top_p=top_p,
        top_k=top_k,
        temperature=temperature,
        max_generation_length=max_generation_length,
    )
    action_dims = tuple(model.expert.action_space.get_action_space_dims())
    actions = sampler(model._velocity(cot), (rows * num_samples, *action_dims))
    xyz, rot = model._trajectories(actions, batch, num_samples)
    return Rollout(
        xyz=xyz.reshape(rows, num_samples, *xyz.shape[1:]),
        rot=rot.reshape(rows, num_samples, *rot.shape[1:]),
        cot_ids=cot.generated_ids[:, : cot.length - cot.prompt_length],
        cot_text=extract_text_tokens(model.tokenizer, cot.sequences)["cot"],
    )


__all__ = ["MissingAnchorError", "Rollout", "Sampler", "collate", "pack", "sample_rollout"]
