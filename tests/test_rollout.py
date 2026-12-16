"""CPU tests of the rollout API: one CoT per row, several trajectories behind it."""

import os

import pytest
import torch
from test_model import _tiny_model

from alpamayo2_edge import rollout


class _TokenHead(torch.nn.Module):
    """An LM head that always writes ``token``."""

    def __init__(self, token):
        super().__init__()
        self.token = token

    def forward(self, hidden):
        logits = hidden.new_full((*hidden.shape[:-1], 128), -1000)
        logits[..., self.token] = 1000
        return logits


def _inputs(prompt, rows):
    xyz = torch.zeros(rows, 1, 20, 3)
    xyz[:, 0, :, 0] = torch.arange(20) * 0.1
    return {
        "tokenized_data": {
            "input_ids": torch.tensor([prompt] * rows),
            "attention_mask": torch.ones(rows, len(prompt), dtype=torch.long),
        },
        "ego_history_xyz": xyz,
        "ego_history_rot": torch.eye(3).expand(rows, 1, 20, 3, 3),
    }


def _model(monkeypatch, token):
    model = _tiny_model(monkeypatch)
    model.vlm.lm_head = _TokenHead(token)
    monkeypatch.setattr(
        rollout, "extract_text_tokens", lambda tokenizer, ids: {"cot": ["c"] * len(ids)}
    )
    return model


def _euler(model, seed, shapes):
    def sampler(velocity, shape):
        shapes.append(shape)
        generator = torch.Generator().manual_seed(seed)
        return model.expert.diffusion.sample(shape[0], velocity, generator=generator)

    return sampler


def test_rollout_denoises_k_trajectories_behind_one_cot_per_row(monkeypatch):
    model = _model(monkeypatch, token=9)
    data = _inputs([1, 6], rows=2)
    shapes = []
    result = rollout.sample_rollout(
        model,
        data,
        num_samples=3,
        sampler=_euler(model, 0, shapes),
        top_p=1.0,
        top_k=None,
        temperature=1.0,
    )
    assert shapes == [(6, 4, 2)]
    assert result.xyz.shape == (2, 3, 4, 3)
    assert result.rot.shape == (2, 3, 4, 3, 3)
    assert result.cot_ids.tolist() == [[9], [9]]
    assert result.cot_text == ["c", "c"]
    # Every CoT is the anchor alone, so the default path conditions on the same context.
    generator = torch.Generator().manual_seed(0)
    xyz, rot, _ = model.sample_trajectories_from_data(
        data, num_traj_samples=3, diffusion_kwargs={"generator": generator}
    )
    torch.testing.assert_close(result.xyz, xyz[:, 0])
    torch.testing.assert_close(result.rot, rot[:, 0])


def test_prompt_ending_with_the_anchor_generates_no_cot(monkeypatch):
    # The head never writes the anchor: a CoT prompt fails, a prompt without CoT does not.
    model = _model(monkeypatch, token=5)
    kwargs = {"top_p": 1.0, "top_k": None, "temperature": 1.0, "max_generation_length": 4}
    with pytest.raises(rollout.MissingAnchorError):
        rollout.sample_rollout(
            model, _inputs([1, 6], rows=1), num_samples=2, sampler=_euler(model, 0, []), **kwargs
        )
    result = rollout.sample_rollout(
        model, _inputs([1, 6, 9], rows=2), num_samples=2, sampler=_euler(model, 0, []), **kwargs
    )
    assert result.cot_ids.shape == (2, 0)
    assert torch.isfinite(result.xyz).all()


def test_collate_left_pads_prompts_and_normalizes_uint8_patches():
    from transformers import Cosmos3EdgeImageProcessor

    processor = Cosmos3EdgeImageProcessor(image_mean=[0.5] * 3, image_std=[0.5] * 3)
    patch_dim = 3 * processor.temporal_patch_size * processor.patch_size**2

    def packed(length, patches, value):
        return {
            "tokenized_data": {
                "input_ids": torch.full((1, length), value),
                "attention_mask": torch.ones(1, length, dtype=torch.long),
                "mm_token_type_ids": torch.ones(1, length, dtype=torch.long),
                "pixel_values": torch.full((patches, patch_dim), 255, dtype=torch.uint8),
                "image_grid_thw": torch.tensor([[1, 1, patches]]),
            },
            "ego_history_xyz": torch.full((1, 1, 20, 3), float(value)),
            "ego_history_rot": torch.eye(3).expand(1, 1, 20, 3, 3),
        }

    batch = rollout.collate([packed(3, 2, 5), packed(5, 4, 7)], 0, processor)
    tokenized = batch["tokenized_data"]
    assert tokenized["input_ids"].tolist() == [[0, 0, 5, 5, 5], [7, 7, 7, 7, 7]]
    assert tokenized["attention_mask"].tolist() == [[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]]
    assert tokenized["mm_token_type_ids"].tolist() == [[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]]
    # 255 rescales to 1, which (1 - 0.5) / 0.5 normalizes to 1.
    assert tokenized["pixel_values"].shape == (6, patch_dim)
    torch.testing.assert_close(tokenized["pixel_values"], torch.ones(6, patch_dim))
    assert tokenized["image_grid_thw"].tolist() == [[1, 1, 2], [1, 1, 4]]
    assert batch["ego_history_xyz"][:, 0, 0, 0].tolist() == [5.0, 7.0]


@pytest.mark.skipif(
    "ALPAMAYO2_EDGE_CHECKPOINT" not in os.environ,
    reason="set ALPAMAYO2_EDGE_CHECKPOINT to a local checkpoint directory",
)
def test_local_checkpoint_prompt_without_cot_ends_with_the_anchor():
    from test_inputs import raw_sample
    from transformers import AutoConfig

    from alpamayo2_edge.config import build_alpamayo2_edge_tokenizer
    from alpamayo2_edge.helper import get_processor

    path = os.environ["ALPAMAYO2_EDGE_CHECKPOINT"]
    model_config = AutoConfig.from_pretrained(path)
    processor = get_processor(build_alpamayo2_edge_tokenizer(path), model_config)
    with_cot = rollout.pack(raw_sample(), model_config, processor)["tokenized_data"]
    without = rollout.pack(raw_sample(), model_config, processor, with_cot=False)
    tokenized = without["tokenized_data"]
    assert tokenized["input_ids"][0, -1] == model_config.traj_ids["future_start"]
    assert tokenized["pixel_values"].dtype == torch.uint8
    assert torch.equal(tokenized["pixel_values"], with_cot["pixel_values"])
    for key in ("input_ids", "attention_mask", "mm_token_type_ids"):
        assert tokenized[key].shape == tokenized["input_ids"].shape
    text = processor.tokenizer.decode(tokenized["input_ids"][0])
    assert "Your task: output the future trajectory.<|im_end|>" in text
