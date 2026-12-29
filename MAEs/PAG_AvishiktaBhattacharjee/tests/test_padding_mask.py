"""The particle padding mask must hide the empty slots, not favour them.

``nn.MultiheadAttention`` takes ``key_padding_mask`` as a boolean mask, where
``True`` marks a key that has to be ignored. The models built it with
``.float()``, so PyTorch added 1.0 to the attention score of every empty slot
instead of masking it. The empty slots then drew more attention than the real
particles, and a jet changed its prediction depending on how many empty slots
it was padded with.

These tests pad one jet to two lengths and expect the same prediction.
"""

from typing import Dict

import pytest
import torch
from torch import Tensor

from src.models import LorentzParT, ParticleTransformer
from src.configs import LorentzParTConfig, ParticleTransformerConfig
from src.utils import set_seed

PARTICLES = 6
MAX_PARTICLES = 32


def _jet(batch_size: int = 2, particles: int = PARTICLES, seed: int = 1) -> Tensor:
    """A batch of jets with a non-zero energy in every real particle slot."""
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(batch_size, particles, 4, generator=generator)
    x[..., 3] = x[..., 3].abs() + 1.0  # zero energy marks an empty slot
    return x


def _pad_to(x: Tensor, num_slots: int) -> Tensor:
    """The same jets padded with zero-energy slots up to ``num_slots``."""
    padded = torch.zeros(x.size(0), num_slots, x.size(2))
    padded[:, : x.size(1)] = x
    return padded


def _part_config() -> ParticleTransformerConfig:
    return ParticleTransformerConfig(
        num_classes=10,
        embed_dim=64,
        num_heads=4,
        num_layers=2,
        num_cls_layers=1,
        num_mlp_layers=1,
        hidden_dim=32,
        dropout=0.0,
        expansion_factor=2,
        pair_embed_dims=[8, 8],
        max_num_particles=MAX_PARTICLES,
        num_particle_features=4,
        mask=False,
    )


def _lorentz_config() -> LorentzParTConfig:
    return LorentzParTConfig(
        num_classes=10,
        embed_dim=64,
        num_heads=4,
        num_layers=2,
        num_cls_layers=1,
        num_mlp_layers=1,
        hidden_dim=32,
        hidden_mv_channels=4,
        in_s_channels=1,
        out_s_channels=1,
        hidden_s_channels=4,
        attention={},
        mlp={},
        reinsert_mv_channels=None,
        reinsert_s_channels=None,
        dropout=0.0,
        expansion_factor=2,
        max_num_particles=MAX_PARTICLES,
        num_particle_features=4,
        pair_embed_dims=[8, 8],
        mask=False,
    )


@pytest.mark.parametrize("num_slots", [16, MAX_PARTICLES])
def test_particle_transformer_ignores_padding_slots(num_slots: int):
    set_seed(0)
    model = ParticleTransformer(_part_config()).eval()
    x = _jet()

    with torch.no_grad():
        short = model(_pad_to(x, PARTICLES))
        long = model(_pad_to(x, num_slots))

    assert torch.allclose(short, long, atol=1e-5), (
        f"padding the same jet to {num_slots} slots changed the prediction by "
        f"{(short - long).abs().max().item():.3g}"
    )


def test_lorentz_part_ignores_padding_slots():
    set_seed(0)
    model = LorentzParT(_lorentz_config()).eval()
    x = _jet()

    with torch.no_grad():
        short = model(_pad_to(x, PARTICLES))
        long = model(_pad_to(x, MAX_PARTICLES))

    assert torch.allclose(short, long, atol=1e-5), (
        "padding the same jet changed the prediction by "
        f"{(short - long).abs().max().item():.3g}"
    )


def test_masked_particles_are_still_attended():
    """``mask_idx`` clears the mask on a slot, so it keeps taking part."""
    set_seed(0)
    model = ParticleTransformer(_part_config()).eval()
    x = _pad_to(_jet(), 16)
    mask_idx = torch.tensor([[10], [11]])  # an empty slot in each jet

    with torch.no_grad():
        masked = model(x, mask_idx)
        unmasked = model(x)

    assert torch.isfinite(masked).all()
    assert not torch.allclose(masked, unmasked)
