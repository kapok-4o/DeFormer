# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Blocked inference (`DeFormer.set_low_memory`) gives the same outputs as the unblocked network."""
import pytest
import torch

from deformer.inference import Separator
from deformer.model import DeFormer, DeFormerConfig
from deformer.model.layers import ResidualAttention, ResidualMLP

SMALL = dict(segment_samples=44100, dims=[4, 16, 32], slot_width=32, n_demix_layers=1)


def random_model(device: str = "cpu") -> DeFormer:
    """A small DeFormer with every weight random (zero-init residual branches would hide the blocks)."""
    torch.manual_seed(0)
    model = DeFormer(DeFormerConfig(**SMALL))
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05 * torch.randn_like(p))
    return model.eval().to(device)


def run(model: DeFormer, x: torch.Tensor) -> torch.Tensor:
    """One forward pass without autograd, as the Separator runs it."""
    with torch.no_grad():
        return model(x)


def test_blocked_matches_unblocked():
    model = random_model()
    x = 0.1 * torch.randn(2, 2, SMALL["segment_samples"])
    ref = run(model, x)
    # One sequence and seven positions per block: every layer takes the blocked path.
    model.set_low_memory(score_bytes=1, mlp_rows=7)
    assert all(m.score_bytes == 1 for m in model.modules() if isinstance(m, ResidualAttention))
    assert all(m.chunk_rows == 7 for m in model.modules() if isinstance(m, ResidualMLP))
    torch.testing.assert_close(run(model, x), ref, atol=1e-5, rtol=1e-4)


def test_training_ignores_blocks():
    model = random_model().train()
    model.set_low_memory(score_bytes=1, mlp_rows=7)
    x = 0.1 * torch.randn(1, 2, SMALL["segment_samples"])
    model(x).square().mean().backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)


def test_separator_turns_blocks_on_for_cpu_only_when_asked_or_by_default():
    assert all(m.score_bytes is not None
               for m in Separator(random_model()).model.modules() if isinstance(m, ResidualAttention))
    assert all(m.score_bytes is None
               for m in Separator(random_model(), low_memory=False).model.modules()
               if isinstance(m, ResidualAttention))


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU")
def test_blocked_matches_unblocked_on_mps():
    model = random_model("mps")
    x = 0.1 * torch.randn(1, 2, SMALL["segment_samples"], device="mps")
    ref = run(model, x).cpu()
    # Blocks this small still split every attention layer, without the ~10^5 kernel launches
    # of the CPU test's 7-row MLP blocks (which exhaust Metal's command-buffer memory).
    model.set_low_memory(score_bytes=2**20, mlp_rows=4096)
    torch.testing.assert_close(run(model, x).cpu(), ref, atol=1e-4, rtol=1e-3)
    model.mps_bf16 = True
    assert torch.isfinite(run(model, x)).all()
