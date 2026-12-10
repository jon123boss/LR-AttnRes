from dataclasses import asdict

import pytest
import torch

from checkpoint_config import model_config_from_checkpoint
from idlr_routing import DepthQueries
from model import ModelConfig, OBPM


def build(variant, *, blocks=2):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        return OBPM(ModelConfig(
            block_size=8, vocab_size=24, n_layer=3, n_head=2, n_embd=16,
            mlp_hidden_dim=24, norm_pos="before", attnres_num_blocks=blocks,
            lrid_rank=4, depth_query_variant=variant,
        ))


def test_zero_gain_matches_static_and_learns_offdiagonal_terms():
    static = build("paper-block")
    dense = build("latest-dense-query")
    x = torch.arange(8).reshape(1, 8)
    expected, _ = static(x, use_cache=True)
    actual = dense(x)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    actual.square().mean().backward()
    offdiagonal = dense.transformer.depth_queries.gain_offdiagonal
    assert torch.isfinite(offdiagonal.grad).all() and offdiagonal.grad.abs().max() > 0
    restored = OBPM(model_config_from_checkpoint(asdict(dense.config)))
    restored.load_state_dict(dense.state_dict())
    torch.testing.assert_close(restored(x), expected, atol=0, rtol=0)


def test_aligned_boundaries_and_historical_cadence():
    aligned = build("boundary-aligned-zero-ab", blocks=4)
    old = build("boundary-zero-ab")
    assert aligned.depth_history_ends == aligned.depth_boundaries == (2, 3, 5, 6)
    assert aligned.config.depth_query_cadence is None
    assert old.depth_boundaries == ()
    assert old.config.depth_query_cadence == 8


@pytest.mark.parametrize("variant", ["no-a", "no-b", "scalar-a", "scalar-b", "shared-a", "shared-b"])
def test_affine_query_ablations(variant):
    router = DepthQueries(variant, rank=4, sites=3)
    source = torch.ones(1, 4, 16)
    values = [source, -source]
    router(2, values, source).square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in router.parameters())


@pytest.mark.parametrize("rank", [7, 8])
def test_bias_outside_split_features(rank):
    config = ModelConfig(
        block_size=8, vocab_size=24, n_layer=3, n_head=2, n_embd=16,
        mlp_hidden_dim=24, norm_pos="before", attnres_num_blocks=4,
        lrid_rank=rank, depth_query_variant="boundary-aligned-bias-outside",
    )
    router = OBPM(config).transformer.depth_queries
    source = torch.randn(2, 3, config.n_embd)
    torch.testing.assert_close(router.query(1, source), torch.zeros(2, 3, rank))
    with torch.no_grad():
        router.gain[0].fill_(0.5)
        router.bias[0].fill_(0.3)
    features = source[..., -2 * rank:-rank]
    normed = torch.nn.functional.rms_norm(features, (rank,), eps=torch.finfo(torch.float32).eps)
    torch.testing.assert_close(router.query(1, source), 0.3 + 0.5 * normed / rank**0.5)
    assert router.scale == 1.0
