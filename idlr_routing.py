"""Static and input-dependent depth reads for the paper's block-sum recipe."""

from dataclasses import dataclass, replace
import math

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class QueryRecipe:
    source: str = "boundary"
    layout: str = "split"
    gain: str = "vector"
    bias: str = "vector"
    bias_init_std: float = 0.02
    rms: bool = True
    share_gain: bool = False
    share_bias: bool = False
    aligned: bool = False
    grouped: bool = False
    scale_bias: bool = False
    unit_scale: bool = False
    full_history: bool = False
    bias_outside: bool = False


_HISTORICAL = QueryRecipe()
_ZERO = replace(_HISTORICAL, bias_init_std=0.0)
_ALIGNED = replace(_ZERO, aligned=True, grouped=True)
_STATIC = replace(_ZERO, source="static", layout="shared_tail", gain="absent", rms=False, unit_scale=True)
_ALIGNED_RAW = replace(_ALIGNED, rms=False)
_BIAS_OUTSIDE = replace(_ALIGNED_RAW, unit_scale=True, bias_outside=True)
_LATEST_RAW = replace(_ZERO, source="latest", rms=False, unit_scale=True)

RECIPES = {
    "paper-block": _STATIC,
    "paper-full": replace(_STATIC, full_history=True),
    "boundary": _HISTORICAL,
    "latest": replace(_HISTORICAL, source="latest"),
    "shared-tail": replace(_HISTORICAL, layout="shared_tail"),
    "no-a": replace(_HISTORICAL, gain="absent"),
    "no-b": replace(_HISTORICAL, bias="absent"),
    "no-rms": replace(_HISTORICAL, rms=False),
    "shared-a": replace(_HISTORICAL, share_gain=True),
    "shared-b": replace(_HISTORICAL, share_bias=True),
    "scalar-a": replace(_HISTORICAL, gain="scalar"),
    "scalar-b": replace(_HISTORICAL, bias="scalar"),
    "boundary-zero-ab": _ZERO,
    "boundary-zero-ab-no-rms": replace(_ZERO, rms=False),
    "boundary-aligned-zero-ab": _ALIGNED,
    "boundary-aligned-bias-outside": _BIAS_OUTSIDE,
    "boundary-aligned-bias-outside-direct": replace(_BIAS_OUTSIDE, grouped=False),
    "boundary-aligned-zero-ab-direct": replace(_ALIGNED, grouped=False),
    "boundary-aligned-zero-ab-no-rms": _ALIGNED_RAW,
    "boundary-aligned-zero-ab-no-rms-unit-scale": replace(_ALIGNED_RAW, unit_scale=True),
    "boundary-aligned-zero-ab-no-rms-bias-scale": replace(_ALIGNED_RAW, scale_bias=True),
    "latest-zero-ab-no-rms-unit-scale": _LATEST_RAW,
    "latest-dense-query": replace(_LATEST_RAW, gain="dense"),
}

EPS = torch.finfo(torch.float32).eps
ROUTED_FAST_VERSION = "2.2.2.dev0"
_REPLAY = {"boundary-zero-ab", "boundary-zero-ab-no-rms"}


def depth_block_ends(writes, blocks):
    if not 1 <= blocks <= writes:
        raise ValueError("attnres_num_blocks must be between 1 and the number of writes")
    return tuple((writes * i + blocks - 1) // blocks for i in range(1, blocks + 1))


def block_sizes(ends):
    return tuple(end - start for start, end in zip((0, *ends), ends))


def resolve_depth_cadence(variant, ends, cadence):
    if RECIPES[variant].aligned:
        sizes = block_sizes(ends)
        aligned = sizes[0] if len(set(sizes)) == 1 else None
        if cadence is not None and cadence != aligned:
            raise ValueError("Aligned query cadence is determined by the history blocks")
        return aligned
    cadence = 8 if cadence is None else cadence
    if cadence < 1 or (variant in _REPLAY and cadence != 8):
        raise ValueError("Depth query cadence must be positive and fixed at 8 for the replay recipes")
    return cadence


def cuda_routing():
    # The module version is a static attribute during full-graph capture.
    try:
        from attnres import __version__ as installed
    except ImportError as error:
        raise RuntimeError(f"CUDA depth-query recipes require fast-attnres=={ROUTED_FAST_VERSION}") from error
    if installed != ROUTED_FAST_VERSION:
        raise RuntimeError(f"CUDA depth-query recipes require fast-attnres=={ROUTED_FAST_VERSION}")
    from attnres.routing import RoutingTransform, attnres_routed

    return RoutingTransform, attnres_routed


class DepthQueries(nn.Module):
    def __init__(self, variant, rank, sites):
        super().__init__()
        self.recipe = RECIPES[variant]
        self.rank = rank
        self.scale = 1.0 if self.recipe.unit_scale else rank**-0.5
        self.gain = self._parameter(self.recipe.gain, self.recipe.share_gain, sites)
        self.bias = self._parameter(self.recipe.bias, self.recipe.share_bias, sites)
        if self.bias is not None and self.recipe.bias_init_std:
            with torch.random.fork_rng(devices=[]):
                nn.init.normal_(self.bias, std=self.recipe.bias_init_std)
        if self.recipe.gain == "dense":
            self.gain_offdiagonal = nn.Parameter(torch.zeros(sites, rank, rank - 1))
            other = ~torch.eye(rank, dtype=torch.bool)
            columns = torch.arange(rank).expand(rank, rank)[other].reshape(rank, rank - 1)
            self.register_buffer("mixing_columns", columns, persistent=False)

    def _parameter(self, kind, shared, sites):
        if kind == "absent":
            return None
        return nn.Parameter(torch.zeros(1 if shared else sites, 1 if kind == "scalar" else self.rank))

    def query(self, site, source):
        recipe = self.recipe
        bias = 0.0 if self.bias is None else self.bias[0 if recipe.share_bias else site - 1].float()
        if recipe.source == "static":
            return bias
        if recipe.scale_bias:
            bias = bias * math.sqrt(self.rank)
        gain = 1.0 if self.gain is None else self.gain[0 if recipe.share_gain else site - 1].float()
        rank = self.rank
        features = self.query_features(source)
        query = features * gain + bias
        if recipe.gain == "dense":
            offdiagonal = self.gain_offdiagonal[site - 1].float()
            matrix = offdiagonal.new_zeros(rank, rank).scatter(1, self.mixing_columns, offdiagonal)
            query = query + F.linear(features, matrix) * (rank - 1)**-0.5
        return F.rms_norm(query, (rank,), eps=EPS) if recipe.rms else query

    def query_features(self, source):
        rank = self.rank
        features = source[..., -rank:] if self.recipe.layout == "shared_tail" else source[..., -2 * rank:-rank]
        features = features.float()
        if self.recipe.bias_outside:
            features = F.rms_norm(features, (rank,), eps=EPS) * rank**-0.5
        return features

    def forward(self, site, values, source):
        if len(values) == 1:
            return values[0]
        with torch.autocast(device_type=values[0].device.type, enabled=False):
            query = self.query(site, source)
            if values[0].is_cuda:
                transform, read = cuda_routing()
                static = self.recipe.source == "static"
                return read(
                    values, rank=self.rank, layout="shared_tail",
                    query=transform(a=0.0, b=query, rms_norm=False)
                    if static else transform(rms_norm=False),
                    query_input=None if static else query, eps=EPS, scale=self.scale,
                    backend="triton",
                )
            packed = torch.stack(values).float()
            keys = F.rms_norm(packed[..., -self.rank:], (self.rank,), eps=EPS)
            scores = (keys * query).sum(-1) * self.scale
            mixed = (scores.softmax(dim=0).unsqueeze(-1) * packed).sum(dim=0)
            return mixed.to(values[0].dtype)

    def forward_block(self, start, end, completed, source, writers):
        cuda_routing()
        from attnres._kernels.idlr_block_training import train_source_block

        # Read zero has a sole source, so there is no learned row for it.
        first = max(1, start)
        if first == end:
            queries = source.new_zeros((1, source.numel() // source.size(-1), self.rank),
                                       dtype=torch.float32)
        elif self.recipe.bias_outside:
            features = self.query_features(source).reshape(-1, self.rank)
            gain = self.gain[first - 1:end - 1, None, :].float()
            bias = self.bias[first - 1:end - 1, None, :].float()
            queries = features * gain + bias
        else:
            queries = torch.stack([self.query(site, source).flatten(0, -2) for site in range(first, end)])
        if start == 0 and first < end:
            queries = torch.cat((queries.new_zeros((1, *queries.shape[1:])), queries))
        return train_source_block(
            completed, queries, None, None, writers, EPS, self.scale,
            rms_norm=True, query_at=None, group_history_grad=True,
        )
