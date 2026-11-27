# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""GPU parity and replay checks for prepared DSpark K/V window staging."""

import os
from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="requires FLARE_RUN_CUDA_TESTS=1 and an explicitly assigned CUDA device",
)


def _device():
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        pytest.fail("assign one CUDA device explicitly")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    return torch.device("cuda:0")


def _fixture():
    from ignition.recipes.kimi3 import dspark

    device = _device()
    rows, window, tokens, heads, dim = 2, 16, 6, 2, 64
    shape = (rows, 128, heads, dspark.PADDED_HEAD)
    key_cache = torch.randn((3, window, heads, dim), device=device).bfloat16()
    value_cache = torch.randn((3, window, heads, dim), device=device).bfloat16()
    key = torch.randn((tokens, heads, dim), device=device).bfloat16()
    value = torch.randn((tokens, heads, dim), device=device).bfloat16()
    staged_key = torch.full(shape, 23, dtype=torch.bfloat16, device=device)
    staged_value = torch.full(shape, 29, dtype=torch.bfloat16, device=device)
    lengths = torch.full((rows,), -1, dtype=torch.int32, device=device)
    metadata = SimpleNamespace(
        starts=torch.tensor([17, 19], device=device),
        lengths=torch.tensor([3, 0], dtype=torch.int32, device=device),
        state_rows=torch.tensor([2, 0], device=device),
        query_start_loc=torch.tensor([0, 3, 6], dtype=torch.int32, device=device),
    )
    launch = dspark._prepare_draft_stage_kv_windows(
        key_cache, value_cache, key, value, staged_key, staged_value, lengths, metadata, window)
    return SimpleNamespace(
        dspark=dspark, key_cache=key_cache, value_cache=value_cache, key=key, value=value,
        staged_key=staged_key, staged_value=staged_value, lengths=lengths, metadata=metadata,
        reference_key=torch.empty((rows, 128, heads, dim), dtype=torch.bfloat16, device=device),
        reference_value=torch.empty((rows, 128, heads, dim), dtype=torch.bfloat16, device=device),
        launch=launch, window=window, dim=dim,
    )


def _check_matches_eager(f):
    f.dspark.stage_windows(f.key_cache, f.key, f.reference_key, f.metadata)
    f.dspark.stage_windows(f.value_cache, f.value, f.reference_value, f.metadata)
    expected_lengths = f.metadata.starts.clamp(max=f.window).int() + f.metadata.lengths
    torch.testing.assert_close(f.staged_key[..., :f.dim], f.reference_key, rtol=0, atol=0)
    torch.testing.assert_close(f.staged_value[..., :f.dim], f.reference_value, rtol=0, atol=0)
    torch.testing.assert_close(f.staged_key[..., f.dim:], torch.zeros_like(f.staged_key[..., f.dim:]), rtol=0, atol=0)
    torch.testing.assert_close(f.staged_value[..., f.dim:], torch.zeros_like(f.staged_value[..., f.dim:]),
                               rtol=0, atol=0)
    torch.testing.assert_close(f.lengths, expected_lengths, rtol=0, atol=0)


@torch.no_grad()
def test_fused_staging_ring_wrap_zero_length_padding_and_history_immutability():
    f = _fixture()
    original = tuple(tensor.clone() for tensor in (f.key_cache, f.value_cache, f.key, f.value))

    f.launch()
    torch.cuda.synchronize(f.key.device)

    _check_matches_eager(f)
    assert not f.staged_key[1].any() and not f.staged_value[1].any()
    for tensor, expected in zip((f.key_cache, f.value_cache, f.key, f.value), original, strict=True):
        torch.testing.assert_close(tensor, expected, rtol=0, atol=0)


@torch.no_grad()
def test_compiled_staging_replay_uses_live_metadata_without_allocation_growth():
    from ignition.preparation.compilation import compile_forward

    f = _fixture()
    original_history = (f.key_cache.clone(), f.value_cache.clone())
    compiled = compile_forward(f.launch)
    compiled()
    torch.cuda.synchronize(f.key.device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        compiled()

    cases = (([17, 19], [3, 0]), ([31, 5], [2, 1]), ([16, 0], [0, 3]))
    for starts, lengths in cases:
        f.metadata.starts.copy_(torch.tensor(starts, device=f.key.device))
        f.metadata.lengths.copy_(torch.tensor(lengths, dtype=torch.int32, device=f.key.device))
        f.key.copy_(torch.randn(f.key.shape, device=f.key.device).bfloat16())
        f.value.copy_(torch.randn(f.value.shape, device=f.value.device).bfloat16())
        original_current = (f.key.clone(), f.value.clone())
        f.staged_key.fill_(23)
        f.staged_value.fill_(29)
        f.lengths.fill_(-1)
        before = torch.cuda.memory_stats(f.key.device)["allocation.all.allocated"]

        graph.replay()
        torch.cuda.synchronize(f.key.device)

        assert torch.cuda.memory_stats(f.key.device)["allocation.all.allocated"] == before
        _check_matches_eager(f)
        for tensor, expected in zip((f.key, f.value), original_current, strict=True):
            torch.testing.assert_close(tensor, expected, rtol=0, atol=0)
        for tensor, expected in zip((f.key_cache, f.value_cache), original_history, strict=True):
            torch.testing.assert_close(tensor, expected, rtol=0, atol=0)
