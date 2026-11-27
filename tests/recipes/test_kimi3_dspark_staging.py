# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU checks for DSpark circular-window semantics and fused launch geometry."""

from types import SimpleNamespace

import torch


def test_eager_window_reference_wraps_history_and_zeroes_inactive_rows():
    from ignition.recipes.kimi3.dspark import stage_windows

    rows, window, heads, dim = 2, 8, 2, 4
    history = torch.arange(3 * window * heads * dim).view(3, window, heads, dim)
    original = history.clone()
    values = 1000 + torch.arange(rows * 3 * heads * dim).view(rows * 3, heads, dim)
    metadata = SimpleNamespace(
        starts=torch.tensor([9, 7]),
        lengths=torch.tensor([3, 0], dtype=torch.int32),
        state_rows=torch.tensor([2, 1]),
        query_start_loc=torch.tensor([0, 3, 6], dtype=torch.int32),
    )
    output = torch.empty((rows, 128, heads, dim), dtype=values.dtype)
    stage_windows(history, values, output, metadata)

    expected = torch.zeros_like(output).view(rows, 128, heads, dim)
    for request in range(rows):
        start = metadata.starts[request].item()
        length = metadata.lengths[request].item()
        prefix = min(start, window)
        for offset in range(prefix + length) if length else ():
            if offset < prefix:
                position = (start - prefix + offset) % window
                expected[request, offset] = history[metadata.state_rows[request], position]
            else:
                current = metadata.query_start_loc[request] + offset - prefix
                expected[request, offset] = values[current]
    torch.testing.assert_close(output, expected.view_as(output), rtol=0, atol=0)
    assert not output[1].any()
    torch.testing.assert_close(history, original, rtol=0, atol=0)


def test_fused_window_launch_binds_separate_current_values_and_real_strides(monkeypatch):
    from ignition.recipes.kimi3 import dspark

    rows, window, tokens, heads, dim, padded = 2, 16, 6, 2, 64, 128
    key_cache = torch.zeros((3, window, heads, 96), dtype=torch.bfloat16)[..., :dim]
    value_cache = torch.zeros((3, window, heads, 80), dtype=torch.bfloat16)[..., :dim]
    key = torch.zeros((tokens, heads, 96), dtype=torch.bfloat16)[..., :dim]
    value = torch.zeros((tokens, heads, 80), dtype=torch.bfloat16)[..., :dim]
    staged_key = torch.zeros((rows, 128, heads, padded), dtype=torch.bfloat16)
    staged_value = torch.zeros((rows, 128, heads, padded + 32), dtype=torch.bfloat16)[..., :padded]
    lengths = torch.empty(rows, dtype=torch.int32)
    metadata = SimpleNamespace(
        starts=torch.tensor([17, 19]),
        lengths=torch.tensor([3, 0], dtype=torch.int32),
        state_rows=torch.tensor([0, 2]),
        query_start_loc=torch.tensor([0, 3, 6], dtype=torch.int32),
    )
    prepared = object()
    calls = []

    def prepare(kernel, args, grid, **options):
        calls.append((kernel, args, grid, options))
        return prepared

    monkeypatch.setattr(dspark, "prepare_triton", prepare)
    result = dspark._prepare_draft_stage_kv_windows(
        key_cache, value_cache, key, value, staged_key, staged_value, lengths, metadata, window)

    assert result is prepared
    assert len(calls) == 1
    kernel, args, grid, options = calls[0]
    assert kernel is dspark._draft_stage_kv_windows
    assert grid == (rows, 128 // dspark.POS_BLOCK, 1)
    expected_tensors = (key_cache, value_cache, key, value, metadata.starts, metadata.lengths,
                        metadata.state_rows, metadata.query_start_loc, staged_key, staged_value, lengths)
    assert all(actual is expected for actual, expected in
               zip(args[:len(expected_tensors)], expected_tensors, strict=True))
    expected_strides = (*key_cache.stride(), *value_cache.stride(), *key.stride(), *value.stride(),
                        *staged_key.stride(), *staged_value.stride())
    assert args[len(expected_tensors):] == expected_strides
    assert options == dict(TOKENS=tokens, WINDOW=window, CAPACITY=128, KV_HEADS=heads, HEAD_DIM=dim,
                           PADDED_HEAD_DIM=padded, POS_BLOCK=16, num_warps=2)
