# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Regression coverage for the v1 windowed-prefill fast paths."""

from types import SimpleNamespace

import torch

from ignition.recipes.kimi31 import attention
from ignition.recipes.kimi31.dcp import ContextShards, RECORD_BYTES, TOPK
from ignition.recipes.kimi31.query_selection import query_sharding_eligible


def test_query_sharding_eligibility_restores_declared_history_midrange():
    metadata = SimpleNamespace(starts=torch.tensor([0], dtype=torch.int32))
    complete = SimpleNamespace(remote=True, index_staging=None, index_records=object(),
                               index_columns=object(), selections=object())
    assert not query_sharding_eligible(1023, metadata, complete)
    assert query_sharding_eligible(1024, metadata, complete)
    assert query_sharding_eligible(3584, metadata, complete)
    assert query_sharding_eligible(4096, metadata, None)
    for missing in ("index_records", "index_columns", "selections"):
        context = SimpleNamespace(**{**vars(complete), missing: None})
        assert not query_sharding_eligible(1024, metadata, context)
    context = SimpleNamespace(**{**vars(complete), "remote": False})
    assert not query_sharding_eligible(1024, metadata, context)
    context = SimpleNamespace(**{**vars(complete), "remote": False, "index_staging": object()})
    assert query_sharding_eligible(1024, metadata, context)


def test_windowed_remote_prefill_addresses_staged_records_without_gather(monkeypatch):
    rows = 128

    def projection(self, weights, source, metadata, cache, **kwargs):
        self.absorbed = torch.zeros((rows, 6, RECORD_BYTES), dtype=torch.bfloat16)
        self.attended = torch.zeros((rows, 6, 512), dtype=torch.bfloat16)
        self.query_norm = torch.zeros((rows, 1536), dtype=torch.bfloat16)
        self.buffer = lambda name, dtype: torch.zeros(rows, dtype=dtype)

    dense_calls = []
    gather_calls = []
    monkeypatch.setattr(attention.PreparedMLAProjection, "__init__", projection)
    monkeypatch.setattr(attention.PreparedDSA, "_prepare_remote_exchange", lambda *args, **kwargs: None)
    monkeypatch.setattr(attention, "PreparedDSAIndexer", lambda *args, **kwargs:
                        SimpleNamespace(bounds=((0, rows),), selections={}, sharded=object(),
                                        local_plans=()))
    monkeypatch.setattr(attention, "PreparedDenseMLA", lambda *args, **kwargs:
                        dense_calls.append((args, kwargs)) or SimpleNamespace(plan=None))
    monkeypatch.setattr(attention, "PreparedPeerRecordGather", lambda *args, **kwargs:
                        gather_calls.append((args, kwargs)) or SimpleNamespace(plan=None))
    monkeypatch.setattr(attention, "PreparedAllGather", lambda *args, **kwargs:
                        SimpleNamespace(output=args[1], dependencies=[], plan=None,
                                        single=False, roce=False))
    constants = SimpleNamespace(starts=torch.arange(rows + 1, dtype=torch.int32),
        pages=torch.arange(rows * TOPK, dtype=torch.int32).view(rows, TOPK), scale=torch.ones(1))
    staged = torch.zeros((rows, TOPK, RECORD_BYTES), dtype=torch.uint8)
    context = SimpleNamespace(shards=ContextShards.on(0, 16, "cpu"), attention_constants=constants,
                              heads=object(), coordinator=None, remote=True, window_records=rows,
                              staged_records=staged, staged_address=0)
    cache = torch.zeros((1, 128, RECORD_BYTES), dtype=torch.float8_e4m3fn)
    operation = attention.PreparedDSA({}, torch.zeros((rows, 8)), None, cache,
        index_cache=torch.zeros((2, 64 * 132), dtype=torch.uint8), eps=1e-5, mode="prefill",
        session=None, name="attention", workspace=SimpleNamespace(overlap=False),
        buffers={}, context=context, peers=torch.zeros(16, dtype=torch.int64))

    part = operation.parts[rows]
    assert "gather" not in part
    assert not gather_calls
    args, kwargs = dense_calls[0]
    records, pages = args[1], args[3]
    assert records.data_ptr() == staged.data_ptr()
    assert records.numel() == staged.numel()
    assert pages is part["slots"]
    assert kwargs["caps"].num_cache_pages == staged.numel() // RECORD_BYTES
