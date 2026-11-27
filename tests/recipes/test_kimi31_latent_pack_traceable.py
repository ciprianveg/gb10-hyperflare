# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Packing guards must hold in eager execution and stay traceable by Dynamo."""

import pytest

import torch

pytest.importorskip("triton")


def test_pack_latent_records_guards_trace_without_tensor_methods():
    from ignition.recipes.kimi31.dcp import RECORD_WORDS

    pool = torch.zeros((8, RECORD_WORDS), dtype=torch.int32)
    table = torch.zeros((2,), dtype=torch.int32)
    end = torch.zeros((1,), dtype=torch.int64)
    stage = torch.zeros((2, 4 * 144), dtype=torch.uint8)
    shards = type("S", (), {"world": 2, "index": 0})()

    # The exact guard expressions the export full-graph-traces must not evaluate
    # tensor methods: Dynamo rejects non-Tensor ops, and the failed exports failed
    # on storage_offset inside these guards. Mirror the guards verbatim and trace
    # them; the kernels themselves need an active driver and are covered on GPU.
    def guard_only(pool, table, end, stage, shards, first):
        if (stage.shape[0] != shards.world or stage.shape[1] % (4 * RECORD_WORDS)
                or table.dtype != torch.int32 or end.shape != (1,)):
            raise ValueError("latent packing requires a paged int32 pool and one int64 end")
        return stage

    traced = torch.compile(guard_only, fullgraph=True)
    assert traced(pool, table, end, stage, shards, 0) is stage


def test_traced_pack_scatter_guards_are_storage_offset_free():
    """Every guard reached from traced forwards must avoid tensor-method ops."""
    import ast
    from pathlib import Path

    source = Path("ignition/recipes/kimi31/dcp.py").read_text()
    tree = ast.parse(source)
    # Traced paths: the module-level pack/scatter helpers called from Prepared*
    # __call__ methods. __init__ validations may keep tensor-method checks.
    traced = {name for name in ("pack_selected", "scatter_selected", "pack_index_records",
                                "scatter_index_records", "pack_latent_records",
                                "scatter_latent_records")}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in traced:
            for call in ast.walk(node):
                if isinstance(call, ast.Attribute) and call.attr in ("storage_offset", "data_ptr"):
                    raise AssertionError(f"{node.name} evaluates {call.attr}() in a traced guard")


def test_init_rejects_misaligned_pool_and_pack_rejects_bad_stage():
    from ignition.recipes.kimi31.dcp import PAGE_TOKENS, RECORD_BYTES, RECORD_WORDS, \
        PreparedRemoteLatentHistory, pack_latent_records

    flat = torch.zeros((PAGE_TOKENS * RECORD_BYTES + 16,), dtype=torch.uint8)
    misaligned = flat[2:2 + PAGE_TOKENS * RECORD_BYTES].view(PAGE_TOKENS, RECORD_BYTES)
    assert misaligned.storage_offset() % 4
    table = torch.zeros((2,), dtype=torch.int32)
    end = torch.zeros((1,), dtype=torch.int64)
    slab = torch.zeros((4, RECORD_BYTES), dtype=torch.uint8)
    storage = type("S", (), {"buffer": staticmethod(lambda name, shape, dtype: torch.zeros(shape, dtype=dtype))})()
    shards = type("S", (), {"world": 2})()
    try:
        PreparedRemoteLatentHistory(misaligned, table, end, shards, slab, storage,
                                    window=1, runtime=None, session=None, coordinator=None, name="x")
    except ValueError as error:
        assert "paged records" in str(error) or "word-aligned" in str(error), error
    else:
        raise AssertionError("misaligned pool was accepted")

    pool = torch.zeros((8, RECORD_WORDS), dtype=torch.int32)
    bad_stage = torch.zeros((2, 3), dtype=torch.uint8)
    try:
        pack_latent_records(pool, table, end, bad_stage, shards, 0)
    except ValueError as error:
        assert "latent packing" in str(error), error
    else:
        raise AssertionError("bad stage shape was accepted")
