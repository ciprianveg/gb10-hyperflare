# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU contracts for Kimi's optional dual-output BF16 provider path."""

import ast
import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from ignition.preparation.scratch import GraphBufferPool
from ignition.recipes.kimi3 import decoder
from ignition.recipes.kimi3.routing import REMOTE_ROUTE_ROWS


OVERLAY = Path(__file__).resolve().parents[2] / "patches/kimi3-dual-tc/gemm/bf16_gemv"
# Restoring the one changed import must reproduce the source file identified in
# the overlay README. Helper AST hashes cover only its copied tensor-core defs.
DUAL_TC_SOURCE_SHA256 = "71dc36717c3b85077be5ea36c030933edb602fbe372d11ffa13bb3211a4539c5"
HELPER_AST_SHA256 = {
    "_st_global_wb_v4_f32": "ea4b37dc2341bce4a7a872e162ea35a6e0d2c2234e398b019302108471098a50",
    "_ld_global_cg_v4_f32": "8b09d07e8f838c01cb075758e27d06acc02816f99e2006dd99706955f0a13a24",
    "_atomic_add_gpu_u32": "101a60928a5315f063016f2665c72ebcf5fd9a28583bbbaf1a47fe2f75380875",
    "_st_global_release_u32": "e2d157b144b0b299e593988bebd5cae203cb573a8a935a264584df37e7af2501",
    "_flat": "5939a02b2bfed6d40099179ff17bfeeeac27eb5f6bbbce614d4a84f7c9e72d22",
}


def _sizing_functions():
    tree = ast.parse((OVERLAY / "_dual_tc.py").read_text())
    names = {"dual_tc_split_k", "dual_tc_scratch_numel", "dual_tc_flags_numel"}
    body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    namespace = {}
    exec(compile(ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])), str(OVERLAY), "exec"), namespace)
    return {name: namespace[name] for name in names}


def _provider():
    calls = []
    compiles = []
    program = object()

    def run(x, w_a, w_b, out_a, out_b, scratch, flags, max_rows, split_k):
        calls.append((x, w_a, w_b, out_a, out_b, scratch, flags, max_rows, split_k))
        out_a.fill_(3)
        out_b.fill_(4)

    def compile_projection(*args):
        compiles.append(args)
        return program

    return SimpleNamespace(**_sizing_functions(), bf16_dual_gemv_out=run,
        compile_dual_tc_projection=compile_projection), calls, compiles, program


class _Plan:
    handle = 0

    def memory_requirements(self):
        return SimpleNamespace(scratch_nbytes=0)


class _Projection:
    def __init__(self, source, weight, output, *, name, **kwargs):
        self.source, self.weight, self.output = source, weight, output
        self.name, self.plan, self.calls = name, _Plan(), []

    def __call__(self, source):
        self.calls.append(source)
        self.output.fill_(2 if self.output.dtype == torch.float32 else 1)
        return self.output


class _Reduce:
    def __init__(self, source, output, **kwargs):
        self.output = output

    def __call__(self, *args):
        return self.output


class _Experts:
    def __init__(self, source, weights, ids, route_weights, output, **kwargs):
        self.output, self.plan = output, _Plan()

    def __call__(self):
        return self.output


class _Shared:
    def __init__(self, weights, source, **kwargs):
        self.concurrent = False
        self.output = torch.zeros_like(source)
        self.parallel_plans = kwargs.get("parallel_plans", ())

    def __call__(self, source):
        return self.output


class _Gather:
    def __init__(self, down, logits, correction, latent, weights, ids, **kwargs):
        self.down, self.logits, self.kwargs, self.calls = down, logits, kwargs, 0

    def __call__(self):
        self.calls += 1


def _make_moe(monkeypatch, *, provider=None, provider_loader=None, remote=True, device_supported=True,
              rows=4, hidden=128, latent=16, experts=32, world=1, source=None,
              down_weight=None, router_weight=None):
    projections, gathers, recorded = [], [], []
    loader = (lambda: provider) if provider_loader is None else provider_loader
    monkeypatch.setattr(decoder, "_load_dual_tc_provider", loader)
    # The traced call resolves the provider through the module slot, which the
    # real loader populates; keep it in sync with the fixture loader here.
    monkeypatch.setattr(decoder, "_DUAL_TC_PROVIDER", provider, raising=False)
    monkeypatch.setattr(decoder, "_dual_tc_device_supported", lambda device: device_supported)
    monkeypatch.setattr(decoder, "record_numeric_tensor", recorded.append)

    def projection(*args, **kwargs):
        value = _Projection(*args, **kwargs)
        projections.append(value)
        return value

    def gather(*args, **kwargs):
        value = _Gather(*args, **kwargs)
        gathers.append(value)
        return value

    monkeypatch.setattr(decoder, "prepare_projection", projection)
    monkeypatch.setattr(decoder, "UnquantizedProjection", projection)
    monkeypatch.setattr(decoder, "PreparedChunkedAllReduce", _Reduce)
    monkeypatch.setattr(decoder, "PreparedRoutedExperts", _Experts)
    monkeypatch.setattr(decoder, "PreparedRouteGather", gather)
    monkeypatch.setattr(decoder, "PreparedMLP", _Shared)
    monkeypatch.setattr(decoder, "rms_norm_columns", lambda *args, **kwargs: None)

    source = torch.zeros((rows, hidden), dtype=torch.bfloat16) if source is None else source
    weights = {
        "latent_up": torch.zeros((hidden, latent // world), dtype=torch.bfloat16),
        "latent_down_rows": (torch.zeros((latent // world, hidden), dtype=torch.bfloat16)
                             if down_weight is None else down_weight),
        "latent_norm": torch.ones((latent,), dtype=torch.bfloat16),
        "router": (torch.zeros((experts // world, hidden), dtype=torch.bfloat16)
                   if router_weight is None else router_weight),
        "correction": torch.zeros((experts,), dtype=torch.float32),
        "experts": object(),
        "shared": {},
    }
    config = SimpleNamespace(hidden=hidden, text={
        "routed_expert_hidden_size": latent,
        "num_experts": experts,
        "num_experts_per_token": 16,
        "rms_norm_eps": 1e-5,
        "routed_scaling_factor": 1.0,
    })
    storage = decoder.DecoderStorage({}, torch.arange(hidden // world), torch.zeros(1, dtype=torch.int32))
    buffers = {}
    operation = decoder.PreparedLatentMoE(weights, source, config, SimpleNamespace(world_size=world),
        runtime=object(), router_runtime=object(), coordinator=None, session=None, name="moe",
        workspace=None, buffers=buffers, storage=storage,
        route_runtime=SimpleNamespace(world_size=world), route_remote=remote)
    return operation, SimpleNamespace(weights=weights, buffers=buffers, storage=storage,
        projections=projections, gathers=gathers, recorded=recorded, source=source)


def test_overlay_preserves_source_module_and_only_the_required_helper_identities():
    ported = (OVERLAY / "_dual_tc.py").read_bytes()
    normalized = ported.replace(b"from ._dual_tc_memory import (", b"from ._tensor_core import (")
    assert normalized != ported
    assert hashlib.sha256(normalized).hexdigest() == DUAL_TC_SOURCE_SHA256
    assert not (OVERLAY / "_tensor_core.py").exists()

    tree = ast.parse((OVERLAY / "_dual_tc_memory.py").read_text())
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    assert set(functions) == set(HELPER_AST_SHA256)
    for name, expected in HELPER_AST_SHA256.items():
        identity = ast.dump(functions[name], include_attributes=False)
        assert hashlib.sha256(identity.encode()).hexdigest() == expected


def test_provider_loader_preserves_module_identity_and_rejects_incompatible_imports(monkeypatch):
    provider, _, _, _ = _provider()
    imports = []
    monkeypatch.setattr(decoder.importlib, "import_module",
        lambda name: imports.append(name) or provider)
    assert decoder._load_dual_tc_provider() is provider
    assert imports == ["b12x.gemm.bf16_gemv._dual_tc"]

    monkeypatch.setattr(decoder.importlib, "import_module", lambda name: SimpleNamespace())
    assert decoder._load_dual_tc_provider() is None

    def incompatible(name):
        raise RuntimeError("provider ABI mismatch")

    monkeypatch.setattr(decoder.importlib, "import_module", incompatible)
    assert decoder._load_dual_tc_provider() is None


def _layout_operands(rows=4, columns=128, n_a=16, n_b=32):
    return (torch.zeros((rows, columns), dtype=torch.bfloat16),
        torch.zeros((n_a, columns), dtype=torch.bfloat16),
        torch.zeros((n_b, columns), dtype=torch.bfloat16),
        torch.zeros((rows, n_a), dtype=torch.bfloat16),
        torch.zeros((rows, n_b), dtype=torch.float32))


@pytest.mark.parametrize("case", [
    "too_many_rows", "unsupported_k", "source_strided", "down_strided", "router_strided",
    "source_dtype", "router_dtype", "router_shape", "output_strided", "source_alignment",
])
def test_dual_tc_layout_gate_rejects_incompatible_operands(case):
    source, down, router, output, logits = _layout_operands()
    if case == "too_many_rows":
        source, down, router, output, logits = _layout_operands(rows=REMOTE_ROUTE_ROWS + 1)
    elif case == "unsupported_k":
        source, down, router, output, logits = _layout_operands(columns=60)
    elif case == "source_strided":
        source = torch.zeros((4, 256), dtype=torch.bfloat16)[:, ::2]
    elif case == "down_strided":
        down = torch.zeros((16, 256), dtype=torch.bfloat16)[:, ::2]
    elif case == "router_strided":
        router = torch.zeros((32, 256), dtype=torch.bfloat16)[:, ::2]
    elif case == "source_dtype":
        source = source.float()
    elif case == "router_dtype":
        router = router.float()
    elif case == "router_shape":
        router = torch.zeros((33, 128), dtype=torch.bfloat16)
    elif case == "output_strided":
        output = torch.zeros((4, 32), dtype=torch.bfloat16)[:, ::2]
    elif case == "source_alignment":
        source = torch.zeros(4 * 128 + 1, dtype=torch.bfloat16)[1:].view(4, 128)
        assert source.is_contiguous() and source.data_ptr() % 16 != 0
    assert not decoder._dual_tc_layout_supported(source, down, router, output, logits)


def test_dual_tc_layout_gate_accepts_supported_tails():
    operands = _layout_operands(rows=16, columns=512, n_a=17, n_b=31)
    assert decoder._dual_tc_layout_supported(*operands)


def test_remote_dual_tc_uses_existing_outputs_and_maximum_persistent_scratch(monkeypatch):
    provider, calls, compiles, program = _provider()
    operation, context = _make_moe(monkeypatch, provider=provider, rows=9, hidden=512, latent=32, experts=32)
    dual = operation.dual_tc
    assert dual is not None and operation.router_projection is None
    assert compiles == [(0, 9, 8, 32, 32, 512)]
    assert dual.program is program
    assert dual.down_output is operation.down.output
    assert dual.logits is context.gathers[0].logits
    assert dual.down_output is context.gathers[0].down
    assert dual.flags.numel() == provider.dual_tc_flags_numel(32, 32)
    assert dual.scratch.numel() == provider.dual_tc_scratch_numel(32, 32, REMOTE_ROUTE_ROWS, 8)
    assert dual.scratch.numel() == 8192
    assert torch.all(dual.flags == 0)
    assert operation.concurrent_down is None and operation.shared.parallel_plans == ()
    assert context.recorded == [context.weights["router"]]

    flags, scratch = dual.flags, dual.scratch
    monkeypatch.setattr(torch, "empty", lambda *args, **kwargs: (_ for _ in ()).throw(
        AssertionError("dual execution allocated a tensor")))
    operation(context.source)
    operation(context.source)
    assert len(calls) == 2 and operation.down.calls == []
    for call in calls:
        assert call[3] is operation.down.output and call[4] is dual.logits
        assert call[5] is scratch and call[6] is flags
        assert call[7:] == (9, 8)
    assert torch.all(operation.down.output == 3) and torch.all(dual.logits == 4)
    assert context.gathers[0].calls == 2
    assert dual.flags is flags and dual.scratch is scratch


def test_decoder_storage_reuses_persistent_flags_and_scratch_and_grows_without_rebinding():
    storage = decoder.DecoderStorage({}, torch.arange(4), torch.zeros(1, dtype=torch.int32))
    flags, scratch = storage.dual_tc_buffers(8, 1024, "cpu")
    assert flags.dtype == torch.uint32 and scratch.dtype == torch.float32
    assert torch.all(flags == 0)
    flags.fill_(7)
    same_flags, same_scratch = storage.dual_tc_buffers(4, 512, "cpu")
    assert same_flags is flags and same_scratch is scratch
    assert torch.all(flags == 7)  # Reuse does not add a reset; the kernel owns flag return.

    larger_flags, larger_scratch = storage.dual_tc_buffers(16, 2048, "cpu")
    assert larger_flags is not flags and larger_scratch is not scratch
    assert larger_flags.numel() == 16 and larger_scratch.numel() == 2048
    assert torch.all(larger_flags == 0) and torch.all(flags == 7)
    owners = storage.scratch_tensors()
    assert any(value is larger_flags for value in owners)
    assert any(value is larger_scratch for value in owners)
    with pytest.raises(ValueError, match="positive capacities"):
        storage.dual_tc_buffers(0, 1, "cpu")


def test_decoder_allocation_reserves_dual_scratch_before_stage_forks():
    pool = GraphBufferPool("cpu", chunk_bytes=4096)
    cursor = pool.cursor()
    config = SimpleNamespace(hidden=64, text={"routed_expert_hidden_size": 16, "num_experts": 32})
    shard = SimpleNamespace(world_size=1, partition=lambda width: (0, width))
    storage = decoder.DecoderStorage.allocate(config, shard, "cpu", allocator=cursor)
    flags = storage.scratch["dual_tc_flags"]
    scratch = storage.scratch["dual_tc_scratch"]
    sizing = _sizing_functions()
    split_k = sizing["dual_tc_split_k"](16, 32, 64, REMOTE_ROUTE_ROWS)
    assert flags.numel() == sizing["dual_tc_flags_numel"](16, 32)
    assert scratch.numel() == sizing["dual_tc_scratch_numel"](16, 32, REMOTE_ROUTE_ROWS, split_k)
    assert torch.all(flags == 0)

    stage = storage.stage_allocator("moe")
    stage_flags = stage.zeros((4,), torch.uint32)
    stage_scratch = stage.zeros((4,), torch.float32)
    assert stage_flags.data_ptr() >= flags.data_ptr() + flags.nbytes
    assert stage_scratch.data_ptr() >= scratch.data_ptr() + scratch.nbytes
    with pytest.raises(ValueError, match="not reserved"):
        storage.dual_tc_buffers(flags.numel() * 2, scratch.numel(), "cpu")


def test_missing_provider_preserves_exact_projection_fallback(monkeypatch):
    operation, context = _make_moe(monkeypatch, provider=None)
    assert operation.dual_tc is None and operation.router_projection is not None
    operation(context.source)
    assert len(operation.router_projection.calls) == 1
    assert len(operation.down.calls) == 1
    assert context.gathers[0].calls == 1
    assert torch.all(operation.down.output == 1) and torch.all(operation.router_projection.output == 2)


def test_provider_compile_signature_mismatch_preserves_projection_fallback(monkeypatch):
    provider, calls, _, _ = _provider()
    monkeypatch.setattr(provider, "compile_dual_tc_projection",
        lambda *args: (_ for _ in ()).throw(TypeError("incompatible signature")))
    operation, context = _make_moe(monkeypatch, provider=provider)
    assert operation.dual_tc is None
    operation(context.source)
    assert len(operation.router_projection.calls) == 1 and len(operation.down.calls) == 1
    assert calls == []


@pytest.mark.parametrize("remote,source_strided", [(False, False), (True, True)])
def test_provider_import_is_not_attempted_for_ineligible_routes_or_layouts(monkeypatch, remote, source_strided):
    imports = []

    def unexpected_import():
        imports.append(True)
        raise AssertionError("provider import preceded eligibility")

    source = torch.zeros((4, 256), dtype=torch.bfloat16)[:, ::2] if source_strided else None
    operation, _ = _make_moe(monkeypatch, provider_loader=unexpected_import, remote=remote, source=source)
    assert operation.dual_tc is None and imports == []
