# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Kimi K3.1 GQA DSpark selective body MXFP8: plan forwarding, draft storage, and rejection."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

from ignition.components.parallel import TensorParallelShard
from ignition.components.weights import MLPWeights
from b12x.gemm.blockscaled._linear import MXFP8LinearWeight
from ignition.recipes.kimi3 import weights
from ignition.recipes.kimi3.config import ModelConfig
from ignition.recipes.kimi3.dspark_weights import DraftLayerWeights, DraftWeights, weight_shapes, weight_extents
from ignition.recipes.kimi31 import recipe
from ignition.recipes.kimi31.gqa_dspark_config import DSparkGQAConfig

FIXTURE = Path(__file__).parents[1] / "fixtures/final_dspark"


def target_config():
    return ModelConfig.from_dict(json.loads((FIXTURE / "target-config.json").read_text()))


def final_draft():
    return DSparkGQAConfig.load(FIXTURE, target_config())


def plan(scope="kda-input", body="mxfp8", **speculation):
    return NS(context_parallel=True,
              speculation=replace(recipe.RECIPE.speculation, draft_tokens=6,
                                  draft_body_quantization=body, **speculation),
              online_mxfp8=True, online_mxfp8_scope=scope, hub_cache=None)


def stage_snapshot(root):
    (root / recipe.DSPARK_DIRECTORY).mkdir(parents=True)
    (root / recipe.DSPARK_DIRECTORY / "config.json").write_text((FIXTURE / "config.json").read_text())


def test_plan_forwards_body_mxfp8_without_dflash2(tmp_path, monkeypatch):
    """Production plan semantics reach prepare_kimi with the GQA draft and body mxfp8."""
    root = tmp_path / "snapshot"
    root.mkdir()
    (root / "config.json").write_text((FIXTURE / "target-config.json").read_text())
    stage_snapshot(root)
    received = []
    monkeypatch.setattr(recipe, "prepare_kimi", lambda snapshot, plan, **kwargs: received.append(kwargs))

    recipe.prepare(root, plan(), compile_forwards=False, kernel_cache=None, progress=None,
                   core_storage=None, ranks=None)
    assert received == [dict(compile_forwards=False, kernel_cache=None, progress=None,
        retain_graphs=False, core_storage=None, ranks=None, recipe=recipe.RECIPE,
        draft_source=(recipe.DSPARK_REPOSITORY, recipe.DSPARK_REVISION),
        draft_directory=recipe.DSPARK_DIRECTORY)]


def test_plan_rejects_head_conversion_without_dflash2(tmp_path):
    """The vocabulary head still requires the DFlash2 draft; the body alone does not."""
    root = tmp_path / "snapshot"
    root.mkdir()
    (root / "config.json").write_text((FIXTURE / "target-config.json").read_text())
    stage_snapshot(root)
    with pytest.raises(ValueError, match="draft vocabulary head conversion"):
        recipe.prepare(root, plan(draft_head_quantization="mxfp8"), compile_forwards=False,
                       kernel_cache=None, progress=None)


def test_staged_draft_precision_gate_covers_body_scope(tmp_path):
    """The staged final draft rejects target-wide online conversion before target loading."""
    root = tmp_path / "snapshot"
    root.mkdir()
    (root / "config.json").write_text((FIXTURE / "target-config.json").read_text())
    stage_snapshot(root)
    with pytest.raises(ValueError, match="BF16 draft storage"):
        recipe.prepare(root, plan(scope="all", body=None), compile_forwards=False,
                       kernel_cache=None, progress=None)


def assembled_meta_weights(draft, world, device="meta"):
    shapes, extents = weight_shapes(draft), weight_extents(draft, TensorParallelShard(0, world))

    def tensor(name):
        shape = tuple(len(range(*part.indices(size))) for size, part in zip(shapes[name], extents[name]))
        return torch.zeros(shape, dtype=torch.bfloat16, device=device)

    layers, context = [], []
    for i in range(draft.layers):
        p = f"layers.{i}."
        key, value = tensor(p + "self_attn.k_proj.weight"), tensor(p + "self_attn.v_proj.weight")
        context.extend((key, value))
        layers.append(DraftLayerWeights(torch.cat((tensor(p + "self_attn.q_proj.weight"), key, value)),
            tensor(p + "self_attn.o_proj.weight"), tensor(p + "self_attn.q_norm.weight"),
            tensor(p + "self_attn.k_norm.weight"), tensor(p + "input_layernorm.weight"),
            tensor(p + "post_attention_layernorm.weight"),
            MLPWeights(torch.cat((tensor(p + "mlp.gate_proj.weight"), tensor(p + "mlp.up_proj.weight"))),
                       tensor(p + "mlp.down_proj.weight"))))
    verifier_embedding = tensor("embed_tokens.weight")
    return DraftWeights(tensor("fc.weight"), tensor("hidden_norm.weight"), torch.cat(context),
        tensor("norm.weight"), verifier_embedding, None, tensor("markov_head.markov_w1.weight"),
        tensor("markov_head.markov_w2.weight"), tuple(layers),
        tensor("confidence_head.proj.weight"), tensor("confidence_head.proj.bias")), verifier_embedding


class Converted(MXFP8LinearWeight):
    """Marker matching the b12x storage type for projections submitted to MXFP8 conversion."""

    def __init__(self, tensor):
        self.shape, self.dtype, self.device = tuple(tensor.shape), tensor.dtype, tensor.device


@pytest.fixture
def metadata_loader(monkeypatch):
    """Run ModelWeights.load with a metadata target loader and the fixture's validated draft."""
    config = replace(target_config(), draft=final_draft())
    from ignition.recipes.kimi3 import dspark_weights

    class MetadataTargetLoader:
        scale_scratch = None

        def __init__(self, manifest, device, **kwargs):
            self.config = config

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def linear(self, prefix, *, rows=None, columns=None):
            return torch.zeros((64, 64), device="cpu", dtype=torch.bfloat16)

        def load_tensors(self, names):
            return tuple(torch.zeros(64, device="cpu", dtype=torch.bfloat16) for _ in names)

        def load_tensor(self, name, *, extent=None):
            value = torch.zeros((64, 64), device="cpu", dtype=torch.bfloat16)
            return value if extent is None else value[extent]

        def load_layer(self, index):
            return {}

        def _shared_reads(self):
            return None

    loaded = []

    def load_draft(snapshot, config, device, shard, **kwargs):
        loaded.append(kwargs)
        return assembled_meta_weights(config.draft, shard.world_size,
                                      device="cpu" if str(device) == "cpu" else "meta")[0]

    monkeypatch.setattr(weights, "KimiWeightLoader", MetadataTargetLoader)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 0)
    monkeypatch.setattr(dspark_weights.DraftWeights, "load", staticmethod(load_draft))
    return loaded


@pytest.mark.parametrize("body", ["mxfp8", None])
def test_draft_loader_receives_the_body_format(metadata_loader, body):
    """ModelWeights.load forwards the body format and keeps BF16 draft storage under kda-input."""
    result = weights.ModelWeights.load(NS(snapshot=FIXTURE), torch.device("cpu"),
        shard=TensorParallelShard(0, 16), online_mxfp8=True, online_mxfp8_scope="kda-input",
        draft_checkpoint=FIXTURE, draft_body_quantization=body, vision=False)
    assert metadata_loader == [dict(target_head=result.head, progress=None, online_mxfp8=False,
        draft_body_quantization=body, target_embedding=result.embedding)]
    draft = result.draft
    selected = [draft.projection] + [value for layer in draft.layers
                                     for value in (layer.output, layer.mlp.gate_up, layer.mlp.down)]
    assert all(isinstance(value, torch.Tensor) and value.dtype == torch.bfloat16 for value in selected)
    if body == "mxfp8":
        marked = [Converted(value) for value in selected]
        object.__setattr__(draft, "projection", marked[0])
        for layer, output, gate_up, down in zip(draft.layers, marked[1::3], marked[2::3], marked[3::3]):
            object.__setattr__(layer, "output", output)
            object.__setattr__(layer.mlp, "gate_up", gate_up)
            object.__setattr__(layer.mlp, "down", down)
    draft.validate_selective_storage(body, result.head)
    for layer in draft.layers:
        assert not isinstance(layer.qkv, Converted) and layer.qkv.dtype == torch.bfloat16
        for norm in (layer.query_norm, layer.key_norm, layer.input_norm, layer.post_attention_norm):
            assert norm.dtype == torch.bfloat16
    protected = [draft.hidden_norm, draft.context_kv, draft.norm, draft.embedding,
                 result.head, draft.markov_embedding, draft.markov_head,
                 draft.confidence_head, draft.confidence_bias]
    assert all(value.dtype == torch.bfloat16 for value in protected)


def test_real_draft_load_converts_only_selected_body_projections(monkeypatch):
    """The real loader submits exactly fc, attention outputs and MLP matrices to MXFP8 conversion."""
    from ignition.components import weights as component_weights
    from ignition.recipes.kimi3 import dspark_weights

    draft = DSparkGQAConfig(dict(
        aux_hidden_state_layer_ids=[1, 2], markov_rank=64, enable_confidence_head=True,
        speculators_config={"verifier": {"architectures": ["KimiK31ForConditionalGeneration"]}},
        transformer_layer_config=dict(hidden_size=64, intermediate_size=64, vocab_size=128,
            num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, head_dim=64,
            sliding_window=128)))
    config = NS(hidden=64, vocabulary=128, draft=draft)
    shapes = weight_shapes(draft)
    optional = {"embed_tokens.weight", "lm_head.weight"}
    manifest = NS(tensors={name: NS(dtype="BF16", shape=shape)
                           for name, shape in shapes.items() if name not in optional})
    extents = weight_extents(draft, TensorParallelShard(0, 1))
    codes = {name: float(index + 1) for index, name in enumerate(shapes)}

    class SyntheticLoader:
        def __init__(self, manifest, device, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def load_tensor(self, name, *, extent=None):
            value = torch.full(shapes[name], codes[name], dtype=torch.bfloat16)
            if extent is not None:
                value = value[extent]
            return value

        def load_tensors(self, names):
            return tuple(self.load_tensor(name, extent=extents[name]) for name in names)

    def signature(tensor):
        return tuple(sorted(set(tensor.reshape(-1).tolist())))

    converted = []

    def convert(tensor, **kwargs):
        converted.append(signature(tensor))
        return Converted(tensor)

    monkeypatch.setattr(dspark_weights, "inspect_indexed_checkpoint", lambda snapshot: manifest)
    monkeypatch.setattr(dspark_weights, "DirectWeightLoader", SyntheticLoader)
    monkeypatch.setattr(component_weights, "quantize_bf16_linear_as_mxfp8", convert)
    target_embedding = torch.ones((128, 64), dtype=torch.bfloat16)
    target_head = torch.ones((128, 64), dtype=torch.bfloat16)
    result = DraftWeights.load("synthetic", config, "cpu", TensorParallelShard(0, 1),
        target_head=target_head, target_embedding=target_embedding, draft_body_quantization="mxfp8")

    expected = [(codes["fc.weight"],)]
    for index in range(draft.layers):
        prefix = f"layers.{index}."
        expected.extend(((codes[prefix + "self_attn.o_proj.weight"],),
            tuple(sorted((codes[prefix + "mlp.gate_proj.weight"], codes[prefix + "mlp.up_proj.weight"]))),
            (codes[prefix + "mlp.down_proj.weight"],)))
    assert converted == expected
    assert isinstance(result.projection, Converted)
    for layer in result.layers:
        assert isinstance(layer.output, Converted)
        assert isinstance(layer.mlp.gate_up, Converted)
        assert isinstance(layer.mlp.down, Converted)
        assert isinstance(layer.qkv, torch.Tensor) and layer.qkv.dtype == torch.bfloat16
        for norm in (layer.query_norm, layer.key_norm, layer.input_norm, layer.post_attention_norm):
            assert norm.dtype == torch.bfloat16
    protected = [result.hidden_norm, result.context_kv, result.norm, result.embedding,
        target_head, result.markov_embedding, result.markov_head,
        result.confidence_head, result.confidence_bias]
    assert all(isinstance(value, torch.Tensor) and value.dtype == torch.bfloat16 for value in protected)
    assert result.embedding is target_embedding and result.head is None


def test_draft_storage_validator_rejects_unconverted_selected_projections(metadata_loader):
    """The post-load validator rejects a selected projection left in BF16 under body mxfp8."""
    result = weights.ModelWeights.load(NS(snapshot=FIXTURE), torch.device("cpu"),
        shard=TensorParallelShard(0, 16), online_mxfp8=True, online_mxfp8_scope="kda-input",
        draft_checkpoint=FIXTURE, draft_body_quantization=None, vision=False)
    with pytest.raises(ValueError, match="body projections must use MXFP8 storage"):
        result.draft.validate_selective_storage("mxfp8", result.head)
    result.draft.validate_selective_storage(None, result.head)


@pytest.mark.parametrize("body", ["mxfp8"])
def test_selective_body_requires_gqa_geometry(body):
    """Selective conversion is rejected for draft geometry without validated K3.1 GQA configuration."""
    class UnvalidatedDraft:
        raw = {}
        text = {}
        layers = 0
        heads = kv_heads = head_dim = 0
        markov_rank = 512

        def validate_shard(self, shard):
            raise ValueError("unvalidated draft geometry")

    model = replace(target_config(), draft=UnvalidatedDraft())
    with pytest.raises(ValueError, match="selective confidence-bearing storage"):
        DraftWeights.load("not-opened", model, "cpu", TensorParallelShard(0, 16),
                          target_head=None, draft_body_quantization=body)


def test_invalid_body_format_rejected_everywhere():
    """Each acceptance point rejects formats other than mxfp8."""
    draft_config = final_draft()
    with pytest.raises(ValueError, match="requires body mxfp8"):
        draft_config.validate_storage_precision(online_mxfp8=False, online_mxfp8_scope="kda-input",
                                                draft_body_quantization="nvfp4")
    with pytest.raises(ValueError, match="accepts only body mxfp8"):
        DraftWeights.load("not-opened", replace(target_config(), draft=draft_config), "cpu",
                          TensorParallelShard(0, 16), target_head=None, draft_body_quantization="fp8")
