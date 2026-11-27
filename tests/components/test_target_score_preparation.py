# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CUDA-free target-score references and prepared-launch lifecycle checks."""

from types import SimpleNamespace

import pytest
import torch
import triton

from ignition.components import probability_mask, speculation
from ignition.components.sampling import DeviceRequestState, FINISHED, RequestAdmission, RUNNING
from ignition.components.speculation import PreparedSpeculativeDistributions


@pytest.fixture(autouse=True)
def no_cuda_initialization():
    assert not torch.cuda.is_initialized()
    yield
    assert not torch.cuda.is_initialized()


def request_state(vocab=96, capacity=4):
    state = DeviceRequestState.allocate("cpu", vocab_size=vocab, capacity=capacity)
    for slot in range(capacity):
        state.admit(slot, RequestAdmission(generation=7, seed=91 + slot, max_new_tokens=100,
            temperature=1., top_k=0, top_p=1., eos_token_ids=()), [1, 2])
    return state


def score_operation(batch, width, *, vocab=96, prefix_masks=False, workspace=None):
    state = request_state(vocab)
    slots = torch.arange(batch, dtype=torch.int32)
    generations = torch.full((batch,), 7, dtype=torch.int64)
    live = torch.tensor([batch], dtype=torch.int32)
    candidates = torch.tensor([[3, 3, 4, 5, 6, 7, 8, 9]] * batch, dtype=torch.int64)
    generator = torch.Generator().manual_seed(1100 + batch * 10 + width)
    dtype = torch.float32 if width % 2 else torch.bfloat16
    logits = torch.randn((batch, width, vocab), generator=generator).to(dtype)
    offset = 0 if width == 8 else width % 3
    masks = state.grammar_mask[:, None].expand(-1, 8, -1).clone() if prefix_masks else None
    counts = torch.full((state.capacity,), 8, dtype=torch.int32) if prefix_masks else None
    operation = PreparedSpeculativeDistributions(logits, state, slots, generations, live, candidates,
        prefix_offset=offset, grammar_masks=masks, grammar_mask_count=counts, workspace=workspace)
    return operation


@pytest.mark.parametrize("batch", [1, 2, 4])
@pytest.mark.parametrize("width", range(1, 9))
def test_eager_batch_width_score_catalog_and_scratch(batch, width):
    operation = score_operation(batch, width, prefix_masks=width % 2 == 0)
    safe, params = operation.prepare_scores()
    vocabulary = operation.logits.shape[-1]
    assert operation.block_max.shape == (batch * width, triton.cdiv(vocabulary, 4096))
    assert operation.scores.shape == operation.probabilities.shape == (batch, width, vocabulary)
    assert operation.maximum.shape == operation.valid.shape == (batch, width)
    assert operation.packed_top_k.shape == operation.packed_top_p.shape == (batch * width,)
    assert operation.valid.all() and torch.isfinite(operation.scores).all()
    assert torch.equal(safe, operation.slots.long())
    assert torch.equal(params, operation.state.parameters[safe])


def test_eager_scores_reject_nan_and_infinity_per_position():
    operation = score_operation(2, 3)
    operation.logits[0, 0, 0] = float("nan")
    operation.logits[0, 0, 1] = float("inf")
    operation.logits[0, 0, 2] = -float("inf")
    operation.logits[1, 1, 3] = float("inf")
    operation.prepare_scores()
    assert not operation.valid[0, 0] and not operation.valid[1, 1]
    assert operation.valid[0, 1:].all() and operation.valid[1, [0, 2]].all()
    assert torch.isnan(operation.scores[0, 0, 0])
    assert operation.scores[0, 0, 1] == float("inf")
    assert operation.scores[0, 0, 2] == -float("inf")


def test_eager_scores_reject_stopped_duplicate_and_stale_rows():
    operation = score_operation(4, 2)
    operation.state.status[2] = FINISHED
    operation.slots[3] = 0
    operation.prepare_scores()
    assert operation.valid[:, 0].tolist() == [False, True, False, False]
    operation.live_rows.fill_(2)
    operation.prepare_scores()
    assert operation.valid[:, 0].tolist() == [True, True, False, False]
    operation.generations[1] = 99
    operation.prepare_scores()
    assert operation.valid[:, 0].tolist() == [True, False, False, False]
    assert operation.state.status[0] == RUNNING


def test_eager_penalties_count_only_the_conditional_prefix():
    operation = score_operation(1, 4)
    operation.prefix_offset = 0
    operation.state.parameters[0] = torch.tensor([1., 1., 0., 2., 3., .5])
    operation.state.histogram[0, 4] = 1
    operation.candidates[0, :4] = torch.tensor([4, 4, 5, 6])
    operation.logits.fill_(8.)
    histogram = operation.state.histogram.clone()
    operation.prepare_scores()
    assert operation.scores[0, :, 4].tolist() == [.5, 0., -.5, -.5]
    assert operation.scores[0, :, 5].tolist() == [8., 8., 8., .5]
    assert torch.equal(operation.state.histogram, histogram)


def test_eager_grammar_masks_cover_counts_and_invalid_prefixes():
    operation = score_operation(1, 3)
    operation.logits.fill_(-float("inf"))
    operation.logits[..., 4] = 1.
    operation.state.grammar_enabled.fill_(1)
    operation.state.grammar_mask.zero_()
    operation.state.grammar_mask[..., 0] = 1 << 4
    operation.prepare_scores()
    assert operation.valid.tolist() == [[True, False, False]]
    assert operation.scores[0, :, 4].tolist() == [1., 1., 1.]

    conditional = score_operation(1, 3, prefix_masks=True)
    conditional.logits.fill_(-float("inf"))
    conditional.logits[..., 4] = 1.
    conditional.state.grammar_enabled.fill_(1)
    conditional.grammar_masks.zero_()
    conditional.grammar_masks[..., 0] = 1 << 4
    conditional.grammar_mask_count.fill_(2)
    conditional.prepare_scores()
    assert conditional.valid.tolist() == [[True, True, False]]

    conditional.candidates[0, 0] = 99
    conditional.prepare_scores()
    assert conditional.valid.tolist() == [[True, False, False]]


class Launch:
    def __init__(self, kernel, args, grid, options):
        self.kernel, self.args, self.grid, self.options = kernel, args, grid, options
        self.calls = 0

    def __call__(self):
        self.calls += 1


def capture_launches(monkeypatch, module):
    launches = []

    def prepare(kernel, args, grid, **options):
        launch = Launch(kernel, args, grid, options)
        launches.append(launch)
        return launch

    monkeypatch.setattr(module, "prepare_triton", prepare)
    return launches


def test_block_max_uses_caller_owned_scratch(monkeypatch):
    batch, width, vocabulary = 2, 3, 5000
    layout = PreparedSpeculativeDistributions.scratch_layout(batch, width, vocabulary)
    workspace = {name: torch.empty(shape, dtype=dtype) for name, (shape, dtype) in layout.items()}
    operation = score_operation(batch, width, vocab=vocabulary, workspace=workspace)
    launches = capture_launches(monkeypatch, speculation)
    operation._prepare_target_scoring()
    assert operation.block_max.data_ptr() == workspace["block_max"].data_ptr()
    assert launches[0].args[8] is operation.block_max
    assert launches[1].args[0] is operation.block_max


def test_target_score_kernels_prepare_and_warm_without_cuda(monkeypatch):
    operation = score_operation(2, 3, vocab=5000, prefix_masks=True)
    launches = capture_launches(monkeypatch, speculation)
    operation.logits = SimpleNamespace(device=torch.device("cuda"), shape=operation.logits.shape)
    from flashinfer import sampling
    monkeypatch.setattr(sampling, "_get_cache_buf", lambda *args, **kwargs: torch.empty(1, dtype=torch.uint8))
    monkeypatch.setattr(speculation, "probability_filter_workspace",
                        lambda *args: torch.empty(1, dtype=torch.uint8))
    monkeypatch.setattr(speculation, "filter_probabilities_out", lambda *args: None)
    operation.normalization = lambda probabilities, params: probabilities

    operation.prepare()
    assert len(launches) == 3
    score, finish, invalid = launches
    assert score.kernel is speculation._target_scores_kernel
    assert finish.kernel is speculation._target_scores_finish
    assert invalid.kernel is speculation._mask_invalid_scores
    assert score.grid == invalid.grid == (6, 2, 1)
    assert finish.grid == (6, 1, 1)
    assert score.args[7] is operation.scores and score.args[8] is operation.block_max
    assert score.options["WIDTH"] == 3 and score.options["V"] == 5000
    assert score.options["HAS_3D_GRAMMAR"] and score.options["BLOCK"] == 4096
    assert score.options["enable_fp_fusion"] is False
    assert finish.options["BATCH"] == 2 and finish.options["BLOCK_COUNT"] == 16
    assert finish.options["GRAMMAR_ROWS"] == 8
    assert (score.calls, finish.calls, invalid.calls) == (1, 1, 1)

    operation()
    assert len(launches) == 3
    assert (score.calls, finish.calls, invalid.calls) == (2, 2, 2)


def test_cuda_score_inspection_requires_preparation():
    operation = score_operation(1, 1)
    operation.logits = SimpleNamespace(device=torch.device("cuda"), shape=operation.logits.shape)
    with pytest.raises(RuntimeError, match="requires prepare"):
        operation.prepare_scores()


@pytest.mark.parametrize("limit_offset", [0, 1])
def test_probability_mask_uses_two_dimensional_grid_and_token_limit_offset(monkeypatch, limit_offset):
    batch, columns, vocabulary = 2, 4, 5000
    source = torch.randn((batch, columns, vocabulary))
    destination = torch.empty_like(source)
    valid = torch.tensor([True, False])
    limits = torch.tensor([3, 4], dtype=torch.int32)
    dummy = torch.zeros(vocabulary)
    dummy[0] = 1.
    launches = capture_launches(monkeypatch, probability_mask)
    operation = probability_mask.PreparedProbabilityMask(source, destination, valid, limits, dummy,
        limit_offset=limit_offset, outputs=(destination,))
    operation.prepare()
    operation()
    assert len(launches) == 1
    launch = launches[0]
    assert launch.kernel is probability_mask._mask_probabilities
    assert launch.grid == (batch * columns, 2, 1)
    assert launch.options == dict(COLUMNS=columns, VOCAB=vocabulary, LIMITED=True,
        LIMIT_OFFSET=limit_offset, BLOCK=4096, num_warps=8)
    assert launch.calls == 1


def test_probability_mask_retains_snapshot_staging(monkeypatch):
    source = torch.randn((1, 2, 32))
    destination = torch.empty_like(source)
    launches = capture_launches(monkeypatch, probability_mask)
    operation = probability_mask.PreparedProbabilityMask(source, destination,
        torch.ones(1, dtype=torch.bool), None, torch.zeros(32), limit_offset=0, outputs=(source,))
    assert operation.snapshot is not None
    operation.prepare()
    operation.stage()
    assert torch.equal(operation.snapshot, source)
    assert launches[0].args[0] is operation.snapshot
    assert launches[0].grid == (2, 1, 1)
    assert launches[0].options["LIMITED"] is False
