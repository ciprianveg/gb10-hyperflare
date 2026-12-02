# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Captured chain acceptance and request-state commit.

Model verification produces one row for the pending input and each draft.
Commit emits a clipped prefix and consumes the equally long prefix of those
inputs. Model checkpoints and MTP history are selected by the caller using the
returned counts; these operations never reconstruct model state.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from ignition.components.flashinfer_sampling import filter_probabilities_out, probability_filter_workspace, verify_chain

from ignition.components.capacity import BATCH_CAPACITIES
from ignition.components.completion import VECTOR_TOKENS_FIELD, validate_completion_buffers
from ignition.components.logprobs import PreparedLogprobs
from ignition.components.sampling import (
    DUPLICATE_SLOT,
    ERROR,
    FINISHED,
    INVALID_DISTRIBUTION,
    RUNNING,
)

from ignition.components.sampling import DeviceRequestState
from ignition.preparation.tensor_metadata import record_numeric_tensor
from ignition.preparation.scratch import bind_scratch
from ignition.preparation.triton import prepare_triton

INVALID_SPECULATION = 6
TARGET_RNG_DOMAIN = 0x4D54505F56455249
DRAFT_RNG_DOMAIN = 0x4D54505F44524146
# Vocabulary-wide checks reduce each row in slices first, so compiled forwards spread
# them over many programs instead of one serial program per row.
VOCABULARY_SLICES = 128
_SCORE_BLOCK = 4096


@triton.jit
def _target_scores_kernel(
    Logits, Histogram, Candidates, Slots, Params, GrammarMask, GrammarEnabled,
    Scores, BlockMax,
    hist_stride, mask_row_stride, mask_col_stride, candidate_stride,
    CAPACITY: tl.constexpr, WIDTH: tl.constexpr, V: tl.constexpr,
    PREFIX_OFFSET: tl.constexpr, MAX_PREFIX: tl.constexpr,
    HAS_3D_GRAMMAR: tl.constexpr, BLOCK: tl.constexpr, BLOCKS: tl.constexpr,
):
    pid0 = tl.program_id(0)
    block = tl.program_id(1)
    row = pid0 // WIDTH
    col = pid0 % WIDTH
    prefix = col + PREFIX_OFFSET
    safe = tl.minimum(tl.maximum(tl.load(Slots + row).to(tl.int64), 0), CAPACITY - 1)
    token = block * BLOCK + tl.arange(0, BLOCK)
    inside = token < V
    score = tl.load(Logits + pid0.to(tl.int64) * V + token, mask=inside, other=0.).to(tl.float32)
    temperature = tl.load(Params + safe * 6)
    repetition = tl.load(Params + safe * 6 + 3)
    presence = tl.load(Params + safe * 6 + 4)
    frequency = tl.load(Params + safe * 6 + 5)
    neutral = ((repetition == 1.) & (presence.to(tl.int32, bitcast=True) == 0)
               & (frequency.to(tl.int32, bitcast=True) == 0))
    if not neutral:
        count = tl.load(Histogram + safe * hist_stride + token, mask=inside, other=0)
        for idx in tl.static_range(MAX_PREFIX):
            if idx < prefix:
                candidate = tl.load(Candidates + row * candidate_stride + idx)
                count += ((token == candidate) & (candidate >= 0) & (candidate < V)).to(tl.int32)
        adjusted = tl.where(score > 0, tl.math.div_rn(score, repetition), score * repetition)
        score = tl.where(count > 0, adjusted, score)
        score = score - (count > 0).to(tl.float32) * presence - count.to(tl.float32) * frequency
    score = tl.math.div_rn(score, tl.where(temperature > 0, temperature, 1.))
    if tl.load(GrammarEnabled + safe) != 0:
        if HAS_3D_GRAMMAR:
            word = tl.load(GrammarMask + safe * mask_row_stride + prefix.to(tl.int64) * mask_col_stride
                           + token // 32, mask=inside, other=0)
        else:
            word = tl.load(GrammarMask + safe * mask_row_stride + token // 32, mask=inside, other=0)
        score = tl.where(((word >> (token % 32)) & 1) != 0, score, -float("inf"))
    tl.store(Scores + pid0.to(tl.int64) * V + token, score, mask=inside)
    has_nan = tl.max((inside & (score != score)).to(tl.int32), 0)
    maximum = tl.where(has_nan != 0, float("nan"), tl.max(tl.where(inside, score, -float("inf")), 0))
    tl.store(BlockMax + pid0 * BLOCKS + block, maximum)


@triton.jit
def _selected_row(Slots, Generations, Generation, live_rows, row, CAPACITY: tl.constexpr, BATCH: tl.constexpr):
    slot = tl.load(Slots + row).to(tl.int64)
    safe = tl.minimum(tl.maximum(slot, 0), CAPACITY - 1)
    selected = ((row < live_rows) & (live_rows >= 0) & (live_rows <= BATCH)
                & (slot >= 0) & (slot < CAPACITY))
    return selected & (tl.load(Generation + safe) == tl.load(Generations + row)), slot, safe


@triton.jit
def _target_scores_finish(
    BlockMax, Candidates, Slots, Generations, LiveRows, Generation, Status, TopK,
    Params, GrammarEnabled, GrammarMaskCount, Maximum, Valid, PackedTopK, PackedTopP,
    candidate_stride, CAPACITY: tl.constexpr, BATCH: tl.constexpr, WIDTH: tl.constexpr,
    V: tl.constexpr, PREFIX_OFFSET: tl.constexpr, MAX_PREFIX: tl.constexpr,
    HAS_3D_GRAMMAR: tl.constexpr, GRAMMAR_ROWS: tl.constexpr,
    BLOCKS: tl.constexpr, BLOCK_COUNT: tl.constexpr, RUNNING_STATE: tl.constexpr,
):
    pid0 = tl.program_id(0)
    row = pid0 // WIDTH
    col = pid0 % WIDTH
    prefix = col + PREFIX_OFFSET
    block = tl.arange(0, BLOCK_COUNT)
    maxima = tl.load(BlockMax + pid0 * BLOCKS + block, mask=block < BLOCKS, other=-float("inf"))
    has_nan = tl.max(((block < BLOCKS) & (maxima != maxima)).to(tl.int32), 0)
    maximum = tl.where(has_nan != 0, float("nan"), tl.max(maxima, 0))
    live_rows = tl.load(LiveRows)
    selected, slot, safe = _selected_row(Slots, Generations, Generation, live_rows, row, CAPACITY, BATCH)
    sharing = 0
    for other in tl.static_range(BATCH):
        other_selected, other_slot, _ = _selected_row(Slots, Generations, Generation, live_rows,
                                                      other, CAPACITY, BATCH)
        sharing += (other_selected & (other_slot == slot)).to(tl.int32)
    live = selected & (sharing <= 1) & (tl.load(Status + safe) == RUNNING_STATE)
    prefix_valid = True
    for idx in tl.static_range(MAX_PREFIX):
        if idx < prefix:
            candidate = tl.load(Candidates + row * candidate_stride + idx)
            prefix_valid &= (candidate >= 0) & (candidate < V)
    finite = (maximum == maximum) & (tl.abs(maximum) < float("inf"))
    valid = live & prefix_valid & finite
    grammar_enabled = tl.load(GrammarEnabled + safe) != 0
    if HAS_3D_GRAMMAR:
        count = tl.load(GrammarMaskCount + safe)
        valid &= (~grammar_enabled) | ((prefix < count) & (count <= GRAMMAR_ROWS))
    elif WIDTH > 1:
        valid &= (~grammar_enabled) | (prefix == 0)
    tl.store(Maximum + pid0, maximum)
    tl.store(Valid + pid0, valid)
    top_k = tl.load(TopK + safe)
    tl.store(PackedTopK + pid0, tl.where(top_k > 0, top_k, V))
    tl.store(PackedTopP + pid0, tl.load(Params + safe * 6 + 1))


@triton.jit
def _mask_invalid_scores(Scores, Valid, V: tl.constexpr, BLOCK: tl.constexpr):
    pid0 = tl.program_id(0)
    if tl.load(Valid + pid0) != 0:
        return
    block = tl.program_id(1)
    token = block * BLOCK + tl.arange(0, BLOCK)
    inside = token < V
    value = tl.where(token == 0, 0., -float("inf"))
    tl.store(Scores + pid0.to(tl.int64) * V + token, value, mask=inside)


def _sliced(values: torch.Tensor) -> torch.Tensor:
    slices = VOCABULARY_SLICES if values.shape[-1] % VOCABULARY_SLICES == 0 else 1
    return values.unflatten(-1, (slices, values.shape[-1] // slices))


def _tensor(value, shape, dtype, device, name):
    if value.shape != torch.Size(shape) or value.dtype != dtype or value.device != device or not value.is_contiguous():
        raise ValueError(f"{name} requires contiguous {dtype} {tuple(shape)} on {device}")


def _geometry(batch, width):
    if type(batch) is not int or batch not in BATCH_CAPACITIES or type(width) is not int or not 1 <= width < 1 << 31:
        raise ValueError("speculation requires power-of-two batch capacity through 64 and positive Int32 verification width")


def _metadata(state, slots, generations, live_rows, batch, device):
    if state.generation.device != device:
        raise ValueError("request state and speculative operands must share a device")
    _tensor(slots, (batch,), torch.int32, device, "slots")
    _tensor(generations, (batch,), torch.int64, device, "generations")
    _tensor(live_rows, (1,), torch.int32, device, "live_rows")


def _live(state, slots, generations, live_rows, rows):
    safe = slots.long().clamp(0, state.capacity - 1)
    selected = (rows < live_rows[0]) & (live_rows[0] >= 0) & (live_rows[0] <= slots.numel())
    selected &= (slots >= 0) & (slots < state.capacity) & (state.generation[safe] == generations)
    duplicates = ((slots[:, None] == slots[None, :]) & selected[None, :]).sum(-1) > 1
    return safe, selected & ~duplicates & (state.status[safe] == RUNNING)


@dataclass
class SpeculativeAcceptance:
    token_ids: torch.Tensor
    proposed_count: torch.Tensor
    accepted_drafts: torch.Tensor
    offered_drafts: torch.Tensor
    valid: torch.Tensor
    rng_increment: torch.Tensor
    survival: torch.Tensor

    @classmethod
    def storage_layout(cls, batch, width):
        _geometry(batch, width)
        return dict(token_ids=((batch, width), torch.int64),
                    proposed_count=((batch,), torch.int32), accepted_drafts=((batch,), torch.int32),
                    offered_drafts=((batch,), torch.int32), valid=((batch,), torch.bool),
                    rng_increment=((batch,), torch.int64), survival=((batch, width - 1), torch.float32))

    @classmethod
    def broadcast_layout(cls, batch, width):
        return cls.storage_layout(batch, width)

    @classmethod
    def allocate(cls, batch, width, device):
        return cls(**{name: torch.full(shape, -1 if name in ("token_ids", "survival") else 0, dtype=dtype, device=device)
                      for name, (shape, dtype) in cls.storage_layout(batch, width).items()})

    def validate(self, batch, width, device):
        for name, (shape, dtype) in self.storage_layout(batch, width).items():
            _tensor(getattr(self, name), shape, dtype, device, name)


@dataclass
class SpeculativeRngState:
    """Physical-slot target-verification stream, independent of proposal draws."""

    generation: torch.Tensor
    target_offset: torch.Tensor

    @classmethod
    def allocate(cls, device, *, capacity=4):
        return cls(torch.zeros(capacity, dtype=torch.int64, device=device),
                   torch.zeros(capacity, dtype=torch.int64, device=device))


class PreparedSpeculativeDistributions:
    """Conditional request filtering using the ordinary FlashInfer policy.

    Row j includes candidate IDs before j+prefix_offset in its penalty counts.
    The committed histogram already contains the incoming pending token.
    Optional physical-slot grammar masks describe each conditional prefix.
    """

    @staticmethod
    def scratch_layout(batch, width, vocab):
        return dict(scores=((batch, width, vocab), torch.float32),
            probabilities=((batch, width, vocab), torch.float32),
            maximum=((batch, width), torch.float32), valid=((batch, width), torch.bool),
            packed_top_k=((batch * width,), torch.int32), packed_top_p=((batch * width,), torch.float32),
            block_max=((batch * width, triton.cdiv(vocab, _SCORE_BLOCK)), torch.float32))

    def __init__(self, logits, requests, slots, generations, live_rows, candidate_prefix_ids,
                 *, prefix_offset=0, grammar_masks=None, grammar_mask_count=None, workspace=None):
        batch, width, vocab = logits.shape
        _geometry(batch, width)
        device = logits.device
        if logits.dtype not in (torch.float32, torch.bfloat16) or not logits.is_contiguous() or vocab != requests.vocab_size:
            raise ValueError("conditional logits require contiguous FP32/BF16 [B,W,vocabulary]")
        _metadata(requests, slots, generations, live_rows, batch, device)
        if candidate_prefix_ids.ndim != 2 or candidate_prefix_ids.shape[0] != batch:
            raise ValueError("candidate_prefix_ids requires [B,K]")
        _tensor(candidate_prefix_ids, candidate_prefix_ids.shape, torch.int64, device, "candidate_prefix_ids")
        if type(prefix_offset) is not int or prefix_offset < 0 or width - 1 + prefix_offset > candidate_prefix_ids.shape[1]:
            raise ValueError("prefix_offset must keep every conditional prefix within candidate IDs")
        self.logits, self.state, self.slots, self.generations, self.live_rows = logits, requests, slots, generations, live_rows
        self.candidates, self.prefix_offset = candidate_prefix_ids, prefix_offset
        if (grammar_masks is None) != (grammar_mask_count is None):
            raise ValueError("conditional grammar masks and counts must be provided together")
        if grammar_masks is not None:
            if grammar_masks.ndim != 3 or not 1 <= grammar_masks.shape[1] < 1 << 31:
                raise ValueError("conditional grammar requires a positive Int32 mask-row capacity")
            _tensor(grammar_masks, (requests.capacity, grammar_masks.shape[1], (vocab + 31) // 32), torch.int32, device, "grammar_masks")
            _tensor(grammar_mask_count, (requests.capacity,), torch.int32, device, "grammar_mask_count")
            if width + prefix_offset > grammar_masks.shape[1]:
                raise ValueError("conditional grammar prefix exceeds prepared mask rows")
        self.grammar_masks, self.grammar_mask_count = grammar_masks, grammar_mask_count
        self.rows = torch.arange(batch, device=device)
        self.columns = torch.arange(width, device=device)
        self.vocab_ids = torch.arange(vocab, device=device)
        for tensor in (self.rows, self.columns, self.vocab_ids):
            record_numeric_tensor(tensor)
        for name, tensor in bind_scratch(self.scratch_layout(batch, width, vocab),
                                        device=device, workspace=workspace).items():
            setattr(self, name, tensor)
        from ignition.components.probability_normalization import PreparedProbabilityNormalization
        self.normalization = PreparedProbabilityNormalization(self.probabilities, self.valid)
        self._target_score_kernels = None
        self._invalid_score_kernel = None
        self._prepared = False

    def _prepare_target_scoring(self):
        batch, width, vocab = self.logits.shape
        state = self.state
        blocks = self.block_max.shape[1]
        has_3d = self.grammar_masks is not None
        grammar_mask = self.grammar_masks if has_3d else state.grammar_mask
        grammar_count = self.grammar_mask_count if has_3d else self.slots
        self._target_score_kernels = (
            prepare_triton(_target_scores_kernel,
                (self.logits, state.histogram, self.candidates, self.slots, state.parameters,
                 grammar_mask, state.grammar_enabled, self.scores, self.block_max,
                 state.histogram.stride(0), grammar_mask.stride(0),
                 grammar_mask.stride(1) if has_3d else 0, self.candidates.stride(0)),
                (batch * width, blocks, 1), CAPACITY=state.capacity, WIDTH=width, V=vocab,
                PREFIX_OFFSET=self.prefix_offset, MAX_PREFIX=width - 1 + self.prefix_offset,
                HAS_3D_GRAMMAR=has_3d, BLOCK=_SCORE_BLOCK, BLOCKS=blocks, enable_fp_fusion=False),
            prepare_triton(_target_scores_finish,
                (self.block_max, self.candidates, self.slots, self.generations, self.live_rows,
                 state.generation, state.status, state.top_k, state.parameters, state.grammar_enabled,
                 grammar_count, self.maximum, self.valid, self.packed_top_k, self.packed_top_p,
                 self.candidates.stride(0)),
                (batch * width, 1, 1), CAPACITY=state.capacity, BATCH=batch, WIDTH=width, V=vocab,
                PREFIX_OFFSET=self.prefix_offset, MAX_PREFIX=width - 1 + self.prefix_offset,
                HAS_3D_GRAMMAR=has_3d, GRAMMAR_ROWS=grammar_mask.shape[1] if has_3d else 0,
                BLOCKS=blocks, BLOCK_COUNT=max(16, triton.next_power_of_2(blocks)), RUNNING_STATE=RUNNING),
        )
        self._invalid_score_kernel = prepare_triton(_mask_invalid_scores, (self.scores, self.valid),
            (batch * width, blocks, 1), V=vocab, BLOCK=_SCORE_BLOCK)

    def prepare_scores(self):
        state, columns = self.state, self.columns
        if self.logits.device.type == "cuda":
            if self._target_score_kernels is None:
                raise RuntimeError("target scoring requires prepare() before CUDA execution")
            for kernel in self._target_score_kernels:
                kernel()
            safe = self.slots.long().clamp(0, state.capacity - 1)
            return safe, state.parameters[safe]
        safe, live = _live(state, self.slots, self.generations, self.live_rows, self.rows)
        counts = state.histogram[safe, None, :]
        prefix = columns + self.prefix_offset
        prefix_valid = torch.ones_like(self.valid)
        for index in range(columns.numel() - 1 + self.prefix_offset):
            ids = self.candidates[:, index]
            used = index < prefix
            valid = (ids >= 0) & (ids < state.vocab_size)
            prefix_valid &= valid[:, None] | ~used[None, :]
            matches = self.vocab_ids[None, None, :] == ids[:, None, None]
            additions = matches & valid[:, None, None] & used[None, :, None]
            counts = counts + additions.to(torch.int32)
        params = state.parameters[safe]
        scores = self.logits.float()
        penalty = params[:, None, 3:4]
        adjusted = torch.where(scores > 0, scores / penalty, scores * penalty)
        scores = torch.where(counts > 0, adjusted, scores)
        scores = scores - (counts > 0) * params[:, None, 4:5] - counts * params[:, None, 5:6]
        temperature = params[:, None, :1]
        scores = scores / torch.where(temperature > 0, temperature, 1)
        if self.grammar_masks is None:
            words = state.grammar_mask[safe][:, None, self.vocab_ids // 32]
        else:
            words = self.grammar_masks[safe][:, prefix][:, :, self.vocab_ids // 32]
        allowed = ((words >> (self.vocab_ids % 32)) & 1).bool() | ~state.grammar_enabled[safe, None, None].bool()
        self.scores.copy_(torch.where(allowed, scores, -torch.inf))
        self.maximum.copy_(_sliced(self.scores).amax(-1).amax(-1))
        self.valid.copy_(live[:, None] & prefix_valid & torch.isfinite(self.maximum))
        if self.grammar_masks is not None:
            count = self.grammar_mask_count[safe, None]
            self.valid.logical_and_(~state.grammar_enabled[safe, None].bool()
                                    | ((prefix[None, :] < count) & (count <= self.grammar_masks.shape[1])))
        elif columns.numel() > 1:
            self.valid.logical_and_(~state.grammar_enabled[safe, None].bool() | (prefix[None, :] == 0))
        self.packed_top_k.copy_(torch.where(state.top_k[safe] > 0, state.top_k[safe], state.vocab_size)[:, None].expand_as(self.valid).reshape(-1))
        self.packed_top_p.copy_(params[:, 1:2].expand_as(self.valid).reshape(-1))
        return safe, params

    def prepare(self):
        if self.logits.device.type != "cuda":
            raise ValueError("FlashInfer probability filtering requires CUDA")
        from flashinfer import sampling
        self._flashinfer = sampling
        self.library_scratch = (
            sampling._get_cache_buf(f"top_k_mask_logits_row_states_{self.logits.device}", 1024 * 1024, self.logits.device, zero_init=True),
            sampling._get_cache_buf("softmax_workspace", 1024 * 1024, self.logits.device),
        )
        self.top_p_workspace = probability_filter_workspace(
            self.packed_top_p.numel(), self.state.vocab_size, self.logits.device)
        self._prepare_target_scoring()
        self._prepared = True
        self()

    def __call__(self):
        if not self._prepared:
            raise RuntimeError("probability filtering requires prepare() before capture")
        _, params = self.prepare_scores()
        if self.logits.device.type == "cuda":
            self._invalid_score_kernel()
        else:
            dummy = torch.where(self.vocab_ids == 0, 0., -torch.inf)
            self.scores.copy_(torch.where(self.valid[:, :, None], self.scores, dummy))
        flat = self.scores.view(-1, self.state.vocab_size)
        filter_probabilities_out(flat, self.packed_top_k, self.packed_top_p,
            *self.library_scratch, self.probabilities.view_as(flat), self.top_p_workspace)
        return self.normalization(self.probabilities, params)


class PreparedStochasticVerification:
    """Fixed-width one-row FlashInfer calls with device-owned RNG offsets.

    K+2 bounds scalar Philox draws, including the independent-acceptance metric.
    Reservations are rounded to four draws. Functional library outputs remain
    graph-private and are copied into the persistent acceptance buffers.
    """

    @staticmethod
    def scratch_layout(batch, width, vocab):
        return dict(safe_draft_probs=((batch, width - 1, vocab), torch.float32),
            safe_target_probs=((batch, width, vocab), torch.float32),
            safe_ids=((batch, width - 1), torch.int32), seed_bits=((batch,), torch.int64),
            offset=((batch,), torch.int64), independent_accepted=((batch,), torch.int32),
            emitted_drafts=((batch,), torch.int32))

    def __init__(self, draft_probs, draft_token_ids, target_probs, requests, slots, generations,
                 live_rows, *, rng, draft_valid=None, target_valid=None, output=None, token_limits=None,
                 workspace=None):
        batch, width, vocab = target_probs.shape
        _geometry(batch, width)
        device = target_probs.device
        for value, shape, dtype, name in ((draft_probs, (batch, width - 1, vocab), torch.float32, "draft_probs"),
                (draft_token_ids, (batch, width - 1), torch.int64, "draft_token_ids"),
                (target_probs, (batch, width, vocab), torch.float32, "target_probs")):
            _tensor(value, shape, dtype, device, name)
        _metadata(requests, slots, generations, live_rows, batch, device)
        if vocab != requests.vocab_size:
            raise ValueError("verification vocabulary must match request state")
        for name in ("generation", "target_offset"):
            _tensor(getattr(rng, name), (requests.capacity,), torch.int64, device, f"rng.{name}")
        self.draft_probs, self.drafts, self.target_probs = draft_probs, draft_token_ids, target_probs
        self.state, self.slots, self.generations, self.live_rows, self.rng = requests, slots, generations, live_rows, rng
        self.draft_valid = torch.ones((batch, width - 1), dtype=torch.bool, device=device) if draft_valid is None else draft_valid
        self.target_valid = torch.ones((batch, width), dtype=torch.bool, device=device) if target_valid is None else target_valid
        _tensor(self.draft_valid, (batch, width - 1), torch.bool, device, "draft_valid")
        _tensor(self.target_valid, (batch, width), torch.bool, device, "target_valid")
        self.output = SpeculativeAcceptance.allocate(batch, width, device) if output is None else output
        self.output.validate(batch, width, device)
        self.rows, self.columns = torch.arange(batch, device=device), torch.arange(width, device=device)
        self.dummy = (torch.arange(vocab, device=device) == 0).float()
        for name, tensor in bind_scratch(self.scratch_layout(batch, width, vocab),
                                        device=device, workspace=workspace).items():
            setattr(self, name, tensor)
        self.draw_reservation = 4 * ((width + 1 + 3) // 4)
        if token_limits is not None:
            _tensor(token_limits, (batch,), torch.int32, device, "token_limits")
        self.token_limits = token_limits
        self._prepared = False
        self.broadcast = None
        from .probability_mask import PreparedProbabilityMask

        outputs = (self.safe_draft_probs, self.safe_target_probs)
        self.probability_masks = (
            PreparedProbabilityMask(self.draft_probs, self.safe_draft_probs, self.output.valid,
                token_limits, self.dummy, limit_offset=1, outputs=outputs),
            PreparedProbabilityMask(self.target_probs, self.safe_target_probs, self.output.valid,
                token_limits, self.dummy, limit_offset=0, outputs=outputs),
        )

    def prepare_broadcast(self, **kwargs):
        from .collectives import PreparedBroadcast

        self.broadcast = PreparedBroadcast(tuple(vars(self.output).values()), **kwargs)

    def prepare(self):
        if self.target_probs.device.type != "cuda":
            raise ValueError("FlashInfer chain verification requires CUDA")
        from flashinfer import sampling
        self._flashinfer = sampling
        for mask in self.probability_masks:
            mask.prepare()
        self._prepared = True
        self()

    def __call__(self):
        if not self._prepared:
            raise RuntimeError("chain verification requires prepare() before capture")
        out = self.output
        safe, live = _live(self.state, self.slots, self.generations, self.live_rows, self.rows)
        if self.token_limits is None:
            valid = live & self.draft_valid.all(-1) & self.target_valid.all(-1)
            valid &= ((self.drafts >= 0) & (self.drafts < self.state.vocab_size)).all(-1)
            draft_probs, target_probs, ids = self.draft_probs, self.target_probs, self.drafts
        else:
            target_used = self.columns[None, :] < self.token_limits[:, None]
            draft_used = self.columns[None, :-1] < self.token_limits[:, None] - 1
            valid = live & (self.draft_valid | ~draft_used).all(-1) & (self.target_valid | ~target_used).all(-1)
            valid &= (((self.drafts >= 0) & (self.drafts < self.state.vocab_size)) | ~draft_used).all(-1)
            valid &= (self.token_limits >= 1) & (self.token_limits <= self.target_probs.shape[1])
            draft_probs = torch.where(draft_used[:, :, None], self.draft_probs, self.dummy)
            target_probs = torch.where(target_used[:, :, None], self.target_probs, self.dummy)
            ids = torch.where(draft_used, self.drafts, 0)
        for probabilities in (draft_probs, target_probs):
            slices = _sliced(probabilities)
            entries = (torch.isfinite(slices) & (slices >= 0)).all(-1).all(-1)
            mass = slices.sum(-1).sum(-1)
            valid &= (entries & torch.isfinite(mass) & ((mass - 1).abs() <= 1e-4)).all(-1)
        out.valid.copy_(valid)
        if self.token_limits is not None:
            for mask in self.probability_masks:
                mask.stage()
        for mask in self.probability_masks:
            if self.token_limits is None:
                mask.stage()
            mask()
        self.safe_ids.copy_(torch.where(valid[:, None], ids, 0))
        self.seed_bits.copy_(self.state.seed.view(torch.int64)[safe] ^ TARGET_RNG_DOMAIN)
        self.offset.copy_(torch.where(self.rng.generation[safe] == self.generations, self.rng.target_offset[safe], 0))
        self.independent_accepted.zero_()
        self.emitted_drafts.zero_()
        tokens, _, _ = verify_chain(self.safe_draft_probs, self.safe_ids, self.safe_target_probs,
            self.independent_accepted, self.emitted_drafts, seed=self.seed_bits, offset=self.offset)
        accepted = self.emitted_drafts
        if self.token_limits is None:
            out.offered_drafts.fill_(self.drafts.shape[1])
        else:
            # The fixed-width library may accept dummy columns beyond a short
            # tail. Only the real prefix belongs to the commit contract.
            out.offered_drafts.copy_((self.token_limits - 1).clamp(0, self.drafts.shape[1]))
            accepted = torch.minimum(accepted, out.offered_drafts)
        out.token_ids.copy_(tokens)
        out.accepted_drafts.copy_(torch.where(valid, accepted, 0))
        out.proposed_count.copy_(torch.where(valid, accepted + 1, 0))
        out.rng_increment.copy_(torch.where(valid, self.draw_reservation, 0))
        out.token_ids.masked_fill_(~valid[:, None], -1)
        if self.drafts.shape[1]:
            indices = self.safe_ids.long().unsqueeze(-1)
            draft = self.safe_draft_probs.gather(-1, indices).squeeze(-1)
            target = self.safe_target_probs[:, :-1].gather(-1, indices).squeeze(-1)
            ratio = torch.where(draft > 0, (target / draft).clamp(max=1.), (target > 0).float())
            # Serial products preserve monotonicity despite FP32 rounding at unit ratios.
            prefixes = [ratio[:, 0]]
            for depth in range(1, self.drafts.shape[1]):
                prefixes.append(prefixes[-1] * ratio[:, depth])
            out.survival.fill_(-1.)
            out.survival[:, :self.drafts.shape[1]].copy_(torch.where(valid[:, None], torch.stack(prefixes, -1), -1.))
        if self.broadcast is not None:
            self.broadcast()
        return out


@triton.jit
def _speculative_commit_kernel(
    AcceptanceTokens, AcceptanceProposed, AcceptanceAccepted, AcceptanceOffered,
    AcceptanceValid, AcceptanceIncrement, AcceptanceSurvival,
    Inputs, Slots, Generations, LiveRows,
    Generation, Consumed, Generated, Pending, Status, Error, Counter, Histogram,
    MaxNewTokens, EosTokenIds, EosCount, History, RngGeneration, RngOffset,
    CopyOfferedMask, TokenLimits,
    EmittedIds, CommittedInputIds, EmittedCount, AcceptedCount, AcceptedDrafts, CommitColumn,
    ConsumedBefore, GeneratedBefore, HistoryBefore, ConsumedAfter, HistoryAfter, Owners,
    RecordStaging, Records, SurvivalStaging, Survival, Frame, Sequence,
    consumed_stride, history_stride, draft_context_lag,
    CAPACITY: tl.constexpr, BATCH: tl.constexpr, WIDTH: tl.constexpr, VOCAB: tl.constexpr,
    TOKEN_CAPACITY: tl.constexpr, RECORD_FIELDS: tl.constexpr, EOS_CAPACITY: tl.constexpr,
    RUNNING_STATE: tl.constexpr, FINISHED_STATE: tl.constexpr, ERROR_STATE: tl.constexpr,
    DUPLICATE_SLOT_ERROR: tl.constexpr, INVALID_DISTRIBUTION_ERROR: tl.constexpr,
    INVALID_SPECULATION_ERROR: tl.constexpr, HAS_HISTORY: tl.constexpr, HAS_RNG: tl.constexpr,
    HAS_LIMITS: tl.constexpr, HAS_RECORDS: tl.constexpr, HAS_SURVIVAL: tl.constexpr,
    HAS_DRAFT_CONTEXT: tl.constexpr,
):
    """Finalize each physical slot once, including every row mapped to that slot."""
    program = tl.program_id(0)
    live_rows = tl.load(LiveRows)
    if program == CAPACITY:
        # Out-of-range rows have no physical owner. Their public outputs are still cleared.
        tl.store(Owners + CAPACITY, -1)
        for row in tl.static_range(BATCH):
            row_slot = tl.load(Slots + row)
            if (row_slot < 0) | (row_slot >= CAPACITY):
                safe = tl.minimum(tl.maximum(row_slot, 0), CAPACITY - 1).to(tl.int64)
                tl.store(ConsumedBefore + row, tl.load(Consumed + safe * consumed_stride))
                tl.store(GeneratedBefore + row, tl.load(Generated + safe))
                if HAS_HISTORY:
                    tl.store(HistoryBefore + row * 2, tl.load(History + safe * history_stride))
                    tl.store(HistoryBefore + row * 2 + 1, tl.load(History + safe * history_stride + 1))
                tl.store(EmittedCount + row, 0)
                tl.store(AcceptedCount + row, 0)
                tl.store(AcceptedDrafts + row, 0)
                tl.store(CommitColumn + row, -1)
                for column in tl.static_range(WIDTH):
                    tl.store(EmittedIds + row * WIDTH + column, -1)
                    tl.store(CommittedInputIds + row * WIDTH + column, -1)
        return

    slot = program
    owner = -1
    count = 0
    for row in tl.static_range(BATCH):
        row_slot = tl.load(Slots + row)
        selected = ((row_slot == slot) & (row < live_rows) & (live_rows >= 0) & (live_rows <= BATCH)
                    & (tl.load(Generation + slot) == tl.load(Generations + row)))
        owner = tl.where(selected, row, owner)
        count += selected.to(tl.int32)
    tl.store(Owners + slot, owner)
    owned = owner >= 0
    source = tl.maximum(owner, 0)

    generation = tl.load(Generation + slot)
    consumed_before = tl.load(Consumed + slot * consumed_stride)
    generated_before = tl.load(Generated + slot)
    pending_before = tl.load(Pending + slot)
    status_before = tl.load(Status + slot)
    error_before = tl.load(Error + slot)
    maximum_new = tl.load(MaxNewTokens + slot)
    remaining = tl.maximum(maximum_new - generated_before, 0)
    enabled = (count == 1) & (status_before == RUNNING_STATE) & (remaining > 0)

    proposed = tl.load(AcceptanceProposed + source).to(tl.int64)
    accepted = tl.load(AcceptanceAccepted + source).to(tl.int64)
    offered = tl.load(AcceptanceOffered + source).to(tl.int64)
    increment = tl.load(AcceptanceIncrement + source)
    shape_valid = ((proposed >= 1) & (proposed <= WIDTH) & (accepted == proposed - 1)
                   & (offered >= accepted) & (offered <= WIDTH - 1))
    shape_valid &= (pending_before >= 0) & (tl.load(Inputs + source * WIDTH) == pending_before)
    if HAS_RNG:
        shape_valid &= increment >= 0
    else:
        shape_valid &= increment == 0
    if HAS_LIMITS:
        token_limit = tl.load(TokenLimits + source)
        shape_valid &= (token_limit >= 1) & (token_limit <= WIDTH)

    eos_position = WIDTH
    has_eos = False
    eos_count = tl.load(EosCount + slot)
    for column in tl.static_range(WIDTH):
        token = tl.load(AcceptanceTokens + source * WIDTH + column)
        input_token = tl.load(Inputs + source * WIDTH + column)
        proposed_column = column < proposed
        shape_valid &= ((token >= 0) & (token < VOCAB)) | ~proposed_column
        shape_valid &= ((input_token >= 0) & (input_token < VOCAB)) | ~proposed_column
        if column + 1 < WIDTH:
            shape_valid &= ((column >= accepted)
                            | (token == tl.load(Inputs + source * WIDTH + column + 1)))
        token_is_eos = False
        for eos in tl.static_range(EOS_CAPACITY):
            token_is_eos |= ((eos < eos_count)
                             & (token == tl.load(EosTokenIds + slot * EOS_CAPACITY + eos)))
        eos_here = token_is_eos & proposed_column
        has_eos |= eos_here
        eos_position = tl.where(eos_here & (column + 1 < eos_position), column + 1, eos_position)

    valid = (tl.load(AcceptanceValid + source) != 0) & shape_valid
    emitted = tl.minimum(tl.minimum(proposed, remaining), eos_position)
    if HAS_LIMITS:
        emitted = tl.minimum(emitted, token_limit)
    emitted = tl.where(enabled & valid, tl.maximum(emitted, 0), 0)
    emitted_drafts = tl.minimum(tl.maximum(accepted, 0), emitted)
    live = enabled & valid
    pending_column = tl.minimum(tl.maximum(emitted - 1, 0), WIDTH - 1)
    pending = tl.load(AcceptanceTokens + source * WIDTH + pending_column)
    consumed = consumed_before + emitted
    generated = generated_before + emitted
    terminal = (generated >= maximum_new) | (has_eos & (eos_position <= emitted))
    failed = enabled & ~valid
    duplicate = count > 1
    status = tl.where(duplicate | failed, ERROR_STATE,
        tl.where((count == 1) & (status_before == RUNNING_STATE) & (terminal | (remaining == 0)),
                 FINISHED_STATE, status_before))
    error = tl.where(duplicate, DUPLICATE_SLOT_ERROR,
        tl.where(failed, tl.where(shape_valid, INVALID_DISTRIBUTION_ERROR, INVALID_SPECULATION_ERROR),
                 error_before))

    # Rows sharing a slot read the same pre-commit state. The slot program publishes their
    # outputs before mutating that state, so duplicate and stale rows cannot observe a partial commit.
    for row in tl.static_range(BATCH):
        row_slot = tl.load(Slots + row)
        if row_slot == slot:
            selected = ((row < live_rows) & (live_rows >= 0) & (live_rows <= BATCH)
                        & (generation == tl.load(Generations + row)))
            tl.store(ConsumedBefore + row, consumed_before)
            tl.store(GeneratedBefore + row, generated_before)
            if HAS_HISTORY:
                tl.store(HistoryBefore + row * 2, tl.load(History + slot * history_stride))
                tl.store(HistoryBefore + row * 2 + 1, tl.load(History + slot * history_stride + 1))
            tl.store(EmittedCount + row, tl.where(selected, emitted, 0))
            tl.store(AcceptedCount + row, tl.where(selected, emitted, 0))
            tl.store(AcceptedDrafts + row, tl.where(selected, emitted_drafts, 0))
            tl.store(CommitColumn + row, tl.where(selected, emitted - 1, -1))
            for column in tl.static_range(WIDTH):
                take = selected & (column < emitted)
                token = tl.load(AcceptanceTokens + source * WIDTH + column)
                input_token = tl.load(Inputs + source * WIDTH + column)
                tl.store(EmittedIds + row * WIDTH + column, tl.where(take, token, -1))
                tl.store(CommittedInputIds + row * WIDTH + column, tl.where(take, input_token, -1))

    tl.store(ConsumedAfter + slot, tl.where(owned, consumed, consumed_before))
    if HAS_HISTORY:
        old_zero = tl.load(History + slot * history_stride)
        old_one = tl.load(History + slot * history_stride + 1)
        for part in tl.static_range(2):
            index = emitted + part
            from_history = index < 2
            history_value = tl.load(History + slot * history_stride + tl.minimum(tl.maximum(index, 0), 1),
                                    mask=owned & from_history, other=0)
            input_column = tl.minimum(tl.maximum(index - 2, 0), WIDTH - 1)
            input_value = tl.load(Inputs + source * WIDTH + input_column,
                                  mask=owned & ~from_history, other=0)
            previous = old_zero if part == 0 else old_one
            value = tl.where((emitted > 0) & owned,
                             tl.where(from_history, history_value, input_value), previous)
            tl.store(HistoryAfter + slot * 2 + part, value)

    # Completion records retain their native field layout. Idle slots are explicitly reset in
    # the active frame while the other frame remains untouched.
    frame = tl.load(Frame) if HAS_RECORDS else 0
    sequence = tl.load(Sequence) if HAS_RECORDS else 0
    copy_mask = tl.load(CopyOfferedMask + source)
    for field in tl.static_range(RECORD_FIELDS):
        value = tl.full((), 0, tl.int64)
        if field == 0:
            value = tl.where(owned, generation, 0)
        elif field == 1:
            value = tl.where(owned, sequence, 0)
        elif field == 2:
            value = tl.where(owned, consumed, 0)
        elif field == 3:
            value = tl.where(owned, generated, 0)
        elif field == 4:
            value = tl.where(owned & (emitted > 0), pending, -1)
        elif field == 5:
            value = tl.where(owned, status, 0).to(tl.int64)
        elif field == 6:
            value = tl.where(owned, error, 0).to(tl.int64)
        elif field == 8:
            value = tl.where(owned, emitted, 0)
        elif field == 9:
            value = tl.where(owned & live, offered, 0)
        elif field == 10:
            value = tl.where(owned, emitted_drafts, 0)
        elif field == 11:
            value = tl.where(owned & live, copy_mask, 0)
        elif field == 12:
            value = tl.full((), -1, tl.int64)
        elif field == 13:
            if HAS_DRAFT_CONTEXT:
                value = tl.where(owned, tl.maximum(consumed - draft_context_lag, 0), 0)
            else:
                value = tl.full((), -1, tl.int64)
        elif field == 15:
            value = tl.where(owned, WIDTH, 0).to(tl.int64)
        elif field >= 16:
            record_column = field - 16
            value = tl.full((), -1, tl.int64)
            if record_column < WIDTH:
                token = tl.load(AcceptanceTokens + source * WIDTH + record_column)
                value = tl.where(owned & (record_column < emitted), token, -1)
        tl.store(RecordStaging + slot * RECORD_FIELDS + field, value)
        if HAS_RECORDS:
            tl.store(Records + (frame * CAPACITY + slot) * RECORD_FIELDS + field, value)

    if HAS_SURVIVAL:
        logical = tl.minimum(offered, tl.maximum(remaining - 1, 0))
        if HAS_LIMITS:
            logical = tl.minimum(logical, tl.maximum(tl.load(TokenLimits + source) - 1, 0))
        extent = tl.minimum(logical, tl.where(emitted > emitted_drafts, logical, emitted_drafts))
        for column in tl.static_range(TOKEN_CAPACITY - 1):
            value = -1.
            if column < WIDTH - 1:
                survival = tl.load(AcceptanceSurvival + source * (WIDTH - 1) + column)
                value = tl.where(owned & live & (column < extent), survival, -1.)
            tl.store(SurvivalStaging + slot * (TOKEN_CAPACITY - 1) + column, value)
            tl.store(Survival + (frame * CAPACITY + slot) * (TOKEN_CAPACITY - 1) + column, value)

    if owned:
        for column in tl.static_range(WIDTH):
            token = tl.load(AcceptanceTokens + source * WIDTH + column)
            safe_token = tl.minimum(tl.maximum(token, 0), VOCAB - 1)
            address = Histogram + slot * VOCAB + safe_token
            histogram_previous = tl.load(address)
            tl.store(address, histogram_previous + (column < emitted).to(tl.int32))
        tl.store(Consumed + slot * consumed_stride, consumed)
        tl.store(Generated + slot, generated)
        tl.store(Pending + slot, tl.where(emitted > 0, pending, pending_before))
        tl.store(Counter + slot, tl.load(Counter + slot) + emitted)
        tl.store(Status + slot, status)
        tl.store(Error + slot, error)
        if HAS_HISTORY:
            tl.store(History + slot * history_stride, tl.load(HistoryAfter + slot * 2))
            tl.store(History + slot * history_stride + 1, tl.load(HistoryAfter + slot * 2 + 1))
        if HAS_RNG:
            old_generation = tl.load(RngGeneration + slot)
            old_offset = tl.load(RngOffset + slot)
            base = tl.where(old_generation == generation, old_offset, 0)
            advance = (emitted > 0) & (increment > 0)
            tl.store(RngOffset + slot, tl.where(advance, base + increment, old_offset))
            tl.store(RngGeneration + slot, tl.where(advance, generation, old_generation))


class PreparedSpeculativeStateCommit:
    """Commit a verified chain prefix, optionally publishing native completion vectors.

    A round emitting t tokens commits verification input t-1, leaving emitted
    token t-1 pending. Exact snapshot maintenance selects the committed state
    column after the request's model submissions have drained.
    """

    def __init__(self, requests: DeviceRequestState, acceptance: SpeculativeAcceptance,
                 input_ids, slots, generations, live_rows, completion, frame_index,
                 submission_sequence, *, logits=None, logprobs=None, rng=None, copy_offered_mask=None, draft_context_lag=1, token_limits=None, buffers=None):
        records = None if completion is None else completion.records
        batch, width = input_ids.shape
        tokens = width if completion is None else completion.token_capacity
        if width > tokens:
            raise ValueError("native speculative width exceeds completion token capacity")
        self.token_capacity = tokens
        record_fields = VECTOR_TOKENS_FIELD + tokens
        _geometry(batch, width)
        device = input_ids.device
        if draft_context_lag is not None and (type(draft_context_lag) is not int or draft_context_lag < 0):
            raise ValueError("draft_context_lag must be a nonnegative token count or None")
        self.draft_context_lag = draft_context_lag
        self.history = getattr(requests, "ple_history", None)
        if token_limits is not None:
            _tensor(token_limits, (batch,), torch.int32, device, "token_limits")
        self.token_limits = token_limits
        if completion is None:
            if logits is not None or logprobs is not None:
                raise ValueError("private state commit does not publish logprobs")
        elif logprobs is None:
            if logits is None or logits.dtype not in (torch.bfloat16, torch.float32):
                raise ValueError("target_logits requires BF16 or FP32 storage")
            _tensor(logits, (batch, width, requests.vocab_size), logits.dtype, device, "target_logits")
        elif logits is not None:
            raise ValueError("raw target logits and a prepared logprob reduction are mutually exclusive")
        elif not callable(logprobs) or not callable(getattr(logprobs, "prepare", None)):
            raise TypeError("the logprob reduction requires prepare() and captured execution")
        _tensor(input_ids, (batch, width), torch.int64, device, "input_ids")
        _metadata(requests, slots, generations, live_rows, batch, device)
        acceptance.validate(batch, width, device)
        if completion is not None:
            validate_completion_buffers(completion.buffers(), requests.capacity, tokens)
            _tensor(records, (2, requests.capacity, record_fields), torch.int64, device, "completion_records")
            _tensor(frame_index, (1,), torch.int32, device, "frame_index")
            _tensor(submission_sequence, (1,), torch.int64, device, "submission_sequence")
        self.copy_offered_mask = torch.zeros(batch, dtype=torch.int64, device=device) if copy_offered_mask is None else copy_offered_mask
        _tensor(self.copy_offered_mask, (batch,), torch.int64, device, "copy_offered_mask")
        if rng is not None:
            for name in ("generation", "target_offset"):
                _tensor(getattr(rng, name), (requests.capacity,), torch.int64, device, f"rng.{name}")
        self.logprobs = None if completion is None else (PreparedLogprobs(logits, completion, slots, generations, live_rows, frame_index)
                        if logprobs is None else logprobs)
        self.state, self.acceptance, self.inputs, self.slots = requests, acceptance, input_ids, slots
        self.generations, self.live, self.records, self.frame, self.sequence = generations, live_rows, records, frame_index, submission_sequence
        self.rng = rng
        self.rows, self.columns = torch.arange(batch, device=device), torch.arange(width, device=device)
        self.eos_columns = torch.arange(requests.eos_token_ids.shape[1], device=device)
        self.history_columns = torch.arange(2, device=device)
        def zeros(shape, dtype=torch.int64):
            return torch.zeros(shape, dtype=dtype, device=device) if buffers is None else buffers.zeros(shape, dtype)
        self.emitted_ids = zeros(input_ids.shape).fill_(-1)
        self.committed_input_ids = zeros(input_ids.shape).fill_(-1)
        self.emitted_count = zeros((batch,), torch.int32)
        self.accepted_count = zeros((batch,), torch.int32)
        self.accepted_drafts = zeros((batch,), torch.int32)
        self.commit_column = zeros((batch,), torch.int32).fill_(-1)
        self.consumed_before = zeros((batch,))
        self.generated_before = zeros((batch,))
        self.history_before = zeros((batch, 2))
        # Pool-backed request state is staged here, so compiled commits write the pool without copying it.
        self.consumed_after = zeros((requests.capacity,))
        self.history_after = zeros((requests.capacity, 2))
        # One extra entry receives the rows that own no slot.
        self.owners = zeros((requests.capacity + 1,))
        self._records = zeros((requests.capacity, record_fields))
        self.survival = None if completion is None else completion.speculative_survival
        self._survival = zeros((requests.capacity, tokens - 1), torch.float32) if self.survival is not None else None
        self.survival_columns = torch.arange(tokens - 1, device=device)
        self.idle_record = torch.zeros(record_fields, dtype=torch.int64, device=device)
        self.idle_record[[4, 12, *range(VECTOR_TOKENS_FIELD, record_fields)]] = -1
        if draft_context_lag is None:
            self.idle_record[13] = -1
        self._kernel = None

    def prepare(self):
        if self.logprobs is not None:
            self.logprobs.prepare()
        if self.inputs.device.type != "cuda":
            return
        state, acceptance = self.state, self.acceptance
        batch, width = self.inputs.shape
        history = self.history if self.history is not None else self.history_after
        rng_generation = self.rng.generation if self.rng is not None else state.generation
        rng_offset = self.rng.target_offset if self.rng is not None else state.consumed_tokens
        records = self.records if self.records is not None else self._records
        survival = self.survival if self.survival is not None else acceptance.survival
        survival_staging = self._survival if self._survival is not None else acceptance.survival
        frame = self.frame if self.frame is not None else self.live
        sequence = self.sequence if self.sequence is not None else state.generation
        token_limits = self.token_limits if self.token_limits is not None else self.live
        self._kernel = prepare_triton(
            _speculative_commit_kernel,
            (acceptance.token_ids, acceptance.proposed_count, acceptance.accepted_drafts,
             acceptance.offered_drafts, acceptance.valid, acceptance.rng_increment, acceptance.survival,
             self.inputs, self.slots, self.generations, self.live,
             state.generation, state.consumed_tokens, state.generated_tokens, state.pending_token,
             state.status, state.error_code, state.rng_counter.view(torch.int64), state.histogram,
             state.max_new_tokens, state.eos_token_ids, state.eos_count, history,
             rng_generation, rng_offset, self.copy_offered_mask, token_limits,
             self.emitted_ids, self.committed_input_ids, self.emitted_count, self.accepted_count,
             self.accepted_drafts, self.commit_column, self.consumed_before, self.generated_before,
             self.history_before, self.consumed_after, self.history_after, self.owners,
             self._records, records, survival_staging, survival, frame, sequence,
             state.consumed_tokens.stride(0), history.stride(0),
             0 if self.draft_context_lag is None else self.draft_context_lag),
            (state.capacity + 1, 1, 1),
            CAPACITY=state.capacity, BATCH=batch, WIDTH=width, VOCAB=state.vocab_size,
            TOKEN_CAPACITY=self.token_capacity, RECORD_FIELDS=VECTOR_TOKENS_FIELD + self.token_capacity,
            EOS_CAPACITY=state.eos_token_ids.shape[1], RUNNING_STATE=RUNNING, FINISHED_STATE=FINISHED,
            ERROR_STATE=ERROR, DUPLICATE_SLOT_ERROR=DUPLICATE_SLOT,
            INVALID_DISTRIBUTION_ERROR=INVALID_DISTRIBUTION, INVALID_SPECULATION_ERROR=INVALID_SPECULATION,
            HAS_HISTORY=self.history is not None, HAS_RNG=self.rng is not None,
            HAS_LIMITS=self.token_limits is not None, HAS_RECORDS=self.records is not None,
            HAS_SURVIVAL=self.survival is not None, HAS_DRAFT_CONTEXT=self.draft_context_lag is not None,
            num_warps=1, enable_fp_fusion=False,
        )

    def __call__(self):
        if self.inputs.device.type == "cuda":
            if self._kernel is None:
                raise RuntimeError("speculative commit requires prepare() before CUDA execution")
            self._kernel()
            if self.records is not None:
                self.logprobs()
            return self
        return self._eager_call()

    def _eager_call(self):
        state, acceptance, columns = self.state, self.acceptance, self.columns
        width = columns.numel()
        safe = self.slots.long().clamp(0, state.capacity - 1)
        selected = ((self.rows < self.live[0]) & (self.live[0] >= 0) & (self.live[0] <= self.rows.numel())
            & (self.slots >= 0) & (self.slots < state.capacity) & (state.generation[safe] == self.generations))
        self.consumed_before.copy_(state.consumed_tokens[safe])
        self.generated_before.copy_(state.generated_tokens[safe])
        if self.history is not None:
            self.history_before.copy_(self.history[safe])

        # Every row commits from its slot's last selected row, which alone writes the slot's state.
        # Rows are evaluated together from the state before the round; each slot then takes its
        # owner's values in one update, so no slot is written twice whatever the core capacity.
        matches = selected[:, None] & selected[None, :] & (self.slots[:, None] == self.slots[None, :])
        count = matches.sum(1)
        row = torch.where(matches, self.rows[None, :], 0).amax(1)
        leader = selected & (row == self.rows)
        ids = acceptance.token_ids[row]
        inputs = self.inputs[row]
        proposed = acceptance.proposed_count[row].long()
        accepted = acceptance.accepted_drafts[row].long()
        offered = acceptance.offered_drafts[row].long()
        valid = acceptance.valid[row]
        increment = acceptance.rng_increment[row]
        status_before, error_before = state.status[safe], state.error_code[safe]
        generated_before, pending_before = state.generated_tokens[safe], state.pending_token[safe]
        max_new_tokens = state.max_new_tokens[safe]
        remaining = (max_new_tokens - generated_before).clamp_min(0)
        enabled = (count == 1) & (status_before == RUNNING) & (remaining > 0)
        proposal = columns[None, :] < proposed[:, None]
        shape_valid = ((proposed >= 1) & (proposed <= width) & (accepted == proposed - 1)
            & (offered >= accepted) & (offered <= width - 1))
        shape_valid &= (((ids >= 0) & (ids < state.vocab_size)) | ~proposal).all(-1)
        shape_valid &= (((inputs >= 0) & (inputs < state.vocab_size)) | ~proposal).all(-1)
        shape_valid &= (pending_before >= 0) & (inputs[:, 0] == pending_before)
        shape_valid &= ((ids[:, :-1] == inputs[:, 1:]) | ~(columns[None, :-1] < accepted[:, None])).all(-1)
        if self.rng is None:
            shape_valid &= increment == 0
        else:
            shape_valid &= increment >= 0
        if self.token_limits is not None:
            limits = self.token_limits[row]
            shape_valid &= (limits >= 1) & (limits <= width)
        valid = valid & shape_valid
        eos = ((ids[:, :, None] == state.eos_token_ids[safe][:, None, :])
            & (self.eos_columns[None, None, :] < state.eos_count[safe][:, None, None])).any(-1)
        eos_position = torch.where(eos & proposal, columns[None, :] + 1, width).amin(-1)
        emitted = torch.minimum(torch.minimum(proposed, remaining), eos_position)
        if self.token_limits is not None:
            emitted = torch.minimum(emitted, self.token_limits[row])
        emitted = torch.where(enabled & valid, emitted.clamp_min(0), 0)
        emitted_drafts = torch.minimum(accepted.clamp_min(0), emitted)
        take = columns[None, :] < emitted[:, None]
        pending = ids.gather(1, (emitted - 1).clamp(0, width - 1)[:, None])[:, 0]
        consumed = state.consumed_tokens[safe] + emitted
        generated = generated_before + emitted
        terminal = (generated >= max_new_tokens) | (eos & take).any(-1)
        failed = enabled & ~valid
        duplicate = count > 1
        status = torch.where(duplicate | failed, ERROR,
            torch.where((count == 1) & (status_before == RUNNING) & (terminal | (remaining == 0)), FINISHED, status_before))
        error = torch.where(duplicate, DUPLICATE_SLOT,
            torch.where(failed, torch.where(shape_valid, INVALID_DISTRIBUTION, INVALID_SPECULATION), error_before))
        generation = state.generation[safe]
        counter = state.rng_counter.view(torch.int64)
        counters = counter[safe] + emitted.view(-1, *([1] * (counter.dim() - 1)))
        if self.history is not None:
            history = self.history[safe]
            tail = torch.cat((history, inputs), 1).gather(1, emitted[:, None] + self.history_columns[None, :])
            history = torch.where((emitted > 0)[:, None], tail, history)
        if self.rng is not None:
            offset = self.rng.target_offset[safe]
            base = torch.where(self.rng.generation[safe] == generation, offset, 0)
            advance = (emitted > 0) & (increment > 0)
            rng_offset = torch.where(advance, base + increment, offset)
            rng_generation = torch.where(advance, generation, self.rng.generation[safe])
        live = enabled & valid
        if self.records is not None:
            record = torch.cat((torch.stack((generation, self.sequence.expand_as(generation), consumed, generated,
                torch.where(emitted > 0, pending, -1), status.long(), error.long(), torch.zeros_like(emitted), emitted,
                torch.where(live, offered, 0), emitted_drafts, torch.where(live, self.copy_offered_mask[row], 0),
                torch.full_like(emitted, -1),
                ((consumed - self.draft_context_lag).clamp_min(0) if self.draft_context_lag is not None
                 else torch.full_like(emitted, -1)),
                torch.zeros_like(emitted), torch.full_like(emitted, width)), 1),
                torch.where(take, ids, -1), torch.full((emitted.numel(), self.token_capacity - width), -1, dtype=torch.int64, device=ids.device)), 1)

        # Records and per-row outputs precede request-state mutation: compiled graphs must not
        # re-derive enabled/valid fields from the status and token counts this round rewrites.
        self.emitted_ids.copy_(torch.where(selected[:, None] & take, ids, -1))
        self.committed_input_ids.copy_(torch.where(selected[:, None] & take, inputs, -1))
        self.emitted_count.copy_(torch.where(selected, emitted, 0))
        self.accepted_count.copy_(torch.where(selected, emitted, 0))
        self.accepted_drafts.copy_(torch.where(selected, emitted_drafts, 0))
        self.commit_column.copy_(torch.where(selected, emitted - 1, -1))
        self.owners.fill_(-1)
        self.owners.scatter_(0, torch.where(leader, safe, state.capacity), self.rows)
        owner = self.owners[:state.capacity]
        owned, source = owner >= 0, owner.clamp_min(0)
        if self._survival is not None:
            logical = torch.minimum(offered, (remaining - 1).clamp_min(0))
            if self.token_limits is not None:
                logical = torch.minimum(logical, (self.token_limits[row] - 1).clamp_min(0))
            extent = torch.minimum(logical, torch.where(emitted > emitted_drafts, logical, emitted_drafts))
            observed = owned[:, None] & live[source, None] & (self.survival_columns < extent[source, None])
            values = torch.cat((acceptance.survival[row][source],
                torch.full((state.capacity, self.token_capacity - width), -1., device=ids.device)), 1)
            self._survival.copy_(torch.where(observed, values, -1.))
            self.survival.index_copy_(0, self.frame.long(), self._survival.unsqueeze(0))

        def updated(tensor, values):
            mask = owned.view(-1, *([1] * (tensor.dim() - 1)))
            return torch.where(mask, values[source].to(tensor.dtype), tensor)

        def commit(tensor, values):
            tensor.copy_(updated(tensor, values))

        # Consumed tokens and history may be views of the state pool: both are read before
        # either is written, so compiled commits never materialize an updated pool.
        self.consumed_after.copy_(updated(state.consumed_tokens, consumed))
        if self.history is not None:
            self.history_after.copy_(updated(self.history, history))
        if self.records is not None:
            self._records.copy_(torch.where(owned[:, None], record[source], self.idle_record))
        state.histogram.view(-1).scatter_add_(0, (safe[:, None] * state.vocab_size
            + ids.clamp(0, state.vocab_size - 1)).view(-1), (take & leader[:, None]).to(torch.int32).view(-1))
        commit(state.generated_tokens, generated)
        commit(state.pending_token, torch.where(emitted > 0, pending, pending_before))
        commit(counter, counters)
        commit(state.status, status)
        commit(state.error_code, error)
        if self.rng is not None:
            commit(self.rng.target_offset, rng_offset)
            commit(self.rng.generation, rng_generation)
        state.consumed_tokens.copy_(self.consumed_after)
        if self.history is not None:
            self.history.copy_(self.history_after)
        if self.records is not None:
            self.records.index_copy_(0, self.frame.long(), self._records.unsqueeze(0))
            self.logprobs()
        return self


class PreparedSpeculativeCommit(PreparedSpeculativeStateCommit):
    """Commit a verified prefix and publish the prepared completion token vector."""

    def __init__(self, requests, acceptance, input_ids, slots, generations, live_rows,
                 completion, frame_index, submission_sequence, **kwargs):
        if completion is None:
            raise ValueError("native speculative commit requires completion storage")
        super().__init__(requests, acceptance, input_ids, slots, generations, live_rows,
                         completion, frame_index, submission_sequence, **kwargs)
