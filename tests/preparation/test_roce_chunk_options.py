# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU tests for opt-in RoCE chunk sizing and explicit communicator preservation."""

import sys
from types import SimpleNamespace

import pytest


CAPACITIES = dict(
    group=None,
    device="cpu",
    max_tokens=16,
    pipe_tokens=16,
    hidden_size=128,
    gather_bytes=128,
)


@pytest.fixture
def fake_roce(monkeypatch):
    from ignition.cli import environment
    from ignition.components import roce
    from ignition.preparation import collectives

    created = []

    class AllReduce:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            created.append(self)

    monkeypatch.setattr(roce, "AllReduce", AllReduce)
    monkeypatch.setitem(sys.modules, "flare_heliopause", SimpleNamespace(roce_gid_index=lambda: 3))
    monkeypatch.setattr(environment, "_roce_devices", ())
    monkeypatch.setattr(environment, "_roce_traffic_class", 0)
    monkeypatch.delenv("FLARE_ROCE_PIPE_CHUNK_BYTES", raising=False)
    monkeypatch.delenv("FLARE_ROCE_VARLEN_CHUNK_BYTES", raising=False)
    return collectives, created


def test_chunk_kwargs_are_absent_by_default(fake_roce):
    collectives, created = fake_roce

    runtime = collectives.create_roce_runtime(**CAPACITIES, varlen_bytes=4096)

    assert created == [runtime]
    assert "pipe_chunk_bytes" not in runtime.kwargs
    assert "varlen_chunk_bytes" not in runtime.kwargs
    assert runtime.kwargs["max_varlen_bytes"] == 4096


def test_explicit_chunk_overrides_are_forwarded(fake_roce):
    collectives, created = fake_roce

    runtime = collectives.create_roce_runtime(
        **CAPACITIES,
        varlen_bytes=1 << 20,
        pipe_chunk_bytes=128 << 10,
        varlen_chunk_bytes=256 << 10,
    )

    assert runtime.kwargs["pipe_chunk_bytes"] == 128 << 10
    assert runtime.kwargs["varlen_chunk_bytes"] == 256 << 10


def test_environment_chunk_overrides_are_forwarded(fake_roce, monkeypatch):
    collectives, created = fake_roce
    monkeypatch.setenv("FLARE_ROCE_PIPE_CHUNK_BYTES", str(256 << 10))
    monkeypatch.setenv("FLARE_ROCE_VARLEN_CHUNK_BYTES", str(512 << 10))

    runtime = collectives.create_roce_runtime(**CAPACITIES, varlen_bytes=1 << 20)

    assert runtime.kwargs["pipe_chunk_bytes"] == 256 << 10
    assert runtime.kwargs["varlen_chunk_bytes"] == 512 << 10


@pytest.mark.parametrize(
    "option,value",
    [
        ("pipe_chunk_bytes", 15),
        ("pipe_chunk_bytes", 0),
        ("varlen_chunk_bytes", 17),
        ("varlen_chunk_bytes", -16),
    ],
)
def test_invalid_chunk_overrides_are_rejected(fake_roce, option, value):
    collectives, created = fake_roce

    with pytest.raises(ValueError, match="multiple of 16"):
        collectives.create_roce_runtime(**CAPACITIES, varlen_bytes=4096, **{option: value})
    assert created == []


def test_varlen_chunk_override_must_fit_capacity(fake_roce):
    collectives, created = fake_roce

    with pytest.raises(ValueError, match="within the capacity"):
        collectives.create_roce_runtime(
            **CAPACITIES, varlen_bytes=4096, varlen_chunk_bytes=8192
        )
    assert created == []


def test_invalid_environment_chunk_override_is_rejected(fake_roce, monkeypatch):
    collectives, created = fake_roce
    monkeypatch.setenv("FLARE_ROCE_PIPE_CHUNK_BYTES", "17")

    with pytest.raises(ValueError, match="multiple of 16"):
        collectives.create_roce_runtime(**CAPACITIES)
    assert created == []


def test_explicit_multi_communicator_registration_is_preserved(fake_roce, monkeypatch):
    collectives, created = fake_roce
    from ignition.preparation import collectives as collectives_module
    from ignition.preparation.roce_transport import RegisteredTransport

    allocations = []

    def host_allocate(name, shape, dtype):
        allocations.append((name, shape, dtype))
        return SimpleNamespace(host_view=object())

    storage = SimpleNamespace(world=2, rank=0, transports=[], host_allocate=host_allocate)
    monkeypatch.setattr(collectives_module.dist, "get_world_size", lambda _group: 2)
    monkeypatch.setattr(collectives_module.dist, "get_rank", lambda _group: 0)

    runtime = collectives.create_roce_runtime(
        **CAPACITIES,
        core_storage=storage,
        communicator_id="draft",
        members=[0, 1],
        varlen_bytes=4096,
        ring=True,
        pipe_chunk_bytes=128 << 10,
        varlen_chunk_bytes=4096,
    )

    assert runtime.kwargs["ring"] is True
    assert runtime.kwargs["traffic_class"] == 0
    assert runtime.kwargs["gid_index"] == 3
    assert runtime.kwargs["pipe_chunk_bytes"] == 128 << 10
    assert runtime.kwargs["varlen_chunk_bytes"] == 4096
    runtime.kwargs["region_allocator"](16)
    assert allocations[0][0] == "roce.draft"
    assert len(storage.transports) == 1
    registered = storage.transports[0]
    assert isinstance(registered, RegisteredTransport)
    assert registered.runtime is runtime
    assert registered.communicator_id == "draft"
    assert registered.members == (0, 1)
