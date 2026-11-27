"""Focused lifecycle/admission tests; only the process/CUDA boundaries are simulated."""
from concurrent.futures import Future
from types import SimpleNamespace
import os

import pytest
from ignition.preparation import compile_pool as C
from ignition.preparation.tuning import with_autotune_effort


def config(**updates):
    return SimpleNamespace(**(dict(devices=(0,), hosts=None, compile_workers=1,
        compile_decoder=True, headroom_bytes=5 << 30, autotune_effort="default") | updates))


@pytest.fixture
def backend(monkeypatch):
    from torch._inductor.compile_worker import subproc_pool
    events, pools = [], []

    class FakePool:
        def __init__(self, workers, **kwargs):
            assert workers == 1
            self.identity = dict(pid=7000 + len(pools), context=12345, device="cuda:0")
            pools.append(self)
            events.append("spawn")

        def submit(self, function, *args):
            future = Future()
            if function is C._initialize_context:
                events.append("warm")
            else:
                assert function is C._compile_forward and args[-1] == self.identity
                events.append("compile")
            future.set_result(dict(self.identity))
            return future

        def shutdown(self):
            events.append("close")

    def resources(*args, **kwargs):
        events.append("admit")
        return C.CompilerResources(16, 64 << 30, 1, 18 << 30, 8 << 30)

    monkeypatch.setattr(subproc_pool, "SubprocPool", FakePool)
    monkeypatch.setattr(C, "compiler_resources", resources)
    return events, pools


def test_wrapper_warms_before_weights_and_reuses_one_worker(backend):
    events, pools = backend

    @with_autotune_effort
    def prepare(snapshot, cfg, *, rank):
        assert events == ["admit", "spawn", "warm"]
        events.append("weights")
        early = C._EARLY_POOL.get()
        with C.admitted_compile_pool("cuda:0", compile_workers=1) as compiler:
            assert compiler is early
            a = compiler.submit_payload(b"one", "/unused/one").result()
            b = compiler.submit_payload(b"two", "/unused/two").result()
            assert a == b == compiler.warm_identity
            assert compiler.completed_contexts == [a, b]
        assert events[-1] == "close" and early.closed

    prepare(None, config(), rank=0)
    assert events == ["admit", "spawn", "warm", "weights", "admit", "compile", "compile", "close"]
    assert len(pools) == 1 and C._EARLY_POOL.get() is None


@pytest.mark.parametrize("failure", ["inspection", "weights", "construction"])
def test_pre_session_failure_closes_early_child(backend, failure):
    events, _ = backend

    @with_autotune_effort
    def prepare(snapshot, cfg, *, rank):
        raise ValueError(failure)

    with pytest.raises(ValueError, match=failure):
        prepare(None, config(), rank=0)
    assert events[-1] == "close" and C._EARLY_POOL.get() is None


def test_later_admission_denial_closes_child_without_second_pool(backend, monkeypatch):
    events, pools = backend
    with pytest.raises(MemoryError):
        with C.early_compile_pool(config(), 0):
            monkeypatch.setattr(C, "compiler_resources", lambda *a, **k:
                C.CompilerResources(1, 10 << 30, 1, 18 << 30, 8 << 30))
            with C.admitted_compile_pool("cuda:0", compile_workers=1):
                pytest.fail("denied work ran")
    assert events[-1] == "close" and len(pools) == 1 and C._EARLY_POOL.get() is None


def test_cache_hits_or_zero_jobs_close_normally(backend):
    events, pools = backend
    with C.early_compile_pool(config(), 0) as pool:
        assert not pool.completed_contexts
        C.close_unused_early_pool("cuda:0")
        assert pool.closed
    assert events.count("close") == 1 and len(pools) == 1


def test_local_cache_hit_scope_has_no_compile_and_closes(backend):
    events, _ = backend
    with C.early_compile_pool(config(), 0):
        with C.admitted_compile_pool("cuda:0", compile_workers=1):
            pass
    assert events == ["admit", "spawn", "warm", "admit", "close"]


@pytest.mark.parametrize("rank", range(16))
def test_single_host_tp16_does_not_spawn_sixteen_early_workers(backend, rank):
    events, pools = backend
    with C.early_compile_pool(config(devices=tuple(range(16)), hosts=("same-host",) * 16), rank) as pool:
        assert pool is None
    assert not pools and not events


def test_local_multigpu_without_hosts_keeps_existing_lazy_admission(backend):
    events, _ = backend
    with C.early_compile_pool(config(devices=(0, 1)), 0) as pool:
        assert pool is None
    assert not events


def test_multi_host_single_local_rank_is_eligible(backend):
    events, pools = backend
    with C.early_compile_pool(config(devices=(0,) * 16, hosts=tuple(f"host-{i}" for i in range(16))), 7):
        assert events[-1] == "warm"
    assert len(pools) == 1


@pytest.mark.parametrize("updates", [dict(compile_decoder=False), dict(compile_workers=None), dict(compile_workers=2)])
def test_unselected_early_lifecycle_does_not_change_existing_path(backend, updates):
    events, pools = backend
    with C.early_compile_pool(config(**updates), 0) as pool:
        assert pool is None
    assert not pools and not events


def test_worker_budget_mismatch_is_not_silently_replaced(backend):
    _, pools = backend
    with C.early_compile_pool(config(), 0):
        with pytest.raises(RuntimeError, match="worker budget"):
            with C.admitted_compile_pool("cuda:0", workers=2):
                pass
    assert len(pools) == 1


def test_replaced_worker_is_rejected_before_cuda(monkeypatch):
    def unexpected(*args):
        pytest.fail("replacement tried to create a late CUDA context")
    monkeypatch.setattr(C, "_initialize_context", unexpected)
    with pytest.raises(RuntimeError, match="process was replaced") as error:
        C._compile_forward(b"", "cuda:0", {}, "/unused", 1, False,
                           dict(pid=os.getpid() + 100000, context=1, device="cuda:0"))
    assert "context diagnostics" in error.value.__notes__[0]


def test_diagnostic_read_failure_cannot_mask_original(monkeypatch):
    monkeypatch.setattr(C.host_memory, "available_bytes", lambda: (_ for _ in ()).throw(OSError("unavailable")))
    value = C._context_diagnostics("cuda:0")
    assert "unavailable" in value["available_bytes"] and "rss_bytes" in value


def test_real_torch_subprocess_transports_exception_notes():
    from torch._inductor.compile_worker.subproc_pool import SubprocKind, SubprocPool
    from cpu_worker_tasks import fail_context_without_cuda
    pool = SubprocPool(1, kind=SubprocKind.SPAWN)
    try:
        future = pool.submit(fail_context_without_cuda)
        with pytest.raises(Exception) as error:
            future.result(timeout=90)
        message = str(error.value)
        assert "ValueError: CPU simulated context failure" in message
        assert "forward compiler context diagnostics:" in message
        assert "rss_bytes" in message and "mem_available_bytes" in message and "buddyinfo" in message
    finally:
        pool.shutdown()


@pytest.mark.parametrize("mode", ["jobs", "cache-hits", "zero-work", "denial", "compile-error"])
def test_actual_forward_cache_releases_worker_before_materialize(backend, monkeypatch, tmp_path, mode):
    from contextlib import nullcontext
    from ignition.preparation import aot, inductor_tuning
    events, pools = backend
    monkeypatch.setattr(inductor_tuning, "InductorSelections",
                        lambda *a, **k: SimpleNamespace(release=lambda value: None))
    monkeypatch.setattr(aot, "_guard_code_cache", lambda *a: nullcontext())
    monkeypatch.setattr(aot, "release_unused", lambda **kw: None)
    cache = object.__new__(aot.ForwardCache)
    cache.device = C.torch.device("cuda:0")
    cache.headroom_bytes = 8 << 30
    cache.options = C._OPTIONS
    cache.compile_workers = 1
    cache.lock_gpu_clocks = False
    cache.root = tmp_path / "forward-cache"
    bound = lambda owner, pending=None: SimpleNamespace(
        owner=owner, pending=pending, cache_hit=pending is None, prepare_capture=lambda: None)

    def prepare(forward, *, compiler, **kwargs):
        if mode == "compile-error":
            raise ValueError("catalog compilation failure")
        pending = None if mode == "cache-hits" else compiler.submit_payload(b"case", "/unused")
        return bound(forward, pending), tmp_path / "artifact"

    monkeypatch.setattr(cache, "_prepare", prepare)
    monkeypatch.setattr(cache, "_load", lambda owner, *a, **k: bound(owner))
    monkeypatch.setattr(cache, "_warm", lambda value, *a, **k: value)
    with C.early_compile_pool(config(), 0) as pool:
        if mode == "denial":
            monkeypatch.setattr(C, "compiler_resources", lambda *a, **k:
                C.CompilerResources(1, 10 << 30, 1, 18 << 30, 8 << 30))
        functions = {} if mode == "zero-work" else {"one": object(), "two": object()}
        materialized = []

        def materialize():
            assert pool.closed and pool.pool is None and events[-1] == "close"
            materialized.append(True)

        def run():
            return cache._prepare_many(functions, {k: None for k in functions},
                progress=None, coordinator=None, materialize=materialize,
                warmup=nullcontext, before_run=None)

        if mode in ("denial", "compile-error"):
            with pytest.raises(MemoryError if mode == "denial" else ValueError):
                run()
            assert not materialized
        else:
            run()
            assert materialized == [True]
        assert pool.closed and pool.pool is None
    assert len(pools) == 1 and events.count("close") == 1 and C._EARLY_POOL.get() is None
