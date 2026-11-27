# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Trace and compile prepared forwards in workers without model storage."""

import multiprocessing
import json
import os
import sys
import socket
from contextlib import contextmanager
from contextvars import ContextVar
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import torch

from ignition import runtime_patches

from . import host_memory
from .compilation import _OPTIONS, _defer_full_collection
from .host_memory import cpu_workers, device_memory_info

# Device memory one compiler worker can hold: its CUDA context plus Inductor's constant folding.
_WORKER_DEVICE_BYTES = 2 << 30
# A discrete GPU's worker holds only device memory, about 0.7 GiB for Kimi K3's 93-layer forwards.
_DISCRETE_WORKER_DEVICE_BYTES = 1 << 30
_EARLY_POOL = ContextVar("flare_early_forward_compile_pool", default=None)


def _context_diagnostics(device):
    """Best-effort CPU facts; never initialize CUDA or mask a compiler error."""
    record = dict(pid=os.getpid(), device=str(device))
    for key, read in (
        ("host", socket.gethostname),
        ("available_bytes", host_memory.available_bytes),
        ("mem_available_bytes", lambda: int(next(line.split()[1] for line in
            Path("/proc/meminfo").read_text().splitlines() if line.startswith("MemAvailable:"))) * 1024),
        ("rss_bytes", lambda: int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")),
        ("buddyinfo", lambda: Path("/proc/buddyinfo").read_text()[:4096]),
    ):
        try:
            record[key] = read()
        except Exception as error:
            record[key] = f"unavailable: {type(error).__name__}: {error}"
    return record


def _initialize_context(device, num_threads, grad_enabled):
    before = _context_diagnostics(device)
    try:
        runtime_patches.apply()
        torch.set_num_threads(num_threads)
        torch.set_grad_enabled(grad_enabled)
        torch.cuda.set_device(device)
        torch.cuda.current_stream(device)
        from cuda.bindings import driver
        status, context = driver.cuCtxGetCurrent()
        if status != driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"compiler context query failed: {status}")
        return dict(pid=os.getpid(), context=int(context), device=str(device))
    except Exception as error:
        error.add_note("forward compiler context diagnostics: " + json.dumps(before))
        raise


@contextmanager
def early_compile_pool(config, rank=None):
    """Own one early worker for explicitly single-worker, single-rank hosts."""
    devices = getattr(config, "devices", ())
    hosts = getattr(config, "hosts", None)
    if (not getattr(config, "compile_decoder", False)
            or getattr(config, "compile_workers", None) != 1 or not devices):
        yield None
        return
    if rank is None:
        if len(devices) != 1:
            yield None
            return
        rank = 0
    local_ranks = len(devices) if hosts is None else sum(host == hosts[rank] for host in hosts)
    if local_ranks != 1:
        # Retain existing late admission for multi-rank hosts; do not multiply
        # an early host budget across independent preparation processes.
        yield None
        return
    if _EARLY_POOL.get() is not None:
        raise RuntimeError("nested early forward compiler ownership")
    with CompilePool(torch.device("cuda", devices[rank]),
                     headroom_bytes=getattr(config, "headroom_bytes", 0), compile_workers=1) as pool:
        pool.warm()
        token = _EARLY_POOL.set(pool)
        try:
            yield pool
        finally:
            _EARLY_POOL.reset(token)


@contextmanager
def admitted_compile_pool(device, *, headroom_bytes=0, options=None, compile_workers=None, workers=None):
    """Reuse the scoped context only after the ordinary resident admission."""
    early = _EARLY_POOL.get()
    if early is None:
        with CompilePool(device, headroom_bytes=headroom_bytes, options=options,
                         compile_workers=compile_workers, workers=workers) as pool:
            yield pool
        return
    try:
        expected_options = dict(_OPTIONS if options is None else options, compile_threads=1)
        if early.closed or early.device != torch.device(device) or early.options != expected_options:
            raise RuntimeError("early compiler pool does not match the admitted forward")
        if workers is None:
            resources = compiler_resources(device, headroom_bytes=headroom_bytes, options=options,
                                           compile_workers=compile_workers)
            workers = allocate_workers([resources], [resources.limit], ["local"])[0]
        if workers != early.workers:
            raise RuntimeError("resident admission differs from early compiler worker budget")
        # Resident samples include this worker; retain the conservative
        # remaining-work charge, without guessing a context-memory credit.
        yield early
    finally:
        # The compilation scope releases workers before materialization,
        # warmup and capture. The outer owner still closes earlier failures.
        early.close()


def close_unused_early_pool(device):
    pool = _EARLY_POOL.get()
    if pool is not None:
        if pool.device != torch.device(device):
            raise RuntimeError("unused compiler belongs to a different device")
        pool.close()


@dataclass(frozen=True)
class CompilerResources:
    capacity: int
    available: int
    limit: int
    worker_bytes: int
    headroom: int


def compiler_resources(device, *, headroom_bytes=0, options=None, compile_workers=None):
    """Sample a rank's device capacity and its host's compiler memory budget."""
    if type(headroom_bytes) is not int or headroom_bytes < 0:
        raise ValueError("headroom_bytes must be a nonnegative byte count")
    options = _OPTIONS if options is None else options
    limit = min(cpu_workers(compile_workers), cpu_workers())
    if compile_workers is None:
        limit = min(limit, options['compile_threads'])
    available = host_memory.available_bytes()
    free, total = device_memory_info(device)
    shared = torch.cuda.get_device_properties(device).is_integrated
    device_bytes = _WORKER_DEVICE_BYTES if shared else _DISCRETE_WORKER_DEVICE_BYTES
    capacity = max(0, (free - headroom_bytes) // device_bytes)
    if compile_workers is None:
        capacity = min(8, capacity)
    if shared:
        available = min(available, free)
    print("forward compiler resident memory " + json.dumps(dict(
        host=socket.gethostname(), pid=os.getpid(), device=str(device),
        available_bytes=available, device_free_bytes=free, device_total_bytes=total,
        torch_allocated_bytes=torch.cuda.memory_allocated(device),
        torch_reserved_bytes=torch.cuda.memory_reserved(device),
        early_worker_resident=_EARLY_POOL.get() is not None)),
        file=sys.stderr, flush=True)
    return CompilerResources(capacity, available, limit,
        host_memory.FORWARD_WORKER_BYTES + (device_bytes if shared else 0),
        max(host_memory._HEADROOM_BYTES, headroom_bytes if shared else 0))


def allocate_workers(resources, counts, hosts):
    """Admit forward compiler workers once per host, including zero-worker owners."""
    workers = [0] * len(resources)
    for host in dict.fromkeys(hosts):
        members = [rank for rank, name in enumerate(hosts) if name == host]
        jobs = sum(counts[rank] for rank in members)
        if not jobs:
            continue
        available = min(resources[rank].available for rank in members)
        headroom = max(resources[rank].headroom for rank in members)
        limit = min(jobs, min(resources[rank].limit for rank in members))
        remaining = available - headroom
        for _ in range(limit):
            able = [rank for rank in members if workers[rank] < resources[rank].capacity
                    and resources[rank].worker_bytes <= remaining]
            if not able:
                break
            rank = min(able, key=lambda rank: (workers[rank], rank))
            workers[rank] += 1
            remaining -= resources[rank].worker_bytes
        if not any(workers[rank] for rank in members):
            # Small forwards can fit below the concurrency estimate. Preserve one worker per host
            # under the minimum allowance without multiplying that allowance by the rank count.
            able = [rank for rank in members if resources[rank].capacity
                    and resources[rank].worker_bytes - host_memory.FORWARD_WORKER_BYTES
                    + host_memory._WORKER_BYTES <= remaining]
            if able:
                workers[able[0]] = 1
            else:
                raise MemoryError(f"host {host!r} has {jobs} missing forwards but no capacity for a forward compiler "
                                  f"({available >> 20} MiB available host memory, {headroom >> 20} MiB headroom)")
    return workers


@_defer_full_collection()
def _compile_forward(payload, device, options, path, num_threads, grad_enabled, expected_context=None):
    if expected_context is not None and os.getpid() != expected_context["pid"]:
        error = RuntimeError("early forward compiler process was replaced before compilation")
        error.add_note("forward compiler context diagnostics: " + json.dumps(_context_diagnostics(device)))
        raise error
    identity = _initialize_context(device, num_threads, grad_enabled)
    if expected_context is not None and identity != expected_context:
        raise RuntimeError(f"early compiler context identity changed: {expected_context} -> {identity}")
    from .aot import aot_forward
    from .device_binding import bind_device
    from .forward_metadata import loads

    # A lent forward's metadata names its owner's GPU; it loads bound to this worker's.
    with bind_device(device):
        forward = loads(payload)
    artifact = aot_forward(forward, options=options)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.tmp', delete=False) as file:
        temporary = Path(file.name)
    try:
        artifact.save_compiled_function(str(temporary))
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return identity


class CompilePool:
    def __init__(self, device, *, headroom_bytes=0, options=None, compile_workers=None, workers=None):
        """Use admitted workers, or size one rank's pool from its host and device resources."""
        self.device = torch.device(device)
        self.pool = None
        self.closed = False
        self.warm_identity = None
        self.completed_contexts = []
        options = dict(_OPTIONS if options is None else options)
        if workers is None:
            resources = compiler_resources(self.device, headroom_bytes=headroom_bytes, options=options,
                                           compile_workers=compile_workers)
            workers = allocate_workers([resources], [resources.limit], ["local"])[0]
        if type(workers) is not int or workers < 1:
            raise ValueError("forward compiler pool requires a positive admitted worker count")
        self.workers = workers
        # Nested Inductor pools would escape the host's admitted process budget.
        self.options = dict(options, compile_threads=1)

    def submit(self, forward, path):
        from .forward_metadata import dumps

        return self.submit_payload(dumps(forward), path)

    def submit_payload(self, payload, path):
        """Compile a forward serialized by `forward_metadata.dumps`, possibly on another rank, into `path`."""
        self._start()
        future = self.pool.submit(_compile_forward, payload, self.device, self.options, str(path),
                                  torch.get_num_threads(), torch.is_grad_enabled(), self.warm_identity)
        future.add_done_callback(self._completed_context)
        return future

    def _completed_context(self, future):
        if not future.cancelled() and future.exception() is None:
            self.completed_contexts.append(future.result())

    def _start(self):
        from torch._inductor.compile_worker.subproc_pool import SubprocKind, SubprocPool

        if self.closed:
            raise RuntimeError("forward compiler pool is closed")
        if self.pool is None:
            if os.name == "nt":
                self.pool = ProcessPoolExecutor(self.workers, mp_context=multiprocessing.get_context("spawn"))
            else:
                self.pool = SubprocPool(self.workers, kind=SubprocKind.SPAWN)
    def warm(self):
        if self.workers != 1:
            raise ValueError("early context ownership requires one worker per host")
        self._start()
        if self.warm_identity is None:
            self.warm_identity = self.pool.submit(_initialize_context, self.device,
                torch.get_num_threads(), torch.is_grad_enabled()).result()
            print("early forward compiler context " + json.dumps(self.warm_identity),
                  file=sys.stderr, flush=True)
        return self.warm_identity

    def close(self):
        self.closed = True
        if self.pool is not None:
            pool, self.pool = self.pool, None
            pool.shutdown()

    def __enter__(self):
        return self

    def __exit__(self, kind, value, traceback):
        self.close()
