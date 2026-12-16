"""Opt-in runtime utilities for safe Triton optimization experiments.

These utilities deliberately do not change the default autotuner path.  They
provide small, composable building blocks used by downstream autotuners and
benchmarks, with conservative failure behavior.
"""
from __future__ import annotations
import hashlib, json, os, tempfile, threading, time
from dataclasses import dataclass, asdict
from typing import Any, Callable, Iterable, Optional

@dataclass(frozen=True)
class DeviceResources:
    sm_count: int = 0
    warp_size: int = 32
    shared_memory: int = 0
    registers_per_sm: int = 0
    max_threads_per_sm: int = 0
    max_threads_per_block: int = 0
    name: str = "unknown"
    capability: str = "unknown"

def query_device_resources(device=None) -> DeviceResources:
    """Query torch's current CUDA device without importing torch at module load."""
    try:
        import torch
        d = torch.cuda.current_device() if device is None else device
        p = torch.cuda.get_device_properties(d)
        return DeviceResources(p.multi_processor_count, getattr(p, "warp_size", 32),
                               getattr(p, "shared_memory_per_block", 0),
                               getattr(p, "regs_per_multiprocessor", 0),
                               getattr(p, "max_threads_per_multi_processor", 0),
                               getattr(p, "max_threads_per_block", 0),
                               p.name, f"sm_{p.major}{p.minor}")
    except Exception:
        return DeviceResources()

@dataclass(frozen=True)
class ResourceDecision:
    accepted: bool
    reason: str
    kind: str = "verified"

def check_config_resources(config: Any, resources: DeviceResources, *,
                           registers: Optional[int] = None,
                           shared_memory: Optional[int] = None,
                           threads: Optional[int] = None) -> ResourceDecision:
    """Reject only deterministically impossible configurations.

    Unknown compiler metadata is never treated as an over-limit condition.
    """
    warps = getattr(config, "num_warps", 1)
    if resources.max_threads_per_block and warps * resources.warp_size > resources.max_threads_per_block:
        return ResourceDecision(False, "threads_per_block_exceed_device_limit", "verified")
    if registers is not None and resources.registers_per_sm and registers > resources.registers_per_sm:
        return ResourceDecision(False, "registers_exceed_sm_limit", "verified")
    if shared_memory is not None and resources.shared_memory and shared_memory > resources.shared_memory:
        return ResourceDecision(False, "shared_memory_exceed_block_limit", "verified")
    if threads is not None and resources.max_threads_per_sm and threads > resources.max_threads_per_sm:
        return ResourceDecision(False, "threads_exceed_sm_limit", "verified")
    return ResourceDecision(True, "insufficient_metadata_or_within_limits", "unknown" if registers is None and shared_memory is None else "verified")

class SingleFlight:
    """In-process same-key work coalescing; failures are propagated and retryable."""
    def __init__(self):
        self._lock = threading.Lock(); self._active = {}; self.compiles = 0; self.merged = 0; self.wait_seconds = []
    def run(self, key, fn):
        with self._lock:
            item = self._active.get(key)
            if item is None:
                item = [threading.Event(), None, None]; self._active[key] = item; owner = True; self.compiles += 1
            else:
                owner = False; self.merged += 1
        if owner:
            try: item[1] = fn()
            except BaseException as e: item[2] = e
            finally:
                with self._lock: self._active.pop(key, None)
                item[0].set()
        else:
            start = time.perf_counter(); item[0].wait(); self.wait_seconds.append(time.perf_counter() - start)
        if item[2] is not None: raise item[2]
        return item[1]

    def snapshot(self):
        """Return stable counters without exposing in-flight implementation state."""
        waits = sorted(self.wait_seconds)
        p50 = waits[len(waits) // 2] if waits else 0.0
        p95 = waits[min(len(waits) - 1, int(len(waits) * .95))] if waits else 0.0
        return {"actual_compiles": self.compiles, "merged_requests": self.merged,
                "wait_p50_s": p50, "wait_p95_s": p95}

class FineGrainedCache:
    """Atomic JSON cache for individual config timings, enabling incremental tuning."""
    VERSION = 1
    def __init__(self, directory, identity: dict, capacity=4096):
        self.directory = directory; self.capacity = capacity
        payload = json.dumps(identity, sort_keys=True, default=str).encode()
        self.path = os.path.join(directory, hashlib.sha256(payload).hexdigest() + ".json")
    def load(self):
        try:
            with open(self.path, encoding="utf-8") as f: data = json.load(f)
            return data["entries"] if data.get("version") == self.VERSION else {}
        except (OSError, ValueError, KeyError, TypeError): return {}
    def put(self, config_key, timing):
        os.makedirs(self.directory, exist_ok=True); entries = self.load(); entries[str(config_key)] = timing
        entries = dict(list(entries.items())[-self.capacity:]); data = json.dumps({"version": self.VERSION, "entries": entries}, sort_keys=True)
        fd, tmp = tempfile.mkstemp(prefix=".tuning-", dir=self.directory, text=True)
        try:
            with os.fdopen(fd, "w") as f: f.write(data); f.flush(); os.fsync(f.fileno())
            os.replace(tmp, self.path)
        finally:
            if os.path.exists(tmp): os.unlink(tmp)

class CorrectnessGate:
    def __init__(self, reference: Callable, atol=1e-5, rtol=1e-5): self.reference, self.atol, self.rtol = reference, atol, rtol
    def validate(self, candidate: Callable, *args, **kwargs):
        import math
        expected = self.reference(*args, **kwargs); actual = candidate(*args, **kwargs)
        def flat(x):
            try: return list(x.detach().cpu().reshape(-1).tolist())
            except AttributeError: return list(x)
        a, b = flat(actual), flat(expected)
        if len(a) != len(b): return False, "shape_mismatch"
        for x, y in zip(a, b):
            if not (math.isfinite(float(x)) and math.isfinite(float(y))): return False, "nan_or_inf"
            if abs(float(x)-float(y)) > self.atol + self.rtol*abs(float(y)): return False, "tolerance_exceeded"
        return True, "ok"

class BudgetSearch:
    """Bounded search helper. The caller owns compilation and kernel invocation."""
    def __init__(self, max_measurements=None, time_budget_s=None):
        self.max_measurements, self.time_budget_s = max_measurements, time_budget_s
        self.measurements = 0
    def run(self, candidates: Iterable, measure: Callable):
        start = time.perf_counter(); best = None; best_time = float("inf")
        for candidate in candidates:
            if self.max_measurements is not None and self.measurements >= self.max_measurements: break
            if self.time_budget_s is not None and self.measurements and time.perf_counter()-start >= self.time_budget_s: break
            try: value = float(measure(candidate))
            except Exception: value = float("inf")
            self.measurements += 1
            if value < best_time: best, best_time = candidate, value
        if best is None: raise RuntimeError("budget exhausted before a valid candidate was measured")
        return best, best_time
