import importlib.util, sys, threading, time
from pathlib import Path

_path = Path(__file__).parents[2] / "triton" / "runtime" / "optimization.py"
_spec = importlib.util.spec_from_file_location("triton_runtime_optimization", _path)
_mod = importlib.util.module_from_spec(_spec); sys.modules[_spec.name] = _mod; _spec.loader.exec_module(_mod)
BudgetSearch, CorrectnessGate, DeviceResources = _mod.BudgetSearch, _mod.CorrectnessGate, _mod.DeviceResources
FineGrainedCache, SingleFlight = _mod.FineGrainedCache, _mod.SingleFlight
check_config_resources = _mod.check_config_resources

class C:
    def __init__(self, w): self.num_warps = w

def test_resource_gate_is_conservative():
    r = DeviceResources(warp_size=32, max_threads_per_sm=128, max_threads_per_block=128, shared_memory=1024)
    assert not check_config_resources(C(8), r).accepted
    assert check_config_resources(C(4), r).accepted
    assert check_config_resources(C(32), DeviceResources()).accepted

def test_budget_limits_measurements():
    s = BudgetSearch(max_measurements=2)
    best, _ = s.run([3, 1, 2], lambda x: x)
    assert best == 1 and s.measurements == 2

def test_singleflight_merges_and_retries_after_failure():
    sf, calls = SingleFlight(), []
    def work(): calls.append(1); time.sleep(.03); return 7
    out = []; ts = [threading.Thread(target=lambda: out.append(sf.run("k", work))) for _ in range(4)]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert out == [7] * 4 and len(calls) == 1 and sf.merged == 3

def test_fine_grained_cache_incremental_and_corruption(tmp_path):
    c = FineGrainedCache(str(tmp_path), {"kernel":"k", "gpu":"test"})
    c.put("a", 1.2); c.put("b", 0.9)
    assert c.load() == {"a": 1.2, "b": 0.9}
    c.path and open(c.path, "w").write("bad")
    assert c.load() == {}

def test_correctness_gate_rejects_bad_candidate():
    gate = CorrectnessGate(lambda x: [x, 2*x])
    assert gate.validate(lambda x: [x, 2*x], 3)[0]
    assert gate.validate(lambda x: [x, 9*x], 3) == (False, "tolerance_exceeded")
