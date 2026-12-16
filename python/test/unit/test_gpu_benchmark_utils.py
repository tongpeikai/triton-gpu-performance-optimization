import importlib.util
from pathlib import Path
_path = Path(__file__).parents[2] / "triton" / "runtime" / "gpu_benchmark.py"
_spec = importlib.util.spec_from_file_location("triton_runtime_gpu_benchmark", _path)
_mod = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_mod)
percentile, regression, diagnose_bottleneck = _mod.percentile, _mod.regression, _mod.diagnose_bottleneck

def test_percentiles_and_regression():
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert regression({"p50_ms": 1.0}, {"p50_ms": 1.2}, .1)["regressed"]
    assert not regression({"p50_ms": 1.0}, {"p50_ms": 1.05}, .1)["regressed"]
    hints = diagnose_bottleneck(measured_bandwidth_gbps=400, theoretical_bandwidth_gbps=1000,
                                registers_per_thread=200, register_limit=224)
    assert {x["kind"] for x in hints} == {"memory_bandwidth", "register_pressure"}
