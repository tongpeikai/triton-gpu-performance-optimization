import importlib.util
from pathlib import Path
_path = Path(__file__).parents[2] / "triton" / "runtime" / "performance_report.py"
_spec = importlib.util.spec_from_file_location("triton_runtime_performance_report", _path)
_mod = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_mod)
detect_regression, validate_environment, write_reports = _mod.detect_regression, _mod.validate_environment, _mod.write_reports

def test_report_writer_and_regression(tmp_path):
    records = [{"gpu":"test", "triton_source":"checkout", "dtype":"fp16", "shape":"1x256", "p50_ms":1.0}]
    assert validate_environment(records[0])["valid"]
    paths = write_reports(str(tmp_path), records)
    assert all(__import__("pathlib").Path(p).exists() for p in paths)
    current = [{**records[0], "p50_ms":1.2}]
    assert detect_regression(records, current)[0]["regressed"]
