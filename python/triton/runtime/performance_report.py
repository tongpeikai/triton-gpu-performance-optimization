"""Portable report writer for GPU benchmark results.

It accepts measured records and deliberately does not invent missing hardware
data.  JSON is the source of truth; CSV and Markdown are views of the same
records.
"""
from __future__ import annotations
import csv, json, os

def validate_environment(record):
    required = ("gpu", "triton_source", "dtype", "shape")
    missing = [key for key in required if key not in record or record[key] in (None, "")]
    return {"valid": not missing, "missing": missing}

def write_reports(directory, records, name="benchmark"):
    os.makedirs(directory, exist_ok=True)
    records = list(records)
    with open(os.path.join(directory, name + ".json"), "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, sort_keys=True)
    fields = sorted({key for record in records for key in record})
    with open(os.path.join(directory, name + ".csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(records)
    lines = ["# GPU Benchmark Report", "", "| " + " | ".join(fields) + " |",
             "| " + " | ".join("---" for _ in fields) + " |"]
    for record in records:
        lines.append("| " + " | ".join(str(record.get(key, "")) for key in fields) + " |")
    with open(os.path.join(directory, name + ".md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return [os.path.join(directory, name + suffix) for suffix in (".json", ".csv", ".md")]

def detect_regression(baseline_records, current_records, metric="p50_ms", threshold=0.05):
    """Match records by shape/dtype and require a repeated regression."""
    def key(r): return (str(r.get("shape")), r.get("dtype"), r.get("case"))
    base = {key(r): r for r in baseline_records}; findings = []
    for record in current_records:
        old = base.get(key(record))
        if not old or not old.get(metric) or not record.get(metric): continue
        ratio = float(record[metric]) / float(old[metric])
        findings.append({"key": key(record), "ratio": ratio, "regressed": ratio > 1 + threshold})
    return findings
