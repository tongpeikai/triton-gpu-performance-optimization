# Final lightweight acceptance metrics

All runtime metrics below use the isolated Triton 3.6.0 port with its matching
native wheel on the RTX 5080. The original Triton 3.9.0 checkout remains the
development source and is not claimed as native-validated.

| Area | Result |
|---|---|
| Resource filtering | 8 candidates, 2 filtered, 0 resource anomalies |
| Budget search | Full: 4 measurements / 2.318651 s / 0.024896 ms stable P50; budget: 1 measurement / 0.017482 s / 0.026912 ms stable P50; +8.0977% gap on 1M elements |
| Incremental cache | First: 1 measurement, 1.122912 s benchmark; repeat after process restart: 0 measurements, 1.431 µs benchmark |
| SingleFlight, 1 request | 1 compile, 0 merged, 0 ms P95 wait |
| SingleFlight, 4 requests | 1 compile, 3 merged, 20.0650 ms P95 wait |
| SingleFlight, 8 requests | 1 compile, 7 merged, 20.1935 ms P95 wait |
| Correctness admission | 10/10 injected errors detected; 0/90 false rejects |
| Regression detection | +2% normal case: no regression; +20% artificial slowdown: detected |

The SingleFlight workload uses a controlled 20 ms compile callback to measure
coalescing and wait behavior; it is not presented as native compiler latency.
