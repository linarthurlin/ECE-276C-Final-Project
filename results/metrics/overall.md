# Round 5 Six-Method 3×2 Benchmark Summary

## 1. Numeric Benchmark Results (Town10HD `mixed_route`, 70 s / 1400 frames, Seed 276)

| Method | Status | Outcome | Frames | Path RMSE (m) | Proj Gap RMSE (m) | Steer Rate RMS (rad/s) | Jerk RMS (m/s³) | Min Clearance (m) | Latency p95 (ms) | Fallbacks |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Method A: Raw + LQR | PASS | horizon_reached | 1400/1400 | 0.1361 | 3.0782 | 1.3743 | 14.451 | 5.190 | 14.162 | 12 |
| Method B: Classical RTS + LQR | PASS | horizon_reached | 1400/1400 | 0.1335 | 3.2279 | 1.4503 | 14.428 | 5.308 | 6.674 | 12 |
| Method C: RTSNet + LQR | PASS | horizon_reached | 1400/1400 | 0.2562 | 3.1742 | 1.4444 | 14.229 | 5.258 | 10.814 | 12 |
| Method D: Raw + LTV-MPC | PASS | horizon_reached | 1400/1400 | 0.1443 | 2.8699 | 0.1058 | 15.041 | 7.518 | 12.738 | 13 |
| Method E: Classical RTS + LTV-MPC | PASS | horizon_reached | 1400/1400 | 0.1195 | 2.7733 | 0.0389 | 16.099 | 7.619 | 11.784 | 13 |
| Method F: RTSNet + LTV-MPC | PASS | horizon_reached | 1400/1400 | 0.2475 | 2.7768 | 0.0407 | 14.574 | 7.601 | 18.269 | 13 |

## 2. Controller Ablation (LQR+CTH/PI -> Unified LTV-MPC)

| Pair | Path RMSE Δ | Gap RMSE Δ | Steer Rate RMS Δ | Jerk RMS Δ | Min Clearance Δ | Latency p95 Δ |
|---|---:|---:|---:|---:|---:|---:|
| A -> D (Raw History) | +0.0082 m | -0.2083 m | -1.2685 rad/s | +0.590 m/s³ | +2.328 m | -1.424 ms |
| B -> E (Classical RTS) | -0.0141 m | -0.4546 m | -1.4114 rad/s | +1.671 m/s³ | +2.311 m | +5.110 ms |
| C -> F (RTSNet Epoch 44) | -0.0087 m | -0.3974 m | -1.4036 rad/s | +0.345 m/s³ | +2.343 m | +7.455 ms |

## 3. Observer Captures (Visualization Mode — Non-Numeric Latency)

| Method | Observer Status | Observer Outcome | Scoring Frames | Observer Latency p95 (ms) |
|---|---|---|---:|---:|
| Method A: Raw + LQR | PASS | horizon_reached | 1400/1400 | 15.700 |
| Method B: Classical RTS + LQR | PASS | horizon_reached | 1400/1400 | 13.583 |
| Method C: RTSNet + LQR | PASS | horizon_reached | 1400/1400 | 39.492 |
| Method D: Raw + LTV-MPC | PASS | horizon_reached | 1400/1400 | 37.580 |
| Method E: Classical RTS + LTV-MPC | FAIL | support_timeout | 435/1400 | 94.283 |
| Method F: RTSNet + LTV-MPC | FAIL | horizon_reached | 1400/1400 | 66.692 |

## 4. Cross-Round Fairness Verification

- `numeric_cross_arm.scenario_hash_match`: **PASS** (cross-round policy delta allowed; configuration_hash, route_sha256, and pre_roll_stream_hash match)
- `numeric_cross_arm.pre_roll_stream_match`: **PASS**
- `observer_cross_arm.pre_roll_stream_match`: **PASS**
