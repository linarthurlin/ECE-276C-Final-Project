# Learning-Based Trajectory Smoothing and Predictive Control for Autonomous Leader Following

**UCSD ECE 276C Final Project** — A controlled 3×2 benchmark comparing **Raw History**, **Classical Fixed-Lag RTS Smoothing**, and **RTSNet (Learned Kalman/RTS Gain)** paired with **LQR + CTH/PI** vs. a unified **Linear Time-Varying Model Predictive Controller (LTV-MPC)** in **CARLA 0.9.16** using a noisy, object-level Mobileye-inspired virtual sensor.

- **Final Paper:** [ECE 276C Final Project Report.pdf](<ECE 276C Final Project Report.pdf>)
- **Frozen Model Checkpoint:** [`models/rtsnet_epoch44/rtsnet.pt`](models/rtsnet_epoch44/rtsnet.pt) (Epoch 44, SHA-256 `19a45075...1dcd5a7`)

---

## 1. Six-Method 3×2 Architecture

All methods share the identical synthetic object sensor (`VirtualMobileye`, 90° horizontal FOV, 20 Hz sensing / 100 Hz physics), causal velocity estimator, single-coefficient sideslip-compensated ego odometry, routes, safety limits, and strict runtime ground-truth isolation (no actors, true leader pose/velocity, map, route, or RGB enter the controller).

| Method | Historical Reconstruction | Controller | Internal ID | Numeric Status |
| :---: | :--- | :--- | :--- | :---: |
| **A** | Raw History (`0.8 s`) | LQR + CTH/PI | `baseline` | PASS (1400/1400) |
| **B** | Classical Fixed-Lag RTS (`1.0 s`) | LQR + CTH/PI | `classical_rts` | PASS (1400/1400) |
| **C** | RTSNet Epoch 44 (`1.0 s`) | LQR + CTH/PI | `rtsnet_history` | PASS (1400/1400) |
| **D** | Raw History (`1.0 s` matched) | Unified LTV-MPC (`osqp`) | `raw_ltv_mpc` | PASS (1400/1400) |
| **E** | Classical Fixed-Lag RTS (`1.0 s`) | Unified LTV-MPC (`osqp`) | `classical_rts_ltv_mpc` | PASS (1400/1400) |
| **F** | RTSNet Epoch 44 (`1.0 s`) | Unified LTV-MPC (`osqp`) | `rtsnet_ltv_mpc` | PASS (1400/1400) |

> **Note:** Methods D, E, and F share one identical `LTVMPCController` (`osqp`, 8 ms QP budget, 40 ms full-controller deadline). Method A uses its historical `0.8 s` `BaselinePath` publication policy; Methods B–F use `1.0 s` `ProtectedHistoryPath`.

---

## 2. RTSNet Training & Monitoring

- **Architecture:** `RTSNet-1-cv-xy-v1` (fixed-lag `1.0 s`, causal full-trajectory recurrence)
- **Dataset (`round2-formal-20261207T0330Z`):** 20 train / 10 validation physical sources (9 train / 6 validation independent geometric components), 3 nominal noise streams per source → 60 train / 30 validation streams (`60,720` rows total)
- **Training Setup:** RTX 4060 Laptop GPU, budget 75 epochs, patience 10, Adam `lr = 1e-4`, seed `276`
- **Outcome:** Early stopped after **54 epochs**, best checkpoint selected at **Epoch 44** (wall time `16,121 s` ≈ 4.5 h)
- **Full Epoch Log:** [`results/metrics/epochs.csv`](results/metrics/epochs.csv) | **Offline Summary:** [`results/metrics/offline-reconstruction.json`](results/metrics/offline-reconstruction.json)

![RTSNet Training Monitoring Curves](results/figures/training_curves.png)

### Offline Historical Position Reconstruction (18,532 Common Observed Support Points)

| Estimator | Position RMSE (m) | vs. Raw History | vs. Classical RTS |
| :--- | :---: | :---: | :---: |
| Raw History | `0.3055` | — | — |
| Classical RTS | `0.2167` | −29.1% | — |
| **RTSNet (Epoch 44)** | **`0.1583`** | **−48.2%** | **−27.0%** |

---

## 3. Closed-Loop Benchmark Results

Evaluated in CARLA 0.9.16 **Town10HD** (`mixed_route`, `70 s` / `1400` scoring frames, seed `276`, no-rendering numeric batch mode). Cross-round fairness checks (`configuration_hash`, `route_sha256`, `pre_roll_stream_hash`) all **PASS**.

| Method | Path RMSE (m) | Proj. Gap RMSE (m) | Steer Rate RMS (rad/s) | Jerk RMS (m/s³) | Min Clearance (m) | Latency p95 (ms) | Fallbacks |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A**: Raw + LQR | `0.1361` | `3.0782` | `1.3743` | `14.451` | `5.190` | `14.162` | 12 |
| **B**: Classical RTS + LQR | `0.1335` | `3.2279` | `1.4503` | `14.428` | `5.308` | **`6.674`** | 12 |
| **C**: RTSNet + LQR | `0.2562` | `3.1742` | `1.4444` | **`14.229`** | `5.258` | `10.814` | 12 |
| **D**: Raw + LTV-MPC | `0.1443` | `2.8699` | `0.1058` | `15.041` | `7.518` | `12.738` | 13 |
| **E**: Classical RTS + LTV-MPC | **`0.1195`** | **`2.7733`** | **`0.0389`** | `16.099` | **`7.619`** | `11.784` | 13 |
| **F**: RTSNet + LTV-MPC | `0.2475` | `2.7768` | `0.0407` | `14.574` | `7.601` | `18.269` | 13 |

### Controller Ablation (`LQR + CTH/PI → Unified LTV-MPC`)

| Pair | Path RMSE Δ | Gap RMSE Δ | Steer Rate RMS Δ | Min Clearance Δ | Latency p95 Δ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **A → D** (Raw) | `+0.0082 m` | `−0.2083 m` | **`−1.2685 rad/s` (−92.3%)** | **`+2.328 m`** | `−1.424 ms` |
| **B → E** (Classical RTS) | `−0.0141 m` | `−0.4546 m` | **`−1.4114 rad/s` (−97.3%)** | **`+2.311 m`** | `+5.110 ms` |
| **C → F** (RTSNet Epoch 44) | `−0.0087 m` | `−0.3974 m` | **`−1.4036 rad/s` (−97.2%)** | **`+2.343 m`** | `+7.455 ms` |

**Key Finding:** Upgrading the controller to LTV-MPC reduces steering rate RMS by **92–97%** and raises minimum physical clearance by **+2.3 m** across all three history estimators while staying well below the `40 ms` deadline. However, RTSNet's offline reconstruction advantage (`0.1583 m` vs. `0.2167 m` Classical RTS) does not transfer to lower closed-loop path RMSE under this distribution (`0.2475 m` vs. `0.1195 m` with LTV-MPC).

### Six-Method Comparison

![Six-Method Benchmark Comparison](results/figures/six_method_comparison.png)

### 70 s Steering Smoothing Ablation (`A→D`, `B→E`, `C→F`)

![70s Steering Ablation Timelines](results/figures/ablation_timelines.png)

### Qualitative Camera & BEV Comparison (`t = 18.5 s`, 90° Turn)

![CARLA Qualitative Comparison](results/figures/carla_qualitative.png)

---

## 4. Dashboard Videos (All 6 Methods)

All six videos are `1280×720`, `20 fps`, **1400/1400 complete scoring frames** (`70 s`), rendered offline from synchronized CARLA observer captures using the Skia Dashboard renderer and verified with deep decode checks.

| Method | Description | Video File | Size |
| :---: | :--- | :--- | :---: |
| **A** | Raw History + LQR + CTH/PI | [`results/videos/method_A_raw_lqr.mp4`](results/videos/method_A_raw_lqr.mp4) | 16.75 MB |
| **B** | Classical RTS + LQR + CTH/PI | [`results/videos/method_B_classical_rts_lqr.mp4`](results/videos/method_B_classical_rts_lqr.mp4) | 16.45 MB |
| **C** | RTSNet Epoch 44 + LQR + CTH/PI | [`results/videos/method_C_rtsnet_lqr.mp4`](results/videos/method_C_rtsnet_lqr.mp4) | 16.62 MB |
| **D** | Raw History + Unified LTV-MPC | [`results/videos/method_D_raw_ltv_mpc.mp4`](results/videos/method_D_raw_ltv_mpc.mp4) | 16.73 MB |
| **E** | Classical RTS + Unified LTV-MPC *(recovered full run)* | [`results/videos/method_E_classical_rts_ltv_mpc.mp4`](results/videos/method_E_classical_rts_ltv_mpc.mp4) | 16.36 MB |
| **F** | RTSNet Epoch 44 + Unified LTV-MPC | [`results/videos/method_F_rtsnet_ltv_mpc.mp4`](results/videos/method_F_rtsnet_ltv_mpc.mp4) | 16.29 MB |

> **Observational Caveat:** Dual-camera rendering runs are strictly observational and are not used as real-time latency evidence (under rendering CPU contention, Method E and F observer runs exceed the `40 ms` p95 deadline while their headless numeric batch runs pass cleanly at `11.784 ms` and `18.269 ms`). Method E's video uses the full 1400-frame recovered observer capture run under elevated process priority and single-threaded BLAS with zero algorithm/config changes.

---

## 5. Repository Structure

```text
ECE-276C-Final-Project/
├── README.md                          # Project overview, results, figures, and videos
├── pyproject.toml / uv.lock           # Python 3.12 dependency specification
├── configs/                           # Formal sensor/control, visualization, calibration & theme configs
├── src/leader_following/              # Core Python package
│   ├── control/                       #   Baseline LQR/CTH/PI, ProtectedHistoryPath, Unified LTV-MPC
│   ├── estimation/                    #   Causal velocity, ego odometry, Classical RTS, RTSNet adapter
│   ├── models/                        #   RTSNet PyTorch architecture
│   ├── sensors/                       #   Virtual Mobileye polar AR(1) object sensor
│   ├── sim/                           #   CARLA 0.9.16 qualification runner & metrics
│   ├── evaluation/                    #   Acceptance checks & offline replay metrics
│   └── visualization/                 #   Skia BEV / Dashboard renderer & data loader
├── scripts/                           # Essential training, calibration, dataset & visualization CLIs
├── tests/unit/                        # Unit tests (math, isolation, history causality, LTV-MPC)
├── models/rtsnet_epoch44/             # Frozen official RTSNet Epoch 44 weights & validation receipt
├── ECE 276C Final Project Report.pdf  # Final IEEE-format project report
└── results/
    ├── metrics/                       # Overall CSV/JSON/MD, ablation, fairness & 54-epoch training log
    ├── figures/                       # Training curves, benchmark bars, ablation & qualitative figures
    └── videos/                        # All 6 single-method Dashboard MP4s (1280×720, 20 fps, 70 s)
```

---

## 6. Setup & Quick Verification

### 6.1 Python Environment

Requires **Python 3.12** and [`uv`](https://docs.astral.sh/uv/). Unit tests, RTSNet offline scripts, and video rendering do **not** require launching CARLA.

```powershell
# 1. Create virtual environment & install locked dependencies (includes carla==0.9.16 client)
uv sync --locked --extra dev --python 3.12

# Optional: include CPU PyTorch for RTSNet inference (Method C / F)
uv sync --locked --extra dev --extra learning --python 3.12

# 2. Run unit test suite (sensor isolation, history causality, LTV-MPC, RTSNet)
.venv/Scripts/python.exe -m pytest tests/unit -q

# 3. Inspect CLI entry points
$env:PYTHONPATH = 'src'
.venv/Scripts/python.exe -m leader_following.sim.qualification --help
.venv/Scripts/python.exe scripts/train_rtsnet.py --help
.venv/Scripts/python.exe scripts/visualize.py --help
```

### 6.2 CARLA 0.9.16 Simulator Installation (Required Only for Live Simulation)

To run closed-loop CARLA benchmarks or capture new observer runs, install **CARLA 0.9.16** following the standard release workflow:

1. **Download** the pre-built **CARLA 0.9.16** release archive for your OS from the official [CARLA Releases page](https://github.com/carla-simulator/carla/releases/tag/0.9.16) (Windows: `CARLA_0.9.16.zip`; Linux: `CARLA_0.9.16.tar.gz`).
2. **Extract** the archive to a convenient directory with enough disk space (e.g., `C:\CARLA_0.9.16` on Windows or `~/CARLA_0.9.16` on Linux).
3. *(Optional)* **Install additional maps** if needed by downloading `AdditionalMaps_0.9.16.*` from the same release page and placing it inside the extracted folder (Linux: run `ImportAssets.sh`; Windows: extract directly into the CARLA root directory). Note that `Town10HD` used in the main benchmark is included by default.
4. **Verify the Python API**: `carla==0.9.16` is already installed by `uv sync` above (matching the simulator version). Alternatively, you can install the wheel bundled inside `<CARLA_ROOT>\PythonAPI\carla\dist\`.
5. **Launch the simulator** before running live client scripts:
   ```powershell
   # Windows (headless / off-screen server example)
   <CARLA_ROOT>\CarlaUE4.exe -RenderOffScreen -nosound -quality-level=Low
   ```
   ```bash
   # Linux (headless / off-screen server example)
   <CARLA_ROOT>/CarlaUE4.sh -RenderOffScreen -nosound -quality-level=Low
   ```
   *(Optional)* Set `$env:CARLA_CACHE_DIR` to store CARLA runtime cache files in a custom writable location.

### 6.3 Example: Reproducing Training / Offline Visualization

```powershell
# Offline dataset generation from truth trajectory (Virtual Mobileye, no CARLA)
.venv/Scripts/python.exe scripts/generate_object_dataset.py --help

# Monitor training progress with TensorBoard (read-only)
.venv/Scripts/python.exe scripts/monitor_rtsnet_training.py --help

# Export Dashboard video from an archived observer run
.venv/Scripts/python.exe scripts/visualize.py render --help
```

---

## 7. Known Limitations

- Closed-loop benchmark covers a single route (`Town10HD mixed_route`) and single sensor seed (`276`).
- `VirtualMobileye` is a synthetic polar AR(1) object-sensor model, not a calibrated physical Mobileye 630 sensor.
- Offline RTSNet smoothing gain (`0.1583 m` vs. `0.2167 m` Classical RTS) did not yield lower closed-loop path RMSE than Classical RTS (`0.2475 m` vs. `0.1195 m` under LTV-MPC).
- Visualization captures are observational only; official real-time latency numbers come from headless no-rendering batch runs.
