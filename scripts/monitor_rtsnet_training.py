"""Export append-only RTSNet progress to TensorBoard without opening live receipts.

The receipt snapshot is an immutable copy made while training was stopped.
Historical wall times in TensorBoard are import times; use epoch/step axes.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import time


def gpu_observation():
    """Read device-wide utilization outside the fitter, without CUDA sync."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--id=0", "--query-gpu=utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"], capture_output=True, text=True,
            timeout=5, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if result.returncode:
            return None
        values = [float(v.strip()) for v in result.stdout.splitlines()[0].split(",")]
        if len(values) != 3 or not all(math.isfinite(v) for v in values):
            return None
        return dict(zip(("utilization_pct", "device_used_mib", "device_total_mib"), values))
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return None


class ProgressTail:
    def __init__(self, path):
        self.path = Path(path)
        self.offset = 0
        self.pending = b""

    def poll(self):
        if self.path.stat().st_size < self.offset:
            raise ValueError("Append-only progress log was truncated")
        with self.path.open("rb") as stream:
            stream.seek(self.offset)
            raw = self.pending + stream.read()
            self.offset = stream.tell()
        lines = raw.split(b"\n")
        self.pending = lines.pop()
        return [json.loads(line) for line in lines if line.strip()]


def scalar_points(events, episode_count):
    points = []
    for event in events:
        if event["event"] == "episode_completed":
            step = (event["epoch"] - 1) * episode_count + event["episode_index"] + 1
            points += [
                ("training/episode_loss_mse", step, event["loss_mse"]),
                ("timing/episode_training_seconds", step, event["seconds"]),
            ]
        elif event["event"] == "epoch_completed":
            epoch = event["epoch"]
            validation = event["validation"]
            points += [
                ("training/epoch_loss_mse", epoch, event["train_loss_mse"]),
                (
                    "validation/rtsnet_rmse_m",
                    epoch,
                    validation["historical_position_rmse_m"],
                ),
                (
                    "validation/classical_rts_rmse_m",
                    epoch,
                    validation["matched_classical_cv_rts_rmse_m"],
                ),
            ]
            classical = validation["matched_classical_cv_rts_rmse_m"]
            if classical is not None and classical > 0:
                points.append(("validation/relative_improvement_pct", epoch,
                               100 * (1 - validation["historical_position_rmse_m"] / classical)))
            for key, tag in {
                "learning_rate": "optim/learning_rate",
                "epoch_seconds": "timing/epoch_seconds",
                "validation_seconds": "timing/validation_seconds",
                "wall_seconds": "timing/total_training_seconds",
                "best_epoch": "progress/best_epoch",
                "epochs_without_improvement": "early_stopping/epochs_without_improvement",
                "early_stopping_patience": "early_stopping/patience",
                "cuda_peak_allocated_bytes": "system/cuda_peak_allocated_bytes",
                "cuda_peak_reserved_bytes": "system/cuda_peak_reserved_bytes",
            }.items():
                if key in event:
                    points.append((tag, epoch, event[key]))
    return [
        (tag, step, value)
        for tag, step, value in points
        if value is not None and math.isfinite(value)
    ]


def derive_state(events, episode_count):
    state = {
        "status": "unknown",
        "completed_epochs": 0,
        "episode_cursor": 0,
        "optimizer_steps": 0,
        "best_epoch": 0,
        "best_rmse_m": None,
        "latest_rmse_m": None,
        "epochs_without_improvement": 0,
    }
    completed = {}
    for event in events:
        kind = event["event"]
        if kind in {"started", "resumed"}:
            state["status"] = "running"
            state.pop("error", None)
            if kind == "resumed":
                state["completed_epochs"] = event["completed_epochs"]
                state["episode_cursor"] = event["next_episode"]
                state["optimizer_steps"] = (
                    event["completed_epochs"] * episode_count + event["next_episode"]
                )
        elif kind == "episode_completed":
            state["episode_cursor"] = event["episode_index"] + 1
            state["optimizer_steps"] = (event["epoch"] - 1) * episode_count + state[
                "episode_cursor"
            ]
        elif kind == "epoch_completed":
            completed[event["epoch"]] = event["validation"][
                "historical_position_rmse_m"
            ]
            state["completed_epochs"] = event["epoch"]
            state["episode_cursor"] = 0
        elif kind == "interrupted":
            state["status"] = "interrupted"
            state["error"] = event.get("error", "See training stderr")
        elif kind == "completed":
            state["status"] = "training_completed_event"
            state["stop_reason"] = event.get("stop_reason")
    if completed:
        best = min(sorted(completed), key=completed.get)
        state.update(
            best_epoch=best,
            best_rmse_m=completed[best],
            latest_rmse_m=completed[max(completed)],
            epochs_without_improvement=max(completed) - best,
        )
    return state


def estimate_eta(snapshot, events, state, episode_count):
    by_epoch = defaultdict(dict)
    for event in events:
        if event["event"] == "episode_completed":
            by_epoch[event["epoch"]][event["episode_index"]] = event["seconds"]
    full = [
        sum(by_epoch[epoch].values())
        for epoch in sorted(by_epoch)
        if epoch <= state["completed_epochs"] and len(by_epoch[epoch]) == episode_count
    ]
    if not full:
        return None
    recent = full[-5:]
    old = snapshot["execution"]
    completed = max(1, snapshot["training"]["completed_epochs"])
    validation = old["validation_seconds"] / completed
    overhead = max(
        0,
        old["wall_seconds"] - old["training_step_seconds"] - old["validation_seconds"],
    )
    overhead_per_epoch = overhead / max(1, old["optimizer_steps"]) * episode_count
    median = statistics.median(recent) + validation + overhead_per_epoch
    lower = min(recent) + validation + overhead_per_epoch
    overall = old["wall_seconds"] / max(1, old["optimizer_steps"] / episode_count)
    upper = max(max(recent) + validation + overhead_per_epoch, overall)
    end_to_end = [e["epoch_seconds"] for e in events
                  if e["event"] == "epoch_completed"
                  and e.get("epoch_timing_complete") is True
                  and math.isfinite(e.get("epoch_seconds", float("nan")))
                  and e["epoch_seconds"] > 0][-5:]
    if end_to_end:
        median = statistics.median(end_to_end)
        lower, upper = min(end_to_end), max(end_to_end)
    fraction = state["episode_cursor"] / episode_count
    remaining = max(
        0, snapshot["training"]["epochs"] - state["completed_epochs"] - fraction
    )
    if state["status"] == "training_completed_event":
        remaining = 0
    earliest = min(
        remaining,
        max(
            0,
            snapshot["training"]["patience"]
            - state["epochs_without_improvement"]
            - fraction,
        ),
    )
    return {
        "basis": ("last five measured end-to-end complete epochs" if end_to_end else
                  "last five full compute traversals plus recorded validation/checkpoint overhead"),
        "median_epoch_seconds": median,
        "lower_epoch_seconds": lower,
        "upper_epoch_seconds": upper,
        "remaining_budget_epochs": remaining,
        "budget_remaining_seconds": remaining * median,
        "budget_lower_seconds": remaining * lower,
        "budget_upper_seconds": remaining * upper,
        "earliest_if_no_further_improvement_seconds": earliest * median,
        "conditional_early_stop": "Only if no later epoch improves; not a promised finish time",
        "excludes": "paused time, model qualification, CARLA experiments and video export",
    }


def process_alive(pid):
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return None
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.GetExitCodeProcess.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(wintypes.DWORD),
    ]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.OpenProcess(0x1000, False, pid)  # query only; never send signals
    if not handle:
        return None if ctypes.get_last_error() == 5 else False
    try:
        code = wintypes.DWORD()
        if not kernel.GetExitCodeProcess(handle, ctypes.byref(code)):
            return None
        return code.value == 259
    finally:
        kernel.CloseHandle(handle)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-dir", required=True, type=Path)
    parser.add_argument("--receipt-snapshot", required=True, type=Path)
    parser.add_argument("--event-dir", required=True, type=Path)
    parser.add_argument("--status-log", required=True, type=Path)
    parser.add_argument("--training-pid", required=True, type=int)
    parser.add_argument("--poll-seconds", type=float, default=5)
    parser.add_argument("--max-hours", type=float, default=36)
    args = parser.parse_args()
    if (
        args.receipt_snapshot.resolve()
        == (args.training_dir / "receipt.json").resolve()
    ):
        raise ValueError(
            "Use an immutable receipt snapshot, never the live replacement target"
        )
    if args.poll_seconds <= 0 or args.max_hours <= 0:
        raise ValueError("Monitor timing limits must be positive")
    snapshot = json.loads(args.receipt_snapshot.read_text(encoding="utf-8"))
    identity = json.loads((args.training_dir / "run.json").read_text(encoding="utf-8"))
    episode_count = sum(row["split"] == "train" for row in identity["manifests"])
    if episode_count < 1:
        raise ValueError("No training streams in frozen run identity")
    args.event_dir.mkdir(parents=True, exist_ok=False)
    args.status_log.parent.mkdir(parents=True, exist_ok=True)
    if args.status_log.exists():
        raise FileExistsError("Use a new monitoring session; retain prior logs")
    from torch.utils.tensorboard import SummaryWriter

    writer = SummaryWriter(str(args.event_dir), flush_secs=5, max_queue=1000)
    writer.add_text(
        "run/notes",
        "Read-only observer. Training data, weights and optimizer are untouched. "
        "Epoch/step curves are backfilled from original progress. Historical TensorBoard wall times are import times. "
        "Training completion is separate from CPU/GPU/system qualification.",
        0,
    )
    tail = ProgressTail(args.training_dir / "progress.jsonl")
    events, seen = [], set()
    started = time.monotonic()
    gpu_sampled_at, gpu = -float("inf"), None
    try:
        while time.monotonic() - started < args.max_hours * 3600:
            incoming = tail.poll()
            unique = []
            for event in incoming:
                if event["event"] == "episode_completed":
                    key = (event["event"], event["epoch"], event["episode_index"])
                elif event["event"] == "epoch_completed":
                    key = (event["event"], event["epoch"])
                else:
                    events.append(event)
                    continue
                if key not in seen:
                    seen.add(key)
                    unique.append(event)
                    events.append(event)
            for tag, step, value in scalar_points(unique, episode_count):
                writer.add_scalar(tag, value, step)
            state = derive_state(events, episode_count)
            eta = estimate_eta(snapshot, events, state, episode_count)
            age = max(0, time.time() - tail.path.stat().st_mtime)
            alive = process_alive(args.training_pid)
            heartbeat = int(time.monotonic() - started)
            if time.monotonic() - gpu_sampled_at >= 30:
                gpu = gpu_observation()
                gpu_sampled_at = time.monotonic()
                if gpu is not None:
                    for key, value in gpu.items():
                        writer.add_scalar("system/gpu_" + key, value, heartbeat)
            current = {
                "checked_at_utc": datetime.now(timezone.utc).isoformat(),
                **state,
                "training_pid": args.training_pid,
                "process_alive": alive,
                "progress_age_seconds": age,
                "stream_count": episode_count,
                "epoch_budget": snapshot["training"]["epochs"],
                "patience": snapshot["training"]["patience"],
                "eta": eta,
                "does_not_read_live_receipt": True,
                "gpu_device_observation": gpu,
            }
            writer.add_scalar("health/progress_age_seconds", age, heartbeat)
            if alive is not None:
                writer.add_scalar(
                    "health/training_process_alive", int(alive), heartbeat
                )
            writer.add_scalar(
                "progress/completed_epochs", state["completed_epochs"], heartbeat
            )
            writer.add_scalar(
                "progress/current_stream", state["episode_cursor"], heartbeat
            )
            writer.add_scalar(
                "progress/epochs_without_improvement",
                state["epochs_without_improvement"],
                heartbeat,
            )
            if eta:
                writer.add_scalar(
                    "eta/budget_remaining_hours",
                    eta["budget_remaining_seconds"] / 3600,
                    heartbeat,
                )
                writer.add_scalar(
                    "eta/budget_lower_hours",
                    eta["budget_lower_seconds"] / 3600,
                    heartbeat,
                )
                writer.add_scalar(
                    "eta/budget_upper_hours",
                    eta["budget_upper_seconds"] / 3600,
                    heartbeat,
                )
                writer.add_scalar(
                    "eta/earliest_if_no_more_improvement_hours",
                    eta["earliest_if_no_further_improvement_seconds"] / 3600,
                    heartbeat,
                )
            status = f"### {state['status']}\n\nTraining PID: {args.training_pid}; alive: {alive}. "
            status += f"Last progress update: {age:.1f}s ago.\n\nCompleted epochs: {state['completed_epochs']}/{snapshot['training']['epochs']}; "
            status += f"current stream: {state['episode_cursor']}/{episode_count}.\n\nBest epoch: {state['best_epoch']}; RMSE: {state['best_rmse_m']}.\n\n"
            if eta:
                status += f"Budget ETA: {eta['budget_remaining_seconds'] / 3600:.2f}h, observed range {eta['budget_lower_seconds'] / 3600:.2f}–{eta['budget_upper_seconds'] / 3600:.2f}h. "
                status += f"Earliest if no further improvements: {eta['earliest_if_no_further_improvement_seconds'] / 3600:.2f}h. "
                status += "These estimates exclude downtime, qualification, experiments and videos."
            writer.add_text("status/live", status, heartbeat)
            writer.flush()
            with args.status_log.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(current, allow_nan=False) + "\n")
            if state["status"] == "training_completed_event":
                break
            time.sleep(args.poll_seconds)
    finally:
        writer.close()


if __name__ == "__main__":
    main()
