"""Runtime wrapper for receipt-qualified RTSNet history estimation.

Torch and the neural model are imported only by the explicit checkpoint loader.
The adapter consumes the same raw observation as a parallel calibrated CV/RTS
fallback, then exposes the shared ``HistoryEstimate`` stream contract.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from time import perf_counter
from typing import Mapping

from leader_following.config import load_benchmark
from leader_following.estimation.checkpoint_config import config_equivalence
from leader_following.estimation.history_smoothing import (
    CVHistorySmoother,
    HistoryEstimate,
    RawLeaderObservation,
)


ARCHITECTURE = "RTSNet-1-cv-xy-v1"
STATE_ORDER = ("x", "y", "vx", "vy")
OBSERVATION_ORDER = ("x", "y")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _required_hex_sha(receipt, name):
    value = receipt.get(name)
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError("Receipt needs a lowercase {} SHA256".format(name))
    return value


def _verify_receipt(receipt, *, checkpoint_path, config_path):
    if receipt.get("status") != "PASS":
        raise ValueError("RTSNet receipt status must be PASS")
    checks = receipt.get("checks")
    if not isinstance(checks, dict) or any(
        checks.get(name) != "PASS" for name in ("fidelity", "validation", "provenance")
    ):
        raise ValueError("RTSNet fidelity, validation, and provenance gates must pass")
    expected = {
        "checkpoint_sha256": _sha256(checkpoint_path),
        "config_sha256": _sha256(config_path),
        "model_source_sha256": _sha256(
            Path(__file__).resolve().parents[1] / "models" / "rtsnet.py"
        ),
    }
    for name, actual in expected.items():
        if _required_hex_sha(receipt, name) != actual:
            raise ValueError(
                "RTSNet receipt {} does not match the local artifact".format(name)
            )


class RTSNetHistoryAdapter:
    """Make bounded RTSNet interchangeable with ``CVHistorySmoother``."""

    def __init__(
        self,
        neural_smoother,
        *,
        config: Mapping,
        checkpoint_sha256: str,
        device: str = "cpu",
        deadline_s: float | None = None,
    ):
        if device != "cpu":
            raise ValueError("Online RTSNet inference is CPU-only")
        history = config["history"]
        estimation = config["estimation"]
        lag_seconds = float(history["lag_seconds"])
        max_samples = int(history["max_samples"])
        if (
            neural_smoother.lag_seconds != lag_seconds
            or neural_smoother.max_samples != max_samples
        ):
            raise ValueError(
                "RTSNet checkpoint window does not match shared history config"
            )
        if deadline_s is not None and (
            not math.isfinite(deadline_s) or deadline_s <= 0
        ):
            raise ValueError("RTSNet deadline must be finite and positive")
        self.neural = neural_smoother
        self._fallback_config = estimation
        self.lag_seconds = lag_seconds
        self.max_samples = max_samples
        self.deadline_s = deadline_s
        self._checkpoint_sha256 = checkpoint_sha256
        self.qualification_receipt_sha256 = None
        self.reset()

    def reset(self):
        self.neural.reset()
        estimation = self._fallback_config
        self.fallback = CVHistorySmoother(
            self.lag_seconds,
            float(estimation["acceleration_spectral_density"]),
            (
                (float(estimation["measurement_variance_x"]), 0.0),
                (0.0, float(estimation["measurement_variance_y"])),
            ),
            float(estimation["initial_velocity_variance"]),
            self.max_samples,
        )
        self._segment = None
        self._fallback_reason = ""
        self.released: tuple[HistoryEstimate, ...] = ()
        self.metadata = {
            "status": "ready",
            "reason": "",
            "elapsed_s": 0.0,
            "device": "cpu",
            "checkpoint_sha256": self._checkpoint_sha256,
            "qualification_receipt_sha256": self.qualification_receipt_sha256,
        }

    @staticmethod
    def _convert(rows, expected_segment):
        converted = []
        for row in rows:
            if row.segment != expected_segment:
                raise ValueError("RTSNet output crossed the active observation segment")
            values = (*row.filtered_state, *row.smoothed_state)
            if (
                len(row.filtered_state) != 4
                or len(row.smoothed_state) != 4
                or not all(math.isfinite(float(value)) for value in values)
            ):
                raise ValueError("RTSNet produced a nonfinite or malformed state")
            converted.append(
                HistoryEstimate(
                    float(row.timestamp_s),
                    tuple(float(value) for value in row.filtered_state),
                    tuple(float(value) for value in row.smoothed_state),
                    bool(row.observation_backed),
                    *expected_segment,
                )
            )
        return tuple(converted)

    def _fallback_update(self, observation):
        return self.fallback.update(observation)

    def update(self, observation: RawLeaderObservation) -> tuple[HistoryEstimate, ...]:
        if not isinstance(observation, RawLeaderObservation):
            raise TypeError("RTSNetHistoryAdapter accepts RawLeaderObservation only")
        segment = (
            observation.odometry_epoch,
            observation.target_id,
            observation.acquisition_id,
        )
        if segment != self._segment:
            self.neural.reset()
            self._segment = segment
            self._fallback_reason = ""

        # Both estimators receive exactly this one observation before selection.
        fallback_rows = self._fallback_update(observation)
        started = perf_counter()
        if self._fallback_reason:
            self.released = self.fallback.released
            self.metadata = self._metadata("fallback", self._fallback_reason, 0.0)
            return fallback_rows

        try:
            retained = self.neural.update(
                observation.timestamp_s,
                observation.position_xy_m,
                segment=segment,
            )
            rows = self._convert((*self.neural.released, *retained), segment)
            elapsed = perf_counter() - started
            if self.deadline_s is not None and elapsed > self.deadline_s:
                # The finite update completed and consumed this input once.
                # Use the on-time classical history now, retaining the valid
                # neural posterior so the next scheduled input can recover.
                self.released = self.fallback.released
                self.metadata = self._metadata(
                    "fallback", "update_deadline_exceeded", elapsed
                )
                return fallback_rows
        except TimeoutError as error:
            self._fallback_reason = str(error) or "update_deadline_exceeded"
            rows = fallback_rows
            self.released = self.fallback.released
            self.metadata = self._metadata(
                "fallback", self._fallback_reason, perf_counter() - started
            )
            return rows
        except Exception as error:
            self._fallback_reason = "neural_error:{}".format(type(error).__name__)
            self.released = self.fallback.released
            self.metadata = self._metadata(
                "fallback", self._fallback_reason, perf_counter() - started
            )
            return fallback_rows

        released_count = len(self.neural.released)
        self.released = rows[:released_count]
        self.metadata = self._metadata("rtsnet", "", perf_counter() - started)
        return rows[released_count:]

    def _metadata(self, status, reason, elapsed):
        return {
            "status": status,
            "reason": reason,
            "elapsed_s": float(elapsed),
            "device": "cpu",
            "checkpoint_sha256": self._checkpoint_sha256,
        }


def load_rtsnet_history(
    checkpoint_path,
    receipt_path,
    config: Mapping,
    config_path,
    *,
    deadline_s: float | None = None,
):
    """Load an explicitly qualified CPU checkpoint after verifying its receipt."""
    checkpoint_path = Path(checkpoint_path)
    receipt_path = Path(receipt_path)
    config_path = Path(config_path)
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    archived_config = checkpoint_path.with_name("config.toml")
    # Legacy callers without an adjacent archive retain their exact file-hash
    # requirement. An existing frozen archive can never fall back to runtime.
    training_config_path = archived_config if archived_config.exists() else config_path
    _verify_receipt(
        receipt, checkpoint_path=checkpoint_path, config_path=training_config_path
    )
    equivalence = config_equivalence(load_benchmark(training_config_path), config)

    # Imports are intentionally local so importing the runtime wrapper does not
    # initialize PyTorch or select a device.
    import torch
    from leader_following.models.rtsnet import BoundedRTSNetSmoother, RTSNet1

    # Small recurrent matrices run predictably with one CPU inference thread.
    # This is also the thread setting used by the artifact qualification probe.
    torch.set_num_threads(1)
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if payload.get("architecture") != ARCHITECTURE:
        raise ValueError("Unsupported RTSNet checkpoint architecture")
    if tuple(payload.get("state_order", ())) != STATE_ORDER:
        raise ValueError("RTSNet checkpoint state order mismatch")
    if tuple(payload.get("observation_order", ())) != OBSERVATION_ORDER:
        raise ValueError("RTSNet checkpoint observation order mismatch")
    history = config["history"]
    if payload.get("lag_seconds") != float(history["lag_seconds"]):
        raise ValueError("RTSNet checkpoint lag does not match shared config")
    if payload.get("max_samples") != int(history["max_samples"]):
        raise ValueError("RTSNet checkpoint capacity does not match shared config")
    if not all(torch.isfinite(value).all() for value in payload["state_dict"].values()):
        raise ValueError("RTSNet checkpoint contains nonfinite weights")
    model = RTSNet1()
    model.load_state_dict(payload["state_dict"], strict=True)
    model.to("cpu")
    model.eval()
    smoother = BoundedRTSNetSmoother(
        model,
        lag_seconds=float(history["lag_seconds"]),
        max_samples=int(history["max_samples"]),
    )
    adapter = RTSNetHistoryAdapter(
        smoother,
        config=config,
        checkpoint_sha256=_sha256(checkpoint_path),
        device="cpu",
        deadline_s=deadline_s,
    )
    adapter.qualification_receipt_sha256 = _sha256(receipt_path)
    adapter.configuration_equivalence = equivalence
    return adapter
