"""Timestamped 10 Hz IMU sample cache exposed on a 50 Hz control clock.

Policy: zero-order hold only. Each control tick reuses the latest received
physical sample and reports its age. It does not interpolate, fabricate, or
reinterpret sensor values. Samples older than max_age_ms are invalid.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Callable, Mapping, Optional, Tuple


class ImuSampleError(ValueError):
    pass


@dataclass(frozen=True)
class ImuSample:
    device_ts_ms: int
    received_monotonic: float
    gyro_rad_s: Optional[Tuple[float, float, float]]
    gravity_body: Optional[Tuple[float, float, float]]
    accel_g: Optional[Tuple[float, float, float]]


class ImuRateAdapter:
    def __init__(self, control_hz: float = 50.0, max_age_ms: int = 250,
                 clock: Callable[[], float] = time.monotonic):
        if control_hz <= 0 or max_age_ms <= 0:
            raise ValueError("control_hz and max_age_ms must be positive")
        self.period_s = 1.0 / float(control_hz)
        self.max_age_s = max_age_ms / 1000.0
        self._clock = clock
        self._latest: Optional[ImuSample] = None
        self._last_device_ts_ms: Optional[int] = None

    @staticmethod
    def _vec3(packet: Mapping, key: str):
        if key not in packet:
            return None
        raw = packet[key]
        if not isinstance(raw, (list, tuple)) or len(raw) != 3:
            raise ImuSampleError(f"{key} must contain exactly 3 values")
        values = tuple(float(v) for v in raw)
        if not all(math.isfinite(v) for v in values):
            raise ImuSampleError(f"{key} contains non-finite value")
        return values

    def ingest(self, packet: Mapping, received_monotonic: Optional[float] = None) -> ImuSample:
        if packet.get("type") != "imu_contacts":
            raise ImuSampleError("expected imu_contacts packet")
        if "ts_ms" not in packet:
            raise ImuSampleError("ts_ms is required for freshness tracking")
        try:
            ts = int(packet["ts_ms"])
        except (TypeError, ValueError) as exc:
            raise ImuSampleError("ts_ms must be an integer") from exc
        if ts < 0:
            raise ImuSampleError("ts_ms must be non-negative")
        if self._last_device_ts_ms is not None and ts <= self._last_device_ts_ms:
            raise ImuSampleError("out-of-order or duplicate IMU timestamp")
        gyro = self._vec3(packet, "gyro_rad_s")
        gravity = self._vec3(packet, "gravity_body")
        accel = self._vec3(packet, "accel_g")
        if gyro is None and gravity is None and accel is None:
            raise ImuSampleError("packet contains no IMU vector")
        sample = ImuSample(ts, self._clock() if received_monotonic is None else received_monotonic,
                           gyro, gravity, accel)
        self._latest = sample
        self._last_device_ts_ms = ts
        return sample

    def tick(self, now_monotonic: Optional[float] = None) -> dict:
        """Return one 50 Hz control snapshot; caller owns tick scheduling."""
        now = self._clock() if now_monotonic is None else now_monotonic
        sample = self._latest
        if sample is None:
            return {"valid": False, "reason": "no_sample", "age_ms": None,
                    "sample_ts_ms": None, "gyro_rad_s": None,
                    "gravity_body": None, "accel_g": None}
        age_s = max(0.0, now - sample.received_monotonic)
        valid = age_s <= self.max_age_s
        return {"valid": valid, "reason": None if valid else "stale",
                "age_ms": round(age_s * 1000.0, 3),
                "sample_ts_ms": sample.device_ts_ms,
                "gyro_rad_s": sample.gyro_rad_s,
                "gravity_body": sample.gravity_body,
                "accel_g": sample.accel_g,
                "held": True}
