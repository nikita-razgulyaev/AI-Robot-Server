"""Rolling-window health monitor for imu_contacts stream (~10 Hz expected).

Tracks measured rate, drops, max age and exposes a compact snapshot that
can be pushed to panel clients as type=imu_health.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Deque, Optional


@dataclass
class ImuHealthSnapshot:
    measured_hz: float
    samples_in_window: int
    drop_count: int
    max_age_ms: float
    last_ts_ms: Optional[int]
    healthy: bool
    reason: str


class ImuHealthMonitor:
    """Expect ~10 Hz imu_contacts. Window default 2.0 s."""

    def __init__(
        self,
        expected_hz: float = 10.0,
        window_s: float = 2.0,
        min_healthy_hz: float = 7.0,
        max_age_ms: float = 250.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        if expected_hz <= 0 or window_s <= 0:
            raise ValueError("expected_hz and window_s must be positive")
        self.expected_hz = float(expected_hz)
        self.window_s = float(window_s)
        self.min_healthy_hz = float(min_healthy_hz)
        self.max_age_ms = float(max_age_ms)
        self._clock = clock
        self._timestamps: Deque[float] = deque()  # monotonic receive times
        self._last_device_ts_ms: Optional[int] = None
        self._drop_count = 0
        self._last_receive_mono: Optional[float] = None

    def on_sample(self, device_ts_ms: Optional[int] = None) -> None:
        now = self._clock()
        self._timestamps.append(now)
        self._last_receive_mono = now

        # Drop / out-of-order detection by device timestamp.
        if device_ts_ms is not None:
            if self._last_device_ts_ms is not None and device_ts_ms <= self._last_device_ts_ms:
                self._drop_count += 1
            else:
                self._last_device_ts_ms = int(device_ts_ms)

        self._prune(now)

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_s
        while self._timestamps and self._timestamps[0] < cutoff:
            self._timestamps.popleft()

    def snapshot(self) -> ImuHealthSnapshot:
        now = self._clock()
        self._prune(now)
        n = len(self._timestamps)
        measured = n / self.window_s if self.window_s > 0 else 0.0

        if self._last_receive_mono is None:
            age_ms = float("inf")
        else:
            age_ms = max(0.0, (now - self._last_receive_mono) * 1000.0)

        healthy = True
        reason = "ok"
        if n == 0:
            healthy = False
            reason = "no_samples"
        elif measured < self.min_healthy_hz:
            healthy = False
            reason = "low_rate"
        elif age_ms > self.max_age_ms:
            healthy = False
            reason = "stale"

        return ImuHealthSnapshot(
            measured_hz=round(measured, 2),
            samples_in_window=n,
            drop_count=self._drop_count,
            max_age_ms=round(age_ms, 1) if age_ms != float("inf") else -1.0,
            last_ts_ms=self._last_device_ts_ms,
            healthy=healthy,
            reason=reason,
        )

    def as_dict(self) -> dict:
        s = self.snapshot()
        return {
            "type": "imu_health",
            "measured_hz": s.measured_hz,
            "samples_in_window": s.samples_in_window,
            "drop_count": s.drop_count,
            "max_age_ms": s.max_age_ms,
            "last_ts_ms": s.last_ts_ms,
            "healthy": s.healthy,
            "reason": s.reason,
            "expected_hz": self.expected_hz,
        }
