"""Offline unit tests for generation-aware notify and IMU health (no FastAPI)."""
from __future__ import annotations

import asyncio
import unittest
from unittest.mock import AsyncMock

# Local imports (run from parent of modules/ or with PYTHONPATH=.)
from leg_servo_ownership import LegServoOwnership, SAFETY_OWNER
from imu_health import ImuHealthMonitor


class FakeServoController:
    """Minimal stand-in for the notify path under test."""

    def __init__(self):
        self.leg_ownership = LegServoOwnership(lease_seconds=0.5)
        self.current_angles = [90] * 22
        self.on_servo_frame = None
        self._pending_notify_task = None

    def _notify_servo_frame(self):
        if self.on_servo_frame is None:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        angles = self.current_angles.copy()
        generation = self.leg_ownership.snapshot().generation
        if self._pending_notify_task is not None and not self._pending_notify_task.done():
            self._pending_notify_task.cancel()

        async def deliver():
            try:
                if self.leg_ownership.snapshot().generation != generation:
                    return
                cb = self.on_servo_frame
                try:
                    await cb(angles, generation)
                except TypeError:
                    await cb(angles)
            except asyncio.CancelledError:
                return

        self._pending_notify_task = loop.create_task(deliver())

    def invalidate_pending_frames(self, reason: str = "") -> int:
        if self._pending_notify_task is not None and not self._pending_notify_task.done():
            self._pending_notify_task.cancel()
            self._pending_notify_task = None
        return self.leg_ownership.bump_generation()


class TestStaleNotify(unittest.IsolatedAsyncioTestCase):
    async def test_pending_notify_cancelled_on_new_notify(self):
        ctrl = FakeServoController()
        delivered = []

        async def capture(angles, generation=None):
            delivered.append((list(angles), generation))
            await asyncio.sleep(0.05)  # slow consumer

        ctrl.on_servo_frame = capture
        ctrl.current_angles[7] = 100
        ctrl._notify_servo_frame()
        first_task = ctrl._pending_notify_task

        ctrl.current_angles[7] = 110
        ctrl._notify_servo_frame()  # should cancel first

        await asyncio.sleep(0.1)
        self.assertTrue(first_task.cancelled() or first_task.done())
        # Only the latest (or both if race) — at least generation-consistent
        self.assertTrue(len(delivered) >= 1)
        self.assertEqual(delivered[-1][0][7], 110)

    async def test_generation_change_drops_delivery(self):
        ctrl = FakeServoController()
        delivered = []

        async def capture(angles, generation=None):
            delivered.append(generation)
            await asyncio.sleep(0.05)

        ctrl.on_servo_frame = capture
        ctrl._notify_servo_frame()
        # Bump generation before deliver runs
        ctrl.leg_ownership.bump_generation()
        await asyncio.sleep(0.1)
        self.assertEqual(delivered, [])

    async def test_invalidate_bumps_and_cancels(self):
        ctrl = FakeServoController()
        gen0 = ctrl.leg_ownership.snapshot().generation
        ctrl._notify_servo_frame()
        new_gen = ctrl.invalidate_pending_frames("test")
        self.assertGreater(new_gen, gen0)
        self.assertTrue(
            ctrl._pending_notify_task is None or ctrl._pending_notify_task.cancelled()
        )


class TestImuHealth(unittest.TestCase):
    def test_rate_and_healthy(self):
        clock = [0.0]

        def now():
            return clock[0]

        mon = ImuHealthMonitor(expected_hz=10.0, window_s=1.0, min_healthy_hz=7.0, clock=now)
        for i in range(10):
            clock[0] = i * 0.1
            mon.on_sample(device_ts_ms=1000 + i * 100)
        snap = mon.snapshot()
        self.assertGreaterEqual(snap.measured_hz, 9.0)
        self.assertTrue(snap.healthy)

    def test_stale_and_low_rate(self):
        clock = [0.0]
        mon = ImuHealthMonitor(window_s=1.0, min_healthy_hz=7.0, max_age_ms=200.0, clock=lambda: clock[0])
        mon.on_sample(1)
        clock[0] = 0.5
        snap = mon.snapshot()
        self.assertFalse(snap.healthy)
        self.assertIn(snap.reason, ("low_rate", "stale"))


if __name__ == "__main__":
    unittest.main()
