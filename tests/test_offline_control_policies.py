import unittest

from modules.leg_servo_ownership import LegServoOwnership, OwnershipError, LEG_SERVO_IDS, SAFETY_OWNER
from modules.imu_rate_adapter import ImuRateAdapter, ImuSampleError


class FakeClock:
    def __init__(self): self.now = 10.0
    def __call__(self): return self.now
    def advance(self, seconds): self.now += seconds


class OwnershipTests(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.gate = LegServoOwnership(lease_seconds=0.5, clock=self.clock)

    def test_one_owner_blocks_competing_leg_writer(self):
        self.gate.claim("ppo")
        self.assertTrue(self.gate.authorize_write("ppo", LEG_SERVO_IDS))
        self.assertFalse(self.gate.authorize_write("animation", [7, 8]))
        self.assertTrue(self.gate.authorize_write("animation", [0, 1]))
        self.assertEqual(self.gate.stats()["denials"], 1)

    def test_full_frame_writer_is_rejected_if_it_touches_leg_channels(self):
        self.gate.claim("ppo")
        self.assertFalse(self.gate.authorize_write("voice_pose", range(22)))

    def test_write_guard_holds_exclusive_permission_for_mutation(self):
        self.gate.claim("ppo")
        with self.gate.write_guard("ppo", [7, 8]):
            pass
        with self.assertRaises(OwnershipError):
            with self.gate.write_guard("animation", [7, 8]):
                self.fail("conflicting writer entered critical section")

    def test_release_allows_next_owner(self):
        self.gate.claim("ppo")
        self.assertTrue(self.gate.release("ppo"))
        self.gate.claim("manual")
        self.assertEqual(self.gate.snapshot().owner, "manual")

    def test_lease_expiry_allows_takeover(self):
        self.gate.claim("ppo")
        self.clock.advance(0.51)
        self.gate.claim("manual")
        self.assertEqual(self.gate.snapshot().owner, "manual")

    def test_heartbeat_extends_lease(self):
        self.gate.claim("ppo")
        self.clock.advance(0.4)
        self.gate.heartbeat("ppo")
        self.clock.advance(0.2)
        self.assertTrue(self.gate.authorize_write("ppo", [7]))

    def test_safety_preempts_and_revokes_owner(self):
        self.gate.claim("ppo")
        self.assertTrue(self.gate.authorize_write(SAFETY_OWNER, [7, 8, 9]))
        self.assertFalse(self.gate.authorize_write("ppo", [7]))
        self.assertEqual(self.gate.snapshot().owner, SAFETY_OWNER)
        self.assertEqual(self.gate.stats()["safety_preemptions"], 1)
        self.clock.advance(3.01)
        self.assertIsNone(self.gate.snapshot().owner)

    def test_cannot_claim_reserved_safety_identity(self):
        with self.assertRaises(OwnershipError):
            self.gate.claim(SAFETY_OWNER)


class ImuRateAdapterTests(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.adapter = ImuRateAdapter(control_hz=50, max_age_ms=250, clock=self.clock)

    def packet(self, ts):
        return {"type": "imu_contacts", "ts_ms": ts,
                "gyro_rad_s": [0.1, 0.2, 0.3],
                "gravity_body": [0, 0, 1], "accel_g": [0, 0, 1]}

    def test_50hz_ticks_hold_10hz_sample_and_report_age(self):
        self.adapter.ingest(self.packet(1000))
        first = self.adapter.tick()
        self.clock.advance(0.02)
        second = self.adapter.tick()
        self.assertTrue(first["valid"] and second["valid"])
        self.assertEqual(first["sample_ts_ms"], second["sample_ts_ms"])
        self.assertTrue(second["held"])
        self.assertEqual(second["age_ms"], 20.0)

    def test_stale_sample_is_explicitly_invalid(self):
        self.adapter.ingest(self.packet(1000))
        self.clock.advance(0.251)
        result = self.adapter.tick()
        self.assertFalse(result["valid"])
        self.assertEqual(result["reason"], "stale")
        self.assertIsNotNone(result["gyro_rad_s"])

    def test_missing_sample_is_invalid_not_zero_filled(self):
        result = self.adapter.tick()
        self.assertFalse(result["valid"])
        self.assertIsNone(result["gyro_rad_s"])

    def test_rejects_duplicate_or_out_of_order_timestamp(self):
        self.adapter.ingest(self.packet(1000))
        with self.assertRaises(ImuSampleError):
            self.adapter.ingest(self.packet(1000))
        with self.assertRaises(ImuSampleError):
            self.adapter.ingest(self.packet(999))

    def test_rejects_nonfinite_vector(self):
        packet = self.packet(1000)
        packet["gyro_rad_s"] = [0, float("nan"), 0]
        with self.assertRaises(ImuSampleError):
            self.adapter.ingest(packet)


if __name__ == "__main__":
    unittest.main(verbosity=2)
